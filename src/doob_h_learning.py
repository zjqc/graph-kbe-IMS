"""Projected Doob h-learning for hybrid finite-horizon PH-CTMC path tapes.

Trains a calibrated success-probability critic h_theta(t,Phi(Z_t)) by combining
a proper scoring rule, a projected backward residual computed from exact
physical event-successor replay, explicit deterministic-interface consistency,
and true terminal/absorbing boundary targets.  These empirical losses do not
establish that Phi(Z_t) is Markov.  Downstream mechanism scoring loads the
checkpoint and uses V_theta=-log h_theta as a proposal potential.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import hashlib
import json
import os
import secrets
import shutil
import tempfile
import time

import numpy as np

from .doob_variational import _collect, _standardize, _row_weights, _risk_weight_sensitivity, _feature_scale_diagnostics
from .main_state_aliasing import evaluate_projection_aliasing_gate

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover
    torch = None
    nn = None
    F = None
    TORCH_IMPORT_ERROR = repr(_e)

try:
    from sklearn.metrics import roc_auc_score, brier_score_loss
except Exception:  # pragma: no cover
    roc_auc_score = None
    brier_score_loss = None
try:
    from scipy.stats import kendalltau
except Exception:  # pragma: no cover
    kendalltau = None

try:
    from .doob_gnn import FlatGNNPotential, infer_graph_spec
    DOOB_H_GNN_IMPORT_ERROR = None
except Exception as _gnn_e:  # pragma: no cover
    FlatGNNPotential = None
    infer_graph_spec = None
    DOOB_H_GNN_IMPORT_ERROR = repr(_gnn_e)


@dataclass
class DoobHLearningResult:
    enabled: bool
    status: str
    mode: str
    risk_weight_mode: str
    risk_temperature: float
    feature_names: list[str]
    group_names: list[str]
    feature_mean: list[float]
    feature_std: list[float]
    theta_linear: list[float]
    objective_train: float
    objective_val: float | None
    optimization_info: dict[str, Any]
    diagnostics: dict[str, Any]
    group_tilts: list[dict[str, Any]]
    top_positive_tilts: list[dict[str, Any]]
    top_negative_tilts: list[dict[str, Any]]
    timing: dict[str, Any]
    potential_model: str = 'doob_h_mlp'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _EarlyStopper:
    enabled: bool
    min_epochs: int
    patience: int
    min_delta: float
    best_metric: float = float('inf')
    best_epoch: int = -1
    anchor_metric: float = float('inf')
    stale_epochs: int = 0
    stop_reason: str = 'max_epochs_reached'

    @classmethod
    def from_config(cls, cfg: dict[str, Any], warmup_epochs: int) -> '_EarlyStopper':
        requested = int(cfg.get('min_epochs_before_early_stop', 0))
        return cls(
            enabled=bool(cfg.get('early_stopping', False)),
            min_epochs=max(requested, int(warmup_epochs) + 8),
            patience=max(1, int(cfg.get('early_stop_patience', cfg.get('patience', 8)))),
            min_delta=max(0.0, float(cfg.get('early_stop_min_delta', 0.0))),
        )

    def observe(self, epoch: int, metric: float, *, checkpoint_eligible: bool = True) -> tuple[bool, bool]:
        if not checkpoint_eligible:
            return False, False
        metric = float(metric)
        is_best = metric < self.best_metric
        if is_best:
            self.best_metric = metric
            self.best_epoch = int(epoch)
        if metric < self.anchor_metric - self.min_delta:
            self.anchor_metric = metric
            self.stale_epochs = 0
        elif int(epoch) + 1 >= self.min_epochs:
            self.stale_epochs += 1
        should_stop = bool(
            self.enabled
            and int(epoch) + 1 >= self.min_epochs
            and self.stale_epochs >= self.patience
        )
        if should_stop:
            self.stop_reason = 'validation_metric_plateau'
        return is_best, should_stop


def predictive_checkpoint_metric(metrics: dict[str, Any]) -> float:
    """Return the fixed predictive-checkpoint objective for validation metrics."""
    return (
        float(metrics['brier'])
        + 0.5 * float(metrics['ece'])
        + 0.5 * abs(float(metrics['calibration_gap']))
    )


def resolve_checkpoint_policy(cfg: dict[str, Any]) -> str:
    policy = str(cfg.get('checkpoint_policy', 'harmonic')).strip().lower()
    if policy not in {'predictive', 'harmonic'}:
        raise ValueError("checkpoint_policy must be 'predictive' or 'harmonic'")
    return policy


def resolve_aliasing_aware_training_contract(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve training weights, checkpoint selection, and exactness claim guards.

    A blocked projection-aliasing gate is an input to training, not a diagnostic
    appended after optimization.  Under that gate the projected generator
    residual may still be evaluated, but it cannot affect gradients or select
    the default checkpoint.  The compatibility identifier
    ``short_trajectory_semigroup`` denotes the required history-aware finite-lag
    fallback; it is not permission to claim a semigroup on ``Phi`` alone.
    """

    requested_checkpoint_policy = resolve_checkpoint_policy(cfg)
    requested_lambda_generator = float(
        cfg.get('lambda_generator', cfg.get('lambda_gen', 0.5))
    )
    if not np.isfinite(requested_lambda_generator) or requested_lambda_generator < 0.0:
        raise ValueError('lambda_generator must be finite and nonnegative')
    projection_aliasing_gate = evaluate_projection_aliasing_gate(
        cfg.get('projection_aliasing_diagnostic'),
        cfg.get('projection_aliasing_gate'),
        lumpability_proved=bool(cfg.get('lumpability_proved', False)),
        lumpability_proof_sha256=cfg.get('lumpability_proof_sha256'),
    )
    blocked = not bool(
        projection_aliasing_gate.get('approximate_projected_claim_allowed', False)
    )
    exact_allowed = bool(
        projection_aliasing_gate.get('exact_projected_kbe_allowed', False)
    )
    if blocked:
        effective_checkpoint_policy = 'predictive'
        effective_lambda_generator = 0.0
        projected_generator_residual_role = 'diagnostic_only'
        learner_mode = 'history_aware_finite_lag_conditional_propagator'
    else:
        effective_checkpoint_policy = requested_checkpoint_policy
        effective_lambda_generator = requested_lambda_generator
        projected_generator_residual_role = (
            'verified_lumped_operator_regularizer'
            if exact_allowed
            else 'heuristic_regularizer'
        )
        learner_mode = str(projection_aliasing_gate['recommended_learner'])
    return {
        'contract_version': 't0_aliasing_aware_training_v1',
        'projection_aliasing_gate': projection_aliasing_gate,
        'requested_checkpoint_policy': requested_checkpoint_policy,
        'effective_checkpoint_policy': effective_checkpoint_policy,
        'checkpoint_policy_forced': bool(
            effective_checkpoint_policy != requested_checkpoint_policy
        ),
        'requested_lambda_generator': float(requested_lambda_generator),
        'effective_lambda_generator': float(effective_lambda_generator),
        'generator_optimization_forced_off': bool(
            blocked and requested_lambda_generator > 0.0
        ),
        'projected_generator_residual_role': projected_generator_residual_role,
        'learner_mode': learner_mode,
        'compatibility_learner_identifier': str(
            projection_aliasing_gate['recommended_learner']
        ),
        'exact_projected_generator_claim_allowed': exact_allowed,
        'exact_projected_semigroup_claim_allowed': exact_allowed,
        'projected_information_sets_assumed_nested': False,
    }


def resolve_doob_h_model_variant(cfg: dict[str, Any]) -> dict[str, Any]:
    potential_model = str(cfg.get('potential_model', 'doob_h_mlp')).strip().lower()
    configured_variant = cfg.get('model_variant')
    if configured_variant is None:
        gnn_aliases = {'doob_h_gnn', 'h_gnn', 'gnn_h', 'graph_h', 'graph_doob_h'}
        model_variant = 'gnn' if potential_model in gnn_aliases else 'mlp'
    else:
        model_variant = str(configured_variant).strip().lower()
    supported = {'mlp', 'gnn', 'gnn_no_message', 'gnn_identity', 'gnn_attention', 'hybrid'}
    if model_variant not in supported:
        raise ValueError(f'unsupported model_variant={model_variant!r}')
    use_gnn = model_variant in {'gnn', 'gnn_no_message', 'gnn_identity', 'gnn_attention'}
    use_hybrid = model_variant == 'hybrid'
    hidden_dim = int(cfg.get('hidden_dim', cfg.get('gnn_hidden_dim', 64) if use_gnn else 128))
    n_layers = int(cfg.get('n_layers', cfg.get('mlp_layers', 2) if use_gnn else 3))
    return {
        'model_variant': model_variant,
        'potential_model': 'doob_h_hybrid' if use_hybrid else ('doob_h_gnn' if use_gnn else 'doob_h_mlp'),
        'use_gnn': use_gnn,
        'use_hybrid': use_hybrid,
        'use_identity_features': model_variant in {'gnn_identity', 'gnn_attention'},
        'readout_mode': 'mean_attention' if model_variant == 'gnn_attention' else 'mean',
        'message_steps': 0 if model_variant == 'gnn_no_message' else int(cfg.get('message_steps', cfg.get('gnn_message_steps', 2))),
        'hidden_dim': hidden_dim,
        'n_layers': n_layers,
        'hybrid_alpha_init': float(cfg.get('hybrid_alpha_init', 1.0)),
    }


def select_dual_checkpoint_records(
    history: list[dict[str, Any]],
    warmup_epochs: int,
    *,
    brier_tolerance: float = 0.01,
    ece_tolerance: float = 0.015,
) -> dict[str, dict[str, Any]]:
    """Select predictive and harmonic records from eligible training history."""
    eligible = [
        record
        for record in history
        if int(record['epoch']) >= int(warmup_epochs)
        and bool(record.get('checkpoint_eligible', True))
    ]
    if not eligible:
        raise ValueError('no checkpoint-eligible epochs at or after warmup_epochs')

    def metrics(record: dict[str, Any]) -> dict[str, Any]:
        return record.get('val', record)

    best_predictive = min(
        eligible,
        key=lambda record: (
            predictive_checkpoint_metric(metrics(record)),
            int(record['epoch']),
        ),
    )
    predictive_metrics = metrics(best_predictive)
    max_brier = float(predictive_metrics['brier']) + float(brier_tolerance)
    max_ece = float(predictive_metrics['ece']) + float(ece_tolerance)
    harmonic_candidates = [
        record
        for record in eligible
        if float(metrics(record)['brier']) <= max_brier
        and float(metrics(record)['ece']) <= max_ece
    ]
    best_harmonic = min(
        harmonic_candidates,
        key=lambda record: (
            float(metrics(record)['generator_residual_mse']),
            predictive_checkpoint_metric(metrics(record)),
            int(record['epoch']),
        ),
    )
    return {
        'best_predictive': best_predictive,
        'best_harmonic': best_harmonic,
    }


def bind_dual_checkpoint_states(
    history: list[dict[str, Any]],
    epoch_states: Any,
    warmup_epochs: int,
) -> dict[str, dict[str, Any]]:
    selected = select_dual_checkpoint_records(history, warmup_epochs)
    bound: dict[str, dict[str, Any]] = {}
    for policy, selection_key in (('predictive', 'best_predictive'), ('harmonic', 'best_harmonic')):
        record = selected[selection_key]
        epoch = int(record['epoch'])
        if epoch not in epoch_states:
            raise ValueError(f'missing model state for selected checkpoint epoch={epoch}')
        bound[policy] = {'record': record, 'state_dict': epoch_states[epoch]}
    return bound


def build_checkpoint_selection_audit(
    checkpoint_policy: str,
    checkpoint_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if checkpoint_policy not in {'predictive', 'harmonic'}:
        raise ValueError("checkpoint_policy must be 'predictive' or 'harmonic'")
    selected = checkpoint_records[checkpoint_policy]
    objective_name = 'predictive_metric' if checkpoint_policy == 'predictive' else 'generator_residual_mse'
    objective_value = (
        float(selected['predictive_metric'])
        if checkpoint_policy == 'predictive'
        else float(selected['val']['generator_residual_mse'])
    )
    return {
        'selected_checkpoint_policy': checkpoint_policy,
        'selected_objective_name': objective_name,
        'selected_objective_value': objective_value,
        'checkpoint_selections': checkpoint_records,
    }


class _EpochStateSpool:
    """Bound training memory by storing eligible epoch states on temporary disk."""

    def __init__(self, parent: Path):
        parent = Path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix='.doob_h_epoch_states_', dir=parent)
        self.path = Path(self._temporary.name)
        self.epochs: set[int] = set()

    def save(self, epoch: int, state_dict: dict[str, Any]) -> None:
        epoch = int(epoch)
        payload = {
            'state_dict': {
                name: value.detach().cpu() if hasattr(value, 'detach') else value
                for name, value in state_dict.items()
            }
        }
        torch.save(payload, self.path / f'epoch_{epoch:06d}.pt')
        self.epochs.add(epoch)

    def __contains__(self, epoch: object) -> bool:
        return isinstance(epoch, int) and epoch in self.epochs

    def __getitem__(self, epoch: int) -> dict[str, Any]:
        path = self.path / f'epoch_{int(epoch):06d}.pt'
        try:
            payload = torch.load(str(path), map_location='cpu', weights_only=True)
        except TypeError:  # PyTorch < 2.6
            payload = torch.load(str(path), map_location='cpu')
        return dict(payload['state_dict'])

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> '_EpochStateSpool':
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def _atomic_publish_checkpoint_files(staged_to_target: list[tuple[Path, Path]]) -> None:
    if not staged_to_target:
        return
    backup_dir = staged_to_target[0][0].parent / 'backups'
    backup_dir.mkdir()
    backups: dict[Path, Path | None] = {}
    published: list[Path] = []
    try:
        for _, target in staged_to_target:
            backup = backup_dir / target.name
            if target.exists():
                os.replace(target, backup)
                backups[target] = backup
            else:
                backups[target] = None
        for staged, target in staged_to_target:
            os.replace(staged, target)
            published.append(target)
    except Exception:
        for target in published:
            if target.exists():
                target.unlink()
        for target, backup in backups.items():
            if backup is not None and backup.exists():
                os.replace(backup, target)
        raise


def _save_dual_checkpoint_bundle(
    *,
    artifact_dir: Path,
    model_label: str,
    model_variant: str,
    checkpoint_states: dict[str, dict[str, Any]],
    checkpoint_records: dict[str, dict[str, Any]],
    tensor_metadata: dict[str, Any],
    common_meta: dict[str, Any],
    default_policy: str = 'harmonic',
) -> dict[str, dict[str, str]]:
    """Save predictive/harmonic checkpoints and a policy-selected compatibility alias."""
    policies = {'predictive', 'harmonic'}
    if set(checkpoint_states) != policies or set(checkpoint_records) != policies:
        raise ValueError('checkpoint_states and checkpoint_records must contain predictive and harmonic')
    if default_policy not in policies:
        raise ValueError("default checkpoint policy must be 'predictive' or 'harmonic'")
    if model_variant not in {'mlp', 'gnn', 'gnn_no_message', 'gnn_identity', 'gnn_attention', 'hybrid'}:
        raise ValueError(f'checkpoint roundtrip is not implemented for model_variant={model_variant!r}')

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_id = secrets.randbits(62)
    staging_dir = Path(tempfile.mkdtemp(prefix=f'.{model_label}_checkpoint_bundle_', dir=artifact_dir))
    paths: dict[str, dict[str, str]] = {}
    staged_to_target: list[tuple[Path, Path]] = []
    try:
        for policy_code, policy in enumerate(('predictive', 'harmonic')):
            record = dict(checkpoint_records[policy])
            epoch = int(record['epoch'])
            checkpoint_path = artifact_dir / f'{model_label}_best_{policy}.pt'
            meta_path = checkpoint_path.with_name(checkpoint_path.stem + '_meta.json')
            staged_checkpoint = staging_dir / checkpoint_path.name
            staged_meta = staging_dir / meta_path.name
            payload = dict(tensor_metadata)
            payload['state_dict'] = {
                name: value.detach().cpu() if hasattr(value, 'detach') else value
                for name, value in checkpoint_states[policy].items()
            }
            payload['best_epoch'] = torch.tensor(epoch, dtype=torch.int64)
            payload['checkpoint_epoch'] = torch.tensor(epoch, dtype=torch.int64)
            payload['checkpoint_policy_code'] = torch.tensor(policy_code, dtype=torch.int64)
            payload['checkpoint_bundle_id'] = torch.tensor(bundle_id, dtype=torch.int64)
            torch.save(payload, staged_checkpoint)

            meta = dict(common_meta)
            meta['model_variant'] = str(model_variant)
            meta['checkpoint_policy'] = policy
            meta['checkpoint_policy_code'] = policy_code
            meta['checkpoint_bundle_id'] = bundle_id
            meta['best_epoch'] = epoch
            meta['selection_record'] = record
            model_config = dict(meta.get('model_config', {}) or {})
            model_config['model_variant'] = str(model_variant)
            meta['model_config'] = model_config
            staged_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
            staged_to_target.extend([(staged_checkpoint, checkpoint_path), (staged_meta, meta_path)])
            paths[policy] = {
                'checkpoint_path': str(checkpoint_path),
                'checkpoint_meta_path': str(meta_path),
            }

        alias_path = artifact_dir / f'{model_label}_best.pt'
        alias_meta_path = alias_path.with_name(alias_path.stem + '_meta.json')
        selected_checkpoint = staging_dir / Path(paths[default_policy]['checkpoint_path']).name
        selected_meta = staging_dir / Path(paths[default_policy]['checkpoint_meta_path']).name
        staged_alias = staging_dir / alias_path.name
        staged_alias_meta = staging_dir / alias_meta_path.name
        shutil.copyfile(selected_checkpoint, staged_alias)
        shutil.copyfile(selected_meta, staged_alias_meta)
        staged_to_target.extend([(staged_alias, alias_path), (staged_alias_meta, alias_meta_path)])
        paths['default'] = {
            'checkpoint_path': str(alias_path),
            'checkpoint_meta_path': str(alias_meta_path),
        }
        _atomic_publish_checkpoint_files(staged_to_target)
        return paths
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _reset_cuda_peak_memory(torch_module: Any, device: str) -> None:
    if str(device).startswith('cuda') and torch_module is not None and torch_module.cuda.is_available():
        torch_module.cuda.reset_peak_memory_stats()


def _peak_cuda_memory_gb(torch_module: Any, device: str) -> float:
    if not str(device).startswith('cuda') or torch_module is None or not torch_module.cuda.is_available():
        return 0.0
    return float(torch_module.cuda.max_memory_allocated() / (1024.0 ** 3))


def _release_cuda_cache(torch_module: Any, device: str) -> None:
    if str(device).startswith('cuda') and torch_module is not None and torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()


if torch is not None:
    class DoobHCritic(nn.Module):
        def __init__(self, feature_dim: int, hidden_dim: int = 128, n_layers: int = 3, dropout: float = 0.0, eps: float = 1e-4):
            super().__init__()
            self.eps = float(eps)
            layers: list[nn.Module] = []
            d = int(feature_dim) + 1
            for _ in range(max(1, int(n_layers))):
                layers += [nn.Linear(d, int(hidden_dim)), nn.LayerNorm(int(hidden_dim)), nn.GELU()]
                if float(dropout) > 0:
                    layers.append(nn.Dropout(float(dropout)))
                d = int(hidden_dim)
            layers.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x_std: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
            if t_norm.ndim == 1:
                t_norm = t_norm.unsqueeze(-1)
            raw = torch.sigmoid(self.net(torch.cat([x_std, t_norm], dim=-1))).squeeze(-1)
            return self.eps + (1.0 - 2.0 * self.eps) * raw


    class DoobHGNNCritic(nn.Module):
        """Graph neural critic that learns h_theta(t,x), not V_theta.

        The old GNN path in :mod:`src.doob_gnn` was a potential model and
        therefore returned a free scalar V.  This corrected wrapper appends
        normalized time as a global graph feature and maps the graph-network
        logit through a sigmoid, so the trained object is the conditional
        success probability h_theta(t,x) in (eps, 1-eps).  Downstream exact
        action scoring still uses V=-log h, but only after training h with the
        proper scoring and Kolmogorov-backward residual used by Doob-h learning.
        """

        def __init__(
            self,
            feature_names: list[str],
            structural_summary: dict[str, Any] | None = None,
            hidden_dim: int = 64,
            message_steps: int = 2,
            n_layers: int = 2,
            dropout: float = 0.0,
            eps: float = 1e-4,
            device: str | None = None,
            residual_scale: float = 0.25,
            use_layer_norm: bool = True,
            output_scale: float = 0.0,
            use_identity_features: bool = False,
            readout_mode: str = 'mean',
        ):
            super().__init__()
            if FlatGNNPotential is None or infer_graph_spec is None:
                raise RuntimeError('Doob-h GNN requested but src.doob_gnn is unavailable: ' + str(DOOB_H_GNN_IMPORT_ERROR))
            self.eps = float(eps)
            self.feature_dim = int(len(feature_names))
            self.feature_names = list(feature_names)
            augmented_names = list(feature_names) + ['__time_norm__']
            self.spec = infer_graph_spec(augmented_names, structural_summary)
            self.backbone = FlatGNNPotential(
                self.spec,
                feature_dim=len(augmented_names),
                hidden=int(hidden_dim),
                message_steps=int(message_steps),
                layers=int(n_layers),
                dropout=float(dropout),
                device=device,
                residual_scale=float(residual_scale),
                use_layer_norm=bool(use_layer_norm),
                output_scale=float(output_scale),
                use_identity_features=bool(use_identity_features),
                readout_mode=str(readout_mode),
            )

        def forward(self, x_std: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
            if t_norm.ndim == 1:
                t_norm = t_norm.unsqueeze(-1)
            t_norm = torch.clamp(t_norm.to(dtype=x_std.dtype, device=x_std.device), 0.0, 1.0)
            aug = torch.cat([x_std, t_norm], dim=-1)
            raw = torch.sigmoid(self.backbone(aug)).reshape(-1)
            return self.eps + (1.0 - 2.0 * self.eps) * raw

        def graph_spec_report(self) -> dict[str, Any]:
            try:
                return self.spec.to_report()
            except Exception:
                return {}


    class DoobHHybridCritic(nn.Module):
        """MLP safety branch plus a zero-initialized graph residual branch."""

        def __init__(
            self,
            feature_names: list[str],
            structural_summary: dict[str, Any] | None = None,
            hidden_dim: int = 128,
            message_steps: int = 2,
            n_layers: int = 3,
            dropout: float = 0.0,
            eps: float = 1e-4,
            device: str | None = None,
            residual_scale: float = 0.25,
            use_layer_norm: bool = True,
            output_scale: float = 0.0,
            alpha_init: float = 1.0,
        ):
            super().__init__()
            self.eps = float(eps)
            self.mlp_branch = DoobHCritic(len(feature_names), hidden_dim, n_layers, dropout, eps)
            augmented_names = list(feature_names) + ['__time_norm__']
            self.spec = infer_graph_spec(augmented_names, structural_summary)
            self.graph_branch = FlatGNNPotential(
                self.spec,
                feature_dim=len(augmented_names),
                hidden=int(hidden_dim),
                message_steps=int(message_steps),
                layers=int(n_layers),
                dropout=float(dropout),
                device=device,
                residual_scale=float(residual_scale),
                use_layer_norm=bool(use_layer_norm),
                output_scale=float(output_scale),
            )
            final_linear = [module for module in self.graph_branch.gnn.out.modules() if isinstance(module, nn.Linear)][-1]
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)
            self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

        def forward(self, x_std: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
            if t_norm.ndim == 1:
                t_norm = t_norm.unsqueeze(-1)
            t_norm = torch.clamp(t_norm.to(dtype=x_std.dtype, device=x_std.device), 0.0, 1.0)
            base = self.mlp_branch(x_std, t_norm).clamp(self.eps, 1.0 - self.eps)
            base_unit = ((base - self.eps) / (1.0 - 2.0 * self.eps)).clamp(1e-7, 1.0 - 1e-7)
            graph_logit = self.graph_branch(torch.cat([x_std, t_norm], dim=-1)).reshape(-1)
            raw = torch.sigmoid(torch.logit(base_unit) + self.alpha * graph_logit)
            return self.eps + (1.0 - 2.0 * self.eps) * raw

        def graph_spec_report(self) -> dict[str, Any]:
            try:
                return self.spec.to_report()
            except Exception:
                return {}


    def build_doob_h_model(
        *,
        feature_names: list[str],
        structural_summary: dict[str, Any] | None,
        cfg: dict[str, Any],
        device: str,
    ) -> tuple[nn.Module, dict[str, Any]]:
        info = resolve_doob_h_model_variant(cfg)
        common = {
            'hidden_dim': int(info['hidden_dim']),
            'n_layers': int(info['n_layers']),
            'dropout': float(cfg.get('dropout', 0.0)),
            'eps': float(cfg.get('h_eps', 1e-4)),
        }
        if bool(info['use_hybrid']):
            model = DoobHHybridCritic(
                feature_names,
                structural_summary=structural_summary,
                message_steps=int(info['message_steps']),
                device=device,
                residual_scale=float(cfg.get('residual_scale', 0.25)),
                use_layer_norm=bool(cfg.get('use_layer_norm', True)),
                output_scale=float(cfg.get('output_scale', 0.0)),
                alpha_init=float(info['hybrid_alpha_init']),
                **common,
            )
        elif bool(info['use_gnn']):
            model = DoobHGNNCritic(
                feature_names,
                structural_summary=structural_summary,
                message_steps=int(info['message_steps']),
                device=device,
                residual_scale=float(cfg.get('residual_scale', 0.25)),
                use_layer_norm=bool(cfg.get('use_layer_norm', True)),
                output_scale=float(cfg.get('output_scale', 0.0)),
                use_identity_features=bool(info['use_identity_features']),
                readout_mode=str(info['readout_mode']),
                **common,
            )
        else:
            model = DoobHCritic(len(feature_names), common['hidden_dim'], common['n_layers'], common['dropout'], common['eps'])
        return model.to(device), info
else:  # pragma: no cover
    DoobHCritic = object
    DoobHGNNCritic = object
    DoobHHybridCritic = object

    def build_doob_h_model(*args, **kwargs):
        raise RuntimeError('PyTorch is required for Doob-h models')


def _tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def _safe_auc(y, p):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    if roc_auc_score is not None:
        try:
            return float(roc_auc_score(y, p))
        except Exception:
            pass
    # Dependency-free Mann-Whitney fallback.  This prevents AUC from becoming
    # null merely because scikit-learn is unavailable in a deployment runtime.
    try:
        pos = p[y >= 0.5]
        neg = p[y < 0.5]
        if pos.size == 0 or neg.size == 0:
            return None
        vals = np.concatenate([pos, neg])
        order = np.argsort(vals, kind='mergesort')
        ranks = np.empty(vals.size, dtype=float)
        i = 0
        while i < vals.size:
            j = i + 1
            while j < vals.size and vals[order[j]] == vals[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        rank_pos = float(np.sum(ranks[:pos.size]))
        auc = (rank_pos - pos.size * (pos.size + 1.0) / 2.0) / max(1.0, pos.size * neg.size)
        return float(auc)
    except Exception:
        return None


def _brier(y, p):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    if y.size == 0:
        return None
    if brier_score_loss is not None:
        try:
            return float(brier_score_loss(y, np.clip(p, 1e-7, 1-1e-7)))
        except Exception:
            pass
    return float(np.mean((p-y)**2))


def _brier_climatology(y):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return None
    yy = float(np.mean(y))
    return float(np.mean((y - yy) ** 2))


def _brier_skill(y, p):
    b = _brier(y, p)
    c = _brier_climatology(y)
    if b is None or c is None or c <= 1e-12:
        return None
    return float(1.0 - b / c)


def _ece(y, p, bins=10):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    if y.size == 0:
        return None
    edges = np.linspace(0, 1, int(bins)+1); out = 0.0
    for i in range(int(bins)):
        m = (p >= edges[i]) & (p <= edges[i+1] if i == bins-1 else p < edges[i+1])
        if np.any(m):
            out += float(abs(np.mean(p[m]) - np.mean(y[m])) * np.mean(m))
    return float(out)


def _path_tau(pid, y, p):
    if kendalltau is None or len(pid) == 0:
        return None
    rows = []
    for u in np.unique(pid):
        m = pid == u
        rows.append((float(np.mean(p[m])), float(y[m][0])))
    if len(rows) < 3 or len(set(v for _, v in rows)) < 2:
        return None
    tau, _ = kendalltau([r[0] for r in rows], [r[1] for r in rows])
    return None if tau is None or not np.isfinite(tau) else float(tau)


def _slice_arrays(bank: dict[str, Any], horizon_norm: float):
    offs = np.asarray(bank['offsets'], dtype=np.int64).reshape(-1)
    n = max(0, offs.size-1)
    pid = np.asarray(bank['path_id'], dtype=np.int64).reshape(-1)[:n]
    success = np.asarray(bank.get('success', np.zeros(0)), dtype=np.float32).reshape(-1)
    y = np.zeros(n, dtype=np.float32)
    valid = (pid >= 0) & (pid < success.size)
    y[valid] = success[pid[valid]]
    t = np.asarray(bank.get('slice_t', np.zeros(n)), dtype=np.float32).reshape(-1)[:n]
    return {
        'offs': offs,
        'first': offs[:-1].astype(np.int64),
        'pid': pid.astype(np.int64),
        'y': y,
        't': t,
        't_norm': np.clip(t / max(float(horizon_norm), 1e-9), 0, 1).astype(np.float32),
        'dt': np.asarray(bank.get('dt', np.ones(n)), dtype=np.float32).reshape(-1)[:n],
    }


def _stable_path_fraction(seed: int, path_id: int) -> float:
    payload = f'{int(seed)}:{int(path_id)}'.encode('ascii')
    value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), 'big')
    return float(value / 2**64)


def _split(
    pid,
    train_frac,
    seed,
    y=None,
    stratify_by_outcome=False,
    *,
    group_ids=None,
    strategy='legacy_shuffle',
):
    pid = np.asarray(pid)
    groups = np.asarray(pid if group_ids is None else group_ids)
    if groups.shape != pid.shape:
        raise ValueError('group_ids must have the same shape as pid')
    rng = np.random.default_rng(int(seed)); paths = np.unique(groups)
    strategy = str(strategy).strip().lower()
    if strategy == 'stable_source_hash':
        membership = {int(path): _stable_path_fraction(int(seed), int(path)) < float(train_frac) for path in paths}
        if paths.size > 1 and (all(membership.values()) or not any(membership.values())):
            ordered = sorted(((_stable_path_fraction(int(seed), int(path)), int(path)) for path in paths))
            ntr = max(1, min(paths.size - 1, int(round(float(train_frac) * paths.size))))
            train_paths = {path for _, path in ordered[:ntr]}
            membership = {int(path): int(path) in train_paths for path in paths}
        train = np.asarray([membership[int(path)] for path in groups], dtype=bool)
        val = ~train
        return train, val
    if strategy != 'legacy_shuffle':
        raise ValueError(f'unsupported split strategy: {strategy}')
    rng.shuffle(paths)
    if bool(stratify_by_outcome) and y is not None and paths.size > 1:
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        path_labels = {
            int(path): int(float(np.mean(y_arr[groups == path])) >= 0.5)
            for path in paths
        }
        train_paths = []
        for label in sorted(set(path_labels.values())):
            group = np.asarray([path for path in paths if path_labels[int(path)] == label])
            rng.shuffle(group)
            if group.size <= 1:
                ntr = int(group.size)
            else:
                ntr = max(1, min(group.size-1, int(round(float(train_frac)*group.size))))
            train_paths.extend(group[:ntr].tolist())
        tr = set(int(x) for x in train_paths)
        if len(tr) >= paths.size:
            tr.remove(int(paths[-1]))
    elif paths.size <= 1:
        tr = set(int(x) for x in paths)
    else:
        ntr = max(1, min(paths.size-1, int(round(float(train_frac)*paths.size))))
        tr = set(int(x) for x in paths[:ntr])
    train = np.asarray([int(x) in tr for x in groups], dtype=bool); val = ~train
    if train.sum() < 8 or val.sum() < 4:
        idx = np.arange(pid.size); rng.shuffle(idx); ntr = max(1, int(round(float(train_frac)*idx.size)))
        train[:] = False; train[idx[:ntr]] = True; val = ~train
    return train, val


def _identity_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(np.asarray(array))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def build_doob_h_data_identity(
    bank: dict[str, Any],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    *,
    slice_seed: int,
    split_seed: int,
    split_strategy: str = 'legacy_shuffle',
    boundary_train_mask: np.ndarray | None = None,
    boundary_val_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return auditable hashes for a controlled h-model comparison."""
    source_pid = np.asarray(bank.get('source_path_id', bank.get('path_id', [])), dtype=np.int64)
    source_row = np.asarray(bank.get('source_row_index', np.arange(source_pid.size)), dtype=np.int64)
    success = np.asarray(bank.get('success', []), dtype=np.float32)
    lateness = np.asarray(bank.get('lateness', []), dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=np.uint8)
    val_mask = np.asarray(val_mask, dtype=np.uint8)
    boundary_source_pid = np.asarray(bank.get('boundary_source_path_id', []), dtype=np.int64)
    boundary_source_row = np.asarray(bank.get('boundary_source_interface_index', []), dtype=np.int64)
    boundary_train_mask = np.asarray(
        np.zeros(boundary_source_pid.size, dtype=bool)
        if boundary_train_mask is None
        else boundary_train_mask,
        dtype=np.uint8,
    )
    boundary_val_mask = np.asarray(
        np.zeros(boundary_source_pid.size, dtype=bool)
        if boundary_val_mask is None
        else boundary_val_mask,
        dtype=np.uint8,
    )
    if boundary_train_mask.size != boundary_source_pid.size or boundary_val_mask.size != boundary_source_pid.size:
        raise ValueError('boundary split masks must match boundary source rows')
    train_source_paths = np.unique(np.concatenate([
        source_pid[np.asarray(train_mask, dtype=bool)],
        boundary_source_pid[np.asarray(boundary_train_mask, dtype=bool)],
    ])).astype(np.int64)
    val_source_paths = np.unique(np.concatenate([
        source_pid[np.asarray(val_mask, dtype=bool)],
        boundary_source_pid[np.asarray(boundary_val_mask, dtype=bool)],
    ])).astype(np.int64)
    path_source = np.asarray(
        bank.get('path_source_id', np.unique(source_pid)),
        dtype=np.int64,
    )
    return {
        'path_bank_hash': _identity_hash(path_source, success, lateness),
        'slice_ids_hash': _identity_hash(source_pid, source_row),
        'boundary_ids_hash': _identity_hash(boundary_source_pid, boundary_source_row),
        'split_hash': _identity_hash(source_pid, source_row, train_mask, val_mask, boundary_source_pid, boundary_source_row, boundary_train_mask, boundary_val_mask),
        'slice_seed': int(slice_seed),
        'split_seed': int(split_seed),
        'split_strategy': str(split_strategy),
        'n_slices': int(source_pid.size),
        'n_train_slices': int(np.sum(train_mask)),
        'n_val_slices': int(np.sum(val_mask)),
        'n_boundary_rows': int(boundary_source_pid.size),
        'n_train_boundary_rows': int(np.sum(boundary_train_mask)),
        'n_val_boundary_rows': int(np.sum(boundary_val_mask)),
        'n_train_paths': int(train_source_paths.size),
        'n_val_paths': int(val_source_paths.size),
        'train_source_path_ids_hash': _identity_hash(train_source_paths),
        'val_source_path_ids_hash': _identity_hash(val_source_paths),
        'train_source_path_ids': train_source_paths.tolist(),
        'val_source_path_ids': val_source_paths.tolist(),
    }


def _path_level_split_masks(
    bank: dict[str, Any],
    *,
    train_frac: float,
    seed: int,
    split_strategy: str,
    stratify_by_outcome: bool,
) -> dict[str, np.ndarray]:
    """Split every path once, then project membership to all row banks."""

    n_paths = int(bank.get('n_paths_used', 0))
    path_ids = np.arange(n_paths, dtype=np.int64)
    source_ids = np.asarray(
        bank.get('path_source_id', path_ids),
        dtype=np.int64,
    ).reshape(-1)
    if source_ids.size != n_paths:
        raise ValueError('path_source_id must contain one identity per used path')
    success = np.asarray(bank.get('success', np.zeros(n_paths)), dtype=np.float32).reshape(-1)
    if success.size != n_paths:
        raise ValueError('success must contain one outcome per used path')
    path_train, path_val = _split(
        path_ids,
        float(train_frac),
        int(seed),
        y=success,
        stratify_by_outcome=bool(stratify_by_outcome),
        group_ids=(source_ids if str(split_strategy).strip().lower() == 'stable_source_hash' else None),
        strategy=split_strategy,
    )
    stochastic_paths = np.unique(
        np.asarray(bank.get('path_id', []), dtype=np.int64).reshape(-1)
    )
    if stochastic_paths.size:
        stochastic_groups = np.unique(source_ids[stochastic_paths])
        train_has_stochastic = bool(np.any(path_train[stochastic_paths]))
        val_has_stochastic = bool(np.any(path_val[stochastic_paths]))
        if (not train_has_stochastic or not val_has_stochastic) and stochastic_groups.size < 2:
            raise ValueError(
                'Doob h-learning requires at least two independent source-path '
                'groups with stochastic rows for leakage-free train/validation'
            )
        if not train_has_stochastic:
            move_group = min(
                stochastic_groups.tolist(),
                key=lambda group: _stable_path_fraction(int(seed), int(group)),
            )
            path_train[source_ids == move_group] = True
            path_val[source_ids == move_group] = False
        if not val_has_stochastic:
            move_group = max(
                stochastic_groups.tolist(),
                key=lambda group: _stable_path_fraction(int(seed), int(group)),
            )
            path_train[source_ids == move_group] = False
            path_val[source_ids == move_group] = True

    def project(name: str) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(bank.get(name, []), dtype=np.int64).reshape(-1)
        if ids.size and (np.any(ids < 0) or np.any(ids >= n_paths)):
            raise ValueError(f'{name} contains an out-of-range path identity')
        return path_train[ids], path_val[ids]

    slice_train, slice_val = project('path_id')
    boundary_train, boundary_val = project('boundary_path_id')
    return {
        'path_train': path_train,
        'path_val': path_val,
        'slice_train': slice_train,
        'slice_val': slice_val,
        'boundary_train': boundary_train,
        'boundary_val': boundary_val,
    }


def _residual_loss(model, X_all, S_all, rate_all, offs, row_idx, t_all, horizon_norm, device, row_weights=None):
    row_idx = np.asarray(row_idx, dtype=np.int64).reshape(-1)
    if row_idx.size == 0:
        z = torch.tensor(0.0, device=device)
        return z, z
    first = offs[row_idx]
    t_cur = t_all[row_idx].detach().clone().requires_grad_(True)
    h_cur = model(X_all[first], t_cur)
    dh_dtin = torch.autograd.grad(h_cur.sum(), t_cur, create_graph=True)[0]
    dh_dt = dh_dtin / max(float(horizon_norm), 1e-9)
    parts = []; owner = []
    for li, r in enumerate(row_idx.tolist()):
        lo, hi = int(offs[r]), int(offs[r+1])
        if hi > lo:
            parts.append(np.arange(lo, hi, dtype=np.int64)); owner.append(np.full(hi-lo, li, dtype=np.int64))
    if not parts:
        res = dh_dt
    else:
        eidx_np = np.concatenate(parts); owner_np = np.concatenate(owner)
        eidx = torch.as_tensor(eidx_np, dtype=torch.long, device=device)
        own = torch.as_tensor(owner_np, dtype=torch.long, device=device)
        h_succ = model(S_all[eidx], t_cur[own])
        drift_terms = rate_all[eidx] * (h_succ - h_cur[own])
        drift = torch.zeros(row_idx.size, dtype=torch.float32, device=device)
        drift.index_add_(0, own, drift_terms)
        res = dh_dt + drift
    if row_weights is not None:
        ww_np = np.asarray(row_weights, dtype=np.float32).reshape(-1)
        if ww_np.size >= int(np.max(row_idx)) + 1:
            ww_np = ww_np[row_idx]
        elif ww_np.size != row_idx.size:
            ww_np = np.ones(row_idx.size, dtype=np.float32)
        w = torch.as_tensor(ww_np, dtype=torch.float32, device=device)
        w = w / torch.clamp(w.mean(), min=1e-8)
        mse = torch.sum(w * res**2) / torch.clamp(torch.sum(w), min=1e-8)
        mae = torch.sum(w * torch.abs(res)) / torch.clamp(torch.sum(w), min=1e-8)
        return mse, mae
    return torch.mean(res**2), torch.mean(torch.abs(res))


def _explicit_boundary_losses(
    model,
    pre_all,
    post_all,
    t_all,
    target_all,
    target_mask,
    row_idx,
    *,
    device,
):
    """Return exact-value and deterministic-interface losses for explicit rows."""

    row_idx = np.asarray(row_idx, dtype=np.int64).reshape(-1)
    if row_idx.size == 0:
        zero = torch.tensor(0.0, dtype=torch.float32, device=device)
        return zero, zero
    index = torch.as_tensor(row_idx, dtype=torch.long, device=device)
    pre_prediction = model(pre_all[index], t_all[index])
    post_prediction = model(post_all[index], t_all[index])
    interface_loss = F.mse_loss(pre_prediction, post_prediction)
    global_target_mask = np.asarray(target_mask, dtype=bool).reshape(-1)
    selected_target_mask = global_target_mask[row_idx]
    if np.any(selected_target_mask):
        target_index = index[
            torch.as_tensor(selected_target_mask, dtype=torch.bool, device=device)
        ]
        target_prediction = model(post_all[target_index], t_all[target_index])
        target_loss = F.mse_loss(target_prediction, target_all[target_index])
    else:
        target_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    return target_loss, interface_loss


def _predict(model, X, t, device, bs=8192):
    model.eval(); out = []
    with torch.no_grad():
        for lo in range(0, X.shape[0], max(1, int(bs))):
            hi = min(X.shape[0], lo+max(1, int(bs)))
            out.append(model(_tensor(X[lo:hi], device), _tensor(t[lo:hi], device)).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _evaluate_explicit_boundaries(model, bank, mask, cfg, device, horizon_norm):
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {
            'n_boundary_rows': 0,
            'n_boundary_targets': 0,
            'n_terminal_boundaries': 0,
            'n_absorbing_boundaries': 0,
        }
    t = np.clip(
        np.asarray(bank.get('boundary_t', np.zeros(mask.size)), dtype=np.float64)[idx]
        / max(float(horizon_norm), 1e-9),
        0.0,
        1.0,
    ).astype(np.float32)
    pre = np.asarray(bank['boundary_pre_features'], dtype=np.float32)[idx]
    post = np.asarray(bank['boundary_post_features'], dtype=np.float32)[idx]
    pre_prediction = _predict(model, pre, t, device, int(cfg.get('eval_batch_size', 8192)))
    post_prediction = _predict(model, post, t, device, int(cfg.get('eval_batch_size', 8192)))
    difference = pre_prediction - post_prediction
    out = {
        'n_boundary_rows': int(idx.size),
        'interface_consistency_mse': float(np.mean(difference**2)),
        'interface_consistency_mae': float(np.mean(np.abs(difference))),
    }
    target_mask = np.asarray(bank.get('boundary_target_mask', np.zeros(mask.size)), dtype=bool)[idx]
    target = np.asarray(bank.get('boundary_target', np.full(mask.size, np.nan)), dtype=np.float32)[idx]
    target_error = post_prediction[target_mask] - target[target_mask]
    out['n_boundary_targets'] = int(np.sum(target_mask))
    out['boundary_target_mse'] = float(np.mean(target_error**2)) if target_error.size else None
    out['boundary_target_mae'] = float(np.mean(np.abs(target_error))) if target_error.size else None
    terminal_mask = np.asarray(bank.get('boundary_terminal_mask', np.zeros(mask.size)), dtype=bool)[idx]
    terminal_error = post_prediction[terminal_mask] - target[terminal_mask]
    out['n_terminal_boundaries'] = int(np.sum(terminal_mask))
    out['terminal_boundary_mse'] = float(np.mean(terminal_error**2)) if terminal_error.size else None
    absorbing_mask = np.asarray(bank.get('boundary_absorbing_failure', np.zeros(mask.size)), dtype=bool)[idx]
    absorbing_error = post_prediction[absorbing_mask]
    out['n_absorbing_boundaries'] = int(np.sum(absorbing_mask))
    out['absorbing_boundary_mse'] = float(np.mean(absorbing_error**2)) if absorbing_error.size else None
    return out


def _evaluate(model, arrays, bank, mask, cfg, device, horizon_norm, *, boundary_mask=None):
    idx = np.where(mask)[0]
    if idx.size == 0:
        out = {'n': 0}
    else:
        p = _predict(model, bank['X'][arrays['first'][idx]], arrays['t_norm'][idx], device, int(cfg.get('eval_batch_size', 8192)))
        y = arrays['y'][idx]
        out = {'n': int(idx.size), 'auc': _safe_auc(y, p), 'brier': _brier(y, p), 'brier_climatology': _brier_climatology(y), 'brier_skill': _brier_skill(y, p), 'ece': _ece(y, p, int(cfg.get('ece_bins', 10))), 'path_kendall_tau': _path_tau(arrays['pid'][idx], y, p), 'p_mean': float(np.mean(p)), 'y_mean': float(np.mean(y)), 'calibration_gap': float(np.mean(p) - np.mean(y))}
        ridx = idx[:int(cfg.get('eval_residual_max_slices', 4096))]
        if ridx.size:
            model.train()
            mse, mae = _residual_loss(model, _tensor(bank['X'], device), _tensor(bank['S'], device), _tensor(bank['enabled_rate'], device), arrays['offs'], ridx, _tensor(arrays['t_norm'], device), horizon_norm, device)
            out['generator_residual_mse'] = float(mse.detach().cpu().item()); out['generator_residual_mae'] = float(mae.detach().cpu().item())
            model.eval()
    if boundary_mask is not None:
        out.update(_evaluate_explicit_boundaries(model, bank, boundary_mask, cfg, device, horizon_norm))
    return out


def _eval_groups_h(model, bank, arrays, rw, cfg, device):
    n = arrays['offs'].size - 1; total = int(bank['enabled_rate'].size)
    if n <= 0 or total <= 0:
        return [], [], [], {}
    max_edges = int(cfg.get('group_eval_max_enabled', 300000))
    if max_edges > 0 and total > max_edges:
        rng = np.random.default_rng(int(cfg.get('seed', 0)) + 313)
        eidx = np.sort(rng.choice(np.arange(total), size=max_edges, replace=False))
    else:
        eidx = np.arange(total, dtype=np.int64)
    ridx_all = np.repeat(np.arange(n, dtype=np.int64), np.diff(arrays['offs']))
    ridx = ridx_all[eidx]
    t = arrays['t_norm'][ridx]
    hx = _predict(model, bank['X'][eidx], t, device, int(cfg.get('eval_batch_size', 8192)))
    hs = _predict(model, bank['S'][eidx], t, device, int(cfg.get('eval_batch_size', 8192)))
    eps = float(cfg.get('h_eps', 1e-4))
    delta = np.log(np.clip(hs, eps, 1.0)) - np.log(np.clip(hx, eps, 1.0))  # V(x)-V(y)
    expd = np.exp(np.clip(delta, -float(cfg.get('numerical_exp_clip', cfg.get('exp_clip', 3.0))), float(cfg.get('numerical_exp_clip', cfg.get('exp_clip', 3.0)))))
    mass = rw[ridx] * arrays['dt'][ridx].astype(float) * np.asarray(bank['enabled_rate'], dtype=float)[eidx]
    drift = mass * (expd - 1.0); gids = np.asarray(bank['enabled_group_id'], dtype=int)[eidx]
    rows = []
    for g, name in enumerate(bank.get('group_names', [])):
        m = gids == g
        if not np.any(m):
            continue
        sup = float(np.sum(mass[m]))
        if sup <= 1e-14:
            continue
        rows.append({'group': str(name), 'support_exposure_mass': sup, 'mean_delta': float(np.average(delta[m], weights=np.maximum(mass[m], 1e-18))), 'mean_exp_delta_minus_1': float(np.sum(drift[m])/sup), 'positive_risk_drift_mass': float(np.sum(np.maximum(drift[m], 0.0))), 'negative_risk_drift_mass': float(np.sum(np.minimum(drift[m], 0.0))), 'net_risk_drift_mass': float(np.sum(drift[m])), 'enabled_transition_count': int(np.sum(m)), 'positive_delta_share': float(np.mean(delta[m] > 0.0))})
    rows.sort(key=lambda r: abs(r['net_risk_drift_mass']), reverse=True); k = int(cfg.get('top_group_count', 10))
    stats = {'delta_mean': float(np.mean(delta)), 'delta_std': float(np.std(delta)), 'delta_p01': float(np.quantile(delta, 0.01)), 'delta_p05': float(np.quantile(delta, 0.05)), 'delta_p50': float(np.quantile(delta, 0.50)), 'delta_p95': float(np.quantile(delta, 0.95)), 'delta_p99': float(np.quantile(delta, 0.99)), 'max_abs_delta': float(np.max(np.abs(delta))), 'exceed_delta_2_share': float(np.mean(np.abs(delta)>2)), 'exceed_delta_3_share': float(np.mean(np.abs(delta)>3)), 'total_positive_risk_drift_mass': float(np.sum(np.maximum(drift, 0))), 'total_negative_risk_drift_mass': float(np.sum(np.minimum(drift, 0))), 'total_net_risk_drift_mass': float(np.sum(drift)), 'group_eval_enabled_sample': int(eidx.size), 'group_eval_enabled_total': int(total)}
    return rows, sorted(rows, key=lambda r: r['net_risk_drift_mass'], reverse=True)[:k], sorted(rows, key=lambda r: r['net_risk_drift_mass'])[:k], stats


def run_doob_h_learning_pipeline(params: Any, cfg: dict[str, Any], unified_bank: dict[str, Any] | None, structural_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not bool(cfg.get('enable', False)):
        return DoobHLearningResult(False, 'disabled', 'disabled', '', 0.0, [], [], [], [], [], 0.0, None, {}, {}, [], [], [], {'elapsed_sec': 0.0}).to_dict()
    if torch is None:
        return DoobHLearningResult(False, 'skipped_torch_unavailable', 'projected_hybrid_boundary', str(cfg.get('risk_weight_mode','failure_shortfall')), float(cfg.get('risk_temperature',2.0)), [], [], [], [], [], 0.0, None, {'torch_import_error': TORCH_IMPORT_ERROR}, {'torch_import_error': TORCH_IMPORT_ERROR}, [], [], [], {'elapsed_sec': float(time.perf_counter()-t0)}, potential_model='doob_h_mlp').to_dict()
    if unified_bank is None or unified_bank.get('path_tapes') is None:
        raise ValueError('Doob h-learning requires a unified bank with path_tapes')
    aliasing_aware_training_contract = resolve_aliasing_aware_training_contract(cfg)
    projection_aliasing_gate = aliasing_aware_training_contract['projection_aliasing_gate']
    print('[Doob-h] collecting exact-successor tape for calibrated martingale h-learning ...')
    bank = _collect(
        unified_bank.get('path_tapes'),
        {**cfg, 'require_t0_boundary_rows': True},
        structural_summary,
    )
    boundary_pre_raw = np.asarray(bank.get('boundary_pre_features_raw', np.zeros((0, bank['X_raw'].shape[1]))), dtype=np.float32)
    boundary_post_raw = np.asarray(bank.get('boundary_post_features_raw', np.zeros((0, bank['X_raw'].shape[1]))), dtype=np.float32)
    X, S, mu, sd = _standardize(
        bank['X_raw'],
        bank['S_raw'],
        extra_arrays=[boundary_pre_raw, boundary_post_raw],
    )
    bank['X'] = X; bank['S'] = S
    bank['boundary_pre_features'] = ((boundary_pre_raw-mu)/sd).astype(np.float32)
    bank['boundary_post_features'] = ((boundary_post_raw-mu)/sd).astype(np.float32)
    horizon_norm = float(cfg.get('horizon_norm', getattr(params, 'horizon_min', 1.0) or 1.0))
    arrays = _slice_arrays(bank, horizon_norm)
    rw, pw = _row_weights(bank, cfg); ess = float(1.0/max(np.sum(pw*pw), 1e-12)) if pw.size else 0.0
    split_strategy = str(cfg.get('split_strategy', 'legacy_shuffle'))
    split_masks = _path_level_split_masks(
        bank,
        train_frac=float(cfg.get('train_frac', 0.8)),
        seed=int(cfg.get('split_seed', int(cfg.get('seed', 0))+17)),
        split_strategy=split_strategy,
        stratify_by_outcome=bool(cfg.get('stratify_split_by_outcome', False)),
    )
    train_mask=split_masks['slice_train']; val_mask=split_masks['slice_val']
    boundary_train_mask=split_masks['boundary_train']; boundary_val_mask=split_masks['boundary_val']
    slice_seed = int(cfg.get('slice_seed', cfg.get('seed', 20260429)))
    split_seed = int(cfg.get('split_seed', int(cfg.get('seed', 0))+17))
    data_identity = build_doob_h_data_identity(
        bank,
        train_mask,
        val_mask,
        slice_seed=slice_seed,
        split_seed=split_seed,
        split_strategy=split_strategy,
        boundary_train_mask=boundary_train_mask,
        boundary_val_mask=boundary_val_mask,
    )
    tr_idx = np.where(train_mask)[0]
    tr_boundary_idx = np.where(boundary_train_mask)[0]
    print(f"[Doob-h] rows={arrays['pid'].size} boundaries={bank['boundary_path_id'].size} enabled={bank['enabled_rate'].size} paths={bank['n_paths_used']} train_rows={int(train_mask.sum())} val_rows={int(val_mask.sum())} train_boundaries={int(boundary_train_mask.sum())} val_boundaries={int(boundary_val_mask.sum())} ESS={ess:.1f}")
    seed = int(cfg.get('seed', 2026052111)); np.random.seed(seed); torch.manual_seed(seed)
    device = 'cuda' if bool(cfg.get('use_cuda', False)) and torch.cuda.is_available() else 'cpu'
    _reset_cuda_peak_memory(torch, device)
    variant_info = resolve_doob_h_model_variant(cfg)
    model_variant = str(variant_info['model_variant'])
    model_label = str(variant_info['potential_model'])
    message_steps = int(variant_info['message_steps'])
    hidden_dim = int(variant_info['hidden_dim'])
    n_layers = int(variant_info['n_layers'])
    model, variant_info = build_doob_h_model(
        feature_names=list(bank['feature_names']),
        structural_summary=structural_summary,
        cfg=cfg,
        device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr', cfg.get('learning_rate', 3e-4))), weight_decay=float(cfg.get('weight_decay', 1e-4)))
    X_all = _tensor(bank['X'], device); S_all = _tensor(bank['S'], device); rate_all = _tensor(bank['enabled_rate'], device); t_all = _tensor(arrays['t_norm'], device); y_all = _tensor(arrays['y'], device); first = arrays['first']
    boundary_pre_all = _tensor(bank['boundary_pre_features'], device)
    boundary_post_all = _tensor(bank['boundary_post_features'], device)
    boundary_t_all = _tensor(np.clip(np.asarray(bank['boundary_t'], dtype=np.float64)/max(horizon_norm, 1e-9), 0.0, 1.0).astype(np.float32), device)
    boundary_target_all = _tensor(np.nan_to_num(np.asarray(bank['boundary_target'], dtype=np.float32), nan=0.0), device)
    boundary_target_mask = np.asarray(bank['boundary_target_mask'], dtype=bool)
    epochs = int(cfg.get('epochs', 40)); bs = int(cfg.get('batch_slices', cfg.get('batch_rows', 1024))); boundary_bs = int(cfg.get('batch_boundaries', bs)); warm = int(cfg.get('warmup_epochs', max(1, min(5, epochs//4)))); checkpoint_min_epoch = max(warm, int(cfg.get('checkpoint_min_epoch', warm)))
    legacy_boundary_alias_used = bool(cfg.get('legacy_lambda_boundary_alias_used', 'lambda_terminal_boundary' not in cfg and 'lambda_boundary' in cfg))
    lbce = float(cfg.get('lambda_bce', 1.0)); lgen = float(aliasing_aware_training_contract['effective_lambda_generator']); lterminal = float(cfg.get('lambda_terminal_boundary', cfg.get('lambda_boundary', 1.0))); linterface = float(cfg.get('lambda_interface_consistency', 1.0)); lcal = float(cfg.get('lambda_calibration', 0.0)); grad_clip = float(cfg.get('grad_clip_norm', 5.0)); rng = np.random.default_rng(seed+101)
    bce_weight_mode = str(cfg.get('bce_weight_mode', 'unweighted')).lower()
    gen_weight_mode = str(cfg.get('generator_weight_mode', 'risk')).lower()
    train_y_mean = float(np.mean(arrays['y'][train_mask])) if np.any(train_mask) else float(np.mean(arrays['y']))
    checkpoint_policy = str(aliasing_aware_training_contract['effective_checkpoint_policy'])
    artifact_dir = Path(cfg.get('model_artifact_dir', cfg.get('artifact_dir', 'doob_h_model'))); artifact_dir.mkdir(parents=True, exist_ok=True)
    state_spool = _EpochStateSpool(artifact_dir)
    history = []; stopper = _EarlyStopper.from_config(cfg, warm); ttrain = time.perf_counter()
    for ep in range(epochs):
        model.train(); idx = tr_idx.copy(); boundary_idx = tr_boundary_idx.copy(); rng.shuffle(idx); rng.shuffle(boundary_idx)
        sums = {'loss':0.0,'bce':0.0,'gen':0.0,'terminal':0.0,'interface':0.0,'cal':0.0}; nb = 0
        n_steps=max(int(np.ceil(idx.size/max(1,bs))),int(np.ceil(boundary_idx.size/max(1,boundary_bs))),1)
        for step in range(n_steps):
            b = idx[step*max(1,bs):(step+1)*max(1,bs)]
            bb = boundary_idx[step*max(1,boundary_bs):(step+1)*max(1,boundary_bs)]
            if b.size==0 and (bb.size==0 or (lterminal<=0 and linterface<=0)):
                continue
            zero=torch.tensor(0.0,dtype=torch.float32,device=device)
            loss_bce=zero; loss_gen=zero; loss_cal=zero
            if b.size:
                pred = model(X_all[first[b]], t_all[b]).clamp(1e-7, 1-1e-7)
                bce_raw = F.binary_cross_entropy(pred, y_all[b], reduction='none')
                if bce_weight_mode in {'risk', 'risk_weighted', 'weighted'}:
                    wb = torch.as_tensor(np.asarray(rw[b], dtype=np.float32), dtype=torch.float32, device=device); wb = wb / torch.clamp(wb.mean(), min=1e-8)
                    loss_bce = torch.mean(wb * bce_raw)
                else:
                    loss_bce = torch.mean(bce_raw)
                if ep >= warm and lgen > 0:
                    gen_w = rw if gen_weight_mode in {'risk', 'risk_weighted', 'weighted'} else None
                    loss_gen, _ = _residual_loss(model, X_all, S_all, rate_all, arrays['offs'], b, t_all, horizon_norm, device, row_weights=gen_w)
                if lcal > 0:
                    loss_cal = (torch.mean(pred) - torch.tensor(train_y_mean, dtype=torch.float32, device=device))**2
            if bb.size and (lterminal>0 or linterface>0):
                loss_terminal, loss_interface = _explicit_boundary_losses(model,boundary_pre_all,boundary_post_all,boundary_t_all,boundary_target_all,boundary_target_mask,bb,device=device)
            else:
                loss_terminal=zero; loss_interface=zero
            loss = lbce*loss_bce + (lgen if ep >= warm else 0.0)*loss_gen + lterminal*loss_terminal + linterface*loss_interface + lcal*loss_cal
            opt.zero_grad(set_to_none=True); loss.backward()
            if grad_clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step(); nb += 1
            sums['loss'] += float(loss.detach().cpu()); sums['bce'] += float(loss_bce.detach().cpu()); sums['gen'] += float(loss_gen.detach().cpu()); sums['terminal'] += float(loss_terminal.detach().cpu()); sums['interface'] += float(loss_interface.detach().cpu()); sums['cal'] += float(loss_cal.detach().cpu())
        val = _evaluate(model, arrays, bank, val_mask, cfg, device, horizon_norm, boundary_mask=boundary_val_mask)
        train_eval = _evaluate(model, arrays, bank, train_mask, {**cfg, 'eval_residual_max_slices': min(1024, int(cfg.get('eval_residual_max_slices', 4096)))}, device, horizon_norm, boundary_mask=boundary_train_mask)
        metric = predictive_checkpoint_metric(val)
        checkpoint_eligible = bool(ep >= checkpoint_min_epoch)
        rec = {'epoch': ep, 'loss': sums['loss']/max(1,nb), 'loss_bce': sums['bce']/max(1,nb), 'loss_generator': sums['gen']/max(1,nb), 'loss_terminal_boundary': sums['terminal']/max(1,nb), 'loss_interface_consistency': sums['interface']/max(1,nb), 'loss_calibration': sums['cal']/max(1,nb), 'train': train_eval, 'val': val, 'selection_metric': metric, 'predictive_metric': metric, 'checkpoint_eligible': checkpoint_eligible, 'generator_weight_active': float(lgen if ep >= warm else 0.0)}
        history.append(rec)
        if checkpoint_eligible:
            state_spool.save(ep, model.state_dict())
        _, should_stop = stopper.observe(ep, metric, checkpoint_eligible=checkpoint_eligible)
        if ep == 0 or (ep+1) % max(1, int(cfg.get('print_every_epoch', 5))) == 0 or should_stop or ep == epochs-1:
            print(f"[Doob-h] ep={ep:03d} loss={rec['loss']:.5g} bce={rec['loss_bce']:.5g} gen={rec['loss_generator']:.5g} terminal={rec['loss_terminal_boundary']:.5g} interface={rec['loss_interface_consistency']:.5g} val_brier={val.get('brier')} val_auc={val.get('auc')} val_resid={val.get('generator_residual_mse')} val_terminal={val.get('terminal_boundary_mse')} val_interface={val.get('interface_consistency_mse')}")
        if should_stop:
            break
    epochs_ran = len(history)
    try:
        bound_checkpoints = bind_dual_checkpoint_states(history, state_spool, warm)
    finally:
        state_spool.close()
    selected_default = bound_checkpoints[checkpoint_policy]
    best_epoch = int(selected_default['record']['epoch'])
    model.load_state_dict(selected_default['state_dict'])
    train_final = _evaluate(model, arrays, bank, train_mask, cfg, device, horizon_norm, boundary_mask=boundary_train_mask); val_final = _evaluate(model, arrays, bank, val_mask, cfg, device, horizon_norm, boundary_mask=boundary_val_mask)
    rows, pos, neg, stats = _eval_groups_h(model, bank, arrays, rw, cfg, device)
    summary_path = artifact_dir / 'doob_h_learning_summary.json'
    # PyTorch 2.6 defaults torch.load(..., weights_only=True). Keep the .pt
    # checkpoint tensor-only and move lists/dicts to JSON so exact action scoring
    # can safely load it in future runs.
    tensor_metadata = {
        'feature_mean': torch.as_tensor(mu.astype(np.float32)),
        'feature_std': torch.as_tensor(sd.astype(np.float32)),
        'horizon_norm': torch.tensor(float(horizon_norm), dtype=torch.float32),
        'feature_dim': torch.tensor(int(len(bank['feature_names'])), dtype=torch.int64),
        'hidden_dim': torch.tensor(hidden_dim, dtype=torch.int64),
        'n_layers': torch.tensor(n_layers, dtype=torch.int64),
        'dropout': torch.tensor(float(cfg.get('dropout',0.0)), dtype=torch.float32),
        'h_eps': torch.tensor(float(cfg.get('h_eps',1e-4)), dtype=torch.float32),
        'message_steps': torch.tensor(message_steps, dtype=torch.int64),
        'residual_scale': torch.tensor(float(cfg.get('residual_scale', 0.25)), dtype=torch.float32),
        'use_layer_norm': torch.tensor(1 if bool(cfg.get('use_layer_norm', True)) else 0, dtype=torch.int64),
        'output_scale': torch.tensor(float(cfg.get('output_scale', 0.0)), dtype=torch.float32),
    }
    graph_spec_report = model.graph_spec_report() if hasattr(model, 'graph_spec_report') else None
    common_meta = {
        'format': f'{model_label}_tensor_checkpoint_v4',
        'potential_model': model_label,
        'model_variant': model_variant,
        'feature_names': list(bank['feature_names']),
        'group_names': list(bank['group_names']),
        'model_config': {
            'potential_model': model_label,
            'model_variant': model_variant,
            'hidden_dim': hidden_dim,
            'n_layers': n_layers,
            'message_steps': message_steps,
            'dropout': float(cfg.get('dropout',0.0)),
            'h_eps': float(cfg.get('h_eps',1e-4)),
            'feature_dim': int(len(bank['feature_names'])),
            'residual_scale': float(cfg.get('residual_scale', 0.25)),
            'use_layer_norm': bool(cfg.get('use_layer_norm', True)),
            'output_scale': float(cfg.get('output_scale', 0.0)),
            'use_identity_features': bool(variant_info['use_identity_features']),
            'readout_mode': str(variant_info['readout_mode']),
            'hybrid_alpha_init': float(variant_info['hybrid_alpha_init']),
        },
        'graph_spec': graph_spec_report,
        'horizon_norm': float(horizon_norm),
    }
    checkpoint_records = {
        policy: {
            'epoch': int(bound_checkpoints[policy]['record']['epoch']),
            'predictive_metric': float(bound_checkpoints[policy]['record']['predictive_metric']),
            'val': dict(bound_checkpoints[policy]['record']['val']),
        }
        for policy in ('predictive', 'harmonic')
    }
    selection_audit = build_checkpoint_selection_audit(checkpoint_policy, checkpoint_records)
    best_metric = float(selection_audit['selected_objective_value'])
    checkpoint_paths = _save_dual_checkpoint_bundle(
        artifact_dir=artifact_dir,
        model_label=model_label,
        model_variant=model_variant,
        checkpoint_states={policy: bound_checkpoints[policy]['state_dict'] for policy in ('predictive', 'harmonic')},
        checkpoint_records=checkpoint_records,
        tensor_metadata=tensor_metadata,
        common_meta=common_meta,
        default_policy=checkpoint_policy,
    )
    ckpt_path = Path(checkpoint_paths['default']['checkpoint_path'])
    meta_path = Path(checkpoint_paths['default']['checkpoint_meta_path'])
    checkpoint_summary = {
        policy: {**checkpoint_records[policy], **checkpoint_paths[policy]}
        for policy in ('predictive', 'harmonic')
    }
    checkpoint_summary['default'] = {'policy': checkpoint_policy, **checkpoint_paths['default']}
    early_stopping_info = {'enabled': bool(stopper.enabled), 'epochs_ran': int(epochs_ran), 'max_epochs': int(epochs), 'min_epochs': int(stopper.min_epochs), 'patience': int(stopper.patience), 'min_delta': float(stopper.min_delta), 'stop_reason': str(stopper.stop_reason)}
    peak_cuda_memory_gb = _peak_cuda_memory_gb(torch, device)
    loss_weights = {'lambda_bce': lbce, 'requested_lambda_generator': float(aliasing_aware_training_contract['requested_lambda_generator']), 'lambda_generator': lgen, 'lambda_terminal_boundary': lterminal, 'lambda_interface_consistency': linterface, 'lambda_calibration': lcal, 'legacy_lambda_boundary_alias_used': bool(legacy_boundary_alias_used), 'warmup_epochs': warm, 'bce_weight_mode': bce_weight_mode, 'generator_weight_mode': gen_weight_mode}
    summary = {'potential_model': model_label, 'model_variant': model_variant, 'checkpoint_policy': checkpoint_policy, 'checkpoints': checkpoint_summary, 'data_identity': data_identity, **selection_audit, 'best_epoch': int(best_epoch), 'best_selection_metric': float(best_metric), 'checkpoint_selection_metric': str(selection_audit['selected_objective_name']), 'checkpoint_min_epoch': int(checkpoint_min_epoch), 'predictive_checkpoint_formula': 'brier + 0.5 * ece + 0.5 * abs(calibration_gap)', 'train_final': train_final, 'val_final': val_final, 'history_tail': history[-10:], 'loss_weights': loss_weights, 'aliasing_aware_training_contract': aliasing_aware_training_contract, 'early_stopping': early_stopping_info, 'peak_cuda_memory_gb': float(peak_cuda_memory_gb)}
    summary['projection_aliasing_gate'] = projection_aliasing_gate
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    opt_info = {'optimizer': 'AdamW', 'potential_model': model_label, 'model_variant': model_variant, 'checkpoint_policy': checkpoint_policy, 'checkpoint_paths': checkpoint_summary, 'data_identity': data_identity, **selection_audit, 'success': True, 'epochs_ran': int(epochs_ran), 'best_epoch': int(best_epoch), 'best_selection_metric': float(best_metric), 'checkpoint_path': str(ckpt_path), 'checkpoint_meta_path': str(meta_path), 'summary_path': str(summary_path), 'horizon_norm': float(horizon_norm), 'train_final': train_final, 'val_final': val_final, 'history_tail': history[-10:], 'loss_weights': summary['loss_weights'], 'aliasing_aware_training_contract': aliasing_aware_training_contract, 'early_stopping': early_stopping_info, 'peak_cuda_memory_gb': float(peak_cuda_memory_gb), 'elapsed_train_sec': float(time.perf_counter()-ttrain)}
    opt_info['projection_aliasing_gate'] = projection_aliasing_gate
    obj_tr = float(train_final.get('brier') or 0.0) + lgen*float(train_final.get('generator_residual_mse') or 0.0) + lterminal*float(train_final.get('boundary_target_mse') or 0.0) + linterface*float(train_final.get('interface_consistency_mse') or 0.0); obj_val = None if not val_final or int(val_final.get('n',0)) <= 0 else float(val_final.get('brier') or 0.0) + lgen*float(val_final.get('generator_residual_mse') or 0.0) + lterminal*float(val_final.get('boundary_target_mse') or 0.0) + linterface*float(val_final.get('interface_consistency_mse') or 0.0)
    objective_type = ('bce_plus_t0_boundary_interface_with_projected_generator_diagnostic_only' if aliasing_aware_training_contract['projected_generator_residual_role'] == 'diagnostic_only' else 'bce_plus_projected_generator_residual_plus_t0_boundary_interface')
    diag = {'objective_type': objective_type, 'potential_model': model_label, 'model_variant': model_variant, 'checkpoint_policy': checkpoint_policy, 'checkpoint_paths': checkpoint_summary, 'data_identity': data_identity, **selection_audit, 'h_transform_convention': 'train h_theta as a probability predictor; exact event-successor replay, terminal targets, and deterministic-interface pairs define separate diagnostics and do not prove projected Markov exactness', 'concavity': ('nonconvex graph h-critic trained with a proper score and explicit T0 interface/boundary penalties' if model_label == 'doob_h_gnn' else 'nonconvex MLP h-critic trained with a proper score and explicit T0 interface/boundary penalties'), 'n_paths_used': bank['n_paths_used'], 'n_slices_used': bank['n_slices_used'], 'n_boundary_rows_used': bank.get('n_boundary_rows_used', 0), 'n_terminal_boundary_rows': bank.get('n_terminal_boundary_rows', 0), 'n_enabled_transitions': bank['n_enabled_transitions'], 'n_train_slices': int(train_mask.sum()), 'n_val_slices': int(val_mask.sum()), 'n_train_boundary_rows': int(boundary_train_mask.sum()), 'n_val_boundary_rows': int(boundary_val_mask.sum()), 'has_exact_enabled_successors': True, 'exact_event_successor_replay': True, 'projected_generator_residual': True, 'projected_generator_residual_role': aliasing_aware_training_contract['projected_generator_residual_role'], 'learner_mode': aliasing_aware_training_contract['learner_mode'], 'exact_projected_generator_claim_allowed': bool(aliasing_aware_training_contract['exact_projected_generator_claim_allowed']), 'exact_projected_semigroup_claim_allowed': bool(aliasing_aware_training_contract['exact_projected_semigroup_claim_allowed']), 'projected_information_sets_assumed_nested': False, 'raw_feature_names': bank.get('raw_feature_names', []), 'interaction_feature_meta': bank.get('interaction_feature_meta', {}), 'graph_spec': graph_spec_report, 'feature_scale_diagnostics': _feature_scale_diagnostics(bank), 'risk_weight_ess': ess, 'weighted_shortfall_mean': float(np.sum(pw*bank['shortfall'][:pw.size])) if pw.size else 0.0, 'risk_weight_sensitivity': _risk_weight_sensitivity(bank, cfg), 'train_diag': train_final, 'val_diag': val_final, 'best_epoch': int(best_epoch), 'model_checkpoint_path': str(ckpt_path), 'model_checkpoint_meta_path': str(meta_path), **bank.get('native_tape_diagnostics', {}), **stats}
    diag['projection_aliasing_gate'] = projection_aliasing_gate
    result = DoobHLearningResult(True, 'ok_doob_h_t0_boundaries', 'exact_event_successor_replay_projected_h_residual', str(cfg.get('risk_weight_mode','failure_shortfall')), float(cfg.get('risk_temperature',2.0)), list(bank['feature_names']), list(bank['group_names']), mu.astype(float).tolist(), sd.astype(float).tolist(), [], float(obj_tr), None if obj_val is None else float(obj_val), opt_info, diag, rows, pos, neg, {'elapsed_sec': float(time.perf_counter()-t0)}, potential_model=model_label).to_dict()
    result['data_identity'] = data_identity
    del model, opt, X_all, S_all, rate_all, t_all, y_all, boundary_pre_all, boundary_post_all, boundary_t_all, boundary_target_all
    _release_cuda_cache(torch, device)
    return result


def _as_scalar(x, default):
    try:
        if torch is not None and torch.is_tensor(x):
            return x.detach().cpu().item()
        return x
    except Exception:
        return default


def load_doob_h_checkpoint(checkpoint_path: str, device: str | None = None, structural_summary: dict[str, Any] | None = None):
    if torch is None:
        raise RuntimeError('PyTorch is required to load a Doob h checkpoint')
    path = Path(str(checkpoint_path))
    meta_path = path.with_name(path.stem + '_meta.json')
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except Exception:
            meta = {}
    try:
        try:
            ckpt = torch.load(str(path), map_location='cpu', weights_only=True)
        except TypeError:  # PyTorch < 2.6
            ckpt = torch.load(str(path), map_location='cpu')
    except Exception as e_safe:
        # Backward compatibility for legacy checkpoints produced before the
        # tensor-only format.  The project only loads checkpoints created by the
        # local training run; keep the error message explicit for auditability.
        try:
            ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
            ckpt['_legacy_unsafe_load_warning'] = str(e_safe)
        except TypeError:
            ckpt = torch.load(str(path), map_location='cpu')
        except Exception as e_unsafe:
            raise RuntimeError(f'failed to load Doob-h checkpoint with safe and legacy loaders: safe={e_safe}; legacy={e_unsafe}')
    if 'checkpoint_bundle_id' in ckpt:
        tensor_identity = {
            'checkpoint_bundle_id': int(_as_scalar(ckpt.get('checkpoint_bundle_id'), -1)),
            'checkpoint_policy_code': int(_as_scalar(ckpt.get('checkpoint_policy_code'), -1)),
            'best_epoch': int(_as_scalar(ckpt.get('checkpoint_epoch', ckpt.get('best_epoch')), -1)),
        }
        meta_identity = {
            'checkpoint_bundle_id': int(meta.get('checkpoint_bundle_id', -2)),
            'checkpoint_policy_code': int(meta.get('checkpoint_policy_code', -2)),
            'best_epoch': int(meta.get('best_epoch', -2)),
        }
        if tensor_identity != meta_identity:
            raise ValueError(f'checkpoint metadata mismatch: tensor={tensor_identity}, meta={meta_identity}')
    model_cfg = dict(meta.get('model_config', {}) or {})
    feature_names = list(meta.get('feature_names', ckpt.get('feature_names', [])))
    feature_dim = int(_as_scalar(ckpt.get('feature_dim', model_cfg.get('feature_dim', len(feature_names))), len(feature_names)))
    hidden_dim = int(_as_scalar(ckpt.get('hidden_dim', model_cfg.get('hidden_dim', 128)), 128))
    n_layers = int(_as_scalar(ckpt.get('n_layers', model_cfg.get('n_layers', 3)), 3))
    dropout = float(_as_scalar(ckpt.get('dropout', model_cfg.get('dropout', 0.0)), 0.0))
    h_eps = float(_as_scalar(ckpt.get('h_eps', model_cfg.get('h_eps', 1e-4)), 1e-4))
    potential_model = str(model_cfg.get('potential_model', meta.get('potential_model', 'doob_h_mlp'))).lower()
    gnn_families = {'doob_h_gnn', 'h_gnn', 'gnn_h', 'graph_h', 'graph_doob_h'}
    hybrid_families = {'doob_h_hybrid', 'hybrid_h'}
    inferred_variant = 'hybrid' if potential_model in hybrid_families else ('gnn' if potential_model in gnn_families else 'mlp')
    model_variant = str(model_cfg.get('model_variant', meta.get('model_variant', inferred_variant))).lower()
    if model_variant not in {'mlp', 'gnn', 'gnn_no_message', 'gnn_identity', 'gnn_attention', 'hybrid'}:
        raise ValueError(f'unsupported checkpoint model_variant={model_variant!r}')
    expected_potential = resolve_doob_h_model_variant({'model_variant': model_variant})['potential_model']
    canonical_potential = 'doob_h_gnn' if potential_model in gnn_families else ('doob_h_hybrid' if potential_model in hybrid_families else potential_model)
    if canonical_potential != expected_potential:
        raise ValueError(f'checkpoint model_variant={model_variant!r} is inconsistent with potential_model={potential_model!r}')
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if str(dev).startswith('cuda') and not torch.cuda.is_available():
        dev = 'cpu'
    message_steps = int(_as_scalar(ckpt.get('message_steps', model_cfg.get('message_steps', 2)), 2))
    if model_variant == 'gnn_no_message' and message_steps != 0:
        raise ValueError('gnn_no_message checkpoint must have message_steps=0')
    residual_scale = float(_as_scalar(ckpt.get('residual_scale', model_cfg.get('residual_scale', 0.25)), 0.25))
    use_layer_norm = bool(int(_as_scalar(ckpt.get('use_layer_norm', 1 if model_cfg.get('use_layer_norm', True) else 0), 1)))
    output_scale = float(_as_scalar(ckpt.get('output_scale', model_cfg.get('output_scale', 0.0)), 0.0))
    load_cfg = {
        **model_cfg,
        'potential_model': canonical_potential,
        'model_variant': model_variant,
        'hidden_dim': hidden_dim,
        'n_layers': n_layers,
        'message_steps': message_steps,
        'dropout': dropout,
        'h_eps': h_eps,
        'residual_scale': residual_scale,
        'use_layer_norm': use_layer_norm,
        'output_scale': output_scale,
    }
    model, _ = build_doob_h_model(
        feature_names=feature_names,
        structural_summary=structural_summary,
        cfg=load_cfg,
        device=str(dev),
    )
    model.load_state_dict(ckpt['state_dict'])
    ckpt_obj = dict(ckpt)
    ckpt_obj.update(meta)
    ckpt_obj['potential_model'] = potential_model
    ckpt_obj['model_variant'] = model_variant
    if 'feature_mean' in ckpt_obj and torch.is_tensor(ckpt_obj['feature_mean']):
        ckpt_obj['feature_mean'] = ckpt_obj['feature_mean'].detach().cpu().numpy()
    if 'feature_std' in ckpt_obj and torch.is_tensor(ckpt_obj['feature_std']):
        ckpt_obj['feature_std'] = ckpt_obj['feature_std'].detach().cpu().numpy()
    if 'horizon_norm' in ckpt_obj:
        ckpt_obj['horizon_norm'] = float(_as_scalar(ckpt_obj['horizon_norm'], meta.get('horizon_norm', 1.0)))
    model.to(dev); model.eval()
    return model, ckpt_obj, dev
