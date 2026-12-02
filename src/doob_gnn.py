"""Graph neural potential for Doob-native CTMC variational fitting.

This module deliberately consumes the existing compact feature vectors and the
exact successor feature vectors already stored in the Doob transition tape.  It
DOES NOT require JSON/full-state payloads.  A deterministic tensorizer maps
feature columns to a manufacturing-island graph:

    stage nodes  = processing islands
    directed edges = transport segments
    global vector = AGV/due/global failure-geometry features

The learned scalar potential V_theta(y,t;rho) is then used exactly as in the
Doob h-transform likelihood through V(current)-V(successor).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import time
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

if torch is None or nn is None:  # pragma: no cover
    raise ImportError('PyTorch is required for src.doob_gnn')


@dataclass
class GraphSpec:
    stages: list[str]
    edges: list[tuple[str, str]]
    node_feature_names: list[str]
    edge_feature_names: list[str]
    global_feature_names: list[str]
    node_index: list[list[int]]
    edge_index: list[list[int]]
    global_index: list[int]
    edge_src: list[int]
    edge_dst: list[int]

    def to_report(self) -> dict[str, Any]:
        return {
            "stages": self.stages,
            "edges": [f"{u}->{v}" for u, v in self.edges],
            "node_feature_names": self.node_feature_names,
            "edge_feature_names": self.edge_feature_names,
            "global_feature_names": self.global_feature_names,
            "node_feature_dim": len(self.node_feature_names),
            "edge_feature_dim": len(self.edge_feature_names),
            "global_feature_dim": len(self.global_feature_names),
        }


def _ordered_unique(xs):
    out=[]
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def infer_graph_spec(feature_names: list[str], structural_summary: dict[str, Any] | None = None) -> GraphSpec:
    names = [str(x) for x in feature_names]
    idx = {n:i for i,n in enumerate(names)}

    stages: list[str] = []
    edges: list[tuple[str,str]] = []
    if isinstance(structural_summary, dict):
        stages.extend([str(x) for x in (structural_summary.get('stage_load_ratio') or {}).keys()])
        for rr in structural_summary.get('transport_ranking', []) or []:
            seg = rr.get('segment')
            if isinstance(seg, str) and '->' in seg:
                u,v = seg.split('->',1); edges.append((u,v))
    # Fallback from feature-name suffixes.
    for n in names:
        if '@' in n:
            suf=n.split('@',1)[1]
            if '->' in suf:
                u,v=suf.split('->',1); edges.append((u,v))
            elif suf and not suf.startswith('fg_'):
                stages.append(suf)
    stages=_ordered_unique(stages)
    edges=_ordered_unique(edges)
    if not stages:
        stages=['T','M','D','G']
    stage_to_i={s:i for i,s in enumerate(stages)}

    # GNN inputs are limited to continuous physical quantities.  Diagnostic
    # fields (primary labels, flags, hit phases) are intentionally excluded.
    node_templates = [
        'qin_frac@{s}', 'qin_overflow@{s}', 'qout_frac@{s}', 'qout_overflow@{s}',
        'busy_frac@{s}', 'block_flag@{s}', 'starve_flag@{s}', 'rem_proc_work_min@{s}', 'dyn_stage_load@{s}',
        'abs_qin_count@{s}', 'abs_qout_count@{s}', 'abs_busy_count@{s}',
        'resource_machine_count@{s}', 'resource_qin_capacity@{s}',
        'resource_qout_capacity@{s}', 'resource_qout_infinite@{s}',
        'free_machine_count@{s}', 'free_qin_capacity@{s}', 'free_qout_capacity@{s}',
        'fg_stage_pressure@{s}', 'fg_stage_margin_proxy@{s}', 'fg_stage_soft_overload@{s}',
        'fg_stage_queue_pressure@{s}', 'fg_stage_block_pressure@{s}',
    ]
    edge_templates = [
        'segment_busy@{u}->{v}', 'rem_transport_work_min@{u}->{v}', 'dyn_transport_load@{u}->{v}',
        'fg_transport_pressure@{u}->{v}', 'fg_transport_margin_proxy@{u}->{v}',
        'fg_transport_soft_overload@{u}->{v}', 'fg_transport_coupling@{u}->{v}',
    ]
    global_names = [
        'agv_busy_frac', 'global_wip', 'due_pressure',
        'due_remaining_demand_frac', 'due_overdue_demand_frac',
        'due_critical_demand_frac', 'due_upcoming_demand_frac',
        'due_slack_min_norm', 'due_slack_mean_norm',
        'due_lateness_pressure', 'due_remaining_work_pressure',
        'abs_agv_busy_count', 'resource_agv_count', 'free_agv_count',
        'fg_global_margin_proxy', 'fg_negative_margin_pressure', 'fg_due_soft_pressure',
        'fg_system_overload_soft', 'fg_transport_system_pressure',
        # Optional synthetic global feature used by corrected Doob-h GNN.
        # The legacy V-potential path never appends this column, so this is
        # backward compatible.
        '__time_norm__',
    ]

    node_feature_names=[t.replace('{s}','stage') for t in node_templates]
    edge_feature_names=[t.replace('{u}->{v}','edge') for t in edge_templates]
    global_feature_names=[g for g in global_names if g in idx]

    node_index=[]
    for s in stages:
        node_index.append([idx.get(t.format(s=s), -1) for t in node_templates])
    edge_index=[]; edge_src=[]; edge_dst=[]
    for u,v in edges:
        edge_index.append([idx.get(t.format(u=u,v=v), -1) for t in edge_templates])
        edge_src.append(stage_to_i.get(u,0)); edge_dst.append(stage_to_i.get(v,0))
    global_index=[idx[g] for g in global_feature_names]
    return GraphSpec(stages, edges, node_feature_names, edge_feature_names, global_feature_names, node_index, edge_index, global_index, edge_src, edge_dst)


class GraphTensorizer:
    def __init__(self, spec: GraphSpec, device: str | None = None):
        if torch is None:
            raise RuntimeError('PyTorch is required for GNN Doob potential')
        self.spec = spec
        self.device = torch.device(device or 'cpu')
        self.node_idx = torch.tensor(spec.node_index, dtype=torch.long, device=self.device) if spec.node_index else torch.empty((0,0), dtype=torch.long, device=self.device)
        self.edge_idx = torch.tensor(spec.edge_index, dtype=torch.long, device=self.device) if spec.edge_index else torch.empty((0,0), dtype=torch.long, device=self.device)
        self.global_idx = torch.tensor(spec.global_index, dtype=torch.long, device=self.device) if spec.global_index else torch.empty((0,), dtype=torch.long, device=self.device)
        self.edge_src = torch.tensor(spec.edge_src, dtype=torch.long, device=self.device) if spec.edge_src else torch.empty((0,), dtype=torch.long, device=self.device)
        self.edge_dst = torch.tensor(spec.edge_dst, dtype=torch.long, device=self.device) if spec.edge_dst else torch.empty((0,), dtype=torch.long, device=self.device)

    def __call__(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # flat: [B,F]. Missing feature index -1 is filled with zero.
        B = flat.shape[0]
        if self.node_idx.numel():
            ni = self.node_idx.clamp_min(0)
            node = flat[:, ni.reshape(-1)].reshape(B, self.node_idx.shape[0], self.node_idx.shape[1])
            node = node * (self.node_idx >= 0).to(flat.dtype).unsqueeze(0)
        else:
            node = torch.zeros((B, 0, 0), dtype=flat.dtype, device=flat.device)
        if self.edge_idx.numel():
            ei = self.edge_idx.clamp_min(0)
            edge = flat[:, ei.reshape(-1)].reshape(B, self.edge_idx.shape[0], self.edge_idx.shape[1])
            edge = edge * (self.edge_idx >= 0).to(flat.dtype).unsqueeze(0)
        else:
            edge = torch.zeros((B, 0, 0), dtype=flat.dtype, device=flat.device)
        if self.global_idx.numel():
            glob = flat[:, self.global_idx]
        else:
            glob = torch.zeros((B, 0), dtype=flat.dtype, device=flat.device)
        return node, edge, glob


def _mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2, dropout: float = 0.0):
    mods=[]; d=in_dim
    for _ in range(max(1,layers-1)):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        if dropout>0: mods.append(nn.Dropout(dropout))
        d=hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class DoobGNNPotential(nn.Module):
    def __init__(
        self,
        spec: GraphSpec,
        hidden: int = 64,
        message_steps: int = 3,
        layers: int = 2,
        dropout: float = 0.0,
        residual_scale: float = 0.25,
        use_layer_norm: bool = True,
        output_scale: float = 0.0,
        use_identity_features: bool = False,
        readout_mode: str = 'mean',
    ):
        super().__init__()
        self.spec = spec
        self.hidden = int(hidden)
        self.message_steps = int(message_steps)
        self.residual_scale = float(residual_scale)
        self.output_scale = float(output_scale)
        self.use_identity_features = bool(use_identity_features)
        self.readout_mode = str(readout_mode).lower()
        if self.readout_mode not in {'mean', 'mean_attention'}:
            raise ValueError("readout_mode must be 'mean' or 'mean_attention'")
        nv=len(spec.node_feature_names); ne=len(spec.edge_feature_names); ng=len(spec.global_feature_names)
        self.node_enc = _mlp(max(1,nv+ng), hidden, hidden, layers, dropout)
        self.edge_enc = _mlp(max(1,ne+ng), hidden, hidden, layers, dropout)
        self.glob_enc = _mlp(max(1,ng), hidden, hidden, layers, dropout)
        self.msg_mlp = _mlp(hidden*3 + hidden, hidden, hidden, layers, dropout)
        self.node_upd = _mlp(hidden*3 + hidden, hidden, hidden, layers, dropout)
        self.edge_upd = _mlp(hidden*3 + hidden, hidden, hidden, layers, dropout)
        self.glob_upd = _mlp(hidden*3, hidden, hidden, layers, dropout)
        self.stage_identity = nn.Embedding(len(spec.stages), hidden) if self.use_identity_features and spec.stages else None
        self.edge_identity = nn.Embedding(len(spec.edges), hidden) if self.use_identity_features and spec.edges else None
        self.node_attention = nn.Linear(hidden, 1, bias=False) if self.readout_mode == 'mean_attention' else None
        self.edge_attention = nn.Linear(hidden, 1, bias=False) if self.readout_mode == 'mean_attention' else None
        readout_blocks = 5 if self.readout_mode == 'mean_attention' else 3
        self.out = _mlp(hidden*readout_blocks, hidden, 1, layers, dropout)
        ident = nn.Identity()
        self.node_norm = nn.LayerNorm(hidden) if use_layer_norm else ident
        self.edge_norm = nn.LayerNorm(hidden) if use_layer_norm else ident
        self.glob_norm = nn.LayerNorm(hidden) if use_layer_norm else ident

    def forward_graph(self, node: torch.Tensor, edge: torch.Tensor, glob: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
        B = node.shape[0]
        S = node.shape[1]
        E = edge.shape[1]
        if glob.numel()==0:
            g = torch.zeros((B, self.hidden), dtype=node.dtype, device=node.device)
            g_in_node = torch.zeros((B, S, 0), dtype=node.dtype, device=node.device)
            g_in_edge = torch.zeros((B, E, 0), dtype=node.dtype, device=node.device)
        else:
            g0 = glob
            g_in_node = g0[:,None,:].expand(B,S,g0.shape[-1]) if S else torch.zeros((B,0,g0.shape[-1]),dtype=node.dtype,device=node.device)
            g_in_edge = g0[:,None,:].expand(B,E,g0.shape[-1]) if E else torch.zeros((B,0,g0.shape[-1]),dtype=node.dtype,device=node.device)
        h = self.node_enc(torch.cat([node, g_in_node], dim=-1)) if S else torch.zeros((B,0,self.hidden),dtype=node.dtype,device=node.device)
        r = self.edge_enc(torch.cat([edge, g_in_edge], dim=-1)) if E else torch.zeros((B,0,self.hidden),dtype=node.dtype,device=node.device)
        if S and self.stage_identity is not None:
            stage_ids = torch.arange(S, dtype=torch.long, device=node.device)
            h = h + self.stage_identity(stage_ids).unsqueeze(0)
        if E and self.edge_identity is not None:
            edge_ids = torch.arange(E, dtype=torch.long, device=edge.device)
            r = r + self.edge_identity(edge_ids).unsqueeze(0)
        if glob.numel():
            g = self.glob_enc(glob)
        else:
            g = torch.zeros((B,self.hidden), dtype=node.dtype, device=node.device)
        h = self.node_norm(h) if S else h
        r = self.edge_norm(r) if E else r
        g = self.glob_norm(g)
        for _ in range(max(0,self.message_steps)):
            if E and S:
                hs = h[:, edge_src, :]
                hd = h[:, edge_dst, :]
                ge = g[:,None,:].expand(B,E,self.hidden)
                m = self.msg_mlp(torch.cat([hs, hd, r, ge], dim=-1))
                incoming = torch.zeros_like(h)
                outgoing = torch.zeros_like(h)
                incoming.index_add_(1, edge_dst, m)
                outgoing.index_add_(1, edge_src, m)
                gn = g[:,None,:].expand(B,S,self.hidden)
                h = self.node_norm(h + self.residual_scale * self.node_upd(torch.cat([h, incoming, outgoing, gn], dim=-1)))
                hs2 = h[:, edge_src, :]
                hd2 = h[:, edge_dst, :]
                r = self.edge_norm(r + self.residual_scale * self.edge_upd(torch.cat([hs2, hd2, r, ge], dim=-1)))
            hp = h.mean(dim=1) if S else torch.zeros((B,self.hidden),dtype=node.dtype,device=node.device)
            rp = r.mean(dim=1) if E else torch.zeros((B,self.hidden),dtype=node.dtype,device=node.device)
            g = self.glob_norm(g + self.residual_scale * self.glob_upd(torch.cat([g, hp, rp], dim=-1)))
        hp = h.mean(dim=1) if S else torch.zeros((B,self.hidden),dtype=node.dtype,device=node.device)
        rp = r.mean(dim=1) if E else torch.zeros((B,self.hidden),dtype=node.dtype,device=node.device)
        readout_parts = [g, hp, rp]
        if self.readout_mode == 'mean_attention':
            ha = self._attention_pool(h, self.node_attention, B, node.dtype, node.device)
            ra = self._attention_pool(r, self.edge_attention, B, node.dtype, node.device)
            readout_parts.extend([ha, ra])
        raw = self.out(torch.cat(readout_parts, dim=-1)).squeeze(-1)
        if self.output_scale > 0.0:
            raw = self.output_scale * torch.tanh(raw / max(self.output_scale, 1e-6))
        return raw

    def _attention_pool(self, values: torch.Tensor, scorer: nn.Module | None, batch: int, dtype, device) -> torch.Tensor:
        if values.shape[1] == 0 or scorer is None:
            return torch.zeros((batch, self.hidden), dtype=dtype, device=device)
        weights = torch.softmax(scorer(values).squeeze(-1), dim=1)
        return torch.sum(values * weights.unsqueeze(-1), dim=1)


class FlatGNNPotential(nn.Module):
    def __init__(
        self,
        spec: GraphSpec,
        feature_dim: int,
        hidden: int = 64,
        message_steps: int = 3,
        layers: int = 2,
        dropout: float = 0.0,
        device: str | None = None,
        residual_scale: float = 0.25,
        use_layer_norm: bool = True,
        output_scale: float = 0.0,
        use_identity_features: bool = False,
        readout_mode: str = 'mean',
    ):
        super().__init__()
        self.tensorizer = GraphTensorizer(spec, device=device)
        self.gnn = DoobGNNPotential(
            spec,
            hidden=hidden,
            message_steps=message_steps,
            layers=layers,
            dropout=dropout,
            residual_scale=residual_scale,
            use_layer_norm=use_layer_norm,
            output_scale=output_scale,
            use_identity_features=use_identity_features,
            readout_mode=readout_mode,
        )
        self.feature_dim = int(feature_dim)
        self.spec = spec

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        node, edge, glob = self.tensorizer(flat)
        return self.gnn.forward_graph(node, edge, glob, self.tensorizer.edge_src, self.tensorizer.edge_dst)


def _slice_subbank(bank: dict[str, Any], rows: np.ndarray) -> dict[str, Any]:
    X=[]; S=[]; rate=[]; gid=[]; offs=[0]; real=[]; dt=[]; src=[]; O=bank['offsets']
    for r in rows.tolist():
        lo,hi=int(O[r]),int(O[r+1])
        if hi<=lo: continue
        X.append(bank['X'][lo:hi]); S.append(bank['S'][lo:hi]); rate.append(bank['enabled_rate'][lo:hi]); gid.append(bank['enabled_group_id'][lo:hi]); offs.append(offs[-1]+hi-lo); real.append(int(bank['realized_local_index'][r])); dt.append(float(bank['dt'][r])); src.append(int(r))
    if not X:
        return {'X':np.zeros((0,bank['X'].shape[1]),np.float32),'S':np.zeros((0,bank['X'].shape[1]),np.float32),'rate':np.zeros(0,np.float32),'gid':np.zeros(0,np.int16),'offs':np.zeros(1,np.int64),'real':np.zeros(0,np.int64),'dt':np.zeros(0,np.float32),'src':np.zeros(0,np.int64)}
    return {'X':np.vstack(X).astype(np.float32),'S':np.vstack(S).astype(np.float32),'rate':np.concatenate(rate).astype(np.float32),'gid':np.concatenate(gid).astype(np.int16),'offs':np.asarray(offs,np.int64),'real':np.asarray(real,np.int64),'dt':np.asarray(dt,np.float32),'src':np.asarray(src,np.int64)}




def _path_risk_scores(bank: dict[str, Any], cfg: dict[str, Any]) -> np.ndarray:
    """Path-level terminal risk score used only as an anchor for V=-log h.

    The additive constant of V is not identifiable, so scores are centered.  The
    returned target for V is negative risk: high terminal shortfall/lateness ->
    lower V.  This is an auxiliary terminal/path anchor; the exact generator
    likelihood remains the primary objective.
    """
    mode = str(cfg.get('risk_weight_mode', 'failure_shortfall')).lower()
    temp = float(cfg.get('risk_temperature', 2.0))
    shortfall = np.asarray(bank.get('shortfall', []), dtype=np.float32)
    success = np.asarray(bank.get('success', []), dtype=np.float32)
    lateness = np.asarray(bank.get('lateness', []), dtype=np.float32)
    if shortfall.size == 0:
        return np.zeros(0, dtype=np.float32)
    if mode in {'failure_indicator', 'failure', 'indicator'}:
        score = temp * (1.0 - success)
    elif mode in {'lateness_tail', 'tail'}:
        scale = max(1.0, float(np.quantile(np.maximum(lateness, 0.0), 0.75)) if lateness.size else 1.0)
        score = temp * np.maximum(lateness, 0.0) / scale
    else:
        score = temp * np.log1p(np.maximum(shortfall, 0.0))
    score = score.astype(np.float32)
    # Robust centering/scaling keeps the auxiliary target comparable with the
    # bounded GNN output scale while preserving ranking by terminal severity.
    score = score - float(np.mean(score))
    scale = float(np.std(score))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    target_scale = float(dict(cfg.get('gnn', {}) or {}).get('terminal_target_scale', 1.0))
    return (-target_scale * score / scale).astype(np.float32)


def _row_terminal_anchor(bank: dict[str, Any], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row terminal anchor target and time-weight.

    Exact terminal states are not stored in the compact Doob successor tape.  This
    auxiliary anchor therefore attaches each sampled row to its path-level
    terminal risk score and weights it more strongly near the horizon.  It is a
    stabilizer, not a replacement for the generator likelihood.
    """
    gcfg = dict(cfg.get('gnn', {}) or {})
    pid = np.asarray(bank.get('path_id', []), dtype=np.int64)
    scores = _path_risk_scores(bank, cfg)
    if pid.size == 0 or scores.size == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    pidx = np.clip(pid, 0, scores.size - 1)
    target = scores[pidx].astype(np.float32)
    t = np.asarray(bank.get('slice_t', np.zeros(pid.size)), dtype=np.float32)
    # Prefer configured horizon, otherwise infer from sampled times.
    horizon = float(gcfg.get('horizon_min', cfg.get('horizon_min', 0.0)) or 0.0)
    if horizon <= 0.0:
        horizon = float(np.nanmax(t)) if t.size else 1.0
    if horizon <= 0.0:
        horizon = 1.0
    frac = np.clip(t / horizon, 0.0, 1.0)
    power = float(gcfg.get('terminal_time_power', 2.0))
    floor = float(gcfg.get('terminal_time_floor', 0.05))
    weight = np.maximum(floor, frac ** max(0.0, power)).astype(np.float32)
    return target, weight

def _torch_objective(
    model,
    sub: dict[str, Any],
    rw_rows: np.ndarray,
    clip: float,
    device: torch.device,
    batch_events: int = 65536,
    delta_l2_reg: float = 0.0,
    *,
    include_aux: bool = True,
    terminal_target_rows: np.ndarray | None = None,
    terminal_weight_rows: np.ndarray | None = None,
    terminal_anchor_weight: float = 0.0,
    generator_residual_reg: float = 0.0,
    delta_excess_reg: float = 0.0,
    delta_excess_threshold: float = 1.0,
):
    if sub['rate'].size == 0:
        return None, {'delta_mean_sample':0.0,'delta_std_sample':0.0,'delta_p95_sample':0.0,'enabled_transition_count':0}
    X_np=sub['X']; S_np=sub['S']; rate_np=sub['rate']; offs=sub['offs']; real=sub['real']; dt=sub['dt']
    counts=np.diff(offs).astype(np.int64)
    ridx=np.repeat(np.arange(counts.size,dtype=np.int64),counts)
    coef_np=rw_rows[ridx].astype(np.float32)*dt[ridx].astype(np.float32)*rate_np.astype(np.float32)
    raw_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    delta_l2_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    delta_excess_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    generator_residual_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    sample_delta=[]
    coef_denom_np = max(float(np.sum(coef_np)), 1e-8)
    for lo in range(0, rate_np.size, max(1,batch_events)):
        hi=min(rate_np.size, lo+batch_events)
        X=torch.as_tensor(X_np[lo:hi], dtype=torch.float32, device=device)
        S=torch.as_tensor(S_np[lo:hi], dtype=torch.float32, device=device)
        coef=torch.as_tensor(coef_np[lo:hi], dtype=torch.float32, device=device)
        delta = model(X)-model(S)
        if clip>0:
            de = torch.clamp(delta, -clip, clip)
        else:
            de = delta
        expd=torch.exp(de)
        raw_loss = raw_loss + torch.sum(coef*(expd-1.0))
        if include_aux and delta_l2_reg > 0.0:
            # Legacy full L2 on all tilts.  Kept for backwards compatibility;
            # recommended new configs should set it to zero and use the excess
            # penalty below.
            delta_l2_loss = delta_l2_loss + float(delta_l2_reg) * torch.sum(coef.detach() * delta.pow(2)) / coef_denom_np
        if include_aux and delta_excess_reg > 0.0:
            thr = float(delta_excess_threshold)
            excess = torch.relu(torch.abs(delta) - thr)
            delta_excess_loss = delta_excess_loss + float(delta_excess_reg) * torch.sum(coef.detach() * excess.pow(2)) / coef_denom_np
        if include_aux and generator_residual_reg > 0.0:
            # Light jump-generator residual proxy.  This is deliberately weak:
            # a large coefficient would collapse the optimum to a flat potential.
            generator_residual_loss = generator_residual_loss + float(generator_residual_reg) * torch.sum(coef.detach() * (expd-1.0).pow(2)) / coef_denom_np
        if len(sample_delta)<4:
            sample_delta.append(delta.detach().cpu()[:2048])
    # observed jump term: maximize sum wr * delta_real, so minimization loss subtracts it.
    valid=np.where(real>=0)[0]
    if valid.size:
        rf=(offs[valid]+real[valid]).astype(np.int64)
        Xr=torch.as_tensor(X_np[rf], dtype=torch.float32, device=device)
        Sr=torch.as_tensor(S_np[rf], dtype=torch.float32, device=device)
        wr=torch.as_tensor(rw_rows[valid].astype(np.float32), dtype=torch.float32, device=device)
        dreal=model(Xr)-model(Sr)
        raw_loss = raw_loss - torch.sum(wr*dreal)
    terminal_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
    if include_aux and terminal_anchor_weight > 0.0 and terminal_target_rows is not None and terminal_target_rows.size:
        # Anchor current-state potential to path-level terminal risk, with
        # stronger weight later in the horizon.  This supplies the missing
        # Feynman-Kac terminal boundary signal without storing full terminal
        # graph states.
        row_x_idx = offs[:-1].astype(np.int64)
        row_x_idx = row_x_idx[(row_x_idx >= 0) & (row_x_idx < X_np.shape[0])]
        if row_x_idx.size:
            Xrow=torch.as_tensor(X_np[row_x_idx], dtype=torch.float32, device=device)
            tgt_np=np.asarray(terminal_target_rows[:row_x_idx.size], dtype=np.float32)
            wt_np=np.asarray(terminal_weight_rows[:row_x_idx.size] if terminal_weight_rows is not None else np.ones(row_x_idx.size), dtype=np.float32)
            # Couple with risk row weights so that severe paths remain emphasized.
            wt_np = wt_np * np.asarray(rw_rows[:row_x_idx.size], dtype=np.float32)
            tgt=torch.as_tensor(tgt_np, dtype=torch.float32, device=device)
            wt=torch.as_tensor(wt_np, dtype=torch.float32, device=device)
            v=model(Xrow)
            denom=torch.clamp(torch.sum(wt), min=1e-8)
            terminal_loss = float(terminal_anchor_weight) * torch.sum(wt * (v - tgt).pow(2)) / denom
    total_loss = raw_loss + delta_l2_loss + delta_excess_loss + generator_residual_loss + terminal_loss
    if sample_delta:
        ds=torch.cat(sample_delta).numpy()
    else:
        ds=np.zeros(1,dtype=np.float32)
    diag={
        'delta_mean_sample':float(np.mean(ds)),
        'delta_std_sample':float(np.std(ds)),
        'delta_p95_sample':float(np.quantile(ds,0.95)),
        'enabled_transition_count':int(rate_np.size),
        'raw_loss': float(raw_loss.detach().cpu()),
        'raw_objective': float((-raw_loss).detach().cpu()),
        'regularized_loss': float(total_loss.detach().cpu()),
        'delta_l2_loss': float(delta_l2_loss.detach().cpu()),
        'delta_excess_loss': float(delta_excess_loss.detach().cpu()),
        'generator_residual_loss': float(generator_residual_loss.detach().cpu()),
        'terminal_anchor_loss': float(terminal_loss.detach().cpu()),
    }
    return total_loss, diag

def fit_gnn_doob(bank: dict[str, Any], train_mask: np.ndarray, val_mask: np.ndarray, rw: np.ndarray, cfg: dict[str, Any], structural_summary: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    if torch is None:
        raise RuntimeError('PyTorch is not installed; cannot train GNN Doob potential')
    gcfg=dict(cfg.get('gnn', {}))
    seed = int(gcfg.get('seed', int(cfg.get('seed',20260429))+791))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device_str=str(gcfg.get('device','cuda' if torch.cuda.is_available() and bool(gcfg.get('use_cuda', True)) else 'cpu'))
    if device_str.startswith('cuda') and not torch.cuda.is_available():
        device_str='cpu'
    device=torch.device(device_str)
    spec=infer_graph_spec(bank['feature_names'], structural_summary)
    model=FlatGNNPotential(
        spec,
        feature_dim=len(bank['feature_names']),
        hidden=int(gcfg.get('hidden_dim',64)),
        message_steps=int(gcfg.get('message_steps',3)),
        layers=int(gcfg.get('mlp_layers',2)),
        dropout=float(gcfg.get('dropout',0.0)),
        device=device_str,
        residual_scale=float(gcfg.get('residual_scale', 0.25)),
        use_layer_norm=bool(gcfg.get('use_layer_norm', True)),
        output_scale=float(gcfg.get('output_scale', 0.0)),
    ).to(device)
    lr=float(gcfg.get('lr',1e-3)); wd=float(gcfg.get('weight_decay',1e-5)); epochs=int(gcfg.get('epochs',60)); batch_rows=int(gcfg.get('batch_rows',512)); batch_events=int(gcfg.get('batch_events',65536)); clip=float(cfg.get('numerical_exp_clip', cfg.get('exp_clip', 8.0)))
    delta_l2_reg=float(gcfg.get('delta_l2_reg', 0.0))
    opt=torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rows=np.where(train_mask)[0]
    terminal_targets, terminal_time_weights = _row_terminal_anchor(bank, cfg)
    terminal_anchor_weight=float(gcfg.get('terminal_anchor_weight', 0.0))
    generator_residual_reg=float(gcfg.get('generator_residual_reg', gcfg.get('hjb_residual_reg', 0.0)))
    # New recommended regularizer: only penalize excessive tilts instead of
    # shrinking all event tilts.  Legacy delta_l2_reg is kept separately.
    delta_excess_reg=float(gcfg.get('delta_excess_reg', 0.0))
    delta_excess_threshold=float(gcfg.get('delta_excess_threshold', 1.0))
    scale_cfg=gcfg.get('objective_scale', cfg.get('objective_scale', 'auto'))
    if isinstance(scale_cfg, str) and scale_cfg.strip().lower() == 'auto':
        objective_scale=float(max(1.0, min(1024.0, (max(1, rows.size) / max(1, batch_rows)) * 64.0)))
    else:
        objective_scale=float(scale_cfg)
    if not np.isfinite(objective_scale) or objective_scale <= 0.0:
        objective_scale=1.0
    rng=np.random.default_rng(seed)
    hist=[]; val_probes=[]; t0=time.perf_counter(); show=bool(cfg.get('show_progress',True)); every=max(1,int(gcfg.get('print_every_epoch',5)))
    early_stop=bool(gcfg.get('early_stopping', True)); patience=max(1,int(gcfg.get('patience',8))); eval_every=max(1,int(gcfg.get('early_stop_eval_every', every)))
    checkpoint_warmup=max(1,int(gcfg.get('checkpoint_warmup_epochs', gcfg.get('min_checkpoint_epoch', 1))))
    min_epochs_before_stop=max(1,int(gcfg.get('min_epochs_before_early_stop', min(epochs, max(patience * eval_every, eval_every)))))
    best_val=-float('inf'); best_epoch=0; best_state=None; bad_epochs=0; early_stopped=False
    print(f"[Doob-GNN] start device={device_str} rows={rows.size} dim={len(bank['feature_names'])} stages={len(spec.stages)} edges={len(spec.edges)} hidden={model.gnn.hidden} steps={model.gnn.message_steps} epochs={epochs} objective_scale={objective_scale:g} checkpoint_warmup={checkpoint_warmup}")
    for ep in range(1, epochs+1):
        rng.shuffle(rows)
        losses=[]; scaled_losses=[]; last_diag={}
        model.train()
        for lo in range(0, rows.size, max(1,batch_rows)):
            rr=rows[lo:lo+batch_rows]
            sub=_slice_subbank(bank, rr)
            rwsub=rw[sub['src']] if sub['src'].size else np.zeros(0,dtype=np.float32)
            loss,diag=_torch_objective(model, sub, rwsub, clip, device, batch_events=batch_events, delta_l2_reg=delta_l2_reg, terminal_target_rows=terminal_targets[sub['src']] if terminal_targets.size and sub['src'].size else None, terminal_weight_rows=terminal_time_weights[sub['src']] if terminal_time_weights.size and sub['src'].size else None, terminal_anchor_weight=terminal_anchor_weight, generator_residual_reg=generator_residual_reg, delta_excess_reg=delta_excess_reg, delta_excess_threshold=delta_excess_threshold)
            if loss is None: continue
            opt.zero_grad(set_to_none=True)
            train_loss=loss * objective_scale
            train_loss.backward()
            max_grad=float(gcfg.get('grad_clip_norm',5.0))
            if max_grad>0: torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            scaled_losses.append(float(train_loss.detach().cpu()))
            last_diag=diag
        rec={'epoch':ep,'loss_mean':float(np.mean(losses)) if losses else 0.0,'scaled_loss_mean':float(np.mean(scaled_losses)) if scaled_losses else 0.0,'objective_scale':float(objective_scale), **last_diag}
        should_eval = bool(val_mask is not None and np.any(val_mask) and (ep == 1 or ep == checkpoint_warmup or ep % eval_every == 0 or ep == epochs))
        if early_stop and should_eval:
            val_probe, _vd = evaluate_gnn_objective(model, bank, val_mask, rw, cfg, device=device, batch_rows=batch_rows, batch_events=batch_events)
            rec['val_objective_probe'] = float(val_probe)
            checkpoint_eligible = bool(ep >= checkpoint_warmup)
            rec['checkpoint_eligible'] = checkpoint_eligible
            val_probes.append({'epoch': int(ep), 'val_objective_probe': float(val_probe), 'checkpoint_eligible': checkpoint_eligible})
            if checkpoint_eligible and val_probe > best_val + float(gcfg.get('early_stop_min_delta', 1e-7)):
                best_val=float(val_probe); best_epoch=int(ep); bad_epochs=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            elif checkpoint_eligible:
                bad_epochs += 1
                if ep >= min_epochs_before_stop and bad_epochs >= patience:
                    early_stopped=True
        hist.append(rec)
        if show and (ep==1 or ep%every==0 or ep==epochs or early_stopped):
            val_msg = f" val={rec.get('val_objective_probe'):.6g}" if 'val_objective_probe' in rec else ''
            print(f"[Doob-GNN] epoch={ep:04d}/{epochs} loss={rec['loss_mean']:.6g}{val_msg} delta_p95={rec.get('delta_p95_sample',0):.3g} enabled={rec.get('enabled_transition_count',0)}")
        if early_stopped:
            print(f"[Doob-GNN] early stopping at epoch={ep}, best_epoch={best_epoch}, best_val={best_val:.6g}")
            break
    if best_state is None and hist:
        best_epoch = int(hist[-1].get('epoch', len(hist)))
        best_val = float(hist[-1].get('val_objective_probe', -float('inf')))
        best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if show and np.isfinite(best_val):
        print(f"[Doob-GNN] finished epochs_ran={len(hist)}, best_epoch={int(best_epoch or len(hist))}, best_val={best_val:.6g}")
    if best_state is not None:
        model.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    train_obj, train_diag = evaluate_gnn_objective(model, bank, train_mask, rw, cfg, device=device, batch_rows=batch_rows, batch_events=batch_events)
    val_obj, val_diag = (None,{}) if val_mask is None or not np.any(val_mask) else evaluate_gnn_objective(model, bank, val_mask, rw, cfg, device=device, batch_rows=batch_rows, batch_events=batch_events)
    info={'optimizer':'AdamW','success':True,'message':'completed GNN Doob training','epochs':epochs,'epochs_ran':len(hist),'early_stopping':early_stop,'early_stopped':bool(early_stopped),'best_epoch':int(best_epoch or len(hist)),'best_val_objective':None if best_val == -float('inf') else float(best_val),'device':device_str,'torch_seed':int(seed),'lr':lr,'weight_decay':wd,'objective_scale':float(objective_scale),'delta_l2_reg':float(delta_l2_reg),'terminal_anchor_weight':float(terminal_anchor_weight),'generator_residual_reg':float(generator_residual_reg),'delta_excess_reg':float(delta_excess_reg),'delta_excess_threshold':float(delta_excess_threshold),'residual_scale':float(gcfg.get('residual_scale', 0.25)),'use_layer_norm':bool(gcfg.get('use_layer_norm', True)),'output_scale':float(gcfg.get('output_scale', 0.0)),'checkpoint_warmup_epochs':int(checkpoint_warmup),'min_epochs_before_early_stop':int(min_epochs_before_stop),'history_len':len(hist),'history_first':hist[:5],'history_tail':hist[-10:],'history_val_probes':val_probes,'last_val_objective_probe':None if not val_probes else float(val_probes[-1]['val_objective_probe']),'final_objective':float(train_obj),'final_val_objective':None if val_obj is None else float(val_obj),'elapsed_sec':float(time.perf_counter()-t0),'train_diag':train_diag,'val_diag':val_diag,'graph_spec':spec.to_report(),'checkpoint_selection_metric':'val_raw_generator_objective_after_warmup','objective_component_note':'loss_mean is the regularized minimization loss; val_objective_probe / final_val_objective are raw generator objectives without auxiliary losses. Checkpoint selection ignores probes before checkpoint_warmup_epochs to avoid selecting first-epoch noise.','parameter_count':int(sum(p.numel() for p in model.parameters()))}
    artifact_dir = str(cfg.get('model_artifact_dir', '') or '')
    if artifact_dir:
        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        ckpt_path = str(Path(artifact_dir) / 'doob_gnn_potential.pt')
        torch.save({
            'state_dict': model.state_dict(),
            'feature_dim': int(len(bank['feature_names'])),
            'feature_names': list(bank['feature_names']),
            'gnn_config': {
                'hidden_dim': int(gcfg.get('hidden_dim',64)),
                'message_steps': int(gcfg.get('message_steps',3)),
                'mlp_layers': int(gcfg.get('mlp_layers',2)),
                'dropout': float(gcfg.get('dropout',0.0)),
                'residual_scale': float(gcfg.get('residual_scale', 0.25)),
                'use_layer_norm': bool(gcfg.get('use_layer_norm', True)),
                'output_scale': float(gcfg.get('output_scale', 0.0)),
            },
            'graph_spec_report': spec.to_report(),
        }, ckpt_path)
        info['checkpoint_path'] = ckpt_path
    model.eval()
    return model, info, {'graph_spec': spec.to_report(), 'potential_model': 'gnn_message_passing'}


def load_gnn_potential_from_checkpoint(checkpoint_path: str, feature_names: list[str], structural_summary: dict[str, Any] | None = None, device: str | None = None):
    if torch is None:
        raise RuntimeError('PyTorch is not installed; cannot load GNN Doob potential')
    device_str = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if str(device_str).startswith('cuda') and not torch.cuda.is_available():
        device_str = 'cpu'
    ckpt = torch.load(str(checkpoint_path), map_location=device_str)
    spec = infer_graph_spec(list(feature_names), structural_summary)
    gcfg = dict(ckpt.get('gnn_config', {}))
    model = FlatGNNPotential(
        spec,
        feature_dim=int(ckpt.get('feature_dim', len(feature_names))),
        hidden=int(gcfg.get('hidden_dim',64)),
        message_steps=int(gcfg.get('message_steps',3)),
        layers=int(gcfg.get('mlp_layers',2)),
        dropout=float(gcfg.get('dropout',0.0)),
        device=device_str,
        residual_scale=float(gcfg.get('residual_scale', 0.25)),
        use_layer_norm=bool(gcfg.get('use_layer_norm', True)),
        output_scale=float(gcfg.get('output_scale', 0.0)),
    ).to(torch.device(device_str))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def evaluate_gnn_objective(model, bank, mask, rw, cfg, device=None, batch_rows=512, batch_events=65536):
    device=device or next(model.parameters()).device
    rows=np.where(mask)[0]
    clip=float(cfg.get('numerical_exp_clip', cfg.get('exp_clip', 8.0)))
    vals=[]; diags=[]; n_enabled_total=0; n_rows_used=0
    model.eval()
    with torch.no_grad():
        for lo in range(0, rows.size, max(1,batch_rows)):
            rr=rows[lo:lo+batch_rows]
            sub=_slice_subbank(bank, rr)
            rwsub=rw[sub['src']] if sub['src'].size else np.zeros(0,dtype=np.float32)
            loss,diag=_torch_objective(model, sub, rwsub, clip, device, batch_events=batch_events)
            if loss is None: continue
            vals.append(-float(loss.detach().cpu()))  # objective is - minimization loss
            diags.append(diag)
            n_enabled_total += int(diag.get('enabled_transition_count', 0))
            n_rows_used += int(sub.get('offs', np.zeros(1)).size - 1)
    if not vals:
        return 0.0, {'enabled_transition_count':0, 'objective_sum_batches':0.0}
    total=float(np.sum(vals))
    d=diags[-1] if diags else {}
    d['objective_sum_batches']=total
    d['objective_per_row']=float(total / max(1, n_rows_used))
    d['objective_per_enabled_transition']=float(total / max(1, n_enabled_total))
    d['enabled_transition_count_total']=int(n_enabled_total)
    d['row_count_total']=int(n_rows_used)
    return total, d


def eval_gnn_groups(model, bank, rw, cfg):
    device=next(model.parameters()).device
    clip=float(cfg.get('numerical_exp_clip', cfg.get('exp_clip', 8.0)))
    batch_events=int(dict(cfg.get('gnn',{})).get('batch_events_eval',65536))
    X=bank['X']; S=bank['S']; rate=bank['enabled_rate']; gids=bank['enabled_group_id']; offs=bank['offsets']; n=offs.size-1
    counts=np.diff(offs).astype(np.int64); ridx=np.repeat(np.arange(n),counts)
    mass=rw[ridx]*bank['dt'][ridx].astype(float)*rate.astype(float)
    deltas=[]
    model.eval()
    with torch.no_grad():
        for lo in range(0, rate.size, max(1,batch_events)):
            hi=min(rate.size,lo+batch_events)
            Xt=torch.as_tensor(X[lo:hi],dtype=torch.float32,device=device)
            St=torch.as_tensor(S[lo:hi],dtype=torch.float32,device=device)
            d=(model(Xt)-model(St)).detach().cpu().numpy()
            deltas.append(d)
    delta=np.concatenate(deltas) if deltas else np.zeros(0,dtype=np.float32)
    expd=np.exp(np.clip(delta,-clip,clip)); drift=mass*(expd-1.0)
    rows=[]
    for g,name in enumerate(bank['group_names']):
        m=(gids.astype(int)==g)
        if not np.any(m): continue
        sup=float(np.sum(mass[m]));
        if sup<=1e-14: continue
        rows.append({'group':str(name),'support_exposure_mass':sup,'mean_delta':float(np.average(delta[m],weights=np.maximum(mass[m],1e-18))),'mean_exp_delta_minus_1':float(np.sum(drift[m])/sup),'positive_risk_drift_mass':float(np.sum(np.maximum(drift[m],0.0))),'negative_risk_drift_mass':float(np.sum(np.minimum(drift[m],0.0))),'net_risk_drift_mass':float(np.sum(drift[m])),'enabled_transition_count':int(np.sum(m)),'positive_delta_share':float(np.mean(delta[m]>0))})
    rows.sort(key=lambda r:abs(r['net_risk_drift_mass']),reverse=True); k=int(cfg.get('top_group_count',10)); pos=sorted(rows,key=lambda r:r['net_risk_drift_mass'],reverse=True)[:k]; neg=sorted(rows,key=lambda r:r['net_risk_drift_mass'])[:k]
    stats={'delta_mean':float(np.mean(delta)) if delta.size else 0.0,'delta_std':float(np.std(delta)) if delta.size else 0.0,'delta_p01':float(np.quantile(delta,0.01)) if delta.size else 0.0,'delta_p05':float(np.quantile(delta,0.05)) if delta.size else 0.0,'delta_p50':float(np.quantile(delta,0.50)) if delta.size else 0.0,'delta_p95':float(np.quantile(delta,0.95)) if delta.size else 0.0,'delta_p99':float(np.quantile(delta,0.99)) if delta.size else 0.0,'max_abs_delta':float(np.max(np.abs(delta))) if delta.size else 0.0,'exceed_delta_2_share':float(np.mean(np.abs(delta)>2.0)) if delta.size else 0.0,'exceed_delta_3_share':float(np.mean(np.abs(delta)>3.0)) if delta.size else 0.0,'total_positive_risk_drift_mass':float(np.sum(np.maximum(drift,0.0))),'total_negative_risk_drift_mass':float(np.sum(np.minimum(drift,0.0))),'total_net_risk_drift_mass':float(np.sum(drift))}
    return rows,pos,neg,stats
