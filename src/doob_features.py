"""Feature utilities shared by Doob fitting and exact action scoring."""
from __future__ import annotations
from typing import Any
import numpy as np


def _as2d(X: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return A


def _col_index(names: list[str]) -> dict[str, int]:
    return {str(n): i for i, n in enumerate(names)}


def add_graph_interaction_features(
    X: np.ndarray,
    feature_names: list[str],
    *,
    stages: list[str] | None = None,
    transport_segments: list[tuple[str, str]] | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Append deterministic graph-structured interaction features.

    These features are products of physically adjacent resource-face quantities.
    No fitted/manual coefficients are introduced here; downstream Doob fitting
    learns the coefficients from the exact generator likelihood.
    """
    cfg = dict(cfg or {})
    if not bool(cfg.get('augment_graph_interactions', cfg.get('enable_graph_interactions', True))):
        return _as2d(X), list(feature_names), {'enabled': False, 'added_count': 0, 'added_names': []}
    A = _as2d(X)
    names = list(map(str, feature_names))
    idx = _col_index(names)
    stages = [str(s) for s in (stages or [])]
    transport_segments = [(str(u), str(v)) for (u, v) in (transport_segments or [])]
    cols: list[np.ndarray] = []
    new_names: list[str] = []
    max_added = int(cfg.get('max_graph_interaction_features', 512))

    def add(name: str, a: str, b: str) -> None:
        if len(new_names) >= max_added:
            return
        if name in idx or name in new_names:
            return
        ia = idx.get(a); ib = idx.get(b)
        if ia is None or ib is None:
            return
        cols.append((A[:, ia].astype(np.float32) * A[:, ib].astype(np.float32)).reshape(-1, 1))
        new_names.append(name)

    # Same-stage physical couplings.
    for s in stages:
        add(f'int:q_in*busy@{s}', f'qin_frac@{s}', f'busy_frac@{s}')
        add(f'int:q_in*stage_load@{s}', f'qin_frac@{s}', f'dyn_stage_load@{s}')
        add(f'int:q_out*block@{s}', f'qout_frac@{s}', f'block_flag@{s}')
        add(f'int:q_out*stage_load@{s}', f'qout_frac@{s}', f'dyn_stage_load@{s}')
        add(f'int:fg_pressure*neg_margin@{s}', f'fg_stage_pressure@{s}', f'fg_stage_margin_proxy@{s}')
        add(f'int:fg_pressure*failure_set@{s}', f'fg_stage_pressure@{s}', 'fg_failure_set_proxy')

    # Edge-neighborhood couplings: upstream output, transport edge, downstream input/machine.
    for u, v in transport_segments:
        e = f'{u}->{v}'
        add(f'int:q_out@{u}*q_in@{v}', f'qout_frac@{u}', f'qin_frac@{v}')
        add(f'int:q_out@{u}*segment_busy@{e}', f'qout_frac@{u}', f'segment_busy@{e}')
        add(f'int:segment_busy@{e}*q_in@{v}', f'segment_busy@{e}', f'qin_frac@{v}')
        add(f'int:transport_load@{e}*stage_load@{v}', f'dyn_transport_load@{e}', f'dyn_stage_load@{v}')
        add(f'int:transport_load@{e}*q_in@{v}', f'dyn_transport_load@{e}', f'qin_frac@{v}')
        add(f'int:agv_busy*segment_busy@{e}', 'agv_busy_frac', f'segment_busy@{e}')
        add(f'int:fg_transport*fg_stage@{e}->{v}', f'fg_transport_pressure@{e}', f'fg_stage_pressure@{v}')
        add(f'int:fg_transport*failure_set@{e}', f'fg_transport_pressure@{e}', 'fg_failure_set_proxy')

    if not cols:
        return A.astype(np.float32, copy=False), names, {'enabled': True, 'added_count': 0, 'added_names': []}
    B = np.concatenate([A] + cols, axis=1).astype(np.float32, copy=False)
    return B, names + new_names, {'enabled': True, 'added_count': int(len(new_names)), 'added_names': new_names}


def split_non_interaction_feature_names(feature_names: list[str]) -> list[str]:
    return [str(n) for n in feature_names if not str(n).startswith('int:')]
