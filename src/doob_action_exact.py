"""Exact local-generator action response for Doob design guidance.

This module evaluates a candidate resource action by re-computing the local CTMC
Doob generator drift on recorded pre-event states.  It does not simulate new
paths; however, on each stored state it enumerates enabled clocks, rates and
post-closure successors under both rho and rho+a.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
from copy import deepcopy
from dataclasses import replace
from typing import Any
import hashlib
import os
import zlib
import json
import time
import numpy as np

from .case_3x4_delta5 import DBNParams
from .ph_ctmc_sim import JobToken, MachineState, AGVState, _current_state_snapshot, _select_machine_job_id, _select_transport_candidate, _find_transport_candidates, _remove_stage_output_job
from .doob_tape import DOOB_EVENT_KIND, build_doob_group_names
from .failure_geometry import augment_feature_matrix_with_failure_geometry
from .doob_features import add_graph_interaction_features, split_non_interaction_feature_names
try:
    import torch
    from .doob_gnn import load_gnn_potential_from_checkpoint
except Exception:  # pragma: no cover
    torch = None
    load_gnn_potential_from_checkpoint = None
try:
    from .doob_h_learning import load_doob_h_checkpoint
except Exception:  # pragma: no cover
    load_doob_h_checkpoint = None
from .path_tape import iter_path_tape_records, path_tape_count


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def doob_local_response_components(
    value_baseline: float,
    value_candidate: float,
    gamma_baseline: float,
    gamma_candidate: float,
) -> dict[str, float]:
    """Return the signed candidate-minus-baseline local Doob response.

    The learned potential is ``V=-log(h)``.  A beneficial action raises ``h``
    and therefore lowers ``V``; its closure delta is negative and its mechanism
    score is positive.  The legacy implementation exposed the opposite-signed
    closure jump, which remains available only under an explicit legacy name.
    """
    closure_delta = float(value_candidate) - float(value_baseline)
    generator_delta = float(gamma_candidate) - float(gamma_baseline)
    local_response = closure_delta + generator_delta
    return {
        'doob_closure_value_delta': float(closure_delta),
        'doob_closure_value_jump_legacy': float(-closure_delta),
        'doob_generator_delta': float(generator_delta),
        'doob_local_response': float(local_response),
        'doob_mechanism_score': float(-local_response),
    }


def apply_resource_action_to_params(params: DBNParams, apply: dict[str, Any]) -> DBNParams:
    p = deepcopy(params)
    for s, v in dict(apply.get('machines_per_stage', {})).items():
        p.stage_cap[str(s)] = max(1, int(p.stage_cap.get(str(s), 0)) + int(v))
    for s, v in dict(apply.get('buffer_in_capacity', {})).items():
        p.buf_in_cap[str(s)] = max(1, int(p.buf_in_cap.get(str(s), 0)) + int(v))
    for s, v in dict(apply.get('buffer_out_capacity', {})).items():
        p.buf_out_cap[str(s)] = max(1, int(p.buf_out_cap.get(str(s), 0)) + int(v))
    if int(apply.get('agv_count', 0)) != 0:
        p.agv_cap = max(1, int(p.agv_cap) + int(apply.get('agv_count', 0)))
    return p



def _risk_weights_from_records(path_tapes: Any, cfg: dict[str, Any]) -> list[float]:
    mode = str(cfg.get('doob_variational', {}).get('risk_weight_mode', 'failure_shortfall')).lower()
    temp = float(cfg.get('doob_variational', {}).get('risk_temperature', 2.0))
    shorts=[]; succ=[]; late=[]
    for _pid, tape in iter_path_tape_records(path_tapes):
        shorts.append(float(tape.get('shortfall', 0.0)))
        succ.append(float(tape.get('success', 0.0)))
        late.append(float(tape.get('lateness', 0.0)))
    if not shorts:
        return []
    sh=np.asarray(shorts,dtype=float); su=np.asarray(succ,dtype=float); la=np.asarray(late,dtype=float)
    if mode in {'failure_indicator','failure','indicator'}:
        score=temp*(1.0-su)
    elif mode in {'lateness_tail','tail'}:
        scale=max(1.0,float(np.quantile(np.maximum(la,0),0.75)) if la.size else 1.0); score=temp*np.maximum(la,0)/scale
    else:
        score=temp*np.log1p(np.maximum(sh,0.0))
    score -= float(np.max(score))
    w=np.exp(score); w=w/max(float(np.sum(w)),1e-12)
    return [float(x) for x in w.tolist()]

def _decode_state_payload(payload: str, params: DBNParams):
    if not payload:
        raise ValueError('empty state payload')
    d = json.loads(str(payload))
    jobs = []
    for row in d.get('jobs', []):
        if len(row) == 8:
            jid, ci, bt, route, rel, due, pos, comp = row
            released = bool(comp) or float(rel) <= 0.0
        elif len(row) == 9:
            jid, ci, bt, route, rel, due, pos, comp, released = row
        else:
            raise ValueError('unsupported serialized JobToken row width')
        jobs.append(JobToken(int(jid), int(ci), str(bt), tuple(str(x) for x in route), float(rel), float(due), int(pos), bool(comp), bool(released)))
    stage_queues = {s: deque(int(x) for x in d.get('stage_queues', {}).get(s, [])) for s in params.stages}
    stage_outputs = {s: deque((int(j), float(rt)) for j, rt in d.get('stage_outputs', {}).get(s, [])) for s in params.stages}
    machines_by_stage = {s: [] for s in params.stages}
    for row in d.get('machines', []):
        s, mid, jid, ci, phases_left, blocked = row
        s = str(s); jid = int(jid); ci = int(ci); phases_left = int(phases_left)
        ph = None
        if jid >= 0 and 0 <= jid < len(jobs):
            ph = params.ph_proc[(s, jobs[jid].base_type)]
        m = MachineState(stage=s, machine_idx=int(mid), job_id=None if jid < 0 else jid, class_idx=None if ci < 0 else ci, ph=ph, phases_left=phases_left, blocked_complete=bool(blocked))
        machines_by_stage.setdefault(s, []).append(m)
    for s in params.stages:
        machines_by_stage.setdefault(s, [])
        machines_by_stage[s].sort(key=lambda m: int(m.machine_idx))
    agvs = []
    for row in d.get('agvs', []):
        aid, jid, ci, src, dst, phases_left, blocked = row
        jid = int(jid); ci = int(ci); src = str(src) or None; dst = str(dst) or None; phases_left = int(phases_left)
        ph = params.ph_tr[(src, dst)] if jid >= 0 and src is not None and dst is not None else None
        agvs.append(AGVState(agv_idx=int(aid), job_id=None if jid < 0 else jid, class_idx=None if ci < 0 else ci, src_stage=src, dst_stage=dst, ph=ph, phases_left=phases_left, blocked_unload=bool(blocked)))
    agvs.sort(key=lambda a: int(a.agv_idx))
    n_done = np.asarray(d.get('n_done', [0] * params.C), dtype=int).reshape(-1)
    if n_done.size < params.C:
        n_done = np.pad(n_done, (0, params.C - n_done.size))
    return float(d.get('t', 0.0)), jobs, stage_queues, stage_outputs, machines_by_stage, agvs, n_done[:params.C]


def _embed_extra_resources(params: DBNParams, machines_by_stage, agvs):
    max_mid = max([m.machine_idx for ms in machines_by_stage.values() for m in ms] + [-1])
    for s in params.stages:
        cur = len(machines_by_stage.get(s, []))
        target = int(params.stage_cap[s])
        if cur < target:
            for _ in range(target - cur):
                max_mid += 1
                machines_by_stage.setdefault(s, []).append(MachineState(stage=s, machine_idx=max_mid))
        machines_by_stage[s].sort(key=lambda m: int(m.machine_idx))
    cur_a = len(agvs)
    if cur_a < int(params.agv_cap):
        for aid in range(cur_a, int(params.agv_cap)):
            agvs.append(AGVState(agv_idx=aid))
    agvs.sort(key=lambda a: int(a.agv_idx))


def _try_unblock_or_start(now: float, params: DBNParams, stage_queues, stage_outputs, machines_by_stage, agvs, jobs) -> None:
    stage_idx = {s: i for i, s in enumerate(params.stages)}
    changed = True
    while changed:
        changed = False
        for s in params.stages:
            out_cap = int(params.buf_out_cap[s])
            for m in machines_by_stage[s]:
                if m.blocked_complete and len(stage_outputs[s]) < out_cap:
                    stage_outputs[s].append((m.job_id, now))
                    m.job_id = None; m.class_idx = None; m.ph = None; m.phases_left = 0; m.blocked_complete = False
                    changed = True
        for a in agvs:
            if not a.blocked_unload:
                continue
            dst = a.dst_stage
            if dst is None or a.job_id is None:
                continue
            if len(stage_queues[dst]) < int(params.buf_in_cap[dst]):
                jobs[a.job_id].stage_pos += 1
                stage_queues[dst].append(a.job_id)
                a.job_id = None; a.class_idx = None; a.src_stage = None; a.dst_stage = None; a.ph = None; a.phases_left = 0; a.blocked_unload = False
                changed = True
        for s in params.stages:
            for m in machines_by_stage[s]:
                if m.busy or not stage_queues[s]:
                    continue
                jid = _select_machine_job_id(stage_queues[s], jobs, s, params)
                jb = jobs[jid]
                ph = params.ph_proc[(s, jb.base_type)]
                m.job_id = jid; m.class_idx = jb.class_idx; m.ph = ph; m.phases_left = int(ph.phases); m.blocked_complete = False
                changed = True
        idle = [a for a in agvs if not a.busy]
        while idle:
            candidates = _find_transport_candidates(stage_outputs, stage_queues, agvs, jobs, params, stage_idx)
            if not candidates:
                break
            selected = _select_transport_candidate(candidates, params)
            src = selected[3]
            jid = selected[4]
            output_pos = int(selected[5]) if len(selected) > 5 else None
            agv = idle.pop(0)
            _remove_stage_output_job(stage_outputs, src, jid, output_pos)
            jb = jobs[jid]
            dst = jb.next_stage
            ph = params.ph_tr[(src, dst)]
            agv.job_id = jid; agv.class_idx = jb.class_idx; agv.src_stage = src; agv.dst_stage = dst; agv.ph = ph; agv.phases_left = int(ph.phases); agv.blocked_unload = False
            changed = True


def _classify_event(params: DBNParams, event_type: str, entity_idx: int, machine_map, agvs, stage_outputs, stage_queues, jobs):
    if event_type == 'machine_phase':
        m = machine_map[entity_idx]
        if not (m.busy and m.ph is not None and m.phases_left >= 1 and not m.blocked_complete):
            return None, 0
        s = m.stage
        if m.phases_left > 1:
            return f'proc_phase_internal@{s}', DOOB_EVENT_KIND['machine_phase_internal']
        jb = jobs[m.job_id] if m.job_id is not None else None
        if jb is not None and jb.has_next_stage:
            if len(stage_outputs[s]) < int(params.buf_out_cap[s]):
                return f'proc_complete_to_output@{s}', DOOB_EVENT_KIND['machine_complete_to_output']
            return f'proc_complete_blocked@{s}', DOOB_EVENT_KIND['machine_complete_blocked']
        return f'proc_complete_final@{s}', DOOB_EVENT_KIND['machine_complete_final']
    if event_type == 'agv_phase':
        a = agvs[entity_idx]
        if not (a.busy and a.ph is not None and a.phases_left >= 1 and not a.blocked_unload):
            return None, 0
        src, dst = a.src_stage, a.dst_stage
        if src is None or dst is None:
            return None, 0
        if a.phases_left > 1:
            return f'tr_phase_internal@{src}->{dst}', DOOB_EVENT_KIND['agv_phase_internal']
        if len(stage_queues[dst]) < int(params.buf_in_cap[dst]):
            return f'tr_arrive_enqueue@{src}->{dst}', DOOB_EVENT_KIND['agv_arrive_enqueue']
        return f'tr_arrive_blocked@{src}->{dst}', DOOB_EVENT_KIND['agv_arrive_blocked']
    return None, 0


def _feature_vector(params: DBNParams, now: float, jobs, stage_queues, stage_outputs, machines_by_stage, agvs, n_done, raw_feature_names, target_feature_names, structural_summary, fg_cfg, interaction_cfg, tau_min=0.0):
    n_need = np.array([sc.count for sc in params.subclasses], dtype=int)
    snap = _current_state_snapshot(stage_queues=stage_queues, stage_outputs=stage_outputs, machines_by_stage=machines_by_stage, agvs=agvs, jobs=jobs, n_need=n_need, n_done=n_done, now=now, tau_min=tau_min, feat_acc=None, near_due_window_min=float(fg_cfg.get('near_due_window_min', 20.0)), params=params)
    raw_names = list(raw_feature_names)
    raw = np.asarray([[float(snap.get(f, 0.0)) for f in raw_names]], dtype=np.float32)
    base = raw
    names = raw_names
    if any(str(n).startswith('fg_') for n in target_feature_names):
        base, names = augment_feature_matrix_with_failure_geometry(base, names, structural_summary, fg_cfg)
    if any(str(n).startswith('int:') for n in target_feature_names):
        base, names, _ = add_graph_interaction_features(base, names, stages=list(params.stages), transport_segments=list(params.transport_segments), cfg=interaction_cfg)
    idx = {str(n): i for i, n in enumerate(names)}
    out = np.zeros((len(target_feature_names),), dtype=np.float32)
    for j, name in enumerate(target_feature_names):
        k = idx.get(str(name))
        if k is not None:
            out[j] = float(base[0, k])
    return out


def _enumerate_successors(params: DBNParams, now: float, jobs, stage_queues, stage_outputs, machines_by_stage, agvs, n_done, raw_feature_names, target_feature_names, structural_summary, fg_cfg, interaction_cfg):
    machine_map = [m for s in params.stages for m in machines_by_stage[s]]
    group_names = build_doob_group_names(list(params.stages), list(params.transport_segments))
    group_index = {g: i for i, g in enumerate(group_names)}
    current = _feature_vector(params, now, jobs, stage_queues, stage_outputs, machines_by_stage, agvs, n_done, raw_feature_names, target_feature_names, structural_summary, fg_cfg, interaction_cfg)
    events = []

    def force(event_type: str, entity_idx: int):
        jobs0 = deepcopy(jobs)
        sq0 = {s: deque(list(stage_queues[s])) for s in params.stages}
        so0 = {s: deque(list(stage_outputs[s])) for s in params.stages}
        mb0 = {s: deepcopy(machines_by_stage[s]) for s in params.stages}
        mm0 = [m for s in params.stages for m in mb0[s]]
        ag0 = deepcopy(agvs)
        nd0 = np.asarray(n_done, dtype=int).copy()
        if event_type == 'machine_phase':
            m = mm0[entity_idx]
            if m.phases_left > 1:
                m.phases_left -= 1
            else:
                jid = m.job_id; jb = jobs0[jid] if jid is not None else None; s = m.stage
                if jb is not None and jb.has_next_stage:
                    if len(so0[s]) < int(params.buf_out_cap[s]):
                        so0[s].append((jid, now)); m.job_id = None; m.class_idx = None; m.ph = None; m.phases_left = 0; m.blocked_complete = False
                    else:
                        m.blocked_complete = True; m.phases_left = 0
                elif jb is not None:
                    jb.completed = True; nd0[jb.class_idx] += 1; m.job_id = None; m.class_idx = None; m.ph = None; m.phases_left = 0; m.blocked_complete = False
                _try_unblock_or_start(now, params, sq0, so0, mb0, ag0, jobs0)
        elif event_type == 'agv_phase':
            a = ag0[entity_idx]
            if a.phases_left > 1:
                a.phases_left -= 1
            else:
                dst = a.dst_stage; jid = a.job_id
                if dst is not None and jid is not None and len(sq0[dst]) < int(params.buf_in_cap[dst]):
                    jobs0[jid].stage_pos += 1; sq0[dst].append(jid); a.job_id = None; a.class_idx = None; a.src_stage = None; a.dst_stage = None; a.ph = None; a.phases_left = 0; a.blocked_unload = False
                else:
                    a.blocked_unload = True; a.phases_left = 0
                _try_unblock_or_start(now, params, sq0, so0, mb0, ag0, jobs0)
        return _feature_vector(params, now, jobs0, sq0, so0, mb0, ag0, nd0, raw_feature_names, target_feature_names, structural_summary, fg_cfg, interaction_cfg)

    for m in machine_map:
        if m.busy and m.ph is not None and m.phases_left >= 1 and not m.blocked_complete:
            g, kind = _classify_event(params, 'machine_phase', int(m.machine_idx), machine_map, agvs, stage_outputs, stage_queues, jobs)
            if g is not None and g in group_index:
                events.append((group_index[g], kind, float(m.ph.rate), force('machine_phase', int(m.machine_idx))))
    for a in agvs:
        if a.busy and a.ph is not None and a.phases_left >= 1 and not a.blocked_unload:
            g, kind = _classify_event(params, 'agv_phase', int(a.agv_idx), machine_map, agvs, stage_outputs, stage_queues, jobs)
            if g is not None and g in group_index:
                events.append((group_index[g], kind, float(a.ph.rate), force('agv_phase', int(a.agv_idx))))
    return current, events, group_names



class _DoobPotentialEvaluator:
    def __init__(self, doob_report: dict[str, Any], structural_summary: dict[str, Any], cfg: dict[str, Any]):
        self.feature_names = [str(x) for x in doob_report.get('feature_names', [])]
        self.mu = np.asarray(doob_report.get('feature_mean', []), dtype=np.float32).reshape(-1)
        self.sd = np.asarray(doob_report.get('feature_std', []), dtype=np.float32).reshape(-1)
        self.sd = np.where(self.sd < 1e-6, 1.0, self.sd).astype(np.float32)
        if self.mu.size != len(self.feature_names) or self.sd.size != len(self.feature_names):
            raise ValueError('Doob feature normalization is missing or dimension-mismatched')
        self.kind = str(doob_report.get('potential_model', doob_report.get('diagnostics', {}).get('potential_model', 'linear'))).lower()
        self.theta = None
        self.model = None
        self.device = None
        self.horizon_norm = float(dict(doob_report.get('optimization_info', {}) or {}).get(
            'horizon_norm',
            cfg.get('doob_h_learning', {}).get('horizon_norm', cfg.get('time', {}).get('horizon_min', 1.0)),
        ))
        is_h_model = (
            self.kind in {'doob_h_mlp', 'h_mlp', 'mlp_h', 'calibrated_h', 'doob_h_gnn', 'h_gnn', 'gnn_h', 'graph_h', 'graph_doob_h'}
            or 'h_mlp' in self.kind
            or 'h_gnn' in self.kind
            or self.kind.startswith('doob_h_')
        )
        if is_h_model:
            ckpt = str(dict(doob_report.get('optimization_info', {})).get('checkpoint_path', '') or dict(doob_report.get('diagnostics', {}) or {}).get('model_checkpoint_path', '') or '')
            if not ckpt:
                raise ValueError('Doob h-learning exact action scoring requires optimization_info.checkpoint_path')
            if load_doob_h_checkpoint is None or torch is None:
                raise RuntimeError('PyTorch/Doob-h loader is unavailable')
            hcfg = dict(cfg.get('doob_h_learning', {}) or {})
            device = str(hcfg.get('action_device', hcfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')))
            self.model, ckpt_obj, self.device = load_doob_h_checkpoint(ckpt, device=device, structural_summary=structural_summary)
            self.horizon_norm = float(ckpt_obj.get('horizon_norm', self.horizon_norm))
            self.kind = 'doob_h'
        elif self.kind == 'gnn_message_passing' or 'gnn' in self.kind:
            ckpt = str(dict(doob_report.get('optimization_info', {})).get('checkpoint_path', '') or '')
            if not ckpt:
                raise ValueError('GNN exact action scoring requires doob_report.optimization_info.checkpoint_path')
            if load_gnn_potential_from_checkpoint is None or torch is None:
                raise RuntimeError('PyTorch/GNN loader is unavailable')
            gcfg = dict(cfg.get('doob_variational', {}).get('gnn', {}))
            device = str(gcfg.get('action_device', gcfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')))
            self.model = load_gnn_potential_from_checkpoint(ckpt, self.feature_names, structural_summary, device=device)
            self.device = next(self.model.parameters()).device
            self.kind = 'gnn'
        else:
            th = np.asarray(doob_report.get('theta_linear', []), dtype=np.float32).reshape(-1)
            if th.size != len(self.feature_names):
                raise ValueError('Linear exact action scoring requires theta_linear with matching dimension')
            self.theta = th
            self.kind = 'linear'

    def values(self, arr: np.ndarray, t: float | np.ndarray | None = None) -> np.ndarray:
        X = np.asarray(arr, dtype=np.float32).reshape(-1, len(self.feature_names))
        Z = ((X - self.mu) / self.sd).astype(np.float32)
        if self.kind == 'linear':
            return Z @ self.theta
        if self.kind == 'doob_h':
            if t is None:
                tt_np = np.zeros((Z.shape[0],), dtype=np.float32)
            else:
                t_arr = np.asarray(t, dtype=np.float32).reshape(-1)
                if t_arr.size == 1:
                    tt_np = np.full((Z.shape[0],), float(t_arr[0]) / max(self.horizon_norm, 1e-9), dtype=np.float32)
                elif t_arr.size == Z.shape[0]:
                    tt_np = t_arr.astype(np.float32) / max(self.horizon_norm, 1e-9)
                else:
                    tt_np = np.resize(t_arr.astype(np.float32), Z.shape[0]) / max(self.horizon_norm, 1e-9)
                tt_np = np.clip(tt_np, 0.0, 1.0).astype(np.float32)
            with torch.no_grad():
                xx = torch.as_tensor(Z, dtype=torch.float32, device=self.device)
                tt = torch.as_tensor(tt_np, dtype=torch.float32, device=self.device)
                h = self.model(xx, tt).detach().cpu().numpy().astype(np.float32)
            return (-np.log(np.clip(h, 1e-7, 1.0))).astype(np.float32)
        with torch.no_grad():
            tt = torch.as_tensor(Z, dtype=torch.float32, device=self.device)
            return self.model(tt).detach().cpu().numpy().astype(np.float32)


def _gamma(current, events, potential: _DoobPotentialEvaluator, exp_clip, now: float | None = None):
    if not events:
        return 0.0, []
    cur = np.asarray(current, dtype=np.float32).reshape(1, -1)
    succ = np.vstack([np.asarray(ev[3], dtype=np.float32).reshape(1, -1) for ev in events]).astype(np.float32)
    X = np.repeat(cur, succ.shape[0], axis=0)
    t_arg = None if now is None else np.full((2 * succ.shape[0],), float(now), dtype=np.float32)
    vals = potential.values(np.vstack([X, succ]), t=t_arg)
    vcur = vals[:succ.shape[0]]
    vsuc = vals[succ.shape[0]:]
    delta_all = vcur - vsuc
    rows = []
    total = 0.0
    for (gid, kind, rate, _), delta in zip(events, delta_all):
        de = float(np.clip(float(delta), -exp_clip, exp_clip))
        contrib = float(rate) * float(np.exp(de) - 1.0)
        total += contrib
        rows.append({'group_id': int(gid), 'event_kind': int(kind), 'rate': float(rate), 'theta': float(delta), 'gamma': contrib})
    return float(total), rows


def _decode_compact_state_from_tape(tape: dict[str, Any], row_index: int, params: DBNParams):
    offs = np.asarray(tape.get('doob_state_offsets', []), dtype=np.int64).reshape(-1)
    mask = np.asarray(tape.get('doob_state_recorded_mask', []), dtype=np.uint8).reshape(-1)
    if offs.size <= row_index + 1 or mask.size <= row_index or int(mask[row_index]) == 0:
        raise ValueError('compact action-state is not available for this slice')
    lo, hi = int(offs[row_index]), int(offs[row_index + 1])
    times = np.asarray(tape.get('doob_slice_t', np.zeros(row_index + 1)), dtype=np.float32).reshape(-1)
    now = float(times[row_index]) if row_index < times.size else 0.0
    fields = {}
    for name, dtype in [
        ('job_id', np.int32), ('class_idx', np.int16), ('stage_pos', np.int16), ('loc_kind', np.int8),
        ('stage_idx', np.int16), ('aux_idx', np.int16), ('slot_idx', np.int16), ('phase_left', np.int16),
        ('flag', np.int8), ('ready_time', np.float32)]:
        fields[name] = np.asarray(tape.get('doob_state_' + name, []), dtype=dtype).reshape(-1)[lo:hi]
    n_done_all = np.asarray(tape.get('doob_state_n_done', np.zeros((0, params.C))), dtype=np.uint16)
    n_done = np.asarray(n_done_all[row_index], dtype=int).reshape(-1) if row_index < n_done_all.shape[0] else np.zeros(params.C, dtype=int)
    if n_done.size < params.C:
        n_done = np.pad(n_done, (0, params.C - n_done.size))
    n_done = n_done[:params.C]
    stage_by_idx = list(params.stages)
    # Create JobToken objects only for active jobs; preserve original job IDs so queue tie-breaking remains deterministic.
    max_jid = int(np.max(fields['job_id'])) if fields['job_id'].size else -1
    jobs = [None] * (max_jid + 1)
    for jid, ci, pos, loc, flag, ready in zip(fields['job_id'], fields['class_idx'], fields['stage_pos'], fields['loc_kind'], fields['flag'], fields['ready_time']):
        jid = int(jid); ci = int(ci); pos = int(pos)
        if jid < 0 or ci < 0 or ci >= params.C:
            continue
        sc = params.subclasses[ci]
        release_time = float(ready) if int(loc) == 0 else 0.0
        jobs[jid] = JobToken(jid, ci, sc.base_type, tuple(params.routes[sc.base_type]), release_time, float(sc.due_min), pos, False, bool(int(flag)) if int(loc) == 0 else True)
    for i, jb in enumerate(jobs):
        if jb is None:
            sc = params.subclasses[0]
            jobs[i] = JobToken(i, 0, sc.base_type, tuple(params.routes[sc.base_type]), 0.0, float(sc.due_min), 0, True)
    stage_queues = {s: deque() for s in params.stages}
    stage_outputs = {s: deque() for s in params.stages}
    machines_by_stage = {
        s: [MachineState(stage=s, machine_idx=sum(params.stage_cap[t] for t in params.stages[:si]) + mi)
            for mi in range(params.stage_cap[s])]
        for si, s in enumerate(params.stages)
    }
    machine_by_idx = {int(m.machine_idx): m for ms in machines_by_stage.values() for m in ms}
    agvs = [AGVState(agv_idx=i) for i in range(params.agv_cap)]
    rows = list(range(fields['job_id'].size))
    # Sort queues and outputs by stage then slot to preserve FCFS order.
    for r in sorted(rows, key=lambda k: (int(fields['loc_kind'][k]), int(fields['stage_idx'][k]), int(fields['slot_idx'][k]))):
        jid = int(fields['job_id'][r]); ci = int(fields['class_idx'][r]); loc = int(fields['loc_kind'][r])
        st_i = int(fields['stage_idx'][r]); aux_i = int(fields['aux_idx'][r]); slot = int(fields['slot_idx'][r])
        phase = int(fields['phase_left'][r]); flag = bool(int(fields['flag'][r])); ready = float(fields['ready_time'][r])
        if jid < 0 or jid >= len(jobs):
            continue
        if loc == 0:
            if ready > 0.0:
                jobs[jid].release_time = ready
            continue
        if loc == 1:
            s = stage_by_idx[st_i]
            stage_queues[s].append(jid)
        elif loc == 2:
            s = stage_by_idx[st_i]
            stage_outputs[s].append((jid, ready))
        elif loc == 3:
            s = stage_by_idx[st_i]
            m = machine_by_idx.get(slot)
            if m is None:
                m = MachineState(stage=s, machine_idx=slot)
                machines_by_stage.setdefault(s, []).append(m)
                machine_by_idx[slot] = m
            jb = jobs[jid]
            m.job_id = jid; m.class_idx = ci; m.ph = params.ph_proc[(s, jb.base_type)]; m.phases_left = phase; m.blocked_complete = flag
        elif loc == 4:
            if slot >= len(agvs):
                for aid in range(len(agvs), slot + 1):
                    agvs.append(AGVState(agv_idx=aid))
            a = agvs[slot]
            src = stage_by_idx[st_i] if 0 <= st_i < len(stage_by_idx) else None
            dst = stage_by_idx[aux_i] if 0 <= aux_i < len(stage_by_idx) else None
            a.job_id = jid; a.class_idx = ci; a.src_stage = src; a.dst_stage = dst; a.ph = params.ph_tr[(src, dst)] if src is not None and dst is not None else None; a.phases_left = phase; a.blocked_unload = flag
    for s in params.stages:
        machines_by_stage[s].sort(key=lambda m: int(m.machine_idx))
    agvs.sort(key=lambda a: int(a.agv_idx))
    return now, jobs, stage_queues, stage_outputs, machines_by_stage, agvs, n_done


def _feature_name_lists(doob_report: dict[str, Any], cfg: dict[str, Any]):
    target_names = [str(x) for x in doob_report.get('feature_names', [])]
    raw_names = [str(x) for x in doob_report.get('diagnostics', {}).get('raw_feature_names', [])]
    if not raw_names:
        raw_names = [str(x) for x in cfg.get('pathspace_variational', {}).get('feature_names', [])]
    if not raw_names:
        raw_names = split_non_interaction_feature_names([x for x in target_names if not str(x).startswith('fg_')])
    return raw_names, target_names


def _exact_feature_context(doob_report: dict[str, Any], structural_summary: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    fg_cfg = dict(cfg.get('failure_geometry', {}))
    fg_cfg.setdefault('enable', True)
    fg_cfg.setdefault('augment_regime_features', True)
    fg_cfg.setdefault(
        'near_due_window_min',
        float(cfg.get('pathspace_variational', {}).get('near_due_window_min', 20.0)),
    )
    interaction_cfg = dict(cfg.get('doob_variational', {}).get('interaction_features', {}))
    interaction_cfg.setdefault(
        'augment_graph_interactions',
        bool(cfg.get('doob_variational', {}).get(
            'augment_graph_interaction_features',
            cfg.get('doob_variational', {}).get('augment_interaction_features', False),
        )),
    )
    raw_names, target_names = _feature_name_lists(doob_report, cfg)
    return {
        'fg_cfg': fg_cfg,
        'interaction_cfg': interaction_cfg,
        'raw_names': raw_names,
        'target_names': target_names,
        'structural_summary': structural_summary,
        'exp_clip': float(cfg.get('doob_screening', {}).get(
            'action_exp_clip',
            cfg.get('doob_variational', {}).get('numerical_exp_clip', 12.0),
        )),
    }


def _baseline_from_decoded_state(
    now,
    jobs,
    sq,
    so,
    mb,
    ag,
    nd,
    params: DBNParams,
    feature_ctx: dict[str, Any],
    potential: _DoobPotentialEvaluator,
) -> dict[str, Any]:
    _embed_extra_resources(params, mb, ag)
    cur0, ev0, group_names = _enumerate_successors(
        params,
        now,
        jobs,
        sq,
        so,
        mb,
        ag,
        nd,
        feature_ctx['raw_names'],
        feature_ctx['target_names'],
        feature_ctx['structural_summary'],
        feature_ctx['fg_cfg'],
        feature_ctx['interaction_cfg'],
    )
    g0, rows0 = _gamma(cur0, ev0, potential, feature_ctx['exp_clip'], now=now)
    baseline_trace = {
        'feature_names': list(feature_ctx['target_names']),
        'current_feature': np.asarray(cur0, dtype=np.float32),
        'event_group_id': np.asarray([int(ev[0]) for ev in ev0], dtype=np.int16),
        'event_kind': np.asarray([int(ev[1]) for ev in ev0], dtype=np.int16),
        'event_rate': np.asarray([float(ev[2]) for ev in ev0], dtype=np.float32),
        'successor_features': np.vstack([np.asarray(ev[3], dtype=np.float32).reshape(1, -1) for ev in ev0]).astype(np.float32) if ev0 else np.zeros((0, len(feature_ctx['target_names'])), dtype=np.float32),
    }
    return {
        'now': float(now),
        'jobs': jobs,
        'sq': sq,
        'so': so,
        'mb': mb,
        'ag': ag,
        'nd': np.asarray(nd, dtype=int).copy(),
        'current_feature': np.asarray(cur0, dtype=np.float32),
        'baseline_events_raw': ev0,
        'baseline_gamma': float(g0),
        'baseline_events': rows0,
        'baseline_trace': baseline_trace,
        'group_names': group_names,
    }


def _decode_ref_context(
    ref: dict[str, Any],
    params: DBNParams,
    feature_ctx: dict[str, Any],
    potential: _DoobPotentialEvaluator,
) -> dict[str, Any]:
    tape = ref['tape']
    r = int(ref['row_index'])
    if bool(ref['has_compact']):
        now, jobs, sq, so, mb, ag, nd = _decode_compact_state_from_tape(tape, r, params)
    else:
        now, jobs, sq, so, mb, ag, nd = _decode_state_payload(str(ref.get('payload', '')), params)
    ctx = _baseline_from_decoded_state(now, jobs, sq, so, mb, ag, nd, params, feature_ctx, potential)
    ctx.update({
        'tape': tape,
        'row_index': r,
        'has_compact': bool(ref.get('has_compact', False)),
        'dt_weighted': float(ref.get('dt_weighted', 0.0)),
        'path_weight': float(ref.get('path_weight', 0.0)),
    })
    return ctx


def _prepare_exact_ref_contexts(
    refs: list[dict[str, Any]],
    params: DBNParams,
    feature_ctx: dict[str, Any],
    potential: _DoobPotentialEvaluator,
) -> tuple[list[dict[str, Any]], int]:
    contexts: list[dict[str, Any]] = []
    errors = 0
    for ref in refs:
        try:
            contexts.append(_decode_ref_context(ref, params, feature_ctx, potential))
        except Exception:
            errors += 1
    return contexts, errors


def _evaluate_candidate_from_context(
    ctx: dict[str, Any],
    params: DBNParams,
    apply: dict[str, Any],
    feature_ctx: dict[str, Any],
    potential: _DoobPotentialEvaluator,
    params_a: DBNParams | None = None,
) -> dict[str, Any]:
    if not apply:
        return {
            'baseline_gamma': float(ctx['baseline_gamma']),
            'candidate_gamma': float(ctx['baseline_gamma']),
            'delta_gamma': 0.0,
            'closure_value_delta': 0.0,
            'closure_value_jump_legacy': 0.0,
            'closure_feature_l2': 0.0,
            'local_response_unweighted': 0.0,
            'baseline_events': ctx['baseline_events'],
            'candidate_events': ctx['baseline_events'],
            'group_names': ctx['group_names'],
            '_baseline_trace': ctx['baseline_trace'],
        }
    params_a = params_a or apply_resource_action_to_params(params, apply)
    now = float(ctx['now'])
    jobs1 = deepcopy(ctx['jobs'])
    sq1 = {s: deque(list(ctx['sq'][s])) for s in params.stages}
    so1 = {s: deque(list(ctx['so'][s])) for s in params.stages}
    mb1 = {s: deepcopy(ctx['mb'][s]) for s in params.stages}
    ag1 = deepcopy(ctx['ag'])
    nd1 = np.asarray(ctx['nd'], dtype=int).copy()
    _embed_extra_resources(params_a, mb1, ag1)
    _try_unblock_or_start(now, params_a, sq1, so1, mb1, ag1, jobs1)
    cura, eva, _ = _enumerate_successors(
        params_a,
        now,
        jobs1,
        sq1,
        so1,
        mb1,
        ag1,
        nd1,
        feature_ctx['raw_names'],
        feature_ctx['target_names'],
        feature_ctx['structural_summary'],
        feature_ctx['fg_cfg'],
        feature_ctx['interaction_cfg'],
    )
    ga, rowsa = _gamma(cura, eva, potential, feature_ctx['exp_clip'], now=now)
    try:
        vals = potential.values(np.vstack([
            np.asarray(ctx['current_feature'], dtype=np.float32).reshape(1, -1),
            np.asarray(cura, dtype=np.float32).reshape(1, -1),
        ]), t=np.asarray([now, now], dtype=np.float32))
        components = doob_local_response_components(
            float(vals[0]),
            float(vals[1]),
            float(ctx['baseline_gamma']),
            float(ga),
        )
    except Exception:
        components = doob_local_response_components(
            0.0,
            0.0,
            float(ctx['baseline_gamma']),
            float(ga),
        )
    closure_feature_l2 = float(
        np.linalg.norm(np.asarray(cura, dtype=np.float32) - np.asarray(ctx['current_feature'], dtype=np.float32))
        / max(1.0, np.sqrt(len(ctx['current_feature'])))
    )
    return {
        'baseline_gamma': float(ctx['baseline_gamma']),
        'candidate_gamma': float(ga),
        'delta_gamma': float(components['doob_generator_delta']),
        'closure_value_delta': float(components['doob_closure_value_delta']),
        'closure_value_jump_legacy': float(components['doob_closure_value_jump_legacy']),
        'closure_feature_l2': float(closure_feature_l2),
        'local_response_unweighted': float(components['doob_local_response']),
        'baseline_events': ctx['baseline_events'],
        'candidate_events': rowsa,
        'group_names': ctx['group_names'],
        '_baseline_trace': ctx['baseline_trace'],
    }


def _evaluate_decoded_state(now, jobs, sq, so, mb, ag, nd, params: DBNParams, apply: dict[str, Any], potential: _DoobPotentialEvaluator, doob_report: dict[str, Any], structural_summary: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    feature_ctx = _exact_feature_context(doob_report, structural_summary, cfg)
    ctx = _baseline_from_decoded_state(now, jobs, sq, so, mb, ag, nd, params, feature_ctx, potential)
    return _evaluate_candidate_from_context(ctx, params, apply, feature_ctx, potential)


def evaluate_exact_action_response_for_payload(payload: str, params: DBNParams, apply: dict[str, Any], doob_report: dict[str, Any], structural_summary: dict[str, Any], cfg: dict[str, Any], potential: _DoobPotentialEvaluator | None = None) -> dict[str, Any]:
    potential = potential or _DoobPotentialEvaluator(doob_report, structural_summary, cfg)
    now, jobs, sq, so, mb, ag, nd = _decode_state_payload(payload, params)
    return _evaluate_decoded_state(now, jobs, sq, so, mb, ag, nd, params, apply, potential, doob_report, structural_summary, cfg)


def evaluate_exact_action_response_for_compact(tape: dict[str, Any], row_index: int, params: DBNParams, apply: dict[str, Any], doob_report: dict[str, Any], structural_summary: dict[str, Any], cfg: dict[str, Any], potential: _DoobPotentialEvaluator) -> dict[str, Any]:
    now, jobs, sq, so, mb, ag, nd = _decode_compact_state_from_tape(tape, row_index, params)
    return _evaluate_decoded_state(now, jobs, sq, so, mb, ag, nd, params, apply, potential, doob_report, structural_summary, cfg)




def _percentile(xs, q, default=0.0):
    arr = np.asarray(xs, dtype=float)
    if arr.size == 0:
        return float(default)
    return float(np.quantile(arr, q))


def _compact_reconstruction_diagnostic(tape: dict[str, Any], row_index: int, res: dict[str, Any], potential: _DoobPotentialEvaluator, cfg: dict[str, Any]) -> dict[str, float | int | bool]:
    """Compare compact-state reconstruction against the recorded Doob tape row.

    This is the key integrity check for exact action scoring.  The compact
    state must reproduce the baseline generator that was stored during
    simulation; otherwise rho+a finite differences are not trustworthy.
    """
    tr = res.get('_baseline_trace') or {}
    if not tr:
        return {'available': False, 'unavailable_reason': 'missing_baseline_trace'}
    stored_feat = np.asarray(tape.get('slice_features', []))
    feat = np.asarray(stored_feat, dtype=np.float32)
    if feat.ndim != 2 or row_index >= feat.shape[0]:
        return {'available': False, 'unavailable_reason': 'missing_recorded_features'}
    rec_cur = feat[row_index].astype(np.float32, copy=False)
    rec_groups = np.asarray(tape.get('doob_enabled_group_id', []), dtype=np.int16).reshape(-1)
    rec_kinds = np.asarray(tape.get('doob_enabled_event_kind', []), dtype=np.int16).reshape(-1)
    rec_rates = np.asarray(tape.get('doob_enabled_rate', []), dtype=np.float32).reshape(-1)
    stored_succ = np.asarray(tape.get('doob_enabled_successor_features', np.zeros((0, rec_cur.size))))
    rec_succ = np.asarray(stored_succ, dtype=np.float32)
    off = np.asarray(tape.get('doob_enabled_offsets', []), dtype=np.int64).reshape(-1)
    if off.size <= row_index + 1:
        return {'available': False, 'unavailable_reason': 'missing_recorded_event_offsets'}
    lo, hi = int(off[row_index]), int(off[row_index + 1])
    rg = rec_groups[lo:hi]
    rk = rec_kinds[lo:hi]
    rr = rec_rates[lo:hi]
    rs = rec_succ[lo:hi]
    cg = np.asarray(tr.get('event_group_id', []), dtype=np.int16).reshape(-1)
    ck = np.asarray(tr.get('event_kind', []), dtype=np.int16).reshape(-1)
    cr = np.asarray(tr.get('event_rate', []), dtype=np.float32).reshape(-1)
    cs = np.asarray(tr.get('successor_features', np.zeros((0, rec_cur.size))), dtype=np.float32)
    cc = np.asarray(tr.get('current_feature', np.zeros(rec_cur.size)), dtype=np.float32).reshape(-1)
    nrec = int(rg.size); ncmp = int(cg.size)
    event_count_match = bool(nrec == ncmp)
    group_seq_match = bool(event_count_match and np.array_equal(rg, cg) and np.array_equal(rk, ck))
    def multiset(a,b):
        if a.size != b.size:
            return False
        return sorted([tuple(map(int,x)) for x in a.tolist()]) == sorted([tuple(map(int,x)) for x in b.tolist()])
    group_multiset_match = bool(event_count_match and multiset(np.column_stack([rg, rk]), np.column_stack([cg, ck])))
    recorded_names = [str(name) for name in list(tape.get('feature_names', []))]
    reconstructed_names = [str(name) for name in list(tr.get('feature_names', []))]
    if recorded_names and reconstructed_names:
        reconstructed_index = {name: index for index, name in enumerate(reconstructed_names)}
        if any(name not in reconstructed_index for name in recorded_names):
            return {'available': False, 'unavailable_reason': 'recorded_feature_name_missing_from_reconstruction'}
        aligned_columns = [reconstructed_index[name] for name in recorded_names]
        cc_compare = cc[aligned_columns]
        cs_compare = cs[:, aligned_columns] if cs.ndim == 2 else cs
    elif cc.size == rec_cur.size:
        cc_compare = cc
        cs_compare = cs
    else:
        return {'available': False, 'unavailable_reason': 'feature_dimension_mismatch_without_names'}
    if cc_compare.size != rec_cur.size:
        return {'available': False, 'unavailable_reason': 'aligned_current_feature_dimension_mismatch'}
    feature_storage_dtype = stored_feat.dtype if np.issubdtype(stored_feat.dtype, np.floating) else np.float32
    cc_stored_precision = cc_compare.astype(feature_storage_dtype).astype(np.float32)
    cur_rounding_diff = cc_compare.astype(np.float32) - cc_stored_precision
    cur_diff = cc_stored_precision - rec_cur
    rate_sum_rel = abs(float(np.sum(cr)) - float(np.sum(rr))) / max(1e-12, abs(float(np.sum(rr))))
    succ_l2 = np.nan
    succ_max = np.nan
    succ_rounding_l2 = np.nan
    succ_rounding_max = np.nan
    successor_diff = np.zeros((0, rec_cur.size), dtype=np.float32)
    if group_seq_match and rs.shape == cs_compare.shape and rs.size:
        successor_storage_dtype = stored_succ.dtype if np.issubdtype(stored_succ.dtype, np.floating) else np.float32
        cs_stored_precision = cs_compare.astype(successor_storage_dtype).astype(np.float32)
        successor_rounding_diff = cs_compare.astype(np.float32) - cs_stored_precision
        successor_diff = cs_stored_precision - rs.astype(np.float32)
        succ_l2 = float(np.linalg.norm(successor_diff) / max(1.0, np.sqrt(successor_diff.size)))
        succ_max = float(np.max(np.abs(successor_diff)))
        succ_rounding_l2 = float(np.linalg.norm(successor_rounding_diff) / max(1.0, np.sqrt(successor_rounding_diff.size)))
        succ_rounding_max = float(np.max(np.abs(successor_rounding_diff)))

    def top_feature_errors(diff: np.ndarray) -> list[dict[str, Any]]:
        values = np.abs(np.asarray(diff, dtype=np.float32))
        if values.ndim == 2:
            values = np.max(values, axis=0) if values.shape[0] else np.zeros(values.shape[1], dtype=np.float32)
        rows = [
            {'feature_name': name, 'max_abs_error': float(values[index])}
            for index, name in enumerate(recorded_names)
            if index < values.size and float(values[index]) > 0.0
        ]
        return sorted(rows, key=lambda row: (-float(row['max_abs_error']), str(row['feature_name'])))[:5]
    # Recompute gamma with recorded event identities/rates and the reconstructed
    # full model features. Raw recorded features are checked separately above.
    exp_clip = float(cfg.get('doob_screening', {}).get('action_exp_clip', cfg.get('doob_variational', {}).get('numerical_exp_clip', 12.0)))
    rec_events = (
        [(int(g), int(k), float(r), cs_i) for g, k, r, cs_i in zip(rg, rk, rr, cs)]
        if group_seq_match and cs.ndim == 2 and cs.shape[0] == rg.size
        else []
    )
    rec_t_arr = np.asarray(tape.get('doob_slice_t', [0.0]), dtype=np.float32).reshape(-1)
    rec_now = float(rec_t_arr[row_index]) if row_index < rec_t_arr.size else None
    rec_gamma, _ = _gamma(cc, rec_events, potential, exp_clip, now=rec_now)
    return {
        'available': True,
        'event_count_match': event_count_match,
        'group_sequence_match': group_seq_match,
        'group_multiset_match': group_multiset_match,
        'recorded_event_count': nrec,
        'reconstructed_event_count': ncmp,
        'current_feature_l2': float(np.linalg.norm(cur_diff) / max(1.0, np.sqrt(cur_diff.size))),
        'current_feature_max_abs': float(np.max(np.abs(cur_diff))) if cur_diff.size else 0.0,
        'current_feature_storage_rounding_l2': float(np.linalg.norm(cur_rounding_diff) / max(1.0, np.sqrt(cur_rounding_diff.size))),
        'current_feature_storage_rounding_max_abs': float(np.max(np.abs(cur_rounding_diff))) if cur_rounding_diff.size else 0.0,
        'top_current_feature_errors': top_feature_errors(cur_diff),
        'successor_feature_l2': succ_l2,
        'successor_feature_max_abs': succ_max,
        'successor_feature_storage_rounding_l2': succ_rounding_l2,
        'successor_feature_storage_rounding_max_abs': succ_rounding_max,
        'top_successor_feature_errors': top_feature_errors(successor_diff),
        'rate_sum_relative_error': float(rate_sum_rel),
        'recorded_baseline_gamma': float(rec_gamma),
        'reconstructed_baseline_gamma': float(res.get('baseline_gamma', 0.0)),
        'baseline_gamma_abs_error': float(abs(float(res.get('baseline_gamma', 0.0)) - rec_gamma)),
    }


def _summarize_reconstruction_diags(diags: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [d for d in diags if d.get('available')]
    unavailable = [d for d in diags if not d.get('available')]
    reason_counts: dict[str, int] = {}
    for row in unavailable:
        reason = str(row.get('unavailable_reason') or 'unspecified')
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    error_examples = list(dict.fromkeys(str(row.get('error')) for row in unavailable if row.get('error')))[:5]
    if not vals:
        return {
            'available': False,
            'checked_slices': 0,
            'unavailable_checks': int(len(unavailable)),
            'unavailable_reason_counts': reason_counts,
            'unavailable_error_examples': error_examples,
        }
    def arr(name):
        return np.asarray([float(d[name]) for d in vals if name in d and np.isfinite(float(d[name]))], dtype=float)
    def aggregate_top(name):
        by_feature: dict[str, float] = {}
        for diag in vals:
            for row in diag.get(name, []):
                feature_name = str(row.get('feature_name', ''))
                if not feature_name:
                    continue
                by_feature[feature_name] = max(
                    by_feature.get(feature_name, 0.0),
                    float(row.get('max_abs_error', 0.0)),
                )
        return [
            {'feature_name': feature_name, 'max_abs_error': float(max_abs_error)}
            for feature_name, max_abs_error in sorted(by_feature.items(), key=lambda item: (-item[1], item[0]))[:10]
        ]
    out = {
        'available': True,
        'checked_slices': int(len(vals)),
        'unavailable_checks': int(len(unavailable)),
        'unavailable_reason_counts': reason_counts,
        'unavailable_error_examples': error_examples,
        'event_count_match_rate': float(np.mean([bool(d.get('event_count_match')) for d in vals])),
        'group_sequence_match_rate': float(np.mean([bool(d.get('group_sequence_match')) for d in vals])),
        'group_multiset_match_rate': float(np.mean([bool(d.get('group_multiset_match')) for d in vals])),
        'top_current_feature_errors': aggregate_top('top_current_feature_errors'),
        'top_successor_feature_errors': aggregate_top('top_successor_feature_errors'),
    }
    for name in [
        'current_feature_l2', 'current_feature_max_abs',
        'current_feature_storage_rounding_l2', 'current_feature_storage_rounding_max_abs',
        'successor_feature_l2', 'successor_feature_max_abs',
        'successor_feature_storage_rounding_l2', 'successor_feature_storage_rounding_max_abs',
        'rate_sum_relative_error', 'baseline_gamma_abs_error',
    ]:
        a = arr(name)
        out[name + '_mean'] = float(np.mean(a)) if a.size else None
        out[name + '_p95'] = float(np.quantile(a, 0.95)) if a.size else None
        out[name + '_max'] = float(np.max(a)) if a.size else None
    return out


def _bootstrap_action_delta(samples: list[float], reps: int = 200, seed: int = 20260513) -> dict[str, Any]:
    x = np.asarray(samples, dtype=float)
    if x.size < 2 or reps <= 0:
        return {'bootstrap_reps': 0, 'delta_std': None, 'delta_p05': None, 'delta_p50': None, 'delta_p95': None, 'prob_delta_negative': None}
    rng = np.random.default_rng(int(seed))
    n = x.size
    sums = np.empty(int(reps), dtype=float)
    for b in range(int(reps)):
        idx = rng.integers(0, n, size=n)
        sums[b] = float(np.sum(x[idx]))
    return {
        'bootstrap_reps': int(reps),
        'delta_std': float(np.std(sums)),
        'delta_p05': float(np.quantile(sums, 0.05)),
        'delta_p50': float(np.quantile(sums, 0.50)),
        'delta_p95': float(np.quantile(sums, 0.95)),
        'prob_delta_negative': float(np.mean(sums < 0.0)),
    }


def _resolve_exact_action_n_jobs(dg: dict[str, Any], action_count: int) -> int:
    raw = int(dg.get('exact_action_n_jobs', dg.get('exact_action_max_workers', 1)))
    if raw < 0:
        raw = os.cpu_count() or 1
    if raw == 0:
        raw = 1
    return max(1, min(int(action_count), int(raw)))


def select_exact_action_slice_refs(
    refs: list[dict[str, Any]],
    *,
    max_slices: int,
    mode: str = 'prefix',
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Select a deterministic prefix or seeded uniform permutation prefix."""
    rows = list(refs)
    normalized = str(mode).strip().lower()
    if normalized not in {'prefix', 'uniform'}:
        raise ValueError(f'unsupported exact-action slice selection mode: {mode!r}')
    if max_slices <= 0 or max_slices >= len(rows):
        return rows
    if normalized == 'prefix':
        return rows[: int(max_slices)]
    order = np.random.default_rng(int(seed)).permutation(len(rows))
    return [rows[int(index)] for index in order[: int(max_slices)]]


def _collect_exact_action_slice_refs(path_tapes: Any, cfg: dict[str, Any], max_slices: int) -> tuple[list[dict[str, Any]], int, int]:
    path_weights = _risk_weights_from_records(path_tapes, cfg)
    dg = dict(cfg.get('doob_screening', {}) or {})
    selection_mode = str(dg.get('exact_action_slice_selection', 'prefix')).strip().lower()
    selection_seed = int(dg.get('exact_action_slice_seed', 0))
    refs: list[dict[str, Any]] = []
    for _pid, tape in iter_path_tape_records(path_tapes):
        dts = np.asarray(tape.get('slice_dt', np.zeros(int(tape.get('slice_count', 0)))), dtype=np.float32).reshape(-1)
        compact_mask = np.asarray(tape.get('doob_state_recorded_mask', []), dtype=np.uint8).reshape(-1)
        payloads = np.asarray(tape.get('doob_state_payload', []), dtype=np.str_).reshape(-1)
        masks = np.asarray(tape.get('doob_recorded_mask', np.zeros(max(dts.size, compact_mask.size, payloads.size))), dtype=np.uint8).reshape(-1)
        n = int(max(dts.size, compact_mask.size, payloads.size, masks.size))
        for r in range(n):
            has_compact = (compact_mask.size > r and int(compact_mask[r]) != 0)
            has_payload = (payloads.size > r and bool(str(payloads[r])))
            if not has_compact and not has_payload:
                continue
            if selection_mode == 'prefix' and max_slices > 0 and len(refs) >= max_slices:
                break
            dt0 = float(dts[r]) if r < dts.size and np.isfinite(float(dts[r])) else 0.0
            pw = path_weights[_pid] if 0 <= int(_pid) < len(path_weights) else 1.0 / max(1, len(path_weights))
            refs.append({
                'pid': int(_pid),
                'tape': tape,
                'row_index': int(r),
                'has_compact': bool(has_compact),
                'payload': str(payloads[r]) if has_payload else '',
                'dt_weighted': float(dt0 * float(pw)),
                'path_weight': float(pw),
            })
        if selection_mode == 'prefix' and max_slices > 0 and len(refs) >= max_slices:
            break
    selected = select_exact_action_slice_refs(
        refs,
        max_slices=max_slices,
        mode=selection_mode,
        seed=selection_seed,
    )
    compact_seen = sum(int(bool(ref.get('has_compact'))) for ref in selected)
    json_seen = sum(int(not bool(ref.get('has_compact')) and bool(ref.get('payload'))) for ref in selected)
    return selected, compact_seen, json_seen


def _exact_slice_refs_hash(refs: list[dict[str, Any]]) -> str:
    payload = [[int(ref['pid']), int(ref['row_index'])] for ref in refs]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('utf-8')).hexdigest()


def _score_exact_action_on_refs(
    *,
    action_index: int,
    action: dict[str, Any],
    key: tuple,
    contexts: list[dict[str, Any]],
    prep_errors: int,
    params: DBNParams,
    cfg: dict[str, Any],
    doob_report: dict[str, Any],
    structural_summary: dict[str, Any],
    potential: _DoobPotentialEvaluator,
    feature_ctx: dict[str, Any],
    do_consistency: bool,
    consistency_max_checks: int,
    closure_weight: float,
) -> tuple[tuple, dict[str, Any], list[dict[str, Any]]]:
    st = {
        'sum_delta': 0.0,
        'sum_baseline': 0.0,
        'sum_candidate': 0.0,
        'sum_closure_delta': 0.0,
        'sum_closure_jump_legacy': 0.0,
        'sum_local_response': 0.0,
        'slices': 0,
        'errors': int(prep_errors),
        'group_delta': {},
        'delta_samples': [],
        'local_response_samples': [],
        'closure_delta_samples': [],
    }
    recon_diags: list[dict[str, Any]] = []
    apply = dict(action.get('apply', {}))
    params_a = params if not apply else apply_resource_action_to_params(params, apply)
    for ctx in contexts:
        try:
            res = _evaluate_candidate_from_context(ctx, params, apply, feature_ctx, potential, params_a=params_a)
            dt = float(ctx['dt_weighted'])
            pw = float(ctx['path_weight'])
            wdelta = dt * float(res['delta_gamma'])
            # Closure value delta is weighted by the path risk weight but not by
            # slice_dt; it is an instantaneous zero-time response at the sampled
            # state.  It is kept separate from generator_delta for auditability.
            wclosure = pw * closure_weight * float(res.get('closure_value_delta', 0.0))
            wtotal = wdelta + wclosure
            st['sum_delta'] += wdelta
            st['sum_closure_delta'] += wclosure
            st['sum_closure_jump_legacy'] -= wclosure
            st['sum_local_response'] += wtotal
            st['sum_baseline'] += dt * float(res['baseline_gamma'])
            st['sum_candidate'] += dt * float(res['candidate_gamma'])
            st['slices'] += 1
            st['delta_samples'].append(float(wdelta))
            st['closure_delta_samples'].append(float(wclosure))
            st['local_response_samples'].append(float(wtotal))
            if (
                do_consistency
                and action_index == 0
                and bool(ctx['has_compact'])
                and (consistency_max_checks < 0 or len(recon_diags) < consistency_max_checks)
            ):
                try:
                    recon_diags.append(_compact_reconstruction_diagnostic(ctx['tape'], int(ctx['row_index']), res, potential, cfg))
                except Exception as _e:
                    recon_diags.append({
                        'available': False,
                        'unavailable_reason': 'diagnostic_exception',
                        'error': f'{type(_e).__name__}: {_e}'[:240],
                    })
            gmap = st['group_delta']
            for row in res.get('baseline_events', []):
                g = int(row['group_id']); gmap[g] = gmap.get(g, 0.0) - dt * float(row['gamma'])
            for row in res.get('candidate_events', []):
                g = int(row['group_id']); gmap[g] = gmap.get(g, 0.0) + dt * float(row['gamma'])
        except Exception:
            st['errors'] += 1
    return key, st, recon_diags


def evaluate_exact_action_response(
    *,
    params: DBNParams,
    cfg: dict[str, Any],
    path_tapes: Any,
    actions: list[dict[str, Any]],
    doob_report: dict[str, Any],
    structural_summary: dict[str, Any],
) -> dict[tuple, dict[str, Any]]:
    from .doob_guidance import _canonical_apply  # local import avoids module cycle
    t0 = time.perf_counter()
    if path_tape_count(path_tapes) <= 0:
        return {}
    dg = dict(cfg.get('doob_screening', {}))
    force_primary = bool(dg.get('force_doob_primary_scoring', False))
    max_slices = int(dg.get('exact_action_max_slices', 2000))
    selection_mode = str(dg.get('exact_action_slice_selection', 'prefix')).strip().lower()
    selection_seed = int(dg.get('exact_action_slice_seed', 0))
    max_actions = int(dg.get('exact_action_max_actions', 0))
    act = actions[:max_actions] if max_actions > 0 else list(actions)
    if not act:
        return {}
    keys = [_canonical_apply(dict(a.get('apply', {}))) for a in act]
    do_consistency = bool(dg.get('exact_action_consistency_checks', True))
    consistency_max_checks = int(dg.get('exact_action_consistency_max_checks', 128))
    bootstrap_reps = int(dg.get('exact_action_bootstrap_reps', 200))
    bootstrap_seed = int(dg.get('exact_action_bootstrap_seed', 20260513))
    closure_weight = float(dg.get('closure_value_delta_weight', dg.get('closure_value_jump_weight', 1.0)))
    try:
        potential = _DoobPotentialEvaluator(doob_report, structural_summary, cfg)
    except Exception as e:
        msg = f'[Doob-ExactAction] cannot initialize potential evaluator: {e}'
        print(msg)
        if force_primary:
            raise RuntimeError(msg) from e
        return {}
    refs, compact_seen, json_seen = _collect_exact_action_slice_refs(path_tapes, cfg, max_slices)
    refs_hash = _exact_slice_refs_hash(refs)
    seen = len(refs)
    if not refs:
        msg = f'[Doob-ExactAction] no compact/json Markov-state refs available; compact_seen={compact_seen} json_seen={json_seen} max_slices={max_slices}'
        print(msg)
        if force_primary:
            raise RuntimeError(msg)
        return {}
    feature_ctx = _exact_feature_context(doob_report, structural_summary, cfg)
    tprep0 = time.perf_counter()
    contexts, prep_errors = _prepare_exact_ref_contexts(refs, params, feature_ctx, potential)
    prep_elapsed = time.perf_counter() - tprep0
    if not contexts:
        msg = f'[Doob-ExactAction] no usable decoded contexts; refs={seen}, prep_errors={prep_errors}'
        print(msg)
        if force_primary:
            raise RuntimeError(msg)
        return {}
    n_jobs = _resolve_exact_action_n_jobs(dg, len(act))
    backend = str(dg.get('exact_action_parallel_backend', 'thread')).strip().lower()
    if backend not in {'thread', 'threads'}:
        print(f"[Doob-ExactAction] unsupported exact_action_parallel_backend={backend!r}; using thread backend.")
    action_progress_every = max(1, int(dg.get('exact_action_action_progress_every', max(1, min(10, len(act))))))
    print(
        f'[Doob-ExactAction] start exact local generator scoring: actions={len(act)} '
        f'slices={len(contexts)}/{seen} compact={compact_seen} json={json_seen} max_slices={max_slices} '
        f'baseline_precompute={prep_elapsed:.1f}s prep_errors={prep_errors} '
        f'potential={potential.kind} parallel=thread n_jobs={n_jobs}'
    )
    acc: dict[tuple, dict[str, Any]] = {}
    recon_diags: list[dict[str, Any]] = []

    def run_one(idx: int, action: dict[str, Any], key: tuple):
        return _score_exact_action_on_refs(
            action_index=idx,
            action=action,
            key=key,
            contexts=contexts,
            prep_errors=prep_errors,
            params=params,
            cfg=cfg,
            doob_report=doob_report,
            structural_summary=structural_summary,
            potential=potential,
            feature_ctx=feature_ctx,
            do_consistency=do_consistency,
            consistency_max_checks=consistency_max_checks,
            closure_weight=closure_weight,
        )

    if n_jobs <= 1:
        for idx, (a, key) in enumerate(zip(act, keys)):
            k, st, diags = run_one(idx, a, key)
            acc[k] = st
            recon_diags.extend(diags)
            done = idx + 1
            if done == 1 or done == len(act) or done % action_progress_every == 0:
                print(f'[Doob-ExactAction] completed_actions={done}/{len(act)} slices_per_action={len(contexts)} elapsed={time.perf_counter()-t0:.1f}s')
    else:
        done = 0
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futs = [ex.submit(run_one, idx, a, key) for idx, (a, key) in enumerate(zip(act, keys))]
            for fut in as_completed(futs):
                k, st, diags = fut.result()
                acc[k] = st
                recon_diags.extend(diags)
                done += 1
                if done == 1 or done == len(act) or done % action_progress_every == 0:
                    print(f'[Doob-ExactAction] completed_actions={done}/{len(act)} slices_per_action={len(contexts)} elapsed={time.perf_counter()-t0:.1f}s')
    # finalize.
    group_names = build_doob_group_names(list(params.stages), list(params.transport_segments))
    out = {}
    for a, key in zip(act, keys):
        st = acc[key]
        denom = max(1, int(st['slices']))
        gd = []
        for gid, val in sorted(st['group_delta'].items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]:
            name = group_names[gid] if 0 <= gid < len(group_names) else str(gid)
            gd.append({'group': name, 'delta_gamma_dt_sum': float(val), 'delta_gamma_dt_mean': float(val / denom)})
        seed_i = bootstrap_seed + (zlib.crc32(repr(key).encode('utf-8')) % 1000003)
        boot = _bootstrap_action_delta(st.get('delta_samples', []), reps=bootstrap_reps, seed=seed_i)
        boot_total = _bootstrap_action_delta(st.get('local_response_samples', []), reps=bootstrap_reps, seed=seed_i + 17)
        boot_closure = _bootstrap_action_delta(st.get('closure_delta_samples', []), reps=bootstrap_reps, seed=seed_i + 31)
        out[key] = {
            'method': 'closure_plus_exact_local_generator_finite_difference',
            'evaluated_slices': int(st['slices']),
            'exact_slice_refs_hash': refs_hash,
            'exact_slice_selection_mode': selection_mode,
            'exact_slice_selection_seed': selection_seed,
            'errors': int(st['errors']),
            'baseline_precompute_sec': float(prep_elapsed),
            'baseline_precompute_errors': int(prep_errors),
            'baseline_gamma_dt_sum': float(st['sum_baseline']),
            'candidate_gamma_dt_sum': float(st['sum_candidate']),
            'doob_generator_delta_exact': float(st['sum_delta']),
            'doob_generator_delta_exact_mean': float(st['sum_delta'] / denom),
            'doob_closure_value_delta': float(st['sum_closure_delta']),
            'doob_closure_value_delta_mean': float(st['sum_closure_delta'] / denom),
            'doob_closure_value_jump_legacy': float(st['sum_closure_jump_legacy']),
            'doob_closure_value_jump_mean_legacy': float(st['sum_closure_jump_legacy'] / denom),
            'doob_local_response_exact': float(st['sum_local_response']),
            'doob_local_response_exact_mean': float(st['sum_local_response'] / denom),
            'doob_benefit_exact': float(-st['sum_delta']),
            'doob_mechanism_score_exact': float(-st['sum_local_response']),
            'top_event_contributions': gd,
            'bootstrap': boot,
            'bootstrap_local_response': boot_total,
            'bootstrap_closure_delta': boot_closure,
        }
    recon_summary = _summarize_reconstruction_diags(recon_diags)
    if recon_summary.get('available'):
        print('[Doob-ExactAction] compact-state reconstruction: '
              f"event_match={recon_summary.get('event_count_match_rate',0):.3f} "
              f"group_seq={recon_summary.get('group_sequence_match_rate',0):.3f} "
              f"cur_l2_p95={recon_summary.get('current_feature_l2_p95')} "
              f"succ_l2_p95={recon_summary.get('successor_feature_l2_p95')}")
    for v in out.values():
        v['compact_state_reconstruction_diagnostics'] = recon_summary
    if out:
        best_key, best_val = min(out.items(), key=lambda kv: float(kv[1].get('doob_local_response_exact', kv[1].get('doob_generator_delta_exact', 0.0))))
        print('[Doob-ExactAction] best local response=' + f"{float(best_val.get('doob_local_response_exact',0.0)):.6g}; " + f"generator_only={float(best_val.get('doob_generator_delta_exact',0.0)):.6g}; closure_delta={float(best_val.get('doob_closure_value_delta',0.0)):.6g}")
    print(f'[Doob-ExactAction] complete slices={len(contexts)}/{seen} compact={compact_seen} json={json_seen} actions={len(act)} elapsed={time.perf_counter()-t0:.1f}s')
    return out
