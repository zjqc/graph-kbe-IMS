"""Doob-native exact-successor variational layer.

This version supports two potentials:

1. linear: V_theta(phi)=theta^T phi.  This keeps the concave CTMC
   generator likelihood and is useful as a transparent baseline.
2. gnn: V_theta(y,t;rho)=GNN(G_rho, node features, edge features, global
   features).  It consumes compact slice/successor feature tensors and does not
   require full JSON state payloads.  The likelihood remains the exact CTMC
   likelihood-ratio objective built from enabled rates and exact successors.

For both models the Doob sign convention follows V=-log h:
    Theta(y,t;nu) = V(y,t) - V(J_nu(y,t), t).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import json
import time
import numpy as np
from scipy.optimize import minimize

from .path_tape import iter_path_tape_records, path_tape_count
from .failure_geometry import augment_feature_matrix_with_failure_geometry
try:
    from .doob_gnn import fit_gnn_doob, eval_gnn_groups
    DOOB_GNN_IMPORT_ERROR = None
except Exception as _gnn_import_error:  # pragma: no cover
    fit_gnn_doob = None
    eval_gnn_groups = None
    DOOB_GNN_IMPORT_ERROR = repr(_gnn_import_error)


@dataclass
class DoobResult:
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
    potential_model: str = 'linear'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _risk_weights(shortfall, success, lateness, cfg):
    mode=str(cfg.get('risk_weight_mode','failure_shortfall')).lower(); temp=float(cfg.get('risk_temperature',2.0))
    shortfall=np.asarray(shortfall,dtype=float); success=np.asarray(success,dtype=float); lateness=np.asarray(lateness,dtype=float)
    if shortfall.size==0: return np.zeros(0,dtype=float)
    if mode in {'failure_shortfall','shortfall','fail'}:
        score=temp*np.log1p(np.maximum(shortfall,0.0))
    elif mode in {'failure_indicator','failure','indicator'}:
        score=temp*(1.0-success)
    elif mode in {'lateness_tail','tail'}:
        scale=max(1.0,float(np.quantile(np.maximum(lateness,0),0.75)) if lateness.size else 1.0)
        score=temp*np.maximum(lateness,0)/scale
    else:
        score=temp*np.log1p(np.maximum(shortfall,0.0))
    score-=float(np.max(score)); w=np.exp(score); return w/max(float(np.sum(w)),1e-12)


def _standardize(Xraw,Sraw,extra_arrays=None):
    arrays=[np.asarray(Xraw,dtype=np.float32)]
    if np.asarray(Sraw).size:
        arrays.append(np.asarray(Sraw,dtype=np.float32))
    for extra in list(extra_arrays or []):
        value=np.asarray(extra,dtype=np.float32)
        if value.size:
            arrays.append(value)
    base=np.vstack(arrays)
    mu=base.astype(float).mean(axis=0); sd=base.astype(float).std(axis=0); sd=np.where(sd<1e-6,1.0,sd)
    return ((Xraw-mu)/sd).astype(np.float32), ((Sraw-mu)/sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def _collect(path_tapes,cfg,structural_summary):
    if path_tape_count(path_tapes)<=0:
        raise ValueError('Doob layer requires non-empty path_tapes')
    # Slice selection is part of the data protocol, not model initialization.
    # Keeping a dedicated seed lets controlled model comparisons consume the
    # exact same materialized rows while retaining independent model seeds.
    rng=np.random.default_rng(int(cfg.get('slice_seed',cfg.get('seed',20260429))))
    max_paths=int(cfg.get('max_fit_paths',0)); max_total=int(cfg.get('max_fit_slices',160000)); max_per=int(cfg.get('max_slices_per_path',160)); min_dt=float(cfg.get('min_slice_dt',1e-9))
    require_real=bool(cfg.get('require_realized_event',True))
    require_t0_boundaries=bool(cfg.get('require_t0_boundary_rows',False))
    augment_fg=bool(cfg.get('augment_failure_geometry_features',True)) and structural_summary is not None
    fg_cfg=cfg.get('failure_geometry',{'enable':True,'augment_regime_features':True})
    raw_names=None; source_names=None; feature_columns=None; fit_names=None; group_names=None
    requested_raw_names=[str(name) for name in cfg.get('raw_feature_names',[])]
    Xs=[]; Ss=[]; rates=[]; gids=[]; kinds=[]; offs=[0]; reals=[]; dts=[]; times=[]; pids=[]; source_pids=[]; source_rows=[]; scales=[]
    boundary_pre=[]; boundary_post=[]; boundary_kind=[]; boundary_times=[]
    boundary_pre_state=[]; boundary_post_state=[]; boundary_metadata=[]
    boundary_target=[]; boundary_target_mask=[]; boundary_terminal=[]
    boundary_absorbing=[]; boundary_pids=[]; boundary_source_pids=[]
    boundary_source_rows=[]; path_source_ids=[]; shorts=[]; succs=[]; lates=[]
    used_paths=0; used_rows=0; used_enabled=0; no_native=0; cand_slices=0; recorded_slices=0; skipped_no_real=0; boundary_only_paths=0; post_terminal_slices_skipped=0
    storage_meta={'state_payload_stored': False, 'state_payload_policy': 'disabled_for_gnn_storage_refactor', 'compact_action_state_stored': False, 'compact_action_state_slices_seen': 0}
    for _pid,tape in iter_path_tape_records(path_tapes):
        if max_paths>0 and used_paths>=max_paths: break
        if max_total>0 and used_rows>=max_total: break
        if 'doob_enabled_offsets' not in tape:
            no_native+=1; continue
        fn=[str(x) for x in tape.get('feature_names',[])]; gn=[str(x) for x in tape.get('doob_group_names',[])]
        if source_names is None:
            source_names=fn; group_names=gn
            raw_names=list(requested_raw_names or fn)
            source_index={name:i for i,name in enumerate(source_names)}
            missing=[name for name in raw_names if name not in source_index]
            if missing: raise KeyError(f'requested Doob raw features are missing from path tape: {missing[:8]}')
            feature_columns=np.asarray([source_index[name] for name in raw_names],dtype=np.int64)
        if fn!=source_names or gn!=group_names:
            continue
        Xfull=np.asarray(tape.get('slice_features',np.zeros((0,len(fn)))),dtype=np.float32).reshape(-1,len(fn))
        X=Xfull[:,feature_columns]
        DT=np.asarray(tape.get('slice_dt',np.zeros(X.shape[0])),dtype=np.float32).reshape(-1)
        Time=np.asarray(tape.get('doob_slice_t',np.zeros(X.shape[0])),dtype=np.float32).reshape(-1)
        Off=np.asarray(tape.get('doob_enabled_offsets',np.zeros(X.shape[0]+1)),dtype=np.int64).reshape(-1)
        Rloc=np.asarray(tape.get('doob_realized_local_index',-np.ones(X.shape[0])),dtype=np.int64).reshape(-1)
        Rate=np.asarray(tape.get('doob_enabled_rate',np.zeros(0)),dtype=np.float32).reshape(-1)
        Gid=np.asarray(tape.get('doob_enabled_group_id',np.zeros(0)),dtype=np.int16).reshape(-1)
        Kind=np.asarray(tape.get('doob_enabled_event_kind',np.zeros(0)),dtype=np.int16).reshape(-1)
        SuccFull=np.asarray(tape.get('doob_enabled_successor_features',np.zeros((0,len(fn)))),dtype=np.float32).reshape(-1,len(fn))
        Succ=SuccFull[:,feature_columns]
        Rec=np.asarray(tape.get('doob_recorded_mask',np.zeros(X.shape[0])),dtype=np.uint8).reshape(-1)
        interface_t_hint=np.asarray(tape.get('doob_interface_t',[]),dtype=np.float64).reshape(-1)
        interface_kind_hint=np.asarray(tape.get('doob_interface_kind',[]),dtype=np.int8).reshape(-1)
        interface_meta_hint=np.asarray(tape.get('doob_interface_mapping_metadata',[]),dtype=np.str_).reshape(-1)
        if interface_t_hint.size!=interface_meta_hint.size or interface_t_hint.size!=interface_kind_hint.size:
            raise ValueError('T0 deterministic interface arrays have inconsistent lengths; regenerate path tapes')
        parsed_meta_hint=[]
        for raw in interface_meta_hint.tolist():
            try:
                value=json.loads(str(raw) or '{}')
            except json.JSONDecodeError as exc:
                raise ValueError('invalid T0 interface metadata; regenerate path tapes') from exc
            if not isinstance(value,dict):
                raise ValueError('T0 interface metadata must be a JSON object')
            parsed_meta_hint.append(value)
        terminal_hint=[index for index,value in enumerate(parsed_meta_hint) if bool(value.get('terminal_interface',False))]
        if 'doob_state_recorded_mask' in tape:
            sm=np.asarray(tape.get('doob_state_recorded_mask',np.zeros(X.shape[0])),dtype=np.uint8).reshape(-1)
            storage_meta['compact_action_state_stored'] = True
            storage_meta['compact_action_state_slices_seen'] += int(np.sum(sm>0))
        n=int(min(X.shape[0],DT.shape[0],Time.shape[0],Rloc.shape[0],Rec.shape[0],max(0,Off.shape[0]-1)))
        cand_slices+=n; recorded_slices+=int(np.sum(Rec[:n]>0))
        idx=np.where((DT[:n]>=min_dt)&(Rec[:n]>0)&((Off[1:n+1]-Off[:n])>0))[0]
        deadline_times=interface_t_hint[interface_kind_hint==2]
        if require_t0_boundaries and idx.size and deadline_times.size:
            starts=Time[idx].astype(np.float64)[:,None]
            ends=(Time[idx]+DT[idx]).astype(np.float64)[:,None]
            crosses=(starts<deadline_times[None,:]-1e-7)&(ends>deadline_times[None,:]+1e-7)
            if np.any(crosses):
                raise ValueError('A recorded stochastic holding interval crosses a scheduled T0 deadline; regenerate path tapes with deadline splitting')
        if len(terminal_hint)==1:
            terminal_time=float(interface_t_hint[terminal_hint[0]])
            before_terminal=Time[idx]<terminal_time-1e-7
            post_terminal_slices_skipped+=int(np.sum(~before_terminal))
            idx=idx[before_terminal]
        if require_real:
            before=idx.size; idx=idx[Rloc[idx]>=0]; skipped_no_real+=int(before-idx.size)
        if max_per>0 and idx.size>max_per:
            keep=np.sort(rng.choice(idx,size=max_per,replace=False)); scale=float(idx.size/max(1,keep.size))
        else:
            keep=idx; scale=1.0
        if max_total>0 and used_rows+keep.size>max_total:
            keep=keep[:max(0,max_total-used_rows)]
        loc_off=[0]; loc_X=[]; loc_S=[]; loc_rate=[]; loc_gid=[]; loc_kind=[]; loc_real=[]; loc_dt=[]; loc_time=[]; loc_source_rows=[]
        for row in keep.tolist():
            lo,hi=int(Off[row]),int(Off[row+1]); m=hi-lo
            if m<=0: continue
            loc_X.append(np.repeat(X[row:row+1],m,axis=0)); loc_S.append(Succ[lo:hi]); loc_rate.append(Rate[lo:hi]); loc_gid.append(Gid[lo:hi]); loc_kind.append(Kind[lo:hi]); loc_off.append(loc_off[-1]+m); loc_real.append(int(Rloc[row])); loc_dt.append(float(DT[row])); loc_time.append(float(Time[row])); loc_source_rows.append(int(row))
        Xe=np.vstack(loc_X).astype(np.float32) if loc_X else np.zeros((0,len(raw_names)),dtype=np.float32)
        Se=np.vstack(loc_S).astype(np.float32) if loc_S else np.zeros((0,len(raw_names)),dtype=np.float32)

        interface_kind=np.asarray(tape.get('doob_interface_kind',[]),dtype=np.int8).reshape(-1)
        interface_count=int(interface_kind.size)
        interface_mask=np.asarray(tape.get('doob_interface_feature_recorded_mask',np.zeros(interface_count)),dtype=np.uint8).reshape(-1)
        has_interface_features=('doob_interface_pre_features' in tape and 'doob_interface_post_features' in tape)
        if has_interface_features:
            interface_pre_full=np.asarray(tape.get('doob_interface_pre_features'),dtype=np.float32).reshape(interface_count,len(fn))
            interface_post_full=np.asarray(tape.get('doob_interface_post_features'),dtype=np.float32).reshape(interface_count,len(fn))
        else:
            interface_pre_full=np.zeros((interface_count,len(fn)),dtype=np.float32)
            interface_post_full=np.zeros((interface_count,len(fn)),dtype=np.float32)
        interface_t=np.asarray(tape.get('doob_interface_t',np.zeros(interface_count)),dtype=np.float64).reshape(-1)
        interface_pre_json=np.asarray(tape.get('doob_interface_pre_state',np.full(interface_count,'')),dtype=np.str_).reshape(-1)
        interface_post_json=np.asarray(tape.get('doob_interface_post_state',np.full(interface_count,'')),dtype=np.str_).reshape(-1)
        interface_meta_json=np.asarray(tape.get('doob_interface_mapping_metadata',np.full(interface_count,'{}')),dtype=np.str_).reshape(-1)
        scalar_lengths=[interface_mask.size,interface_t.size,interface_pre_json.size,interface_post_json.size,interface_meta_json.size]
        if any(length!=interface_count for length in scalar_lengths):
            raise ValueError('T0 deterministic interface arrays have inconsistent lengths; regenerate path tapes')
        if require_t0_boundaries and (not has_interface_features or interface_count==0 or np.any(interface_mask!=1)):
            raise ValueError('Regenerate path tapes with projected interface features under the v3 T0 boundary schema')

        parsed_meta=list(parsed_meta_hint)
        terminal_indices=[index for index,value in enumerate(parsed_meta) if bool(value.get('terminal_interface',False))]
        if require_t0_boundaries:
            if len(terminal_indices)!=1:
                raise ValueError(f'T0 h-learning requires exactly one explicit terminal interface per path; found {len(terminal_indices)}. Regenerate path tapes.')
            if int(interface_kind[terminal_indices[0]])!=2:
                raise ValueError('T0 terminal interface must be a deadline interface; regenerate path tapes')
            if 'terminal_success' not in parsed_meta[terminal_indices[0]]:
                raise ValueError('T0 terminal interface lacks terminal_success; regenerate path tapes')
            if bool(parsed_meta[terminal_indices[0]]['terminal_success'])!=bool(tape.get('success',0.0)):
                raise ValueError('T0 terminal target disagrees with the path success label')
        interface_limit=(terminal_indices[0]+1) if terminal_indices else interface_count
        selected_interfaces=[index for index in range(interface_limit) if int(interface_mask[index])==1]
        Be_pre=interface_pre_full[selected_interfaces][:,feature_columns] if selected_interfaces else np.zeros((0,len(raw_names)),dtype=np.float32)
        Be_post=interface_post_full[selected_interfaces][:,feature_columns] if selected_interfaces else np.zeros((0,len(raw_names)),dtype=np.float32)

        fit_names_local=list(raw_names)
        if augment_fg:
            if Xe.size:
                Xe,n1=augment_feature_matrix_with_failure_geometry(Xe,raw_names,structural_summary,fg_cfg)
                Se,n2=augment_feature_matrix_with_failure_geometry(Se,raw_names,structural_summary,fg_cfg)
            else:
                Be_pre,n1=augment_feature_matrix_with_failure_geometry(Be_pre,raw_names,structural_summary,fg_cfg)
                Be_post,n2=augment_feature_matrix_with_failure_geometry(Be_post,raw_names,structural_summary,fg_cfg)
            if Be_pre.size and Xe.size:
                Be_pre,n3=augment_feature_matrix_with_failure_geometry(Be_pre,raw_names,structural_summary,fg_cfg)
                Be_post,n4=augment_feature_matrix_with_failure_geometry(Be_post,raw_names,structural_summary,fg_cfg)
                if n3!=n4 or n1!=n3: raise RuntimeError('failure geometry interface feature mismatch')
            if n1!=n2: raise RuntimeError('failure geometry feature mismatch')
            fit_names_local=n1
        # No hand-written interaction expansion here.  GNN replaces that layer by
        # message passing on node/edge/global tensors at training time.
        fit_names=fit_names_local if fit_names is None else fit_names
        if fit_names!=fit_names_local:
            raise RuntimeError('feature order changed across paths')
        split_group_id=int(tape.get('split_group_id',_pid))
        if loc_real:
            base=offs[-1]
            for j in range(len(loc_real)): offs.append(base+int(loc_off[j+1]))
            Xs.append(Xe.astype(np.float32)); Ss.append(Se.astype(np.float32)); rates.append(np.concatenate(loc_rate).astype(np.float32)); gids.append(np.concatenate(loc_gid).astype(np.int16)); kinds.append(np.concatenate(loc_kind).astype(np.int16)); reals.append(np.asarray(loc_real,dtype=np.int64)); dts.append(np.asarray(loc_dt,dtype=np.float32)); times.append(np.asarray(loc_time,dtype=np.float32)); pids.append(np.full(len(loc_real),used_paths,dtype=np.int32)); source_pids.append(np.full(len(loc_real),split_group_id,dtype=np.int64)); source_rows.append(np.asarray(loc_source_rows,dtype=np.int64)); scales.append(np.full(len(loc_real),scale,dtype=np.float32))
        elif selected_interfaces:
            boundary_only_paths+=1
        elif not require_t0_boundaries:
            continue

        for local_row,source_interface_index in enumerate(selected_interfaces):
            meta=parsed_meta[source_interface_index]
            try:
                pre_payload=json.loads(str(interface_pre_json[source_interface_index]))
                post_payload=json.loads(str(interface_post_json[source_interface_index]))
            except json.JSONDecodeError as exc:
                raise ValueError('invalid T0 interface state JSON; regenerate path tapes') from exc
            if pre_payload.get('schema_version')!='compact_markov_v2_t0' or post_payload.get('schema_version')!='compact_markov_v2_t0':
                raise ValueError('T0 boundary rows require full compact_markov_v2_t0 states')
            terminal=bool(meta.get('terminal_interface',False))
            absorbing=bool(post_payload.get('absorbing_failure',False))
            has_target=bool(terminal or absorbing)
            target=(float(bool(tape.get('success',0.0))) if terminal else 0.0) if has_target else np.nan
            boundary_pre.append(Be_pre[local_row]); boundary_post.append(Be_post[local_row])
            boundary_kind.append(int(interface_kind[source_interface_index])); boundary_times.append(float(interface_t[source_interface_index]))
            boundary_pre_state.append(str(interface_pre_json[source_interface_index])); boundary_post_state.append(str(interface_post_json[source_interface_index])); boundary_metadata.append(str(interface_meta_json[source_interface_index]))
            boundary_target.append(target); boundary_target_mask.append(int(has_target)); boundary_terminal.append(int(terminal)); boundary_absorbing.append(int(absorbing))
            boundary_pids.append(used_paths); boundary_source_pids.append(split_group_id); boundary_source_rows.append(int(source_interface_index))
        shorts.append(float(tape.get('shortfall',0.0))); succs.append(float(tape.get('success',0.0))); lates.append(float(tape.get('lateness',0.0)))
        path_source_ids.append(split_group_id)
        used_paths+=1; used_rows+=len(loc_real); used_enabled+=int(loc_off[-1])
        if max_total>0 and used_rows>=max_total: break
    if not Xs or fit_names is None or group_names is None:
        raise ValueError('No usable Doob-native exact successor rows. Check record_doob_transition_tape / successor caps.')
    return {
        'feature_names':fit_names,'group_names':group_names,'X_raw':np.vstack(Xs).astype(np.float32),'S_raw':np.vstack(Ss).astype(np.float32),
        'enabled_rate':np.concatenate(rates).astype(np.float32),'enabled_group_id':np.concatenate(gids).astype(np.int16),'enabled_event_kind':np.concatenate(kinds).astype(np.int16),
        'offsets':np.asarray(offs,dtype=np.int64),'realized_local_index':np.concatenate(reals).astype(np.int64),'dt':np.concatenate(dts).astype(np.float32),'slice_t':np.concatenate(times).astype(np.float32),
        'path_id':np.concatenate(pids).astype(np.int32),'source_path_id':np.concatenate(source_pids).astype(np.int64),'source_row_index':np.concatenate(source_rows).astype(np.int64),'sample_scale':np.concatenate(scales).astype(np.float32),'shortfall':np.asarray(shorts,dtype=np.float32),'success':np.asarray(succs,dtype=np.float32),'lateness':np.asarray(lates,dtype=np.float32),
        'path_source_id':np.asarray(path_source_ids,dtype=np.int64),
        'boundary_pre_features_raw':np.vstack(boundary_pre).astype(np.float32) if boundary_pre else np.zeros((0,len(fit_names)),dtype=np.float32),'boundary_post_features_raw':np.vstack(boundary_post).astype(np.float32) if boundary_post else np.zeros((0,len(fit_names)),dtype=np.float32),
        'boundary_kind':np.asarray(boundary_kind,dtype=np.int8),'boundary_t':np.asarray(boundary_times,dtype=np.float64),'boundary_pre_state':np.asarray(boundary_pre_state,dtype=np.str_),'boundary_post_state':np.asarray(boundary_post_state,dtype=np.str_),'boundary_mapping_metadata':np.asarray(boundary_metadata,dtype=np.str_),
        'boundary_target':np.asarray(boundary_target,dtype=np.float32),'boundary_target_mask':np.asarray(boundary_target_mask,dtype=np.uint8),'boundary_terminal_mask':np.asarray(boundary_terminal,dtype=np.uint8),'boundary_absorbing_failure':np.asarray(boundary_absorbing,dtype=np.uint8),
        'boundary_path_id':np.asarray(boundary_pids,dtype=np.int32),'boundary_source_path_id':np.asarray(boundary_source_pids,dtype=np.int64),'boundary_source_interface_index':np.asarray(boundary_source_rows,dtype=np.int64),
        'n_paths_used':used_paths,'n_slices_used':used_rows,'n_enabled_transitions':used_enabled,
        'n_boundary_rows_used':int(len(boundary_kind)),'n_terminal_boundary_rows':int(np.sum(boundary_terminal)),'native_tape_diagnostics':{'skipped_paths_without_native_doob_tape':no_native,'candidate_slices_seen':cand_slices,'recorded_successor_slices_seen':recorded_slices,'skipped_recorded_slices_without_realized_event':skipped_no_real,'post_terminal_stochastic_slices_skipped':int(post_terminal_slices_skipped),'boundary_only_paths_used':int(boundary_only_paths),'deterministic_interface_rows_used':int(len(boundary_kind)),'terminal_boundary_rows_used':int(np.sum(boundary_terminal)),'mean_enabled_transitions_per_used_slice':float(used_enabled/max(1,used_rows)), **storage_meta},
        'raw_feature_names':list(raw_names or []),'interaction_feature_meta':{'enabled':False,'replaced_by':'gnn_message_passing','added_count':0,'added_names':[]}
    }


def _row_weights(bank,cfg):
    pw=_risk_weights(bank['shortfall'],bank['success'],bank['lateness'],cfg)
    pid=np.clip(bank['path_id'].astype(int),0,max(0,pw.size-1))
    rw=pw[pid]*bank['sample_scale'].astype(float)
    rw=rw/max(float(np.sum(rw)),1e-12)
    return rw,pw


def _obj_grad(theta,X,S,rate,offs,real,dt,rw,*,l2,clip,batch_rows=32768):
    th=theta.astype(float); F=th.size; obj=0.0; grad=np.zeros(F); n=offs.size-1; samples=[]; clipped=0; total=0
    for lo in range(0,n,max(1,batch_rows)):
        hi=min(n,lo+batch_rows); elo,ehi=int(offs[lo]),int(offs[hi])
        if ehi<=elo: continue
        D=X[elo:ehi].astype(float)-S[elo:ehi].astype(float); delta=D@th; total+=delta.size
        clipped+=int(np.sum(np.abs(delta)>clip)) if clip>0 else 0; de=np.clip(delta,-clip,clip) if clip>0 else delta; expd=np.exp(de)
        counts=np.diff(offs[lo:hi+1]).astype(np.int64); ridx=np.repeat(np.arange(lo,hi,dtype=np.int64),counts); coef=rw[ridx]*dt[ridx].astype(float)*rate[elo:ehi].astype(float)
        obj-=float(np.sum(coef*(expd-1.0))); grad-=np.sum((coef*expd)[:,None]*D,axis=0)
        valid=np.where(real[lo:hi]>=0)[0]
        if valid.size:
            rf=(offs[lo+valid]+real[lo:hi][valid]).astype(np.int64); Dr=X[rf].astype(float)-S[rf].astype(float); dreal=Dr@th; wr=rw[lo+valid]
            obj+=float(np.sum(wr*dreal)); grad+=np.sum(wr[:,None]*Dr,axis=0)
        if len(samples)<6: samples.append(delta[:min(2048,delta.size)])
    obj-=float(l2)*float(np.dot(th,th)); grad-=2*float(l2)*th
    ds=np.concatenate(samples) if samples else np.zeros(1)
    diag={'delta_mean_sample':float(np.mean(ds)),'delta_std_sample':float(np.std(ds)),'delta_p95_sample':float(np.quantile(ds,0.95)),'clipped_delta_share_sample':float(clipped/max(1,total)),'enabled_transition_count':int(total)}
    return obj,grad,diag


def _subbank(bank,mask):
    keep=np.where(mask)[0]; X=[]; S=[]; R=[]; G=[]; K=[]; off=[0]; real=[]; dt=[]; src=[]; O=bank['offsets']
    for r in keep.tolist():
        lo,hi=int(O[r]),int(O[r+1])
        if hi<=lo: continue
        X.append(bank['X'][lo:hi]); S.append(bank['S'][lo:hi]); R.append(bank['enabled_rate'][lo:hi]); G.append(bank['enabled_group_id'][lo:hi]); K.append(bank['enabled_event_kind'][lo:hi]); off.append(off[-1]+hi-lo); real.append(int(bank['realized_local_index'][r])); dt.append(float(bank['dt'][r])); src.append(r)
    if not X: return None
    return {'X':np.vstack(X),'S':np.vstack(S),'rate':np.concatenate(R),'gid':np.concatenate(G),'kind':np.concatenate(K),'offs':np.asarray(off,dtype=np.int64),'real':np.asarray(real,dtype=np.int64),'dt':np.asarray(dt,dtype=np.float32),'src':np.asarray(src,dtype=np.int64)}


def _fit_linear(bank,train,rw,cfg):
    sub=_subbank(bank,train)
    if sub is None: raise ValueError('empty Doob training rows')
    l2=float(cfg.get('l2_reg',0.01)); clip=float(cfg.get('numerical_exp_clip',cfg.get('exp_clip',12.0))); batch=int(cfg.get('batch_rows',cfg.get('batch_size',32768))); maxit=int(cfg.get('max_iter',240)); tb=float(cfg.get('theta_bound',8.0)); show=bool(cfg.get('show_progress',True)); every=max(1,int(cfg.get('print_every_iter',10))); hist=[]; it={'n':0}; t0=time.perf_counter(); rwsub=rw[sub['src']]
    def fun(th):
        obj,gr,_=_obj_grad(th,sub['X'],sub['S'],sub['rate'],sub['offs'],sub['real'],sub['dt'],rwsub,l2=l2,clip=clip,batch_rows=batch); return -obj,-gr
    def cb(th):
        it['n']+=1
        obj,gr,d=_obj_grad(th,sub['X'],sub['S'],sub['rate'],sub['offs'],sub['real'],sub['dt'],rwsub,l2=l2,clip=clip,batch_rows=batch)
        rec={'iter':it['n'],'objective':float(obj),'grad_norm':float(np.linalg.norm(gr)),**d}; hist.append(rec)
        if show and (it['n']==1 or it['n']%every==0):
            print(f"[Doob-LBFGS] iter={it['n']:04d} obj={obj:.6g} grad_norm={np.linalg.norm(gr):.3e} delta_p95={d['delta_p95_sample']:.3g} enabled={d['enabled_transition_count']}")
    bounds=[(-tb,tb)]*sub['X'].shape[1] if tb>0 else None
    print(f"[Doob-LBFGS] start dim={sub['X'].shape[1]} rows={sub['offs'].size-1} enabled={sub['rate'].size} max_iter={maxit} l2={l2:g} clip={clip:g}")
    res=minimize(lambda z:fun(z)[0],np.zeros(sub['X'].shape[1]),jac=lambda z:fun(z)[1],method='L-BFGS-B',bounds=bounds,callback=cb,options={'maxiter':maxit,'ftol':float(cfg.get('ftol',1e-9)),'gtol':float(cfg.get('gtol',1e-5)),'maxls':int(cfg.get('maxls',30))})
    obj,gr,d=_obj_grad(res.x,sub['X'],sub['S'],sub['rate'],sub['offs'],sub['real'],sub['dt'],rwsub,l2=l2,clip=clip,batch_rows=batch)
    final_rec={'iter':int(getattr(res,'nit',it['n'])),'objective':float(obj),'grad_norm':float(np.linalg.norm(gr)),**d}
    if not hist or hist[-1].get('iter')!=final_rec['iter']: hist.append(final_rec)
    print(f"[Doob-LBFGS] final nit={int(getattr(res,'nit',0))} nfev={int(getattr(res,'nfev',0))} obj={obj:.6g} grad_norm={np.linalg.norm(gr):.3e} success={bool(res.success)}")
    return res.x.astype(float), {'optimizer':'L-BFGS-B','success':bool(res.success),'message':str(res.message),'nit':int(getattr(res,'nit',0)),'nfev':int(getattr(res,'nfev',0)),'callback_call_count':int(it['n']),'history_len':int(len(hist)),'history_first':hist[:5],'history_tail':hist[-10:],'final_objective':float(obj),'final_grad_norm':float(np.linalg.norm(gr)),'elapsed_sec':float(time.perf_counter()-t0),'train_diag':d}


def _objective_mask_linear(theta,bank,mask,rw,cfg):
    sub=_subbank(bank,mask)
    if sub is None: return None,{}
    obj,_,d=_obj_grad(theta,sub['X'],sub['S'],sub['rate'],sub['offs'],sub['real'],sub['dt'],rw[sub['src']],l2=float(cfg.get('l2_reg',0.01)),clip=float(cfg.get('numerical_exp_clip',cfg.get('exp_clip',12.0))),batch_rows=int(cfg.get('batch_rows',cfg.get('batch_size',32768))))
    return obj,d


def _eval_groups_linear(theta,bank,rw,cfg):
    X,S,offs,rate,gids=bank['X'],bank['S'],bank['offsets'],bank['enabled_rate'],bank['enabled_group_id']; n=offs.size-1; D=X.astype(float)-S.astype(float); delta=D@theta; clip=float(cfg.get('numerical_exp_clip',cfg.get('exp_clip',12.0))); expd=np.exp(np.clip(delta,-clip,clip)); ridx=np.repeat(np.arange(n),np.diff(offs)); mass=rw[ridx]*bank['dt'][ridx].astype(float)*rate.astype(float); drift=mass*(expd-1.0)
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




def _feature_scale_diagnostics(bank: dict[str, Any]) -> dict[str, Any]:
    names = [str(x) for x in bank.get('feature_names', [])]
    X = np.asarray(bank.get('X_raw', np.zeros((0, len(names)))), dtype=np.float32)
    if X.ndim != 2 or X.size == 0:
        return {'available': False}
    diag = {'available': True, 'feature_count': int(len(names)), 'rows': int(X.shape[0]), 'out_of_range_features': []}
    idx = {n: i for i, n in enumerate(names)}
    for n in names:
        j = idx[n]
        col = X[:, j]
        row = {
            'feature': n,
            'mean': float(np.mean(col)),
            'std': float(np.std(col)),
            'p01': float(np.quantile(col, 0.01)),
            'p50': float(np.quantile(col, 0.50)),
            'p99': float(np.quantile(col, 0.99)),
            'max_abs': float(np.max(np.abs(col))),
        }
        # Features carrying "frac/flag/pressure" names are expected to be bounded or nearly bounded.
        if any(tok in n for tok in ['_frac@', 'busy_frac', 'block_flag', 'starve_flag', 'pressure', 'soft_overload']):
            frac_hi = float(np.mean(col > 1.0001))
            frac_lo = float(np.mean(col < -0.0001))
            if frac_hi > 0.0 or frac_lo > 0.0 or row['max_abs'] > 2.0:
                row['above_one_share'] = frac_hi
                row['below_zero_share'] = frac_lo
                diag['out_of_range_features'].append(row)
    diag['out_of_range_count'] = int(len(diag['out_of_range_features']))
    diag['out_of_range_features'] = diag['out_of_range_features'][:30]
    return diag

def _risk_weight_sensitivity(bank: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    betas = cfg.get('risk_temperature_list', cfg.get('beta_list', [0.25, 0.5, 1.0, float(cfg.get('risk_temperature', 2.0))]))
    out=[]
    for b in betas:
        c=dict(cfg); c['risk_temperature']=float(b)
        pw=_risk_weights(bank['shortfall'],bank['success'],bank['lateness'],c)
        ess=float(1.0/max(np.sum(pw*pw),1e-12)) if pw.size else 0.0
        ps=np.sort(pw)[::-1] if pw.size else np.zeros(0)
        out.append({'risk_temperature':float(b),'path_weight_ess':ess,'top1_weight_share':float(ps[0]) if ps.size else 0.0,'top5_weight_share':float(np.sum(ps[:5])) if ps.size else 0.0,'top10_weight_share':float(np.sum(ps[:10])) if ps.size else 0.0,'weighted_shortfall_mean':float(np.sum(pw*bank['shortfall'][:pw.size])) if pw.size else 0.0})
    return out


def run_doob_variational_pipeline(params:Any,cfg:dict[str,Any],unified_bank:dict[str,Any]|None,structural_summary:dict[str,Any]|None=None)->dict[str,Any]:
    t0=time.perf_counter()
    if not bool(cfg.get('enable',False)):
        return DoobResult(False,'disabled','disabled','',0.0,[],[],[],[],[],0.0,None,{}, {}, [], [], [], {'elapsed_sec':0.0}).to_dict()
    if unified_bank is None or unified_bank.get('path_tapes') is None:
        raise ValueError('Doob requires a unified bank with path_tapes')
    potential_model=str(cfg.get('potential_model', cfg.get('model_type','gnn'))).lower()
    print('[Doob] collecting compact exact-successor transition tape ...')
    bank=_collect(unified_bank.get('path_tapes'),cfg,structural_summary)
    X,S,mu,sd=_standardize(bank['X_raw'],bank['S_raw']); bank['X']=X; bank['S']=S
    rw,pw=_row_weights(bank,cfg); ess=float(1.0/max(np.sum(pw*pw),1e-12)) if pw.size else 0.0
    rng=np.random.default_rng(int(cfg.get('split_seed',int(cfg.get('seed',0))+17))); paths=np.arange(pw.size); rng.shuffle(paths); ntr=max(1,int(round(float(cfg.get('train_frac',0.8))*len(paths)))); trset=set(int(x) for x in paths[:ntr]); pid=np.clip(bank['path_id'].astype(int),0,max(0,pw.size-1)); train=np.asarray([int(x) in trset for x in pid],dtype=bool); val=~train
    if train.sum()<5 or val.sum()<2: train=np.ones_like(pid,dtype=bool); val=~train
    print(f"[Doob] model={potential_model} native rows={bank['n_slices_used']} enabled={bank['n_enabled_transitions']} paths={bank['n_paths_used']} train_rows={int(train.sum())} val_rows={int(val.sum())} ESS={ess:.1f}")
    theta=[]
    if potential_model in {'gnn','graph','graph_neural','message_passing'}:
        if fit_gnn_doob is None:
            if bool(cfg.get('fallback_to_linear_when_gnn_unavailable', True)):
                detail = f' ({DOOB_GNN_IMPORT_ERROR})' if DOOB_GNN_IMPORT_ERROR else ''
                print('[Doob] GNN requested but PyTorch/GNN module is unavailable' + detail + '; falling back to linear Doob potential.')
                potential_model = 'linear'
            else:
                detail = f': {DOOB_GNN_IMPORT_ERROR}' if DOOB_GNN_IMPORT_ERROR else ''
                raise RuntimeError('GNN Doob requested but src.doob_gnn could not be imported' + detail)
    if potential_model in {'gnn','graph','graph_neural','message_passing'}:
        model,opt,extra=fit_gnn_doob(bank, train, val, rw, cfg, structural_summary=structural_summary)
        obj_tr=float(opt.get('final_objective',0.0)); obj_val=opt.get('final_val_objective', None)
        gcfg=dict(cfg.get('gnn',{}) or {})
        gate_val=opt.get('best_val_objective')
        if gate_val is None:
            gate_val=obj_val
        try:
            gate_val=None if gate_val is None else float(gate_val)
        except Exception:
            gate_val=None
        min_usable=float(gcfg.get('min_usable_val_objective', cfg.get('min_usable_val_objective', 0.0)))
        min_usable_per_row=float(gcfg.get('min_usable_val_objective_per_row', cfg.get('min_usable_val_objective_per_row', -float('inf'))))
        gate_val_per_row=None
        try:
            gate_val_per_row=float(dict(opt.get('val_diag', {}) or {}).get('objective_per_row'))
        except Exception:
            gate_val_per_row=None
        fallback_on_bad=bool(cfg.get('fallback_to_linear_on_bad_gnn_validation', gcfg.get('fallback_to_linear_on_bad_validation', True)))
        bad_total = gate_val is not None and gate_val <= min_usable
        bad_per_row = gate_val_per_row is not None and gate_val_per_row <= min_usable_per_row
        opt['validation_gate'] = {
            'best_val_objective': gate_val,
            'min_usable_val_objective': float(min_usable),
            'val_objective_per_row': gate_val_per_row,
            'min_usable_val_objective_per_row': float(min_usable_per_row),
            'bad_total_objective': bool(bad_total),
            'bad_objective_per_row': bool(bad_per_row),
            'passed': bool(not (bad_total or bad_per_row)),
            'null_potential_objective': 0.0,
            'note': 'Doob generator validation objective must beat the zero-potential baseline unless fallback/diagnostic-only mode is explicitly chosen.',
        }
        if (bad_total or bad_per_row) and fallback_on_bad:
            rejected_opt=dict(opt)
            reason = 'validation_objective_not_better_than_null' if bad_total else 'validation_objective_per_row_too_small'
            print(f"[Doob] GNN rejected ({reason}); val={gate_val}, val_per_row={gate_val_per_row}, thresholds=({min_usable}, {min_usable_per_row}). Falling back to linear Doob potential.")
            theta,opt=_fit_linear(bank,train,rw,cfg)
            obj_tr,diag_tr=_objective_mask_linear(theta,bank,train,rw,cfg)
            obj_val,diag_val=(None,{}) if not val.any() else _objective_mask_linear(theta,bank,val,rw,cfg)
            rows,pos,neg,stats=_eval_groups_linear(theta,bank,rw,cfg)
            opt['fallback_reason']='gnn_' + reason
            opt['rejected_gnn_optimization_info']=rejected_opt
            model_name='linear'
            concavity='linear potential + exact enabled successors yields a concave generator likelihood; L2 regularization gives a unique fitted optimum in non-degenerate directions'
            gnn_meta={'rejected_gnn':{'reason':reason,'min_usable_val_objective':min_usable,'min_usable_val_objective_per_row':min_usable_per_row,'gated_val_objective':gate_val,'gated_val_objective_per_row':gate_val_per_row,'best_epoch':rejected_opt.get('best_epoch'),'epochs_ran':rejected_opt.get('epochs_ran'),'best_val_objective':rejected_opt.get('best_val_objective'),'final_val_objective':rejected_opt.get('final_val_objective'),'parameter_count':rejected_opt.get('parameter_count'),'graph_spec':extra.get('graph_spec') if isinstance(extra,dict) else None}}
        else:
            if bad_total or bad_per_row:
                reason = 'validation_objective_not_better_than_null' if bad_total else 'validation_objective_per_row_too_small'
                opt['validation_warning'] = reason
                print(f"[Doob] WARNING: GNN validation gate failed ({reason}); val={gate_val}, val_per_row={gate_val_per_row}, thresholds=({min_usable}, {min_usable_per_row}). Keeping GNN because fallback is disabled; downstream screening should treat this as diagnostic-only.")
            rows,pos,neg,stats=eval_gnn_groups(model, bank, rw, cfg)
            diag_tr=opt.get('train_diag',{}); diag_val=opt.get('val_diag',{})
            opt['model_note']='GNN weights are not embedded in report to avoid large JSON; rerun from tape to refit or persist externally if needed.'
            model_name='gnn_message_passing'
            concavity='nonconvex neural potential; exact CTMC generator likelihood is retained, but global concavity is not claimed'
            gnn_meta=extra
    else:
        theta,opt=_fit_linear(bank,train,rw,cfg)
        obj_tr,diag_tr=_objective_mask_linear(theta,bank,train,rw,cfg)
        obj_val,diag_val=(None,{}) if not val.any() else _objective_mask_linear(theta,bank,val,rw,cfg)
        rows,pos,neg,stats=_eval_groups_linear(theta,bank,rw,cfg)
        model_name='linear'
        concavity='linear potential + exact enabled successors yields a concave generator likelihood; L2 regularization gives a unique fitted optimum in non-degenerate directions'
        gnn_meta={}
    diag={'objective_type':'risk_weighted_exact_generator_likelihood','potential_model':model_name,'concavity':concavity,'n_paths_used':bank['n_paths_used'],'n_slices_used':bank['n_slices_used'],'n_enabled_transitions':bank['n_enabled_transitions'],'n_train_slices':int(train.sum()),'n_val_slices':int(val.sum()),'has_exact_enabled_successors':True,'raw_feature_names':bank.get('raw_feature_names',[]),'interaction_feature_meta':bank.get('interaction_feature_meta',{}),'gnn_meta':gnn_meta,'feature_scale_diagnostics':_feature_scale_diagnostics(bank),'risk_weight_ess':ess,'weighted_shortfall_mean':float(np.sum(pw*bank['shortfall'][:pw.size])) if pw.size else 0.0,'risk_weight_sensitivity':_risk_weight_sensitivity(bank,cfg),**bank.get('native_tape_diagnostics',{}),**stats,'train_diag':diag_tr,'val_diag':diag_val}
    res=DoobResult(True,'ok_doob_native_exact_generator','exact_event_successor_csr',str(cfg.get('risk_weight_mode','failure_shortfall')),float(cfg.get('risk_temperature',2.0)),bank['feature_names'],bank['group_names'],mu.astype(float).tolist(),sd.astype(float).tolist(),[] if model_name!='linear' else np.asarray(theta,dtype=float).tolist(),float(obj_tr if obj_tr is not None else opt.get('final_objective',0.0)),None if obj_val is None else float(obj_val),opt,diag,rows,pos,neg,{'elapsed_sec':float(time.perf_counter()-t0)},potential_model=model_name)
    return res.to_dict()
