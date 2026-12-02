"""Path-tape storage utilities with optional Doob-native CSR transition tape."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import json
import numpy as np

from .doob_tape import (
    DOOB_COMPACT_STATE_SCHEMA,
    DOOB_GRAPH_KBE_STATE_SCHEMA,
    DOOB_GRAPH_KBE_TAPE_SCHEMA,
    DOOB_GRAPH_KBE_TIME_DTYPE,
    DOOB_INTERFACE_TIME_DTYPE,
    DOOB_LEGACY_PARTIAL_STATE_SCHEMA,
    DOOB_TAPE_SCHEMA,
)
from .full_state_graph_contract import canonical_sha256

PATH_TAPE_FEATURE_DTYPE = np.float16
PATH_TAPE_EXPOSURE_DTYPE = np.float16
PATH_TAPE_DT_DTYPE = np.float16
PATH_TAPE_COUNT_DTYPE = np.uint8
PATH_TAPE_SCALAR_DTYPE = np.float32

@dataclass
class PathTapeSlice:
    features: np.ndarray
    delta_count_by_group: np.ndarray
    delta_exposure_by_group: np.ndarray
    dt: float
    def to_dict(self) -> dict[str, Any]:
        return {"features":np.asarray(self.features,dtype=PATH_TAPE_FEATURE_DTYPE),"delta_count_by_group":np.asarray(self.delta_count_by_group,dtype=PATH_TAPE_COUNT_DTYPE),"delta_exposure_by_group":np.asarray(self.delta_exposure_by_group,dtype=PATH_TAPE_EXPOSURE_DTYPE),"dt":float(self.dt)}

@dataclass
class PathTape:
    feature_names: list[str]
    group_names: list[str]
    shortfall: float
    success: float
    lateness: float
    slices: list[PathTapeSlice]
    def to_dict(self) -> dict[str, Any]:
        return make_path_tape_dict(feature_names=self.feature_names,group_names=self.group_names,shortfall=self.shortfall,success=bool(self.success),lateness=self.lateness,slices=[sl.to_dict() for sl in self.slices])

def _empty_2d(width:int,*,dtype=PATH_TAPE_FEATURE_DTYPE)->np.ndarray:
    return np.zeros((0,int(width)),dtype=dtype)

def _norm_doob(dtape:dict[str,Any]|None,n_slice:int,n_feat:int)->dict[str,Any]|None:
    if dtape is None: return None
    schema=str(dtape.get('schema','doob_transition_tape_v1'))
    is_v4=schema==DOOB_GRAPH_KBE_TAPE_SCHEMA
    off=np.asarray(dtape.get('enabled_offsets',np.zeros(n_slice+1)),dtype=np.int64).reshape(-1)
    if off.size!=n_slice+1: raise ValueError('doob enabled_offsets row count mismatch')
    m=int(off[-1]) if off.size else 0
    out={
        'doob_schema':schema,
        'doob_group_names':np.asarray(list(dtape.get('group_names',[])),dtype=np.str_),
        'doob_event_kind_names':np.asarray(list(dtape.get('event_kind_names',[])),dtype=np.str_),
        'doob_enabled_offsets':off,
        'doob_enabled_group_id':np.asarray(dtape.get('enabled_group_id',np.zeros(m)),dtype=np.int16).reshape(-1),
        'doob_enabled_event_kind':np.asarray(dtape.get('enabled_event_kind',np.zeros(m)),dtype=np.int16).reshape(-1),
        'doob_enabled_entity_id':np.asarray(dtape.get('enabled_entity_id',np.zeros(m)),dtype=np.int16).reshape(-1),
        'doob_enabled_rate':np.asarray(dtape.get('enabled_rate',np.zeros(m)),dtype=np.float32).reshape(-1),
        'doob_enabled_successor_features':np.asarray(dtape.get('enabled_successor_features',np.zeros((m,n_feat))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(m,n_feat),
        'doob_realized_local_index':np.asarray(dtape.get('realized_local_index',-np.ones(n_slice)),dtype=np.int16).reshape(-1),
        'doob_slice_t':np.asarray(dtape.get('slice_t',np.zeros(n_slice)),dtype=DOOB_GRAPH_KBE_TIME_DTYPE if is_v4 else np.float32).reshape(-1),
        'doob_recorded_mask':np.asarray(dtape.get('recorded_mask',np.zeros(n_slice)),dtype=np.uint8).reshape(-1),
    }
    if any(out[k].size!=m for k in ['doob_enabled_group_id','doob_enabled_event_kind','doob_enabled_entity_id','doob_enabled_rate']): raise ValueError('doob enabled array length mismatch')
    if out['doob_realized_local_index'].size!=n_slice: raise ValueError('doob realized length mismatch')
    if out['doob_slice_t'].size!=n_slice or out['doob_recorded_mask'].size!=n_slice: raise ValueError('doob slice metadata length mismatch')
    if is_v4 and np.any(
        (out['doob_recorded_mask']!=0)&(out['doob_recorded_mask']!=1)
    ): raise ValueError('v4 retained-row mask must contain only zero or one')
    if 'state_payload' in dtape:
        payload=np.asarray(dtape.get('state_payload',[]),dtype=np.str_).reshape(-1)
        if payload.size!=n_slice: raise ValueError('doob state_payload row count mismatch')
        out['doob_state_payload']=payload
    interface_kind=np.asarray(dtape.get('interface_kind',[]),dtype=np.int8).reshape(-1)
    interface_count=int(interface_kind.size)
    interface_pre_features=np.asarray(dtape.get('interface_pre_features',np.zeros((interface_count,n_feat))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(interface_count,n_feat)
    interface_post_features=np.asarray(dtape.get('interface_post_features',np.zeros((interface_count,n_feat))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(interface_count,n_feat)
    interface_feature_mask=np.asarray(dtape.get('interface_feature_recorded_mask',np.zeros(interface_count)),dtype=np.uint8).reshape(-1)
    interface_fields={
        'doob_interface_t':np.asarray(dtape.get('interface_t',[]),dtype=DOOB_INTERFACE_TIME_DTYPE).reshape(-1),
        'doob_interface_kind':interface_kind,
        'doob_interface_entity_id':np.asarray(dtape.get('interface_entity_id',[]),dtype=np.int32).reshape(-1),
        'doob_interface_pre_state':np.asarray(dtape.get('interface_pre_state',[]),dtype=np.str_).reshape(-1),
        'doob_interface_post_state':np.asarray(dtape.get('interface_post_state',[]),dtype=np.str_).reshape(-1),
        'doob_interface_mapping_metadata':np.asarray(dtape.get('interface_mapping_metadata',[]),dtype=np.str_).reshape(-1),
    }
    if any(value.size!=interface_count for value in interface_fields.values()):
        raise ValueError('doob deterministic interface array length mismatch')
    if interface_feature_mask.size!=interface_count:
        raise ValueError('doob deterministic interface feature-mask length mismatch')
    out['doob_interface_kind_names']=np.asarray(list(dtape.get('interface_kind_names',[])),dtype=np.str_)
    out.update(interface_fields)
    out['doob_interface_pre_features']=interface_pre_features
    out['doob_interface_post_features']=interface_post_features
    out['doob_interface_feature_recorded_mask']=interface_feature_mask
    out['doob_n_interfaces']=interface_count
    # Optional compact Markov-state tape for exact action scoring.
    if 'state_offsets' in dtape:
        so=np.asarray(dtape.get('state_offsets'),dtype=np.int64).reshape(-1)
        if so.size!=n_slice+1: raise ValueError('doob state_offsets row count mismatch')
        r=int(so[-1]) if so.size else 0
        raw_encoding=str(np.asarray(dtape.get('state_encoding','compact_markov_v1')).item())
        n_done=np.asarray(dtape.get('state_n_done',np.zeros((n_slice,0))),dtype=np.uint16).reshape(n_slice,-1)
        if raw_encoding in {DOOB_COMPACT_STATE_SCHEMA,DOOB_GRAPH_KBE_STATE_SCHEMA}:
            required=['state_deadline_snapshot','state_deadline_processed','state_absorbing_failure']
            missing=[name for name in required if name not in dtape]
            if missing: raise ValueError(f'incomplete T0 state tape: missing {missing}')
            deadline_snapshot=np.asarray(dtape.get('state_deadline_snapshot'),dtype=np.int32).reshape(n_slice,-1)
            deadline_processed=np.asarray(dtape.get('state_deadline_processed'),dtype=np.uint8).reshape(n_slice,-1)
            absorbing=np.asarray(dtape.get('state_absorbing_failure'),dtype=np.uint8).reshape(-1)
            if deadline_snapshot.shape!=n_done.shape or deadline_processed.shape!=n_done.shape or absorbing.size!=n_slice:
                raise ValueError('incomplete T0 state tape: deadline history shape mismatch')
            normalized_encoding=raw_encoding
            partial=0
        elif raw_encoding in {'compact_markov_v1',DOOB_LEGACY_PARTIAL_STATE_SCHEMA}:
            normalized_encoding=DOOB_LEGACY_PARTIAL_STATE_SCHEMA
            partial=1
            deadline_snapshot=np.full(n_done.shape,-1,dtype=np.int32)
            deadline_processed=np.zeros(n_done.shape,dtype=np.uint8)
            absorbing=np.zeros(n_slice,dtype=np.uint8)
        else:
            raise ValueError(f'unsupported doob compact state encoding: {raw_encoding!r}')
        out.update({
            'doob_state_encoding':np.asarray(normalized_encoding,dtype=np.str_),
            'doob_state_partial':np.asarray(partial,dtype=np.uint8),
            'doob_state_offsets':so,
            'doob_state_job_id':np.asarray(dtape.get('state_job_id',np.zeros(r)),dtype=np.int32).reshape(-1),
            'doob_state_class_idx':np.asarray(dtape.get('state_class_idx',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_stage_pos':np.asarray(dtape.get('state_stage_pos',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_loc_kind':np.asarray(dtape.get('state_loc_kind',np.zeros(r)),dtype=np.int8).reshape(-1),
            'doob_state_stage_idx':np.asarray(dtape.get('state_stage_idx',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_aux_idx':np.asarray(dtape.get('state_aux_idx',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_slot_idx':np.asarray(dtape.get('state_slot_idx',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_phase_left':np.asarray(dtape.get('state_phase_left',np.zeros(r)),dtype=np.int16).reshape(-1),
            'doob_state_flag':np.asarray(dtape.get('state_flag',np.zeros(r)),dtype=np.int8).reshape(-1),
            'doob_state_ready_time':np.asarray(dtape.get('state_ready_time',np.zeros(r)),dtype=DOOB_GRAPH_KBE_TIME_DTYPE if is_v4 else np.float32).reshape(-1),
            'doob_state_n_done':n_done,
            'doob_state_deadline_snapshot':deadline_snapshot,
            'doob_state_deadline_processed':deadline_processed,
            'doob_state_absorbing_failure':absorbing,
            'doob_state_recorded_mask':np.asarray(dtape.get('state_recorded_mask',np.zeros(n_slice)),dtype=np.uint8).reshape(-1),
        })
        if any(out[name].size!=r for name in ['doob_state_job_id','doob_state_class_idx','doob_state_stage_pos','doob_state_loc_kind','doob_state_stage_idx','doob_state_aux_idx','doob_state_slot_idx','doob_state_phase_left','doob_state_flag','doob_state_ready_time']): raise ValueError('doob compact state array length mismatch')
        if out['doob_state_recorded_mask'].size!=n_slice: raise ValueError('doob compact state mask length mismatch')
        if is_v4:
            if normalized_encoding!=DOOB_GRAPH_KBE_STATE_SCHEMA:
                raise ValueError('v4 retained rows require full v3 current states')
            if np.any(
                (out['doob_state_recorded_mask']!=0)
                &(out['doob_state_recorded_mask']!=1)
            ):
                raise ValueError(
                    'v4 current-state mask must contain only zero or one'
                )
            if not np.array_equal(
                out['doob_state_recorded_mask'],out['doob_recorded_mask']
            ):
                raise ValueError(
                    'v4 current-state mask must equal the retained-row mask'
                )
    if is_v4:
        required_context=['graph_context_json','graph_context_sha256','path_calendar_json','path_calendar_sha256']
        missing_context=[name for name in required_context if name not in dtape]
        if missing_context: raise ValueError(f'v4 context/calendar fields missing: {missing_context}')
        graph_context_json=str(dtape['graph_context_json']); graph_context_sha=str(dtape['graph_context_sha256'])
        path_calendar_json=str(dtape['path_calendar_json']); path_calendar_sha=str(dtape['path_calendar_sha256'])
        for payload_text,supplied,label in [(graph_context_json,graph_context_sha,'graph_context'),(path_calendar_json,path_calendar_sha,'path_calendar')]:
            payload=json.loads(payload_text); embedded=str(payload.pop('sha256',''))
            if supplied!=embedded or canonical_sha256(payload)!=supplied: raise ValueError(f'v4 {label} sha256 mismatch')
        successor_offsets=np.asarray(dtape.get('successor_state_offsets',[]),dtype=np.int64).reshape(-1)
        if successor_offsets.size!=m+1 or (successor_offsets.size and int(successor_offsets[0])!=0): raise ValueError('v4 successor_state_offsets must align one record per enabled event')
        successor_row_count=int(successor_offsets[-1]) if successor_offsets.size else 0
        successor_encoding=str(np.asarray(dtape.get('successor_state_encoding','')).item())
        successor_mask=np.asarray(dtape.get('successor_state_recorded_mask',[]),dtype=np.uint8).reshape(-1)
        def successor_matrix(name,dtype,default):
            matrix=np.asarray(dtape.get(name,default),dtype=dtype)
            if matrix.ndim!=2 or matrix.shape[0]!=m: raise ValueError(f'v4 {name} row count mismatch')
            return matrix
        successor_n_done=successor_matrix('successor_state_n_done',np.uint16,np.zeros((m,0)))
        successor_deadline_snapshot=successor_matrix('successor_state_deadline_snapshot',np.int32,np.full((m,0),-1))
        successor_deadline_processed=successor_matrix('successor_state_deadline_processed',np.uint8,np.zeros((m,0)))
        successor_absorbing=np.asarray(dtape.get('successor_state_absorbing_failure',[]),dtype=np.uint8).reshape(-1)
        if successor_encoding!=DOOB_GRAPH_KBE_STATE_SCHEMA or successor_mask.size!=m or not np.all(successor_mask==1): raise ValueError('v4 requires one recorded v3 successor per enabled event')
        if successor_deadline_snapshot.shape!=successor_n_done.shape or successor_deadline_processed.shape!=successor_n_done.shape or successor_absorbing.size!=m: raise ValueError('v4 successor deadline history shape mismatch')
        if 'doob_state_n_done' in out and successor_n_done.shape[1]!=out['doob_state_n_done'].shape[1]: raise ValueError('v4 current/successor subclass dimensions differ')
        successor_columns={
            'job_id':np.asarray(dtape.get('successor_state_job_id',[]),dtype=np.int32).reshape(-1),
            'class_idx':np.asarray(dtape.get('successor_state_class_idx',[]),dtype=np.int16).reshape(-1),
            'stage_pos':np.asarray(dtape.get('successor_state_stage_pos',[]),dtype=np.int16).reshape(-1),
            'loc_kind':np.asarray(dtape.get('successor_state_loc_kind',[]),dtype=np.int8).reshape(-1),
            'stage_idx':np.asarray(dtape.get('successor_state_stage_idx',[]),dtype=np.int16).reshape(-1),
            'aux_idx':np.asarray(dtape.get('successor_state_aux_idx',[]),dtype=np.int16).reshape(-1),
            'slot_idx':np.asarray(dtape.get('successor_state_slot_idx',[]),dtype=np.int16).reshape(-1),
            'phase_left':np.asarray(dtape.get('successor_state_phase_left',[]),dtype=np.int16).reshape(-1),
            'flag':np.asarray(dtape.get('successor_state_flag',[]),dtype=np.int8).reshape(-1),
            'ready_time':np.asarray(dtape.get('successor_state_ready_time',[]),dtype=DOOB_GRAPH_KBE_TIME_DTYPE).reshape(-1),
        }
        if any(value.size!=successor_row_count for value in successor_columns.values()): raise ValueError('v4 successor state array length mismatch')
        out.update({
            'doob_graph_context_json':graph_context_json,
            'doob_graph_context_sha256':graph_context_sha,
            'doob_path_calendar_json':path_calendar_json,
            'doob_path_calendar_sha256':path_calendar_sha,
            'doob_successor_state_encoding':np.asarray(successor_encoding,dtype=np.str_),
            'doob_successor_state_partial':np.asarray(0,dtype=np.uint8),
            'doob_successor_state_offsets':successor_offsets,
            **{f'doob_successor_state_{name}':value for name,value in successor_columns.items()},
            'doob_successor_state_n_done':successor_n_done,
            'doob_successor_state_deadline_snapshot':successor_deadline_snapshot,
            'doob_successor_state_deadline_processed':successor_deadline_processed,
            'doob_successor_state_absorbing_failure':successor_absorbing,
            'doob_successor_state_recorded_mask':successor_mask,
        })
    return out

def make_compact_path_tape_dict(*,feature_names:list[str],group_names:list[str],shortfall:float,success:bool,lateness:float,slice_features:np.ndarray,slice_delta_counts:np.ndarray,slice_delta_exposures:np.ndarray,slice_dt:np.ndarray,doob_transition_tape:dict[str,Any]|None=None)->dict[str,Any]:
    feature_names=list(feature_names); group_names=list(group_names); nf=len(feature_names); ng=len(group_names)
    feat=np.asarray(slice_features,dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,nf) if nf>0 else _empty_2d(0)
    cnt=np.asarray(slice_delta_counts,dtype=PATH_TAPE_COUNT_DTYPE).reshape(-1,ng) if ng>0 else _empty_2d(0,dtype=PATH_TAPE_COUNT_DTYPE)
    exp=np.asarray(slice_delta_exposures,dtype=PATH_TAPE_EXPOSURE_DTYPE).reshape(-1,ng) if ng>0 else _empty_2d(0,dtype=PATH_TAPE_EXPOSURE_DTYPE)
    dt=np.asarray(slice_dt,dtype=PATH_TAPE_DT_DTYPE).reshape(-1)
    n=int(max(feat.shape[0],cnt.shape[0],exp.shape[0],dt.shape[0]))
    if feat.shape[0]!=n: feat=np.zeros((n,nf),dtype=PATH_TAPE_FEATURE_DTYPE) if feat.shape[0]==0 else (_ for _ in ()).throw(ValueError('slice_features row count mismatch'))
    if cnt.shape[0]!=n: cnt=np.zeros((n,ng),dtype=PATH_TAPE_COUNT_DTYPE) if cnt.shape[0]==0 else (_ for _ in ()).throw(ValueError('slice_counts row count mismatch'))
    if exp.shape[0]!=n: exp=np.zeros((n,ng),dtype=PATH_TAPE_EXPOSURE_DTYPE) if exp.shape[0]==0 else (_ for _ in ()).throw(ValueError('slice_exposures row count mismatch'))
    if dt.shape[0]!=n: dt=np.zeros(n,dtype=PATH_TAPE_DT_DTYPE) if dt.shape[0]==0 else (_ for _ in ()).throw(ValueError('slice_dt row count mismatch'))
    out={'feature_names':feature_names,'group_names':group_names,'shortfall':float(shortfall),'success':1.0 if bool(success) else 0.0,'lateness':float(lateness),'slice_features':feat,'slice_delta_counts':cnt,'slice_delta_exposures':exp,'slice_dt':dt,'slice_count':n}
    dn=_norm_doob(doob_transition_tape,n,nf)
    if dn is not None: out.update(dn)
    return out

def make_path_tape_dict(*,feature_names:list[str],group_names:list[str],shortfall:float,success:bool,lateness:float,slices:list[dict[str,Any]])->dict[str,Any]:
    nf=len(feature_names); ng=len(group_names); fr=[]; cr=[]; er=[]; dr=[]
    for sl in slices:
        fr.append(np.asarray(sl['features'],dtype=PATH_TAPE_FEATURE_DTYPE).reshape(nf)); cr.append(np.asarray(sl['delta_count_by_group'],dtype=PATH_TAPE_COUNT_DTYPE).reshape(ng)); er.append(np.asarray(sl['delta_exposure_by_group'],dtype=PATH_TAPE_EXPOSURE_DTYPE).reshape(ng)); dr.append(float(sl.get('dt',0.0)))
    return make_compact_path_tape_dict(feature_names=feature_names,group_names=group_names,shortfall=shortfall,success=success,lateness=lateness,slice_features=np.vstack(fr) if fr else _empty_2d(nf),slice_delta_counts=np.vstack(cr) if cr else _empty_2d(ng,dtype=PATH_TAPE_COUNT_DTYPE),slice_delta_exposures=np.vstack(er) if er else _empty_2d(ng,dtype=PATH_TAPE_EXPOSURE_DTYPE),slice_dt=np.asarray(dr,dtype=PATH_TAPE_DT_DTYPE))

def iter_path_tape_slices(path_tape:dict[str,Any]):
    if 'slice_features' in path_tape:
        feat=np.asarray(path_tape.get('slice_features'),dtype=float); cnt=np.asarray(path_tape.get('slice_delta_counts'),dtype=float); exp=np.asarray(path_tape.get('slice_delta_exposures'),dtype=float); dt=np.asarray(path_tape.get('slice_dt',np.zeros(feat.shape[0])),dtype=float).reshape(-1)
        n=int(min(feat.shape[0],cnt.shape[0],exp.shape[0],dt.shape[0] if dt.size else feat.shape[0]))
        for i in range(n): yield feat[i],cnt[i],exp[i],float(dt[i]) if dt.size else 0.0
        return
    for sl in path_tape.get('slices',[]): yield np.asarray(sl['features'],dtype=float),np.asarray(sl['delta_count_by_group'],dtype=float),np.asarray(sl['delta_exposure_by_group'],dtype=float),float(sl.get('dt',0.0))

def path_tape_count(path_tapes:Any)->int:
    if path_tapes is None: return 0
    if isinstance(path_tapes,dict) and str(path_tapes.get('storage','')).lower()=='composite': return int(sum(int(component.get('limit',path_tape_count(component.get('path_tapes')))) for component in path_tapes.get('components',[])))
    if isinstance(path_tapes,dict) and str(path_tapes.get('storage','')).lower()=='npz_shards': return int(path_tapes.get('n_paths',0))
    if isinstance(path_tapes,(list,tuple)): return len(path_tapes)
    return 0

def compose_path_tape_collections(components:dict[str,dict[str,Any]])->dict[str,Any]:
    rows=[]
    for design_id,spec in components.items():
        path_tapes=spec.get('path_tapes'); available=path_tape_count(path_tapes); limit=int(spec.get('limit',available))
        if limit<0 or limit>available: raise ValueError(f'invalid path-tape quota for {design_id}: {limit}/{available}')
        rows.append({'resource_design_id':str(design_id),'path_tapes':path_tapes,'limit':limit})
    return {'storage':'composite','components':rows,'n_paths':int(sum(row['limit'] for row in rows))}

def project_path_tape_features(path_tapes:Any,target_feature_names:list[str])->list[dict[str,Any]]:
    """Project complete in-memory tapes while preserving transition/state identity."""
    if not isinstance(path_tapes,(list,tuple)):
        raise TypeError('feature projection currently requires in-memory path tapes')
    target=[str(name) for name in target_feature_names]
    projected=[]
    for tape in path_tapes:
        source=[str(name) for name in tape.get('feature_names',[])]
        index={name:i for i,name in enumerate(source)}
        missing=[name for name in target if name not in index]
        if missing:
            raise KeyError(f'missing projected path-tape features: {missing[:5]}')
        columns=np.asarray([index[name] for name in target],dtype=np.int64)
        row=dict(tape)
        row['feature_names']=list(target)
        current=np.asarray(tape.get('slice_features',np.zeros((0,len(source)))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,len(source))
        row['slice_features']=current[:,columns].astype(PATH_TAPE_FEATURE_DTYPE,copy=True)
        if 'doob_enabled_successor_features' in tape:
            successor=np.asarray(tape.get('doob_enabled_successor_features'),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,len(source))
            row['doob_enabled_successor_features']=successor[:,columns].astype(PATH_TAPE_FEATURE_DTYPE,copy=True)
        if 'doob_interface_pre_features' in tape:
            pre=np.asarray(tape.get('doob_interface_pre_features'),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,len(source))
            post=np.asarray(tape.get('doob_interface_post_features'),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,len(source))
            row['doob_interface_pre_features']=pre[:,columns].astype(PATH_TAPE_FEATURE_DTYPE,copy=True)
            row['doob_interface_post_features']=post[:,columns].astype(PATH_TAPE_FEATURE_DTYPE,copy=True)
        projected.append(row)
    return projected

def pack_path_tapes(path_tapes:list[dict[str,Any]])->dict[str,Any]:
    if not path_tapes:
        raise ValueError('path_tapes 为空，无法打包。')
    feature_names=list(path_tapes[0].get('feature_names',[]))
    group_names=list(path_tapes[0].get('group_names',[]))
    feature_count=len(feature_names); group_count=len(group_names)
    any_doob=any('doob_enabled_offsets' in tape for tape in path_tapes)
    any_compact=any('doob_state_offsets' in tape for tape in path_tapes)
    any_payload=any(
        any(str(value) for value in np.asarray(tape.get('doob_state_payload',[]),dtype=np.str_).reshape(-1).tolist())
        for tape in path_tapes
    )

    features=[]; counts=[]; exposures=[]; durations=[]; path_offsets=[0]
    shortfall=[]; success=[]; lateness=[]
    doob_offsets=[0]; doob_group=[]; doob_kind=[]; doob_entity=[]; doob_rate=[]
    doob_successor=[]; doob_realized=[]; doob_times=[]; doob_mask=[]; payloads=[]
    doob_schemas=set(); doob_group_names=None; doob_kind_names=None
    state_offsets=[0]
    state_rows={name:[] for name in ['job_id','class_idx','stage_pos','loc_kind','stage_idx','aux_idx','slot_idx','phase_left','flag','ready_time']}
    state_n_done=[]; state_deadline_snapshot=[]; state_deadline_processed=[]
    state_absorbing=[]; state_masks=[]; state_encodings=set()
    graph_context_json=[]; graph_context_sha=[]; path_calendar_json=[]; path_calendar_sha=[]
    successor_state_offsets=[0]
    successor_state_rows={name:[] for name in ['job_id','class_idx','stage_pos','loc_kind','stage_idx','aux_idx','slot_idx','phase_left','flag','ready_time']}
    successor_state_n_done=[]; successor_state_deadline_snapshot=[]; successor_state_deadline_processed=[]
    successor_state_absorbing=[]; successor_state_masks=[]; successor_state_encodings=set()
    interface_offsets=[0]; interface_kind=[]; interface_times=[]; interface_entities=[]
    interface_pre=[]; interface_post=[]; interface_pre_features=[]; interface_post_features=[]
    interface_feature_masks=[]; interface_metadata=[]; interface_kind_names=None

    for tape in path_tapes:
        if list(tape.get('feature_names',[]))!=feature_names or list(tape.get('group_names',[]))!=group_names:
            raise ValueError('path tape feature/group schemas differ')
        shortfall.append(float(tape.get('shortfall',0.0)))
        success.append(float(tape.get('success',0.0)))
        lateness.append(float(tape.get('lateness',0.0)))
        slice_features=np.asarray(tape.get('slice_features',np.zeros((0,feature_count))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(-1,feature_count)
        slice_counts=np.asarray(tape.get('slice_delta_counts',np.zeros((0,group_count))),dtype=PATH_TAPE_COUNT_DTYPE).reshape(-1,group_count)
        slice_exposures=np.asarray(tape.get('slice_delta_exposures',np.zeros((0,group_count))),dtype=PATH_TAPE_EXPOSURE_DTYPE).reshape(-1,group_count)
        slice_dt=np.asarray(tape.get('slice_dt',np.zeros(slice_features.shape[0])),dtype=PATH_TAPE_DT_DTYPE).reshape(-1)
        slice_count=int(slice_features.shape[0])
        if slice_counts.shape[0]!=slice_count or slice_exposures.shape[0]!=slice_count or slice_dt.size!=slice_count:
            raise ValueError('path tape 切片长度不一致，无法打包。')
        features.append(slice_features); counts.append(slice_counts); exposures.append(slice_exposures); durations.append(slice_dt)
        path_offsets.append(path_offsets[-1]+slice_count)

        if not any_doob:
            continue
        local_offsets=np.asarray(tape.get('doob_enabled_offsets',np.zeros(slice_count+1)),dtype=np.int64).reshape(-1)
        if local_offsets.size!=slice_count+1:
            raise ValueError('doob enabled offsets length mismatch')
        enabled_count=int(local_offsets[-1])
        local_doob_schema=str(np.asarray(tape.get('doob_schema','doob_transition_tape_v1')).item())
        local_is_v4=local_doob_schema==DOOB_GRAPH_KBE_TAPE_SCHEMA
        doob_group.append(np.asarray(tape.get('doob_enabled_group_id',np.zeros(enabled_count)),dtype=np.int16).reshape(-1))
        doob_kind.append(np.asarray(tape.get('doob_enabled_event_kind',np.zeros(enabled_count)),dtype=np.int16).reshape(-1))
        doob_entity.append(np.asarray(tape.get('doob_enabled_entity_id',np.zeros(enabled_count)),dtype=np.int16).reshape(-1))
        doob_rate.append(np.asarray(tape.get('doob_enabled_rate',np.zeros(enabled_count)),dtype=np.float32).reshape(-1))
        doob_successor.append(np.asarray(tape.get('doob_enabled_successor_features',np.zeros((enabled_count,feature_count))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(enabled_count,feature_count))
        doob_realized.append(np.asarray(tape.get('doob_realized_local_index',-np.ones(slice_count)),dtype=np.int16).reshape(-1))
        doob_times.append(np.asarray(tape.get('doob_slice_t',np.zeros(slice_count)),dtype=DOOB_GRAPH_KBE_TIME_DTYPE if local_is_v4 else np.float32).reshape(-1))
        doob_mask.append(np.asarray(tape.get('doob_recorded_mask',np.zeros(slice_count)),dtype=np.uint8).reshape(-1))
        base=doob_offsets[-1]
        doob_offsets.extend(base+int(value) for value in local_offsets[1:])
        if 'doob_enabled_offsets' in tape:
            doob_schemas.add(local_doob_schema)
            doob_group_names=np.asarray(tape.get('doob_group_names',[]),dtype=np.str_)
            doob_kind_names=np.asarray(tape.get('doob_event_kind_names',[]),dtype=np.str_)

        if any_payload:
            local_payload=np.asarray(tape.get('doob_state_payload',np.full(slice_count,'')),dtype=np.str_).reshape(-1)
            if local_payload.size!=slice_count:
                raise ValueError('doob state payload length mismatch')
            payloads.append(local_payload)

        if any_compact:
            if 'doob_state_offsets' in tape:
                local_state_offsets=np.asarray(tape.get('doob_state_offsets'),dtype=np.int64).reshape(-1)
                if local_state_offsets.size!=slice_count+1:
                    raise ValueError('compact state offsets length mismatch')
                row_low=int(local_state_offsets[0]); row_high=int(local_state_offsets[-1]); state_base=state_offsets[-1]
                state_offsets.extend(state_base+int(value-row_low) for value in local_state_offsets[1:])
                mapping={'job_id':'doob_state_job_id','class_idx':'doob_state_class_idx','stage_pos':'doob_state_stage_pos','loc_kind':'doob_state_loc_kind','stage_idx':'doob_state_stage_idx','aux_idx':'doob_state_aux_idx','slot_idx':'doob_state_slot_idx','phase_left':'doob_state_phase_left','flag':'doob_state_flag','ready_time':'doob_state_ready_time'}
                for name,source in mapping.items():
                    state_rows[name].append(np.asarray(tape.get(source,[]))[row_low:row_high])
                state_n_done.append(np.asarray(tape.get('doob_state_n_done',np.zeros((slice_count,0))),dtype=np.uint16).reshape(slice_count,-1))
                state_deadline_snapshot.append(np.asarray(tape.get('doob_state_deadline_snapshot',np.full((slice_count,0),-1)),dtype=np.int32).reshape(slice_count,-1))
                state_deadline_processed.append(np.asarray(tape.get('doob_state_deadline_processed',np.zeros((slice_count,0))),dtype=np.uint8).reshape(slice_count,-1))
                state_absorbing.append(np.asarray(tape.get('doob_state_absorbing_failure',np.zeros(slice_count)),dtype=np.uint8).reshape(-1))
                state_masks.append(np.asarray(tape.get('doob_state_recorded_mask',np.zeros(slice_count)),dtype=np.uint8).reshape(-1))
                state_encodings.add(str(np.asarray(tape.get('doob_state_encoding',DOOB_LEGACY_PARTIAL_STATE_SCHEMA)).item()))
            else:
                state_offsets.extend([state_offsets[-1]]*slice_count)
                state_n_done.append(np.zeros((slice_count,0),dtype=np.uint16))
                state_deadline_snapshot.append(np.full((slice_count,0),-1,dtype=np.int32))
                state_deadline_processed.append(np.zeros((slice_count,0),dtype=np.uint8))
                state_absorbing.append(np.zeros(slice_count,dtype=np.uint8))
                state_masks.append(np.zeros(slice_count,dtype=np.uint8))

        if local_is_v4:
            for key,target in [('doob_graph_context_json',graph_context_json),('doob_graph_context_sha256',graph_context_sha),('doob_path_calendar_json',path_calendar_json),('doob_path_calendar_sha256',path_calendar_sha)]:
                if key not in tape: raise ValueError(f'v4 path tape missing {key}')
                target.append(str(tape[key]))
            local_successor_offsets=np.asarray(tape.get('doob_successor_state_offsets',[]),dtype=np.int64).reshape(-1)
            if local_successor_offsets.size!=enabled_count+1: raise ValueError('v4 successor offsets length mismatch')
            successor_row_low=int(local_successor_offsets[0]); successor_row_high=int(local_successor_offsets[-1]); successor_state_base=successor_state_offsets[-1]
            successor_state_offsets.extend(successor_state_base+int(value-successor_row_low) for value in local_successor_offsets[1:])
            successor_mapping={'job_id':'doob_successor_state_job_id','class_idx':'doob_successor_state_class_idx','stage_pos':'doob_successor_state_stage_pos','loc_kind':'doob_successor_state_loc_kind','stage_idx':'doob_successor_state_stage_idx','aux_idx':'doob_successor_state_aux_idx','slot_idx':'doob_successor_state_slot_idx','phase_left':'doob_successor_state_phase_left','flag':'doob_successor_state_flag','ready_time':'doob_successor_state_ready_time'}
            for name,source in successor_mapping.items():
                successor_state_rows[name].append(np.asarray(tape.get(source,[]))[successor_row_low:successor_row_high])
            for source,dtype,target in [('doob_successor_state_n_done',np.uint16,successor_state_n_done),('doob_successor_state_deadline_snapshot',np.int32,successor_state_deadline_snapshot),('doob_successor_state_deadline_processed',np.uint8,successor_state_deadline_processed)]:
                matrix=np.asarray(tape.get(source,np.zeros((enabled_count,0))),dtype=dtype)
                if matrix.ndim!=2 or matrix.shape[0]!=enabled_count: raise ValueError(f'v4 {source} row count mismatch')
                target.append(matrix)
            successor_state_absorbing.append(np.asarray(tape.get('doob_successor_state_absorbing_failure',[]),dtype=np.uint8).reshape(-1))
            successor_state_masks.append(np.asarray(tape.get('doob_successor_state_recorded_mask',[]),dtype=np.uint8).reshape(-1))
            successor_state_encodings.add(str(np.asarray(tape.get('doob_successor_state_encoding','')).item()))

        local_interface_kind=np.asarray(tape.get('doob_interface_kind',[]),dtype=np.int8).reshape(-1)
        interface_count=int(local_interface_kind.size)
        interface_offsets.append(interface_offsets[-1]+interface_count)
        if interface_count:
            interface_kind.append(local_interface_kind)
            interface_times.append(np.asarray(tape.get('doob_interface_t',[]),dtype=DOOB_INTERFACE_TIME_DTYPE).reshape(interface_count))
            interface_entities.append(np.asarray(tape.get('doob_interface_entity_id',[]),dtype=np.int32).reshape(interface_count))
            interface_pre.append(np.asarray(tape.get('doob_interface_pre_state',[]),dtype=np.str_).reshape(interface_count))
            interface_post.append(np.asarray(tape.get('doob_interface_post_state',[]),dtype=np.str_).reshape(interface_count))
            interface_pre_features.append(np.asarray(tape.get('doob_interface_pre_features',np.zeros((interface_count,feature_count))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(interface_count,feature_count))
            interface_post_features.append(np.asarray(tape.get('doob_interface_post_features',np.zeros((interface_count,feature_count))),dtype=PATH_TAPE_FEATURE_DTYPE).reshape(interface_count,feature_count))
            interface_feature_masks.append(np.asarray(tape.get('doob_interface_feature_recorded_mask',np.zeros(interface_count)),dtype=np.uint8).reshape(interface_count))
            interface_metadata.append(np.asarray(tape.get('doob_interface_mapping_metadata',[]),dtype=np.str_).reshape(interface_count))
            interface_kind_names=np.asarray(tape.get('doob_interface_kind_names',[]),dtype=np.str_)

    output={'feature_names':np.asarray(feature_names,dtype=np.str_),'group_names':np.asarray(group_names,dtype=np.str_),'path_offsets':np.asarray(path_offsets,dtype=np.int64),'shortfall':np.asarray(shortfall,dtype=PATH_TAPE_SCALAR_DTYPE),'success':np.asarray(success,dtype=np.uint8),'lateness':np.asarray(lateness,dtype=PATH_TAPE_SCALAR_DTYPE),'slice_features':np.vstack(features) if features else np.zeros((0,feature_count),dtype=PATH_TAPE_FEATURE_DTYPE),'slice_delta_counts':np.vstack(counts) if counts else np.zeros((0,group_count),dtype=PATH_TAPE_COUNT_DTYPE),'slice_delta_exposures':np.vstack(exposures) if exposures else np.zeros((0,group_count),dtype=PATH_TAPE_EXPOSURE_DTYPE),'slice_dt':np.concatenate(durations) if durations else np.zeros(0,dtype=PATH_TAPE_DT_DTYPE)}
    if not any_doob:
        return output
    if len(doob_schemas)>1:
        raise ValueError(f'cannot pack mixed doob tape schemas: {sorted(doob_schemas)}')
    doob_schema=next(iter(doob_schemas),DOOB_TAPE_SCHEMA)
    doob_time_dtype=DOOB_GRAPH_KBE_TIME_DTYPE if doob_schema==DOOB_GRAPH_KBE_TAPE_SCHEMA else np.float32
    output.update({
        'doob_schema':np.asarray(doob_schema,dtype=np.str_),
        'doob_group_names':np.asarray([] if doob_group_names is None else doob_group_names,dtype=np.str_),
        'doob_event_kind_names':np.asarray([] if doob_kind_names is None else doob_kind_names,dtype=np.str_),
        'doob_enabled_offsets':np.asarray(doob_offsets,dtype=np.int64),
        'doob_enabled_group_id':np.concatenate(doob_group).astype(np.int16,copy=False) if doob_group else np.zeros(0,dtype=np.int16),
        'doob_enabled_event_kind':np.concatenate(doob_kind).astype(np.int16,copy=False) if doob_kind else np.zeros(0,dtype=np.int16),
        'doob_enabled_entity_id':np.concatenate(doob_entity).astype(np.int16,copy=False) if doob_entity else np.zeros(0,dtype=np.int16),
        'doob_enabled_rate':np.concatenate(doob_rate).astype(np.float32,copy=False) if doob_rate else np.zeros(0,dtype=np.float32),
        'doob_enabled_successor_features':np.vstack(doob_successor).astype(PATH_TAPE_FEATURE_DTYPE,copy=False) if doob_successor else np.zeros((0,feature_count),dtype=PATH_TAPE_FEATURE_DTYPE),
        'doob_realized_local_index':np.concatenate(doob_realized).astype(np.int16,copy=False) if doob_realized else np.zeros(0,dtype=np.int16),
        'doob_slice_t':np.concatenate(doob_times).astype(doob_time_dtype,copy=False) if doob_times else np.zeros(0,dtype=doob_time_dtype),
        'doob_recorded_mask':np.concatenate(doob_mask).astype(np.uint8,copy=False) if doob_mask else np.zeros(0,dtype=np.uint8),
        'doob_interface_offsets':np.asarray(interface_offsets,dtype=np.int64),
        'doob_interface_kind_names':np.asarray([] if interface_kind_names is None else interface_kind_names,dtype=np.str_),
        'doob_interface_kind':np.concatenate(interface_kind).astype(np.int8,copy=False) if interface_kind else np.zeros(0,dtype=np.int8),
        'doob_interface_t':np.concatenate(interface_times).astype(DOOB_INTERFACE_TIME_DTYPE,copy=False) if interface_times else np.zeros(0,dtype=DOOB_INTERFACE_TIME_DTYPE),
        'doob_interface_entity_id':np.concatenate(interface_entities).astype(np.int32,copy=False) if interface_entities else np.zeros(0,dtype=np.int32),
        'doob_interface_pre_state':np.concatenate(interface_pre).astype(np.str_) if interface_pre else np.zeros(0,dtype=np.str_),
        'doob_interface_post_state':np.concatenate(interface_post).astype(np.str_) if interface_post else np.zeros(0,dtype=np.str_),
        'doob_interface_mapping_metadata':np.concatenate(interface_metadata).astype(np.str_) if interface_metadata else np.zeros(0,dtype=np.str_),
    })
    output.update({'doob_interface_pre_features':np.vstack(interface_pre_features).astype(PATH_TAPE_FEATURE_DTYPE,copy=False) if interface_pre_features else np.zeros((0,feature_count),dtype=PATH_TAPE_FEATURE_DTYPE),'doob_interface_post_features':np.vstack(interface_post_features).astype(PATH_TAPE_FEATURE_DTYPE,copy=False) if interface_post_features else np.zeros((0,feature_count),dtype=PATH_TAPE_FEATURE_DTYPE),'doob_interface_feature_recorded_mask':np.concatenate(interface_feature_masks).astype(np.uint8,copy=False) if interface_feature_masks else np.zeros(0,dtype=np.uint8)})
    if any_payload:
        output['doob_state_payload']=np.concatenate(payloads).astype(np.str_)
    if any_compact:
        if len(state_encodings)>1:
            raise ValueError(f'cannot pack mixed compact state encodings: {sorted(state_encodings)}')
        state_encoding=next(iter(state_encodings),DOOB_LEGACY_PARTIAL_STATE_SCHEMA)
        def concatenate_rows(name,dtype):
            values=state_rows[name]
            return np.concatenate(values).astype(dtype,copy=False) if values else np.zeros(0,dtype=dtype)
        def pad_state_matrices(matrices,dtype,fill):
            columns=max((matrix.shape[1] for matrix in matrices),default=0)
            result=np.full((len(state_offsets)-1,columns),fill,dtype=dtype); cursor=0
            for matrix in matrices:
                rows=matrix.shape[0]
                if rows and matrix.shape[1]: result[cursor:cursor+rows,:matrix.shape[1]]=matrix
                cursor+=rows
            return result
        output.update({'doob_state_encoding':np.asarray(state_encoding,dtype=np.str_),'doob_state_partial':np.asarray(int(state_encoding==DOOB_LEGACY_PARTIAL_STATE_SCHEMA),dtype=np.uint8),'doob_state_offsets':np.asarray(state_offsets,dtype=np.int64),'doob_state_job_id':concatenate_rows('job_id',np.int32),'doob_state_class_idx':concatenate_rows('class_idx',np.int16),'doob_state_stage_pos':concatenate_rows('stage_pos',np.int16),'doob_state_loc_kind':concatenate_rows('loc_kind',np.int8),'doob_state_stage_idx':concatenate_rows('stage_idx',np.int16),'doob_state_aux_idx':concatenate_rows('aux_idx',np.int16),'doob_state_slot_idx':concatenate_rows('slot_idx',np.int16),'doob_state_phase_left':concatenate_rows('phase_left',np.int16),'doob_state_flag':concatenate_rows('flag',np.int8),'doob_state_ready_time':concatenate_rows('ready_time',doob_time_dtype),'doob_state_n_done':pad_state_matrices(state_n_done,np.uint16,0),'doob_state_deadline_snapshot':pad_state_matrices(state_deadline_snapshot,np.int32,-1),'doob_state_deadline_processed':pad_state_matrices(state_deadline_processed,np.uint8,0),'doob_state_absorbing_failure':np.concatenate(state_absorbing).astype(np.uint8,copy=False),'doob_state_recorded_mask':np.concatenate(state_masks).astype(np.uint8,copy=False)})
    if doob_schema==DOOB_GRAPH_KBE_TAPE_SCHEMA:
        total_enabled=int(doob_offsets[-1])
        if len(graph_context_json)!=len(path_tapes) or len(path_calendar_json)!=len(path_tapes): raise ValueError('v4 requires one context and calendar per path')
        if len(successor_state_offsets)!=total_enabled+1: raise ValueError('v4 packed successor offsets do not match enabled events')
        if successor_state_encodings!={DOOB_GRAPH_KBE_STATE_SCHEMA}: raise ValueError('v4 successor state encoding mismatch')
        def concatenate_successor_rows(name,dtype):
            values=successor_state_rows[name]
            return np.concatenate(values).astype(dtype,copy=False) if values else np.zeros(0,dtype=dtype)
        def stack_successor_matrices(matrices,dtype):
            if not matrices: return np.zeros((0,0),dtype=dtype)
            columns={matrix.shape[1] for matrix in matrices}
            if len(columns)!=1: raise ValueError('v4 successor subclass dimensions differ across paths')
            return np.vstack(matrices).astype(dtype,copy=False)
        successor_absorbing=np.concatenate(successor_state_absorbing).astype(np.uint8,copy=False) if successor_state_absorbing else np.zeros(0,dtype=np.uint8)
        successor_masks=np.concatenate(successor_state_masks).astype(np.uint8,copy=False) if successor_state_masks else np.zeros(0,dtype=np.uint8)
        if successor_absorbing.size!=total_enabled or successor_masks.size!=total_enabled or not np.all(successor_masks==1): raise ValueError('v4 requires exactly one complete successor per enabled event')
        output.update({
            'doob_graph_context_json':np.asarray(graph_context_json,dtype=np.str_),
            'doob_graph_context_sha256':np.asarray(graph_context_sha,dtype=np.str_),
            'doob_path_calendar_json':np.asarray(path_calendar_json,dtype=np.str_),
            'doob_path_calendar_sha256':np.asarray(path_calendar_sha,dtype=np.str_),
            'doob_successor_state_encoding':np.asarray(DOOB_GRAPH_KBE_STATE_SCHEMA,dtype=np.str_),
            'doob_successor_state_partial':np.asarray(0,dtype=np.uint8),
            'doob_successor_state_offsets':np.asarray(successor_state_offsets,dtype=np.int64),
            'doob_successor_state_job_id':concatenate_successor_rows('job_id',np.int32),
            'doob_successor_state_class_idx':concatenate_successor_rows('class_idx',np.int16),
            'doob_successor_state_stage_pos':concatenate_successor_rows('stage_pos',np.int16),
            'doob_successor_state_loc_kind':concatenate_successor_rows('loc_kind',np.int8),
            'doob_successor_state_stage_idx':concatenate_successor_rows('stage_idx',np.int16),
            'doob_successor_state_aux_idx':concatenate_successor_rows('aux_idx',np.int16),
            'doob_successor_state_slot_idx':concatenate_successor_rows('slot_idx',np.int16),
            'doob_successor_state_phase_left':concatenate_successor_rows('phase_left',np.int16),
            'doob_successor_state_flag':concatenate_successor_rows('flag',np.int8),
            'doob_successor_state_ready_time':concatenate_successor_rows('ready_time',DOOB_GRAPH_KBE_TIME_DTYPE),
            'doob_successor_state_n_done':stack_successor_matrices(successor_state_n_done,np.uint16),
            'doob_successor_state_deadline_snapshot':stack_successor_matrices(successor_state_deadline_snapshot,np.int32),
            'doob_successor_state_deadline_processed':stack_successor_matrices(successor_state_deadline_processed,np.uint8),
            'doob_successor_state_absorbing_failure':successor_absorbing,
            'doob_successor_state_recorded_mask':successor_masks,
        })
    return output

def write_path_tape_shard(path_tapes:list[dict[str,Any]],file_path:str|Any)->dict[str,Any]:
    file_path=str(file_path); packed=pack_path_tapes(path_tapes); np.savez(file_path,**packed)
    meta={'path':file_path,'n_paths':len(path_tapes),'n_slices':int(packed['slice_features'].shape[0]),'feature_dim':int(packed['slice_features'].shape[1]) if packed['slice_features'].ndim==2 else 0,'group_dim':int(packed['slice_delta_counts'].shape[1]) if packed['slice_delta_counts'].ndim==2 else 0}
    if 'doob_enabled_offsets' in packed: meta.update({'doob_native':True,'doob_enabled_transitions':int(np.asarray(packed['doob_enabled_offsets'])[-1]),'doob_recorded_slices':int(np.asarray(packed.get('doob_recorded_mask',[]),dtype=np.uint8).sum())})
    return meta

def load_path_tape_shard(file_path:str|Any)->dict[str,Any]:
    with np.load(str(file_path),allow_pickle=False) as data: return {k:data[k] for k in data.files}

def iter_path_tape_records(path_tapes:Any):
    if isinstance(path_tapes,dict) and str(path_tapes.get('storage','')).lower()=='composite':
        path_counter=0
        for component in path_tapes.get('components',[]):
            design_id=str(component.get('resource_design_id',''))
            limit=int(component.get('limit',path_tape_count(component.get('path_tapes'))))
            used=0
            for _local_pid,tape in iter_path_tape_records(component.get('path_tapes')):
                if used>=limit:
                    break
                record=dict(tape); record['resource_design_id']=design_id; record['split_group_id']=used
                yield path_counter,record
                path_counter+=1; used+=1
            if used!=limit:
                raise ValueError(f'composite path-tape component {design_id!r} yielded {used}/{limit} paths')
        return
    if isinstance(path_tapes,dict) and str(path_tapes.get('storage','')).lower()=='npz_shards':
        path_counter=0
        shards=list(path_tapes.get('shards',[]))
        if shards and all('shard_index' in shard for shard in shards):
            shards.sort(key=lambda shard:int(shard['shard_index']))
        for shard in shards:
            packed=load_path_tape_shard(shard['path'])
            feature_names=[str(value) for value in packed['feature_names'].tolist()]
            group_names=[str(value) for value in packed['group_names'].tolist()]
            path_offsets=np.asarray(packed['path_offsets'],dtype=np.int64)
            shortfall=np.asarray(packed['shortfall'],dtype=PATH_TAPE_SCALAR_DTYPE)
            success=np.asarray(packed['success'],dtype=np.uint8)
            lateness=np.asarray(packed['lateness'],dtype=PATH_TAPE_SCALAR_DTYPE)
            has_doob='doob_enabled_offsets' in packed
            doob_offsets=np.asarray(packed.get('doob_enabled_offsets',[]),dtype=np.int64) if has_doob else None
            interface_offsets=np.asarray(packed.get('doob_interface_offsets',np.zeros(path_offsets.size)),dtype=np.int64)
            total_interfaces=int(np.asarray(packed.get('doob_interface_kind',[]),dtype=np.int8).size)
            for path_index in range(int(path_offsets.size-1)):
                low,high=int(path_offsets[path_index]),int(path_offsets[path_index+1])
                record={'feature_names':feature_names,'group_names':group_names,'shortfall':float(shortfall[path_index]),'success':float(success[path_index]),'lateness':float(lateness[path_index]),'slice_features':packed['slice_features'][low:high],'slice_delta_counts':packed['slice_delta_counts'][low:high],'slice_delta_exposures':packed['slice_delta_exposures'][low:high],'slice_dt':packed['slice_dt'][low:high],'slice_count':int(high-low)}
                if has_doob and doob_offsets is not None:
                    enabled_low,enabled_high=int(doob_offsets[low]),int(doob_offsets[high])
                    record_doob_schema=str(np.asarray(packed.get('doob_schema','doob_transition_tape_v1')).item())
                    record_doob_time_dtype=DOOB_GRAPH_KBE_TIME_DTYPE if record_doob_schema==DOOB_GRAPH_KBE_TAPE_SCHEMA else np.float32
                    record.update({'doob_schema':record_doob_schema,'doob_group_names':[str(value) for value in np.asarray(packed.get('doob_group_names',[]),dtype=np.str_).tolist()],'doob_event_kind_names':[str(value) for value in np.asarray(packed.get('doob_event_kind_names',[]),dtype=np.str_).tolist()],'doob_enabled_offsets':doob_offsets[low:high+1]-enabled_low,'doob_enabled_group_id':np.asarray(packed.get('doob_enabled_group_id',[]),dtype=np.int16)[enabled_low:enabled_high],'doob_enabled_event_kind':np.asarray(packed.get('doob_enabled_event_kind',[]),dtype=np.int16)[enabled_low:enabled_high],'doob_enabled_entity_id':np.asarray(packed.get('doob_enabled_entity_id',[]),dtype=np.int16)[enabled_low:enabled_high],'doob_enabled_rate':np.asarray(packed.get('doob_enabled_rate',[]),dtype=np.float32)[enabled_low:enabled_high],'doob_enabled_successor_features':np.asarray(packed.get('doob_enabled_successor_features',np.zeros((0,len(feature_names)))),dtype=PATH_TAPE_FEATURE_DTYPE)[enabled_low:enabled_high],'doob_realized_local_index':np.asarray(packed.get('doob_realized_local_index',[]),dtype=np.int16)[low:high],'doob_slice_t':np.asarray(packed.get('doob_slice_t',[]),dtype=record_doob_time_dtype)[low:high],'doob_recorded_mask':np.asarray(packed.get('doob_recorded_mask',[]),dtype=np.uint8)[low:high]})
                    if 'doob_state_payload' in packed:
                        record['doob_state_payload']=np.asarray(packed.get('doob_state_payload'),dtype=np.str_)[low:high]
                    if interface_offsets.size==path_offsets.size:
                        interface_low,interface_high=int(interface_offsets[path_index]),int(interface_offsets[path_index+1])
                        record.update({'doob_interface_kind_names':[str(value) for value in np.asarray(packed.get('doob_interface_kind_names',[]),dtype=np.str_).tolist()],'doob_interface_kind':np.asarray(packed.get('doob_interface_kind',[]),dtype=np.int8)[interface_low:interface_high],'doob_interface_t':np.asarray(packed.get('doob_interface_t',[]),dtype=DOOB_INTERFACE_TIME_DTYPE)[interface_low:interface_high],'doob_interface_entity_id':np.asarray(packed.get('doob_interface_entity_id',[]),dtype=np.int32)[interface_low:interface_high],'doob_interface_pre_state':np.asarray(packed.get('doob_interface_pre_state',[]),dtype=np.str_)[interface_low:interface_high],'doob_interface_post_state':np.asarray(packed.get('doob_interface_post_state',[]),dtype=np.str_)[interface_low:interface_high],'doob_interface_mapping_metadata':np.asarray(packed.get('doob_interface_mapping_metadata',[]),dtype=np.str_)[interface_low:interface_high],'doob_n_interfaces':int(interface_high-interface_low)})
                        record.update({'doob_interface_pre_features':np.asarray(packed.get('doob_interface_pre_features',np.zeros((total_interfaces,len(feature_names)))),dtype=PATH_TAPE_FEATURE_DTYPE)[interface_low:interface_high],'doob_interface_post_features':np.asarray(packed.get('doob_interface_post_features',np.zeros((total_interfaces,len(feature_names)))),dtype=PATH_TAPE_FEATURE_DTYPE)[interface_low:interface_high],'doob_interface_feature_recorded_mask':np.asarray(packed.get('doob_interface_feature_recorded_mask',np.zeros(total_interfaces)),dtype=np.uint8)[interface_low:interface_high]})
                    if 'doob_state_offsets' in packed:
                        state_offsets=np.asarray(packed.get('doob_state_offsets'),dtype=np.int64)
                        state_low,state_high=int(state_offsets[low]),int(state_offsets[high])
                        total_slices=int(path_offsets[-1])
                        record.update({
                            'doob_state_encoding':str(np.asarray(packed.get('doob_state_encoding',DOOB_LEGACY_PARTIAL_STATE_SCHEMA)).item()),
                            'doob_state_partial':np.asarray(packed.get('doob_state_partial',1),dtype=np.uint8),
                            'doob_state_offsets':state_offsets[low:high+1]-state_low,
                            'doob_state_job_id':np.asarray(packed.get('doob_state_job_id',[]),dtype=np.int32)[state_low:state_high],
                            'doob_state_class_idx':np.asarray(packed.get('doob_state_class_idx',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_stage_pos':np.asarray(packed.get('doob_state_stage_pos',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_loc_kind':np.asarray(packed.get('doob_state_loc_kind',[]),dtype=np.int8)[state_low:state_high],
                            'doob_state_stage_idx':np.asarray(packed.get('doob_state_stage_idx',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_aux_idx':np.asarray(packed.get('doob_state_aux_idx',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_slot_idx':np.asarray(packed.get('doob_state_slot_idx',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_phase_left':np.asarray(packed.get('doob_state_phase_left',[]),dtype=np.int16)[state_low:state_high],
                            'doob_state_flag':np.asarray(packed.get('doob_state_flag',[]),dtype=np.int8)[state_low:state_high],
                            'doob_state_ready_time':np.asarray(packed.get('doob_state_ready_time',[]),dtype=record_doob_time_dtype)[state_low:state_high],
                            'doob_state_n_done':np.asarray(packed.get('doob_state_n_done',np.zeros((total_slices,0))),dtype=np.uint16)[low:high],
                            'doob_state_deadline_snapshot':np.asarray(packed.get('doob_state_deadline_snapshot',np.full((total_slices,0),-1)),dtype=np.int32)[low:high],
                            'doob_state_deadline_processed':np.asarray(packed.get('doob_state_deadline_processed',np.zeros((total_slices,0))),dtype=np.uint8)[low:high],
                            'doob_state_absorbing_failure':np.asarray(packed.get('doob_state_absorbing_failure',np.zeros(total_slices)),dtype=np.uint8)[low:high],
                            'doob_state_recorded_mask':np.asarray(packed.get('doob_state_recorded_mask',np.zeros(total_slices)),dtype=np.uint8)[low:high],
                        })
                    if record_doob_schema==DOOB_GRAPH_KBE_TAPE_SCHEMA:
                        successor_offsets=np.asarray(packed.get('doob_successor_state_offsets',[]),dtype=np.int64)
                        successor_low,successor_high=int(successor_offsets[enabled_low]),int(successor_offsets[enabled_high])
                        record.update({
                            'doob_graph_context_json':str(np.asarray(packed.get('doob_graph_context_json',[]),dtype=np.str_)[path_index]),
                            'doob_graph_context_sha256':str(np.asarray(packed.get('doob_graph_context_sha256',[]),dtype=np.str_)[path_index]),
                            'doob_path_calendar_json':str(np.asarray(packed.get('doob_path_calendar_json',[]),dtype=np.str_)[path_index]),
                            'doob_path_calendar_sha256':str(np.asarray(packed.get('doob_path_calendar_sha256',[]),dtype=np.str_)[path_index]),
                            'doob_successor_state_encoding':str(np.asarray(packed.get('doob_successor_state_encoding','')).item()),
                            'doob_successor_state_partial':np.asarray(packed.get('doob_successor_state_partial',0),dtype=np.uint8),
                            'doob_successor_state_offsets':successor_offsets[enabled_low:enabled_high+1]-successor_low,
                            'doob_successor_state_job_id':np.asarray(packed.get('doob_successor_state_job_id',[]),dtype=np.int32)[successor_low:successor_high],
                            'doob_successor_state_class_idx':np.asarray(packed.get('doob_successor_state_class_idx',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_stage_pos':np.asarray(packed.get('doob_successor_state_stage_pos',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_loc_kind':np.asarray(packed.get('doob_successor_state_loc_kind',[]),dtype=np.int8)[successor_low:successor_high],
                            'doob_successor_state_stage_idx':np.asarray(packed.get('doob_successor_state_stage_idx',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_aux_idx':np.asarray(packed.get('doob_successor_state_aux_idx',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_slot_idx':np.asarray(packed.get('doob_successor_state_slot_idx',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_phase_left':np.asarray(packed.get('doob_successor_state_phase_left',[]),dtype=np.int16)[successor_low:successor_high],
                            'doob_successor_state_flag':np.asarray(packed.get('doob_successor_state_flag',[]),dtype=np.int8)[successor_low:successor_high],
                            'doob_successor_state_ready_time':np.asarray(packed.get('doob_successor_state_ready_time',[]),dtype=DOOB_GRAPH_KBE_TIME_DTYPE)[successor_low:successor_high],
                            'doob_successor_state_n_done':np.asarray(packed.get('doob_successor_state_n_done',np.zeros((int(doob_offsets[-1]),0))),dtype=np.uint16)[enabled_low:enabled_high],
                            'doob_successor_state_deadline_snapshot':np.asarray(packed.get('doob_successor_state_deadline_snapshot',np.full((int(doob_offsets[-1]),0),-1)),dtype=np.int32)[enabled_low:enabled_high],
                            'doob_successor_state_deadline_processed':np.asarray(packed.get('doob_successor_state_deadline_processed',np.zeros((int(doob_offsets[-1]),0))),dtype=np.uint8)[enabled_low:enabled_high],
                            'doob_successor_state_absorbing_failure':np.asarray(packed.get('doob_successor_state_absorbing_failure',np.zeros(int(doob_offsets[-1]))),dtype=np.uint8)[enabled_low:enabled_high],
                            'doob_successor_state_recorded_mask':np.asarray(packed.get('doob_successor_state_recorded_mask',np.zeros(int(doob_offsets[-1]))),dtype=np.uint8)[enabled_low:enabled_high],
                        })
                yield path_counter,record
                path_counter+=1
        return
    if isinstance(path_tapes,(list,tuple)):
        for index,tape in enumerate(path_tapes):
            yield index,tape
        return
    raise TypeError(f'Unsupported path_tapes storage type: {type(path_tapes)!r}')
