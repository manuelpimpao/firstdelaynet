#!/usr/bin/env python3
"""Reproduce frozen prediction scores on the prepared retrospective TEST cohort.

Uses only the supplied pseudonymized observed inputs, fitted inference parameters,
and frozen architectures. No target data, raw extraction, fitting or threshold tuning.
The archived evaluation cohort is not an independent holdout.
"""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import fd_history as r
import fd_teacher as v
import fd_context as t
import fd_graph as g
import fd_hoeg_graph as pre
import fd_hoeg as h
import fd_inference as s
import fd_reference as legacy

KEYS=s.KEYS
QUERY_COLS=KEYS+['t0','station','observed_event_count','last_event_global_index','last_event_timestamp']+v.QUERY_FEATURES+s.BASE
EVENT_COLS=['case_seg','time:timestamp','concept:name']+v.EVENT_FEATURES
NINE=('primary_soft_full','observed_only_hard','catboost_observed19_hard','logit_hard','pca48_hard','full_hard','standalone_transformer','sequence_lstm','snapshot_lstm')
NEW={'case_soft_control','subsystem_soft_control','multiview_soft_reference','observed_plus_context_stats','case_soft_plus_context_stats','graph_full_soft','hoeg__teacher_only',*[f'{m}__{k}' for m in ('case','multiview') for k in ('logit_hard','pca48_hard','full_hard')],*[f'{m}__teacher_only' for m in ('case','subsystem','multiview','graph')]}
need=s.need

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def asset(folder,name):
    need(isinstance(name,str) and Path(name).name==name and name not in ('.','..'),'Invalid asset name')
    p=folder/name
    need(p.is_file() and not p.is_symlink(),'Missing or invalid asset file')
    return p

def platt(path):
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)=={'coef','intercept','classes'},'Calibration fields')
        c=LogisticRegression();c.coef_=z['coef'];c.intercept_=z['intercept'];c.classes_=z['classes'];c.n_features_in_=1
    need(c.coef_.shape==(1,1) and c.intercept_.shape==(1,) and np.array_equal(c.classes_,[0,1]),'Calibration shape')
    return c

def pca(path):
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)=={'mean','components','explained_variance'},'PCA fields')
        c=PCA(n_components=z['components'].shape[0],whiten=False);c.mean_=z['mean'];c.components_=z['components'];c.explained_variance_=z['explained_variance'];c.n_features_in_=c.components_.shape[1];c.n_components_=c.components_.shape[0]
    need(c.components_.shape==(48,192) and c.mean_.shape==(192,),'PCA shape')
    return c

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(np.asarray(z,dtype=np.float64),-60,60)))

def lstm_calibrate(cal,raw,eps):
    x=np.clip(np.asarray(raw,np.float64),eps,1-eps)
    return cal.predict_proba((np.log(x)-np.log1p(-x)).reshape(-1,1))[:,1]

def build_network(name,config,contracts):
    if name=='hoeg':return h.HOEG(config['dims'],config['width'])
    if name=='reference':return v.Teacher(**config)
    if name=='sequence':return legacy.SequenceLSTM(**config)
    if name=='snapshot':return legacy.SnapshotLSTM(**config)
    cls=g.GraphTeacher if name=='graph' else t.MultiTeacher
    return cls(v.Teacher(**config),[len(a)+2 for a in contracts[name]['context_vocab']])

def load_network(name,folder,info,contracts,device):
    model=build_network(name,info['configuration'],contracts)
    state=torch.load(asset(folder,info['weights']),map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()

def load_arm(folder,rec):
    cal=platt(asset(folder,rec['platt']));pc=pca(asset(folder,rec['pca'])) if 'pca' in rec else None
    bo=None
    if 'booster' in rec:
        if rec['kind']=='catboost':bo=CatBoostClassifier();bo.load_model(str(asset(folder,rec['booster'])),format='json')
        else:bo=xgb.Booster();bo.load_model(str(asset(folder,rec['booster'])));bo.set_param({'nthread':4})
    return cal,pc,bo

def checked_inputs(raw,e,q):
    need(list(raw.columns)==r.SOURCE and list(e.columns)==EVENT_COLS and list(q.columns)==QUERY_COLS,'Unexpected input schema')
    need(len(raw)>0 and len(e)>0 and len(q)>0,'Empty cohort')
    for frame in (raw,e,q):frame['case_seg']=frame.case_seg.astype(str)
    e['time:timestamp']=pd.to_datetime(e['time:timestamp'],utc=True,format='mixed').astype('datetime64[ns, UTC]')
    for c in ('tau_ts','t0','last_event_timestamp'):q[c]=pd.to_datetime(q[c],utc=True,format='mixed').astype('datetime64[ns, UTC]')
    q['k_idx']=q.k_idx.astype('int64')
    need(not q[KEYS].isna().any().any(),'Missing query keys')
    q1,e1=s.prefix(t,q,e)
    need(np.array_equal(q1.last_event_global_index,q.last_event_global_index),'Stored prefix pointer differs from reconstructed prefix')
    need(e1[['case_seg','time:timestamp']].equals(e[['case_seg','time:timestamp']].reset_index(drop=True)),'Stored event ordering differs')
    return t.ordered_raw(r,raw),e1,q1

def context_scores(raw,e,q,contracts,folder,meta,device):
    arms=meta['arms'];need(set(arms)==NEW,'Context model inventory')
    nets={name:load_network(name,folder,info,contracts,device) for name,info in meta['networks'].items()}
    need(set(nets)=={'case','subsystem','multiview','graph','hoeg'},'Context network inventory')
    assets={name:load_arm(folder,a) for name,a in arms.items()}
    transforms={name:s.transform_student(t,v,q,e,contracts[name]['base_transforms']) for name in nets}
    indexes={name:t.Context(r,raw,contracts[name]['context_vocab']) for name in ('case','subsystem','multiview','graph')}
    scores={name:[] for name in arms}
    def score(name,frame):
        rec=arms[name];cal,pc,bo=assets[name]
        if rec['kind']=='teacher_only':p=s.platt_predict(cal,sigmoid(frame.teacher_logit.to_numpy()))
        else:p=s.platt_predict(cal,s.xgb_native_probability(bo,s.features(s,frame,rec['feature_columns'],pc)))
        scores[name].append(p)
    for i in range(0,len(q),2048):
        j=min(i+2048,len(q));sub=q.iloc[i:j].reset_index(drop=True)
        ctx=indexes['case'].build(sub,1);stats,cols=s.context_statistics(sub,ctx,meta['activity_codes_in_order'])
        need(cols==meta['statistical_feature_columns'],'Context summary feature order')
        frame=pd.concat([sub,stats[cols]],axis=1)
        for name,a in arms.items():
            if a['mode'] is None:score(name,frame)
        for mode in ('case','subsystem','multiview','graph'):
            if mode=='graph':ctx1=g.cached_graph_context(t,indexes[mode],sub,1)
            elif mode=='case':ctx1=ctx
            else:ctx1=indexes[mode].build(sub,1)
            en,qn,ec=transforms[mode]
            z,em=s.infer(t,v,nets[mode],mode,sub,en,qn[i:j],ec,ctx1,device)
            f=pd.concat([frame,pd.DataFrame({'teacher_logit':z}),pd.DataFrame(em,columns=s.EMBED)],axis=1)
            for name,a in arms.items():
                if a['mode']==mode:score(name,f)
        print(f'Context and graph inference: {j}/{len(q)}',flush=True)
    en,qn,_=transforms['hoeg']
    for i in range(0,len(q),4096):
        j=min(i+4096,len(q));sub=q.iloc[i:j].reset_index(drop=True)
        graphs=h.PackedGraphs(pre,r,t,raw,sub,e,en,qn[i:j],contracts['hoeg']['context_vocab'])
        need(graphs.dims==meta['networks']['hoeg']['configuration']['dims'],'HOEG dimensions')
        z=h.infer(nets['hoeg'],graphs,device);score('hoeg__teacher_only',pd.DataFrame({'teacher_logit':z}))
        print(f'HOEG inference: {j}/{len(q)}',flush=True)
    return {k:np.concatenate(a) for k,a in scores.items()}

def reference_scores(e,q,contracts,folder,meta,device):
    arms=meta['arms'];need(set(arms)==set(NINE),'Reference model inventory')
    nets={name:load_network(name,folder,info,contracts,device) for name,info in meta['networks'].items()}
    need(set(nets)=={'reference','sequence','snapshot'},'Reference network inventory')
    en,qn,ec=legacy.apply_frozen_transform(e,q,contracts['reference']['base_transforms'],v)
    cfg=meta['networks']['reference']['configuration']
    z,em=legacy.infer(v,nets['reference'],'binary_control',q,en,qn,ec,meta['neural_batch_size'],device,cfg['max_len'])
    frame=q.copy();frame['teacher_logit']=z.astype('float32');frame[list(s.EMBED)]=pd.DataFrame(em.astype('float32'),index=frame.index,columns=list(s.EMBED))
    expanded=legacy.make_frame_with_pcs(frame,pca(asset(folder,'reference_pca.npz')),s)
    obs=frame[s.BASE].copy();scores={}
    for name in NINE[:7]:
        rec=arms[name];cal,_,bo=load_arm(folder,rec);cols=rec['feature_columns']
        if name=='standalone_transformer':p=cal.predict_proba(frame.teacher_logit.to_numpy(np.float64).reshape(-1,1))[:,1]
        elif rec['kind']=='catboost':p=s.platt_predict(cal,bo.predict_proba(obs[cols])[:,1])
        else:p=s.platt_predict(cal,s.xgb_native_probability(bo,obs[cols] if name=='observed_only_hard' else expanded[cols]))
        scores[name]=np.asarray(p,np.float64)
    se,sq,sc=legacy.apply_frozen_transform(e,q,contracts['sequence']['base_transforms'],v)
    seq=meta['networks']['sequence'];loader=DataLoader(v.Queries(q,se,sq,sc,seq['max_len']),batch_size=seq['batch_size'],shuffle=False,num_workers=0,pin_memory=torch.cuda.is_available())
    zs=[]
    with torch.no_grad():
        for cat,num,valid,_y,_w in loader:zs.append(nets['sequence'](cat.to(device),num.to(device),valid.to(device)).detach().float().cpu().numpy())
    raw=torch.sigmoid(torch.from_numpy(np.concatenate(zs))).numpy().astype(np.float64)
    eps=meta['lstm_probability_logit_clip'];scores['sequence_lstm']=lstm_calibrate(platt(asset(folder,arms['sequence_lstm']['platt'])),raw,eps)
    snap=meta['networks']['snapshot'];cols=arms['snapshot_lstm']['feature_columns']
    with np.load(asset(folder,snap['scaler']),allow_pickle=False) as sc:
        need(set(sc.files)=={'mu','sd'},'Snapshot scaler fields');mu=sc['mu'].astype(np.float32);sd=sc['sd'].astype(np.float32)
    xx=q[cols].to_numpy(dtype=np.float32);xx=np.sign(xx)*np.log1p(np.abs(xx));xx=np.clip((xx-mu)/sd,-12.,12.).astype(np.float32)
    zz=[]
    with torch.inference_mode():
        for i in range(0,len(xx),snap['batch_size']):zz.append(nets['snapshot'](torch.from_numpy(xx[i:i+snap['batch_size']]).to(device)).detach().float().cpu().numpy())
    scores['snapshot_lstm']=lstm_calibrate(platt(asset(folder,arms['snapshot_lstm']['platt'])),sigmoid(np.concatenate(zz)),eps)
    print(f'Reference models: {len(q)}/{len(q)}',flush=True)
    return scores

def score_frames(raw,e,q,contracts,context_folder,reference_folder,device):
    raw,e,q=checked_inputs(raw,e,q)
    need(set(contracts)=={'case','subsystem','multiview','graph','hoeg','reference','sequence'},'Preprocessor inventory')
    c=read(context_folder/'model_contract.json');b=read(reference_folder/'model_contract.json')
    a=context_scores(raw,e,q,contracts,context_folder,c,device);a.update(reference_scores(e,q,contracts,reference_folder,b,device))
    need(set(a)==NEW|set(NINE),'Final configuration inventory')
    need(all(np.asarray(z).shape==(len(q),) and np.isfinite(z).all() and ((z>=0)&(z<=1)).all() for z in a.values()),'Invalid final probabilities')
    return pd.concat([q[KEYS].reset_index(drop=True),pd.DataFrame({'prob_'+k:a[k] for k in (*NINE,*sorted(NEW))})],axis=1)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');a=p.parse_args()
    root=Path(a.release_dir).resolve();out=Path(a.out).resolve();need(not out.exists() and not out.is_relative_to(root),'Choose new output outside release folder')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(4)
    dev=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device);need(dev.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    # Deliberately never load the evaluation target table during inference.
    raw=pd.read_parquet(root/'context_events.parquet');e=pd.read_parquet(root/'teacher_events.parquet');q=pd.read_parquet(root/'prediction_queries.parquet')
    scores=score_frames(raw,e,q,read(root/'preprocessing.json'),root/'context_models',root/'reference_models',dev)
    scores.to_parquet(out,index=False);print(f'Frozen inference completed: {len(scores)} queries, 26 configurations.',flush=True)

if __name__=='__main__':main()
