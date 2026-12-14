"""Prepared-input warm-serving runtime benchmark of eight frozen configurations.
Timing is hardware-dependent, not a live-service SLA. No target access or fitting.
"""
import argparse,json,os,platform,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import reproduce as p
ARMS=('case_soft_control','subsystem_soft_control','multiview_soft_reference','observed_plus_context_stats','case_soft_plus_context_stats','graph__teacher_only','graph_full_soft','hoeg__teacher_only')
SIZES=(1,32,128,512)
WINDOWS=5
REPEATS=3

def windows(q,n):
    p.need(len(q)>=n*WINDOWS,'Insufficient benchmark queries')
    order=np.argsort(pd.to_datetime(q.tau_ts,utc=True).astype('datetime64[ns, UTC]').astype('int64').to_numpy(),kind='stable')
    starts=[(2*i+1)*len(q)//(2*WINDOWS)-n//2 for i in range(WINDOWS)]
    return [np.sort(order[a:a+n]) for a in starts]

def summary(x):
    a=np.asarray(x,float);p.need(np.isfinite(a).all() and (a>=0).all(),'Invalid timing')
    return {'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'min':float(a.min()),'max':float(a.max())}

def run(root,device='auto'):
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(4)
    dev=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
    p.need(dev.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    def now():sync();return time.perf_counter()
    t0=now()
    raw,e,q=p.checked_inputs(pd.read_parquet(root/'context_events.parquet'),pd.read_parquet(root/'teacher_events.parquet'),pd.read_parquet(root/'prediction_queries.parquet'))
    contracts=p.read(root/'preprocessing.json');folder=root/'context_models';meta=p.read(folder/'model_contract.json');arms=meta['arms']
    input_setup=now()-t0;t0=now()
    nets={name:p.load_network(name,folder,info,contracts,dev) for name,info in meta['networks'].items()}
    assets={name:p.load_arm(folder,arms[name]) for name in ARMS}
    transforms={name:p.s.transform_student(p.t,p.v,q,e,contracts[name]['base_transforms']) for name in nets}
    model_setup=now()-t0;t0=now()
    indexes={name:p.t.Context(p.r,raw,contracts[name]['context_vocab']) for name in ('case','subsystem','multiview','graph')}
    index_setup=now()-t0
    def one(name,ix):
        rec=arms[name];mode=rec['mode'];cal,pc,bo=assets[name];sub=q.iloc[ix].reset_index(drop=True)
        start=now();ctx=None;stats=None
        if mode=='hoeg':
            en,qn,_=transforms['hoeg'];ctx=p.h.PackedGraphs(p.pre,p.r,p.t,raw,sub,e,en,qn[ix],contracts['hoeg']['context_vocab'])
            p.need(ctx.dims==meta['networks']['hoeg']['configuration']['dims'],'HOEG dimensions')
        elif mode=='graph':ctx=p.g.cached_graph_context(p.t,indexes[mode],sub,1)
        elif mode is not None:ctx=indexes[mode].build(sub,1)
        if name in ('observed_plus_context_stats','case_soft_plus_context_stats'):
            sc=ctx if mode=='case' else indexes['case'].build(sub,1)
            stats,cols=p.s.context_statistics(sub,sc,meta['activity_codes_in_order']);p.need(cols==meta['statistical_feature_columns'],'Statistics schema changed')
            sub=pd.concat([sub,stats[cols]],axis=1)
        c=now()
        if mode=='hoeg':z=p.h.infer(nets[mode],ctx,dev);fr=pd.DataFrame({'teacher_logit':z})
        elif mode is not None:
            en,qn,ec=transforms[mode];z,em=p.s.infer(p.t,p.v,nets[mode],mode,sub,en,qn[ix],ec,ctx,dev)
            fr=pd.concat([sub,pd.DataFrame({'teacher_logit':z}),pd.DataFrame(em,columns=p.s.EMBED)],axis=1)
        else:fr=sub
        f=now()
        if rec['kind']=='teacher_only':prob=p.s.platt_predict(cal,p.sigmoid(fr.teacher_logit.to_numpy()))
        else:prob=p.s.platt_predict(cal,p.s.xgb_native_probability(bo,p.s.features(p.s,fr,rec['feature_columns'],pc)))
        end=now();p.need(np.asarray(prob).shape==(len(ix),) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),'Invalid probability')
        return np.asarray(prob),{'context_ms':(c-start)*1000,'teacher_and_frame_ms':(f-c)*1000,'student_calibration_ms':(end-f)*1000,'total_ms':(end-start)*1000}
    results={};side={}
    for name in ARMS:
        results[name]={}
        for n in SIZES:
            measurements=[];memory=[];through=[];probs=[];positions=[];repeat_max=0.
            for ix in windows(q,n):
                warm,_=one(name,ix);probs.append(warm);positions.append(ix)
                for _ in range(REPEATS):
                    sync()
                    if dev.type=='cuda':
                        torch.cuda.reset_peak_memory_stats(dev);before=torch.cuda.memory_allocated(dev)
                    z,ts=one(name,ix);repeat_max=max(repeat_max,float(np.max(np.abs(z-warm))))
                    measurements.append(ts);through.append(n*1000/max(ts['total_ms'],1e-12))
                    if dev.type=='cuda':memory.append(max(0,torch.cuda.max_memory_allocated(dev)-before))
            results[name][str(n)]={'timed_samples':len(measurements),'timing_ms':{k:summary([m[k] for m in measurements]) for k in measurements[0]},'queries_per_second':summary(through),'incremental_cuda_allocated_bytes':summary(memory) if memory else None,'max_repeat_probability_difference':repeat_max}
            side[name+'_'+str(n)+'_ix']=np.concatenate(positions);side[name+'_'+str(n)+'_prob']=np.concatenate(probs)
            print(f'Runtime: {name}, batch {n}',flush=True)
    report={'population_queries':len(q),'arms':results,'sizes':list(SIZES),'windows_per_size':WINDOWS,'timed_repeats_per_window':REPEATS,'warmups_per_window':1,'setup_seconds':{'checked_inputs':input_setup,'models_and_transforms':model_setup,'context_indexes':index_setup},'environment':{'device':dev.type,'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,'platform':platform.system(),'machine':platform.machine(),'logical_cpus':os.cpu_count(),'python':platform.python_version(),'torch':torch.__version__,'xgboost':xgb.__version__,'torch_threads':torch.get_num_threads()},'limitations':['Prepared retrospective inputs, not live ingestion, raw reconstruction, index updates or alert dispatch. Graph uses existing cached context index; HOEG builds packed graphs per batch. Model and transform setup excluded from warm timing. All models resident; incremental CUDA allocated bytes exclude resident parameters and CPU memory. New deterministic chronological midpoint windows; not asserted identical to earlier runtime-study windows. Timing is hardware-dependent and not expected to match archived wall-clock numbers.']}
    return report,side

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--release-dir',required=True);ap.add_argument('--out',required=True);ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=ap.parse_args()
    root=Path(a.release_dir).resolve();out=Path(a.out).resolve();p.need(not out.exists() and not out.is_relative_to(root),'Choose new output outside release folder')
    report,_=run(root,a.device)
    with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
