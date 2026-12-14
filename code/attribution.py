"""Minimal descriptive TreeSHAP of the frozen graph student, raw margin only.
Uses prepared retrospective observed inputs, never evaluation targets. No fitting.
The fixed sample is chronological midpoint strata with stable stored-row tie breaks.
"""
import argparse,json
from pathlib import Path
import reproduce as p
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
N=4096
BATCH=512

def sample_indices(q,n=N):
    p.need(len(q)>=n>0,'Insufficient queries for fixed sample')
    order=np.argsort(pd.to_datetime(q.tau_ts,utc=True).astype('datetime64[ns, UTC]').astype('int64').to_numpy(),kind='stable')
    ix=order[((np.arange(n,dtype=np.int64)*2+1)*len(q))//(2*n)]
    p.need(len(np.unique(ix))==n,'Duplicate sample positions')
    return np.sort(ix)

def calculate(raw,e,q,contracts,folder,device,n=N,batch=BATCH):
    raw,e,q=p.checked_inputs(raw,e,q)
    meta=p.read(folder/'model_contract.json');rec=meta['arms']['graph_full_soft'];cols=rec['feature_columns']
    p.need(rec['mode']=='graph' and cols==p.s.BASE+['teacher_logit']+p.s.PC,'Unexpected student feature contract')
    model=p.load_network('graph',folder,meta['networks']['graph'],contracts,device)
    cal,pc,bo=p.load_arm(folder,rec)
    base=contracts['graph']['base_transforms'];voc=contracts['graph']['context_vocab']
    en,qn,ec=p.s.transform_student(p.t,p.v,q,e,base);builder=p.t.Context(p.r,raw,voc)
    ix=sample_indices(q,n);phis=[];bias=[];probs=[];maxadd=0.
    for i in range(0,n,batch):
        jj=ix[i:i+batch];sub=q.iloc[jj].reset_index(drop=True)
        ctx=p.g.cached_graph_context(p.t,builder,sub,1)
        z,emb=p.s.infer(p.t,p.v,model,'graph',sub,en,qn[jj],ec,ctx,device)
        fr=pd.concat([sub,pd.DataFrame({'teacher_logit':z}),pd.DataFrame(emb,columns=p.s.EMBED)],axis=1)
        X=p.s.features(p.s,fr,cols,pc);probs.append(p.s.platt_predict(cal,p.s.xgb_native_probability(bo,X)))
        dm=xgb.DMatrix(X,feature_names=bo.feature_names)
        phi=np.asarray(bo.predict(dm,pred_contribs=True,approx_contribs=False),dtype=np.float64)
        margin=np.asarray(bo.predict(dm,output_margin=True),dtype=np.float64)
        p.need(phi.shape==(len(X),69) and margin.shape==(len(X),) and np.isfinite(phi).all() and np.isfinite(margin).all(),'Invalid SHAP output')
        maxadd=max(maxadd,float(np.max(np.abs(phi.sum(1)-margin))))
        phis.append(phi[:,:-1]);bias.append(phi[:,-1])
    p.need(maxadd<=1e-3,'Raw margin additivity failed')
    phi=np.concatenate(phis);bi=np.concatenate(bias);a=np.abs(phi).mean(0);den=float(a.sum());p.need(den>0,'All contributions zero')
    groups={'observed':list(range(19)),'teacher_logit':[19],'teacher_PCA48':list(range(20,68))}
    fam={k:{'feature_count':len(ii),'mean_absolute_sum_of_feature_contributions':float(a[ii].sum()),'share_of_total_absolute_feature_contribution':float(a[ii].sum()/den),'mean_absolute_grouped_contribution':float(np.abs(phi[:,ii].sum(1)).mean()),'mean_signed_grouped_contribution':float(phi[:,ii].sum(1).mean())} for k,ii in groups.items()}
    top=[{'feature':cols[i],'mean_abs_raw_margin':float(a[i]),'mean_signed_raw_margin':float(phi[:,i].mean())} for i in np.argsort(-a[:19],kind='stable')[:6]]
    report={'queries':n,'population_queries':len(q),'distinct_sample_case_segments':int(q.iloc[ix].case_seg.nunique()),'features':68,'batch_size':batch,'max_abs_raw_margin_additivity_error':maxadd,'mean_bias_raw_margin':float(bi.mean()),'sum_mean_absolute_contribution':den,'family_attribution':fam,'top_six_named_operational_factors':top,'limitations':['Descriptive label-free historical sample, not independent evaluation. Tree-path-dependent TreeSHAP on uncalibrated student margin, not calibrated probability or causal effect. Latent PCs are not physical factors. Equal query weights; family shares sum absolute individual contributions.']}
    return report,np.concatenate(probs),ix

def run(root,device='auto'):
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(4)
    dev=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
    p.need(dev.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    return calculate(pd.read_parquet(root/'context_events.parquet'),pd.read_parquet(root/'teacher_events.parquet'),pd.read_parquet(root/'prediction_queries.parquet'),p.read(root/'preprocessing.json'),root/'context_models',dev)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--release-dir',required=True);ap.add_argument('--out',required=True);ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');a=ap.parse_args()
    root=Path(a.release_dir).resolve();out=Path(a.out).resolve();p.need(not out.exists() and not out.is_relative_to(root),'Choose new output outside release folder')
    report,_,_=run(root,a.device)
    with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
