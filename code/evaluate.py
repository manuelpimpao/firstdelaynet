#!/usr/bin/env python3
"""Evaluate frozen predictions on prepared retrospective TEST targets.
No model training or threshold selection; no claim of independent validation.
All economic quantities are hypothetical scenario estimates, not measured savings.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
KEYS=['case_seg','k_idx','tau_ts']
HORIZONS=(0,1,5,10,15)
MINUTE=60_000_000_000
STEP=300_000_000_000
G='graph_full_soft'; HOEG='hoeg__teacher_only'; REF='multiview_soft_reference'
SCENARIOS={'S1_low_assumed_benefit':(.01,.25,False),'S2_intermediate_assumed_benefit':(.05,.5,False),'S3_high_assumed_benefit':(.1,.75,False),'S4_intermediate_graded_lead':(.05,.5,True)}
NAMES=['primary_soft_full', 'observed_only_hard', 'catboost_observed19_hard', 'logit_hard', 'pca48_hard', 'full_hard', 'standalone_transformer', 'sequence_lstm', 'snapshot_lstm', 'case_soft_control', 'subsystem_soft_control', 'multiview_soft_reference', 'observed_plus_context_stats', 'case_soft_plus_context_stats', 'graph_full_soft', 'case__logit_hard', 'case__pca48_hard', 'case__full_hard', 'multiview__logit_hard', 'multiview__pca48_hard', 'multiview__full_hard', 'case__teacher_only', 'subsystem__teacher_only', 'multiview__teacher_only', 'graph__teacher_only', 'hoeg__teacher_only']

class GateError(RuntimeError):
    pass

def require(condition, label):
    if not bool(condition):
        raise GateError(label)

def utc(s):
    return pd.to_datetime(s, utc=True, format='mixed', errors='raise').astype('datetime64[ns, UTC]')

def normalize_keys(df):
    x = df.copy()
    require(x[KEYS].notna().all().all(), 'missing_query_key')
    x['case_seg'] = x.case_seg.astype(str)
    k = pd.to_numeric(x.k_idx, errors='raise')
    require((k >= 0).all() and (k % 1 == 0).all(), 'invalid_transport_index')
    x['k_idx'] = k.astype('int64')
    x['tau_ts'] = utc(x.tau_ts)
    require(x.tau_ts.notna().all() and not x.duplicated(KEYS).any(), 'duplicate_or_missing_normalized_query_key')
    return x

def align(left, right):
    right=normalize_keys(right)
    require(len(left)==len(right), 'aligned_key_count_mismatch')
    x=left[KEYS].merge(right,on=KEYS,how='left',sort=False,validate='one_to_one',indicator=True)
    require(x._merge.eq('both').all() and x[KEYS].equals(left[KEYS]), 'aligned_key_universe_mismatch')
    return x.drop(columns='_merge')

def ratios(tp,fp,fn):
    return {'precision':float(tp/(tp+fp)) if tp+fp else 0.,
            'recall':float(tp/(tp+fn)) if tp+fn else 0.,
            'f1':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.}

def rank_metrics(y,p,w):
    """Tie-aware AP and weighted pairwise ROC AUC, independent of sklearn."""
    ix=np.argsort(p,kind='stable')[::-1]
    p=p[ix]; y=y[ix]; w=w[ix]
    start=np.r_[0,np.flatnonzero(p[1:]!=p[:-1])+1]
    pos=np.add.reduceat(w*y,start); neg=np.add.reduceat(w*(1-y),start)
    P=float(pos.sum()); N=float(neg.sum())
    require(P>0 and N>0,'both_classes_required')
    cp=pos.cumsum(); cn=neg.cumsum()
    ap=np.sum((pos/P)*cp/(cp+cn))
    auc=np.sum(pos*(N-cn+.5*neg))/(P*N)
    return float(ap),float(auc)

def metric(y,p,threshold,w=None):
    require(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),'invalid_archived_probability')
    weighted=w is not None
    if w is None:w=np.ones(len(y),dtype=float)
    yes=p>=threshold
    tp=w[(y==1)&yes].sum(); fp=w[(y==0)&yes].sum()
    fn=w[(y==1)&~yes].sum(); tn=w[(y==0)&~yes].sum()
    ap,auc=rank_metrics(y,p,w); rr=ratios(tp,fp,fn)
    conf={k:float(v) if weighted else int(v) for k,v in zip(('tp','fp','fn','tn'),(tp,fp,fn,tn))}
    result={'average_precision':ap,'AUROC':auc,'Brier':float(np.average((p-y)**2,weights=w)),
            'weighted_confusion' if weighted else 'confusion':conf,
            'precision':rr['precision'],'recall':rr['recall'],'F1':rr['f1']}
    if not weighted:result['alert_query_fraction']=float(yes.mean())
    return result

def calibration(y,p):
    # Match the documented left-inclusive equal-width bins; last includes 1.
    ix=np.minimum(np.floor(p*10).astype(int),9)
    ece=0.; bins=[]
    for j in range(10):
        take=ix==j; n=int(take.sum())
        a=float(p[take].mean()) if n else None; b=float(y[take].mean()) if n else None
        if n: ece+=n/len(y)*abs(a-b)
        bins.append({'count':n,'mean_probability':a,'observed_positive_rate':b})
    return ece,bins

def alarm(y,p,threshold,case_index,chron_order,case_pos,lead_ns,completion_ns):
    # Sort eligible rows by actual query chronology, then take only first alert.
    selected=chron_order[p[chron_order]>=threshold]
    _,first_ix=np.unique(case_index[selected],return_index=True)
    first=selected[first_ix]
    cases=case_index[first]; n=len(case_pos); positive=int(case_pos.sum())
    alerted=np.zeros(n,dtype=np.int8); alerted[cases]=1
    correct=first[y[first]==1]; hit_cases=case_index[correct]
    lead=lead_ns[correct]; comp=completion_ns[correct]
    require((lead>0).all() and (comp>0).all(),'nonpredeadline_correct_alert')
    hits=np.zeros((n,len(HORIZONS)),dtype=np.int8)
    for j,h in enumerate(HORIZONS): hits[hit_cases,j]=(lead>=h*MINUTE)
    out={}
    for j,h in enumerate(HORIZONS):
        tp=int(hits[:,j].sum()); fp=len(first)-tp; fn=positive-tp
        out[str(h)]={'tp':tp,'fp':fp,'fn':fn,**ratios(tp,fp,fn)}
    info={'D_horizons_to_ARCHIVED_PLAN':out,'clean_case_first_alert_count':int((~case_pos[cases]).sum()),
          'wrong_interval_first_alert_count':int((case_pos[cases] & (y[first]==0)).sum()),
          'late_correct_interval_first_alert_count':0,'eligible_cases':n,'observed_first_delay_cases':positive,
          'observed_clean_cases':n-positive,'case_any_alert_E_PERMISSIVE_NOT_LOCALIZATION':{'alerted_cases':len(first),'fraction':len(first)/n}}
    lead_info={'correct_target_first_alert_cases':len(correct)}
    for nm, vals in [('lead_to_archived_plan_minutes',lead/MINUTE),('lead_to_observed_completion_minutes',comp/MINUTE)]:
        lead_info[nm]= {'median':float(np.median(vals)),'mean':float(np.mean(vals)),'p25':float(np.quantile(vals,.25)),'p75':float(np.quantile(vals,.75))} if len(vals) else None
    lead_info['count_at_least_h_minutes_before_completion']={str(h):int((comp>=h*MINUTE).sum()) for h in HORIZONS}
    info['first_correct_alarm_lead_time_DESCRIPTIVE_ONLY']=lead_info
    return info,alerted,hits

def f1_counts(z):
    tp,fp,fn=np.moveaxis(z,-1,0)
    return 2*tp/np.maximum(1,2*tp+fp+fn)

def resample_parent_matrix(z,positive,reps=1200,seed=569):
    # Same frozen RNG draws, independent count construction. No new model selection.
    rng=np.random.default_rng(seed); out=np.zeros((reps,z.shape[1]),float)
    for flag in (False,True):
        block=z[positive==flag].astype(float); n=len(block)
        require(n>0,'empty_parent_stratum')
        for j in range(0,reps,40):
            w=rng.multinomial(n,np.full(n,1/n),size=min(40,reps-j))
            out[j:j+len(w)]+=w@block
    return out

def q95(x):return np.quantile(x,[.025,.975]).tolist()

def evaluate(targets,scores,parents,contracts,*,reps=1200):
    t=normalize_keys(targets); s=align(t,scores)
    require(set(t.columns)==set(KEYS+['t0','t_next','next_static_delay','next_archived_plan']),'target schema mismatch')
    names=NAMES;require(set(contracts)==set(names) and set(s)==set(KEYS+['prob_'+k for k in names]),'model inventory mismatch')
    for c in ('t0','t_next','next_archived_plan'):t[c]=utc(t[c])
    require(t[['t0','t_next','next_archived_plan']].notna().all().all(),'missing target timestamps')
    require(t.tau_ts.ge(t.t0).all() and t.tau_ts.lt(t.t_next).all() and t.tau_ts.lt(t.next_archived_plan).all(),'invalid strict clock')
    require(((t.tau_ts.astype('int64')-t.t0.astype('int64'))%STEP==0).all(),'off-grid query')
    require(t.next_static_delay.isin([0,1]).all() and t.next_static_delay.eq(t.t_next.gt(t.next_archived_plan).astype(int)).all(),'label mismatch')
    y=t.next_static_delay.to_numpy(np.int8);ids,ci=np.unique(t.case_seg.to_numpy(),return_inverse=True);n=len(ids)
    case_pos=np.bincount(ci,weights=y,minlength=n)>0
    lead=(t.next_archived_plan-t.tau_ts).astype('int64').to_numpy();comp=(t.t_next-t.tau_ts).astype('int64').to_numpy()
    require(t.groupby(KEYS[:2])[['t0','t_next','next_archived_plan','next_static_delay']].nunique().eq(1).all().all(),'interval inconsistency')
    require(t.loc[y==1,KEYS[:2]].drop_duplicates().case_seg.is_unique,'multiple first delay intervals')
    parents=parents[['case_seg','case:concept:name']].drop_duplicates().copy();require(parents.notna().all().all(),'missing parent identity')
    parents['case_seg']=parents.case_seg.astype(str);parents['case:concept:name']=parents['case:concept:name'].astype(str);parents=parents.drop_duplicates();require(parents.case_seg.is_unique,'ambiguous parent')
    pa=parents.set_index('case_seg')['case:concept:name'].reindex(ids);require(pa.notna().all(),'missing query parent')
    parentids,pi=np.unique(pa.to_numpy(),return_inverse=True);parent_pos=np.zeros(len(parentids),bool);np.logical_or.at(parent_pos,pi,case_pos)
    order=np.lexsort((t.k_idx.to_numpy(),t.tau_ts.astype('int64').to_numpy(),ci));weights=1/np.bincount(ci)[ci]
    result={'cohort':{'strict_predeadline_queries':len(t),'positive_queries':int(y.sum()),'negative_queries':int((1-y).sum()),'query_bearing_segments':n,'eligible_intervals':len(t[KEYS[:2]].drop_duplicates()),'positive_intervals':len(t.loc[y==1,KEYS[:2]].drop_duplicates()),'segments_with_positive_query':int(case_pos.sum()),'segments_without_positive_query':int((~case_pos).sum())},'opportunities':{},'models':{},'bootstrap':{},'contrasts':{},'monetary':{},'parent_clusters':len(parentids),'positive_parent_clusters':int(parent_pos.sum()),'replicates':reps,'seed':569,'independent_holdout':False}
    for h in HORIZONS:
        hit=np.zeros(n,bool);np.logical_or.at(hit,ci,(y==1)&(lead>=h*MINUTE));result['opportunities'][str(h)]=int(hit.sum())
    X=np.zeros((n,len(names),12),np.int64)
    for i,k in enumerate(names):
        p=s['prob_'+k].to_numpy(float);rec=contracts[k];th=rec['thresholds'];p0=th['primary_snapshot'];p5=th['secondary_D5']
        ece,bb=calibration(y,p)
        m={'primary':metric(y,p,p0),'secondary':metric(y,p,p5),'case_equal':metric(y,p,p0,weights),'ECE':ece,'bins':bb,'policies':{}}
        yes=p>=p0
        for j,mask in enumerate(((y==1)&yes,(y==0)&yes,(y==1)&~yes)):X[:,i,j]=np.bincount(ci,weights=mask,minlength=n).astype(np.int64)
        for policy,threshold in [('primary',p0),('D5',p5)]+list(rec.get('budget_thresholds',{}).items()):
            info,alerted,hits=alarm(y,p,threshold,ci,order,case_pos,lead,comp);info['threshold']=threshold
            if policy not in ('primary','D5'):
                frac=info['clean_case_first_alert_count']/info['observed_clean_cases'];info['realized_clean_case_alert_fraction']=frac;info['budget_violated']=bool(frac>float(policy))
            m['policies'][policy]=info
            if policy=='D5':
                X[:,i,3]=hits[:,2];X[:,i,4]=alerted-hits[:,2];X[:,i,5]=case_pos.astype(int)-hits[:,2];X[:,i,6:11]=hits;X[:,i,11]=alerted
        result['models'][k]=m
    Z=np.zeros((len(parentids),len(names),12),np.int64);np.add.at(Z,pi,X)
    matrix=np.column_stack([Z.reshape(len(parentids),-1),np.bincount(pi,minlength=len(parentids))]);del X,Z
    draws=resample_parent_matrix(matrix,parent_pos,reps=reps);point=matrix.sum(0);sample=draws[:,:-1].reshape(reps,len(names),12);base=point[:-1].reshape(len(names),12)
    sf=f1_counts(sample[:,:,:6].reshape(reps,len(names),2,3));bf=f1_counts(base[:,:6].reshape(len(names),2,3));labels=('primary_snapshot','D5_first_alarm')
    for ref,delta_key,ci_key in [(REF,'OC_minus_arm','paired_delta_95pct'),(HOEG,'arm_minus_HOEG','arm_minus_HOEG_95pct')]:
        ri=names.index(ref);out={}
        for i,k in enumerate(names):
            out[k]={}
            for j,label in enumerate(labels):
                z=sf[:,ri,j]-sf[:,i,j];d=bf[ri,j]-bf[i,j]
                if ref==HOEG:z=-z;d=-d
                out[k][label]={'point_F1':float(bf[i,j]),'F1_95pct':q95(sf[:,i,j]),delta_key:float(d),ci_key:q95(z)}
        result['bootstrap'][ref]=out
    gi=names.index(G)
    for k in ('case_soft_control','primary_soft_full',REF):
        i=names.index(k);result['contrasts'][G+'_minus_'+k]={label:{'delta':float(bf[gi,j]-bf[i,j]),'paired_delta_95pct':q95(sf[:,gi,j]-sf[:,i,j])} for j,label in enumerate(labels)}
    for name,(p,e,graded) in SCENARIOS.items():
        Bval=p*e*(193/13)*48;C=49.5*10/60
        def utility(v):
            hits=(.5*v[...,8]+.25*v[...,9]+.25*v[...,10]) if graded else v[...,8]
            return Bval*hits-C*v[...,11]
        U=utility(sample);u=utility(base);out={}
        for i,k in enumerate(names):
            d=U[:,gi]-U[:,i];out[k]={'net_EUR':float(u[i]),'net_EUR_95pct':q95(U[:,i]),'net_per_1000_EUR':float(u[i]*1000/point[-1]),'net_per_1000_EUR_95pct':q95(U[:,i]*1000/draws[:,-1]),'graph_minus_model_EUR':float(u[gi]-u[i]),'graph_minus_model_EUR_95pct':q95(d),'graph_minus_model_per_1000_EUR_95pct':q95(d*1000/draws[:,-1])}
        result['monetary'][name]=out
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release-dir',required=True);p.add_argument('--scores',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.release_dir).resolve();out=Path(a.out).resolve()
    require(not out.exists() and not out.is_relative_to(root),'write fresh output outside release directory')
    contracts={}
    for f in ('context_models','reference_models'):
        arms=json.loads((root/f/'model_contract.json').read_text(encoding='utf8'))['arms'];require(not set(arms)&set(contracts),'duplicate configuration');contracts.update(arms)
    res=evaluate(pd.read_parquet(root/'evaluation_targets.parquet'),pd.read_parquet(a.scores),pd.read_parquet(root/'context_events.parquet',columns=['case_seg','case:concept:name']),contracts)
    with out.open('x',encoding='utf8') as f:json.dump(res,f,indent=2,allow_nan=False)
    print('Fixed prediction, first-alert, bootstrap and core economic evaluation complete.',flush=True)
if __name__=='__main__':main()
