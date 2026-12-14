#!/usr/bin/env python3
"""Retrospective fixed-policy subsystem analysis. No fitting or threshold selection.
Supply separately permitted, mutually aligned evaluation targets, scores and
subsystem event projection. Does not provide access to industrial records.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import csv
KEYS=['case_seg','k_idx','tau_ts']
GROUPS=('SLS','FTS','ZLS','UNASSIGNED')
MODELS=('graph_full_soft','case_soft_control','primary_soft_full')
THRESHOLDS={'graph_full_soft':(.30,.64),'case_soft_control':(.29,.44),'primary_soft_full':(.24,.35)}
H=(0,1,5,10,15)
MINUTE=60_000_000_000

def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)

def utc(s):return pd.to_datetime(s,utc=True,format='mixed',errors='raise').astype('datetime64[ns, UTC]')
def normalize(x):
    x=x.copy().reset_index(drop=True);need(x[KEYS].notna().all().all(),'Missing query keys')
    x['case_seg']=x.case_seg.astype(str).str.strip();x['k_idx']=x.k_idx.astype('int64');x['tau_ts']=utc(x.tau_ts)
    need(not x.duplicated(KEYS).any() and x.case_seg.ne('').all(),'Invalid query keys');return x

def aligned(left,right):
    right=normalize(right);need(len(left)==len(right),'Different query counts')
    z=left[KEYS].merge(right,on=KEYS,sort=False,how='left',validate='one_to_one',indicator=True)
    need(z['_merge'].eq('both').all() and z[KEYS].equals(left[KEYS]),'Query-key alignment failure');return z.drop(columns='_merge')

def ratio(a,b):return float(a/b) if b else None

def counts(tp,fp,fn):
    return {'tp':int(tp),'fp':int(fp),'fn':int(fn),'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)}

def assignments(e,anchors,field):
    # Same exact-time, transport-category-only rule as V4.263.3. Never choose
    # a nearby event, or break an ambiguous same-time tie by outcome.
    a=anchors[['case_seg',field]].copy();need(a.case_seg.is_unique and a[field].notna().all(),'Invalid anchor inventory')
    z=e.loc[e.category.eq('transport'),['case_seg','time:timestamp','subsystemtype']].merge(a,on='case_seg',how='inner',validate='many_to_one')
    z=z[z['time:timestamp'].eq(z[field])];lookup=z.groupby('case_seg').subsystemtype.agg(lambda v:set(v))
    ans=[];diagnostic={'anchor_not_matched':0,'ambiguous_same_timestamp_subsystem':0,'missing_or_other_label':0}
    for c in a.case_seg:
        v=lookup.get(c,set())
        if not v:diagnostic['anchor_not_matched']+=1;ans.append('UNASSIGNED')
        elif len(v)!=1:diagnostic['ambiguous_same_timestamp_subsystem']+=1;ans.append('UNASSIGNED')
        else:
            label=next(iter(v))
            if label not in GROUPS[:3]:diagnostic['missing_or_other_label']+=1;label='UNASSIGNED'
            ans.append(label)
    return pd.Series(ans,index=a.case_seg,dtype='object'),diagnostic

def analyze(q,e,scores,*,reps=1200):
    q=normalize(q);scores=aligned(q,scores)
    for c in ('t0','t_next','next_static_plan'):q[c]=utc(q[c])
    need(q[['t0','t_next','next_static_plan']].notna().all().all(),'Missing target timing')
    need(q.tau_ts.ge(q.t0).all() and q.tau_ts.lt(q.t_next).all() and q.tau_ts.lt(q.next_static_plan).all(),'Invalid strict predeadline cohort')
    need(((q.tau_ts.astype('int64')-q.t0.astype('int64'))%(5*MINUTE)==0).all(),'Off-grid query')
    need(q.y_next_delay.isin([0,1]).all() and q.y_next_delay.eq(q.t_next.gt(q.next_static_plan).astype(int)).all(),'Label inconsistency')
    need(q.groupby(KEYS[:2])[['t0','t_next','next_static_plan','y_next_delay']].nunique().eq(1).all().all(),'Interval inconsistency')
    y=q.y_next_delay.to_numpy(np.int8);ids,ci=np.unique(q.case_seg.to_numpy(),return_inverse=True);n=len(ids)
    pos=np.bincount(ci,weights=y,minlength=n)>0
    positive=q.loc[y==1,KEYS[:2]+['t_next']].drop_duplicates();need(positive.case_seg.is_unique,'Multiple positive intervals')
    order=np.lexsort((q.k_idx.to_numpy(),q.tau_ts.astype('int64').to_numpy(),ci))
    first=q.iloc[order].drop_duplicates('case_seg');need(first.t0.le(first.tau_ts).all(),'Anchor not observed')
    e=e.copy();need(e[['case_seg','case:concept:name','time:timestamp']].notna().all().all(),'Missing event identity or time')
    for c in ('case_seg','case:concept:name'):e[c]=e[c].astype(str).str.strip()
    e['time:timestamp']=utc(e['time:timestamp']);e['category']=e.category.astype('string').str.strip().str.lower();e['subsystemtype']=e.subsystemtype.astype('string').str.strip().str.upper().fillna('')
    pa=e[['case_seg','case:concept:name']].drop_duplicates();need(pa.case_seg.is_unique,'Ambiguous parent identity');parents=pa.set_index('case_seg')['case:concept:name'].reindex(ids);need(parents.notna().all(),'Missing query parent')
    _,pi=np.unique(parents.to_numpy(),return_inverse=True);np_=int(pi.max()+1);parentpos=np.zeros(np_,bool);np.logical_or.at(parentpos,pi,pos)
    ig,idiag=assignments(e,first,'t0');tg,tdiag=assignments(e,positive,'t_next');initial=ig.reindex(ids).to_numpy();target=tg.reindex(ids).fillna('NO_TARGET').to_numpy()
    need(set(initial)<=set(GROUPS) and set(target[pos])<=set(GROUPS),'Group partition error')
    lead=(q.next_static_plan-q.tau_ts).astype('int64').to_numpy();opp=np.zeros((n,len(H)),bool)
    for j,h in enumerate(H):np.logical_or.at(opp[:,j],ci,(y==1)&(lead>=h*MINUTE))
    need(np.array_equal(opp[:,0],pos),'D0 opportunity mismatch')
    out={'cohort':{'queries':len(q),'positive_queries':int(y.sum()),'segments':n,'positive_segments':int(pos.sum()),'no_target_segments':int((~pos).sum()),'parent_orders':np_,'eligible_intervals':len(q[KEYS[:2]].drop_duplicates())},'initial_assignment_diagnostics':idiag,'target_assignment_diagnostics':tdiag,'initial_groups':{},'target_groups':{},'models':{},'paired_D5_descriptive_intervals':{},'target_transition_counts':{},'opportunities':{str(h):int(opp[:,j].sum()) for j,h in enumerate(H)}}
    for g in GROUPS:
        a=initial==g;b=target==g
        out['initial_groups'][g]={'segments':int(a.sum()),'positive_segments':int((a&pos).sum()),'no_target_segments':int((a&~pos).sum()),'queries':int(a[ci].sum()),'positive_queries':int(y[a[ci]].sum()),'parent_orders':int(len(np.unique(pi[a]))),'opportunities':{str(h):int(opp[a,j].sum()) for j,h in enumerate(H)}}
        out['target_groups'][g]={'positive_segments':int(b.sum()),'opportunities':{str(h):int(opp[b,j].sum()) for j,h in enumerate(H)}}
        out['target_transition_counts'][g]={gg:int((a&(target==gg)).sum()) for gg in GROUPS}
    need(sum(v['segments'] for v in out['initial_groups'].values())==n and sum(v['positive_segments'] for v in out['target_groups'].values())==int(pos.sum()),'Group totals differ')
    # Parent-level count matrices, with each model evaluated at its own frozen D5 threshold.
    Z=np.zeros((np_,len(GROUPS),len(MODELS),3),np.int64)
    for i,k in enumerate(MODELS):
        p=scores['prob_'+k].to_numpy(float);need(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),'Invalid probability')
        model={'primary_threshold':THRESHOLDS[k][0],'D5_threshold':THRESHOLDS[k][1],'pooled':{},'initial':{},'target':{}}
        for policy,th in zip(('primary','D5'),THRESHOLDS[k]):
            yes=p>=th;sel=order[yes[order]];_,ix=np.unique(ci[sel],return_index=True);alarm=sel[ix];alert=np.zeros(n,bool);alert[ci[alarm]]=True
            hit=np.zeros((n,len(H)),bool);right=alarm[y[alarm]==1]
            for j,h in enumerate(H):hit[ci[right],j]=lead[right]>=h*MINUTE
            need((hit<=opp).all(),'True alarms exceed observation opportunity')
            def alarm_stats(a):
                ac=int((alert&a).sum());positive_n=int((pos&a).sum());clean=int((alert&a&~pos).sum());wrong=int((alert&a&pos&~hit[:,0]).sum())
                return {'alerted_segments':ac,'clean_alerts':clean,'wrong_interval_alerts':wrong,'insufficient_lead_D5':int((a&hit[:,0]&~hit[:,2]).sum()),'clean_alert_fraction':ratio(clean,int((a&~pos).sum())),'horizons':{str(h):counts(int(hit[a,j].sum()),ac-int(hit[a,j].sum()),positive_n-int(hit[a,j].sum())) for j,h in enumerate(H)}}
            model['pooled'][policy]=alarm_stats(np.ones(n,bool))
            for gi,g in enumerate(GROUPS):
                a=initial==g;b=target==g;model['initial'].setdefault(g,{})[policy]=alarm_stats(a)
                model['target'].setdefault(g,{})[policy]={str(h):{'correct':int(hit[b,j].sum()),'recall':ratio(int(hit[b,j].sum()),int(b.sum())),'recall_given_opportunity':ratio(int(hit[b,j].sum()),int(opp[b,j].sum()))} for j,h in enumerate(H)}
                if policy=='D5':
                    for jj,val in enumerate((hit[:,2],alert&~hit[:,2],pos&~hit[:,2])):np.add.at(Z[:,gi,i,jj],pi[a],val[a].astype(int))
            for h in H:
                for key in ('tp','fp','fn'):need(sum(model['initial'][g][policy]['horizons'][str(h)][key] for g in GROUPS)==model['pooled'][policy]['horizons'][str(h)][key],'Subgroup confusion does not sum')
                need(sum(model['target'][g][policy][str(h)]['correct'] for g in GROUPS)==model['pooled'][policy]['horizons'][str(h)]['tp'],'Target recall count does not sum')
        for g in (*GROUPS,'POOLED'):
            a=np.ones(len(q),bool) if g=='POOLED' else (initial==g)[ci];yes=p[a]>=THRESHOLDS[k][0];yy=y[a];tp=int(((yy==1)&yes).sum());fp=int(((yy==0)&yes).sum());fn=int(((yy==1)&~yes).sum());tn=int(((yy==0)&~yes).sum());m={**counts(tp,fp,fn),'tn':tn,'average_precision':float(average_precision_score(yy,p[a])) if len(np.unique(yy))==2 else None}
            if g=='POOLED':model['pooled']['snapshot_query_metrics']=m
            else:model['initial'][g]['snapshot_query_metrics']=m
        out['models'][k]=model
    # Stratify resampling by parent-level presence of a canonical positive query.
    # Use common draws across groups and arms; report descriptive intervals only.
    if reps:
        rng=np.random.default_rng(569);flat=Z.reshape(np_,-1);samples=np.zeros((reps,flat.shape[1]),float)
        for flag in (False,True):
            block=flat[parentpos==flag];size=len(block);need(size>0,'Empty parent bootstrap stratum')
            for j in range(0,reps,40):
                w=rng.multinomial(size,np.full(size,1/size),size=min(40,reps-j));samples[j:j+len(w)]+=w@block
        s=samples.reshape(reps,len(GROUPS),len(MODELS),3)
        d=2*s[:,:,:,0]+s[:,:,:,1]+s[:,:,:,2];f=np.divide(2*s[:,:,:,0],d,out=np.full_like(d,np.nan),where=d>0)
        for gi,g in enumerate(GROUPS):
            info=out['initial_groups'][g];out['paired_D5_descriptive_intervals'][g]={}
            # Prespecified reporting safeguard for sparse strata, not case removal.
            if info['parent_orders']<30 or min(info['positive_segments'],info['no_target_segments'])<10:continue
            for i,k in enumerate(MODELS[1:],1):
                vals=f[:,gi,0]-f[:,gi,i];valid=np.isfinite(vals)
                a=out['models'][MODELS[0]]['initial'][g]['D5']['horizons']['5']['f1'];b=out['models'][k]['initial'][g]['D5']['horizons']['5']['f1']
                out['paired_D5_descriptive_intervals'][g][k]={'point_difference':a-b,'valid_draws':int(valid.sum()),'percentile_95pct':np.quantile(vals[valid],[.025,.975]).tolist() if valid.sum()==reps else None}
    return out

def check_reference(result,ref):
    c=result['cohort'];rc=ref['cohort'];need((c['queries'],c['positive_queries'],c['segments'],c['positive_segments'],c['no_target_segments'],c['eligible_intervals'])==(rc['strict_predeadline_queries'],rc['positive_queries'],rc['query_bearing_segments'],rc['segments_with_positive_query'],rc['segments_without_positive_query'],rc['eligible_intervals']),'Canonical cohort totals differ')
    checks=0
    for h in H:
        need(result['opportunities'][str(h)]==ref['opportunity_ceilings_to_ARCHIVED_PLAN'][str(h)]['cases_with_observation_opportunity_at_horizon'],'Opportunity count differs');checks+=1
    for k in MODELS:
        m=ref['models'][k];a=result['models'][k]['pooled'];need((m['primary_fixed_threshold'],m['D5_fixed_threshold'])==THRESHOLDS[k],'Frozen threshold mismatch')
        for policy,field in [('primary','primary_strict_first_alarm'),('D5','secondary_D5_strict_first_alarm')]:
            z=m[field];v=a[policy]
            for h in H:
                for key in ('tp','fp','fn','precision','recall','f1'):
                    need(abs(v['horizons'][str(h)][key]-z['D_horizons_to_ARCHIVED_PLAN'][str(h)][key])<=1e-12,'Frozen first-alarm metric mismatch');checks+=1
            for key,other in [('alerted_segments','case_any_alert_E_PERMISSIVE_NOT_LOCALIZATION'),('clean_alerts','clean_case_first_alert_count'),('wrong_interval_alerts','wrong_interval_first_alert_count')]:
                truth=z[other]['alerted_cases'] if key=='alerted_segments' else z[other];need(v[key]==truth,'Frozen alert count mismatch');checks+=1
        snap=a['snapshot_query_metrics'];rs=m['primary_predeadline_query_metrics']
        for key in ('tp','fp','fn','tn'):need(snap[key]==rs['confusion'][key],'Snapshot confusion mismatch');checks+=1
        for key,other in [('f1','F1'),('precision','precision'),('recall','recall'),('average_precision','average_precision')]:need(abs(snap[key]-rs[other])<=1e-12,'Snapshot metric mismatch');checks+=1
    return checks

def selftest():
    d=pd.Timestamp('2024-01-01T00:00:00Z');dt=lambda m:d+pd.Timedelta(minutes=m)
    q=pd.DataFrame([('a',0,dt(0),dt(0),dt(10),dt(7),1),('a',0,dt(5),dt(0),dt(10),dt(7),1),('b',0,dt(0),dt(0),dt(5),dt(6),0),('c',0,dt(0),dt(0),dt(5),dt(6),0),('d',0,dt(0),dt(0),dt(10),dt(7),1)],columns=KEYS+['t0','t_next','next_static_plan','y_next_delay'])
    e=pd.DataFrame([('a','p1',dt(0),'transport','SLS'),('a','p1',dt(10),'transport','FTS'),('b','p2',dt(0),'transport','SLS'),('c','p3',dt(0),'transport','ZLS'),('c','p3',dt(0),'transport','FTS'),('d','p1',dt(0),'transport','FTS'),('d','p1',dt(10),'transport','FTS')],columns=['case_seg','case:concept:name','time:timestamp','category','subsystemtype'])
    s=q[KEYS].copy()
    for k in MODELS:s['prob_'+k]=[.8,.99,.9,.1,.8]
    r=analyze(q,e,s.sample(frac=1,random_state=42),reps=20);m=r['models'][MODELS[0]]
    need(r['initial_groups']['SLS']['segments']==2 and r['initial_groups']['UNASSIGNED']['segments']==1 and r['target_groups']['FTS']['positive_segments']==2,'Synthetic subgroup assignment')
    need(m['pooled']['D5']['horizons']['5']['tp']==2 and m['pooled']['D5']['clean_alerts']==1,'Synthetic first alarm')
    s.loc[0,'prob_graph_full_soft']=.1;r=analyze(q,e,s,reps=0);need(r['models'][MODELS[0]]['pooled']['D5']['horizons']['5']['tp']==1,'Insufficient lead not counted as D5 hit')
    for bad in (s.iloc[:-1],pd.concat([s.iloc[:-1],s.iloc[:1]],ignore_index=True)):
        try:analyze(q,e,bad,reps=0)
        except RuntimeError:pass
        else:raise RuntimeError('Invalid score keys accepted')
    # Exercise reportable paired intervals with both parent strata and sufficient support.
    qq=[];ee=[];ss=[]
    for i in range(32):
        a=q.copy();b=e.copy();c=s.copy()
        for frame in (a,b,c):frame['case_seg']=frame.case_seg+'_'+str(i)
        b['case:concept:name']=b['case:concept:name']+'_'+str(i)
        qq.append(a);ee.append(b);ss.append(c)
    big=analyze(pd.concat(qq),pd.concat(ee),pd.concat(ss),reps=40)
    ci=big['paired_D5_descriptive_intervals']['SLS']['case_soft_control'];need(ci['valid_draws']==40 and ci['percentile_95pct'] is not None and ci['point_difference']<0,'Paired interval test failed')
    # Verify a future transport cannot change the initial group, even when it
    # determines the retrospective target group.
    ee0=e.copy();ee0.loc[ee0['time:timestamp'].eq(dt(10)),'subsystemtype']='ZLS'
    changed=analyze(q,ee0,s,reps=0);need(changed['initial_groups']==r['initial_groups'] and changed['target_groups']['ZLS']['positive_segments']==2,'Future subsystem changed initial group')
    print('Synthetic subgroup, first-alarm, paired bootstrap, sparse-stratum, future-event and key-integrity tests passed.',flush=True)


DISPLAY_NAMES={'graph_full_soft':'FirstDelayNet','case_soft_control':'Matched case','primary_soft_full':'Soft reference'}

def display_rows(result):
    """Format the two canonical subgroup tables from aggregate results only."""
    initial=[];target=[];contrasts=[]
    def fmt(x,n=3):return '' if x is None else format(x,f'.{n}f')
    for g in GROUPS:
        gi=result['initial_groups'][g];tg=result['target_groups'][g]
        if gi['segments'] or tg['positive_segments']:
            if tg['positive_segments']:
                target.append([g,'Opportunity',str(tg['positive_segments']),*[fmt(tg['opportunities'][str(h)]/tg['positive_segments']) for h in H]])
            for k in MODELS:
                m=result['models'][k];a=m['initial'][g];d=a['D5'];s=a['snapshot_query_metrics']
                if gi['segments']:
                    initial.append([g,DISPLAY_NAMES[k],fmt(s['f1']),fmt(s['average_precision']),fmt(d['horizons']['5']['precision']),fmt(d['horizons']['5']['recall']),*[fmt(d['horizons'][str(h)]['f1']) for h in H],fmt(None if d['clean_alert_fraction'] is None else 100*d['clean_alert_fraction'],2)])
                if tg['positive_segments']:
                    target.append([g,DISPLAY_NAMES[k],'',*[fmt(m['target'][g]['D5'][str(h)]['recall']) for h in H]])
        for k,c in result['paired_D5_descriptive_intervals'].get(g,{}).items():
            ci=c['percentile_95pct'];contrasts.append([g,DISPLAY_NAMES[k],fmt(c['point_difference']),fmt(ci[0]) if ci else '',fmt(ci[1]) if ci else '',c['valid_draws']])
    return initial,target,contrasts

def write_tables(result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=display_rows(result)
    for name,header,data in zip(('canonical_subsystems','canonical_target_subsystems','canonical_subsystem_contrasts'),(['group','model','Q_F1','AP','P','R','D0','D1','D5','D10','D15','clean_percent'],['target','model','positives','D0','D1','D5','D10','D15'],['group','comparator','difference','lower','upper','draws']),rows):
        with (out/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(data)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('self-test')
    a=sub.add_parser('analyze');a.add_argument('--targets',type=Path,required=True);a.add_argument('--scores',type=Path,required=True);a.add_argument('--subsystem-events',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--archived-reference',type=Path);a.add_argument('--authorize-private-use',action='store_true')
    t=sub.add_parser('tables');t.add_argument('--summary',type=Path,required=True);t.add_argument('--out-dir',type=Path,required=True);t.add_argument('--authorize-private-use',action='store_true')
    args=p.parse_args()
    if args.command=='self-test':selftest();return
    need(args.authorize_private_use,'Use only separately permitted data and outputs')
    if args.command=='tables':
        write_tables(json.loads(args.summary.read_text(encoding='utf-8-sig')),args.out_dir);return
    need(not args.out.exists(),'Output already exists')
    # Accept the frozen evaluation contract, adapting names only. No target fields are used in scoring.
    q=pd.read_parquet(args.targets,columns=KEYS+['t0','t_next','next_archived_plan','next_static_delay']).rename(columns={'next_archived_plan':'next_static_plan','next_static_delay':'y_next_delay'})
    s=pd.read_parquet(args.scores,columns=KEYS+['prob_'+k for k in MODELS]);e=pd.read_parquet(args.subsystem_events,columns=['case_seg','case:concept:name','category','time:timestamp','subsystemtype'])
    result=analyze(q,e,s)
    result['archived_reference_checks']=check_reference(result,json.loads(args.archived_reference.read_text(encoding='utf-8-sig'))) if args.archived_reference else None
    result.update({'independent_holdout':False,'model_fit':False,'model_forward':False,'threshold_selection':False,'private_only':True})
    with args.out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
