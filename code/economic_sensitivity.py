"""Extended conditional economic sensitivity from evaluate.py aggregate output.
No model fitting or threshold selection; no observed savings claim.
Use the fixed 26-model, 120-policy retrospective evaluation.
"""
import argparse, csv, hashlib, itertools, json, math, gzip
from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd

RATES={'local_48':48.,'direct_line_370_USD':370/1.1810,'comprehensive_line_10000_USD':10000/1.1810}
N=13983; DELAYED=4500; DURATION=193/13; WAGE=49.5
GRAPH='graph_full_soft'; HOEG='hoeg__teacher_only'; CASE='primary_soft_full'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def readj(p): return json.loads(p.read_text(encoding='utf-8'))

def upper_envelope(rows):
    # Exact rational intersections of the primary D5 net-utility lines in units of C.
    lines=[(r.model,int(r.tp),int(r.alerts)) for r in rows.itertuples()]+[('no_intervention',0,0)]
    cuts={Fraction(0)}
    for (a,t,n),(b,s,m) in itertools.combinations(lines,2):
        if t!=s:
            x=Fraction(n-m,t-s)
            if x>0: cuts.add(x)
    cuts=sorted(cuts); spans=[]
    for i,lo in enumerate(cuts):
        hi=cuts[i+1] if i+1<len(cuts) else None
        probe=(lo+hi)/2 if hi is not None else lo+1
        v=max(t*probe-n for _,t,n in lines)
        winners=tuple(a for a,t,n in lines if t*probe-n==v)
        if spans and spans[-1][2]==winners: spans[-1]=(spans[-1][0],hi,winners)
        else: spans.append((lo,hi,winners))
    return [{'benefit_cost_ratio_low':float(lo),'benefit_cost_ratio_high':None if hi is None else float(hi),'low_exact':str(lo),'high_exact':None if hi is None else str(hi),'models':list(w)} for lo,hi,w in spans]

def policy_table(result):
    if result.get('independent_holdout') is not False:
        raise ValueError('Expected retrospective evaluation')
    cohort=result['cohort']
    if (cohort['query_bearing_segments'],cohort['positive_intervals'],cohort['strict_predeadline_queries'])!=(N,DELAYED,70444):
        raise ValueError('Unexpected cohort')
    rows=[]
    for name,model in result['models'].items():
        policies=model['policies']
        if not {'primary','D5'}<=set(policies) or set(policies)-{'primary','D5','0.01','0.02','0.05','0.1'}:
            raise ValueError('Unexpected fixed policies')
        for k,r in policies.items():
            v=r['D_horizons_to_ARCHIVED_PLAN']['5']
            tp,fp,fn=(v[x] for x in ('tp','fp','fn'))
            if any(type(x) is not int or x<0 for x in (tp,fp,fn)) or tp+fn!=DELAYED or tp+fp>N:
                raise ValueError('Invalid first-alert counts')
            name_policy={'primary':'snapshot_F1','D5':'D5_F1'}.get(k,'clean_budget_'+k)
            th=float(r['threshold'])
            if not math.isfinite(th) or not 0<=th<=1:raise ValueError('Invalid threshold')
            rows.append(dict(model=name,policy=name_policy,threshold=th,tp=tp,fp=fp,fn=fn,alerts=tp+fp))
    d=pd.DataFrame(rows); main=d[d.policy.eq('D5_F1')].copy()
    if len(d)!=120 or len(main)!=26 or d.model.nunique()!=26 or d.duplicated(['model','policy']).any() or not {GRAPH,HOEG,CASE}<=set(d.model):
        raise ValueError('Incomplete fixed policy inventory')
    return d,main

def calc(d,rate,p,e,dur,minutes,k):
    B=p*e*dur*rate; C=WAGE*minutes/60; K=k*C
    gross=d.tp.to_numpy()*B; labour=d.alerts.to_numpy()*C; extra=d.fp.to_numpy()*K
    return B,C,K,gross,labour,extra,gross-labour-extra

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--evaluation',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);args=ap.parse_args()
    d,primary=policy_table(readj(args.evaluation)); checks=0;out=args.out_dir;out.mkdir(parents=True,exist_ok=False)
    # Controlled rate-only comparison, plus rare full-line disruption stress tests;
    # the probabilities are hypothetical, never estimated from the retrospective event log.
    named=[]
    scenarios=[(name+'_common_5pct',rate,.05) for name,rate in RATES.items()]+[(name+'_rare_0_1pct',rate,.001) for name,rate in RATES.items()]
    for name,rate,p in scenarios:
        B,C,K,g,l,x,u=calc(primary,rate,p,.5,DURATION,10,0)
        for i,r in enumerate(primary.itertuples()):
            named.append(dict(scenario=name,model=r.model,threshold=r.threshold,rate_eur_min=rate,p=p,e=.5,duration_minutes=DURATION,worker_minutes=10,benefit_per_hit=B,cost_per_alert=C,tp=int(r.tp),fp=int(r.fp),alerts=int(r.alerts),gross_eur=g[i],response_cost_eur=l[i],net_eur=u[i],net_per_1000=u[i]/N*1000,break_even_p=(int(r.alerts)*C)/(int(r.tp)*.5*DURATION*rate) if r.tp else None))
        named.append(dict(scenario=name,model='no_intervention',rate_eur_min=rate,p=p,e=.5,duration_minutes=DURATION,worker_minutes=10,benefit_per_hit=B,cost_per_alert=C,tp=0,fp=0,alerts=0,gross_eur=0,response_cost_eur=0,net_eur=0,net_per_1000=0))
    nd=pd.DataFrame(named);nd['rank_within_scenario']=nd.groupby('scenario').net_eur.rank(method='min',ascending=False).astype(int);nd.to_csv(out/'named_scenarios.csv',index=False)
    # One row per fixed policy x parameter combination. No threshold optimization.
    # Grid includes no downtime, rare severe shutdowns and original assumptions.
    gridpath=out/'fixed_policy_sensitivity.csv.gz'; grid_summary=[]; count=0
    with gzip.open(gridpath,'wt',newline='',encoding='utf-8') as f:
        fields=['scenario_id','rate_name','rate_eur_min','p','e','duration_minutes','worker_minutes','extra_unsuccessful_cost_ratio','benefit_per_hit','cost_per_alert','model','policy','threshold','tp','fp','alerts','net_eur']
        writer=csv.writer(f);writer.writerow(fields)
        for sid,(name,p,e,dur,mins,k) in enumerate(itertools.product(RATES,[0,.0001,.0005,.001,.005,.01,.05,.1],[.25,.5,.75],[5,DURATION,30],[5,10,20],[0,.5,1]),1):
            rate=RATES[name];B,C,K,g,l,x,u=calc(d,rate,p,e,dur,mins,k)
            vals=dict(zip(zip(d.model,d.policy),u)); prim={m:v for (m,policy),v in vals.items() if policy=='D5_F1'};prim['no_intervention']=0.
            best=max(prim.values());winners=sorted(m for m,v in prim.items() if math.isclose(v,best,rel_tol=0,abs_tol=1e-7))
            grid_summary.append(dict(scenario_id=sid,rate_name=name,rate_eur_min=rate,p=p,e=e,duration_minutes=dur,worker_minutes=mins,extra_unsuccessful_cost_ratio=k,benefit_per_hit=B,cost_per_alert=C,graph_net=prim[GRAPH],HOEG_net=prim[HOEG],case_net=prim[CASE],best_fixed_D5_net=best,best_fixed_D5_models=';'.join(winners)))
            for i,r in enumerate(d.itertuples()):writer.writerow([sid,name,rate,p,e,dur,mins,k,B,C,r.model,r.policy,r.threshold,r.tp,r.fp,r.alerts,u[i]])
            count+=len(d)
    gd=pd.DataFrame(grid_summary);gd.to_csv(out/'scenario_sensitivity_summary.csv',index=False)
    env=upper_envelope(primary); assert count==233280 and len(gd)==1944
    # Graph vs HOEG crossover, no extra penalty, identical intervention cost.
    a=primary.set_index('model');tg,ag=int(a.loc[GRAPH,'tp']),int(a.loc[GRAPH,'alerts']);th,ah=int(a.loc[HOEG,'tp']),int(a.loc[HOEG,'alerts']); crossover=(ah-ag)/(th-tg)
    # Independent endpoint checks on each primary scenario, including no intervention.
    for r in nd.itertuples():
        assert math.isclose(r.net_eur,r.tp*r.benefit_per_hit-r.alerts*r.cost_per_alert,abs_tol=1e-7);checks+=1
    summary={'version':'1.0','status':'COMPLETE_AGGREGATE_EXTENDED_ECONOMIC_SENSITIVITY_NO_PROMOTION','evaluation_sha256':sha(args.evaluation),'checks_passed':checks,'models':26,'frozen_policies':120,'parameter_combinations':len(gd),'fixed_policy_evaluations':count,'named_scenario_rows_including_no_intervention':len(nd),'rate_eur_min':RATES,'conversion_USD_per_EUR_2018':1.1810,'duration_minutes':DURATION,'wage_eur_hour':WAGE,'graph_HOEG_crossover_B_over_C_K0':crossover,'graph_break_even_B_over_C_K0':ag/tg,'HOEG_break_even_B_over_C_K0':ah/th,'upper_envelope_fixed_D5_K0':env,'named_scenarios':nd.where(pd.notna(nd),None).to_dict('records'),'new_model_scoring':False,'new_model_fit':False,'threshold_selection':False,'promotion_authorized':False,'independent_holdout':False,'new_bootstrap':False,'limitations':['Counterfactual conditional scenario utility, not observed savings.','External nominal cost rates from different settings and years; no inflation harmonization.','p, e, response time, extra penalty and most duration values are hypothetical; no transferability or feasibility guarantee.','Uniform incremental losses per delayed case and additive non-overlapping benefits; ignores shared stoppages, staffing, dispatch/expediting and deployment costs.','D5 correct first alarm relative to archived plan is a proxy for intervention opportunity, not observed success.','Best fixed policy comparisons descriptive only, no TEST-based selection; grid frequencies are not probabilities.','No new bootstrap intervals for higher costs; original €48 scenario retains previously reported conditional intervals.']}
    # JSON strict: pandas missing fields converted by roundtrip.
    summary['named_scenarios']=json.loads(nd.to_json(orient='records',double_precision=15))
    (out/'v4_625_1_extended_economic_sensitivity_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    # Dimensionless sensitivity plot: all candidates included in envelope; selected curves for clarity.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.geomspace(.8,35,800);fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    names={GRAPH:'Graph teacher–student',HOEG:'HOEG',CASE:'Case-centric reference','multiview__pca48_hard':'Multiview PCA48 hard','case_soft_plus_context_stats':'Case + context statistics'}
    all_y=[]
    for r in primary.itertuples():
        yy=(x*r.tp-r.alerts)/N*1000;all_y.append(yy)
        if r.model in names:ax.plot(x,yy,label=names[r.model],linewidth=1.6)
    ax.plot(x,np.maximum(0,np.max(all_y,axis=0)),label='Best of all 26 + no intervention',linestyle='--',linewidth=2)
    ax.axhline(0,linestyle=':',color='gray',label='No intervention');ax.set_xscale('log');ax.set_xticks([1,2,5,10,20,30],labels=['1','2','5','10','20','30']);ax.set_xlabel('Expected benefit per timely warning / response cost (B/C)');ax.set_ylabel('Net utility (response-cost units per 1,000 segments)');ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper left');fig.savefig(out/'economic_sensitivity.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='named_scenarios'},indent=2));print(nd[nd.model.isin([GRAPH,HOEG,CASE,'no_intervention'])|nd.rank_within_scenario.eq(1)][['scenario','model','net_eur','rank_within_scenario']].to_string(index=False))

if __name__=='__main__':main()
