"""Generate canonical retrospective manuscript tables and figures from fixed evaluation outputs.
No threshold search, fitting, or new inference. Inputs may contain private records;
write outputs to an authorized private directory. Figures reproduce plotted values,
not the exact typography of the archived manuscript PDF.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate as ev
import economic_sensitivity as econ

MODELS=dict(zip([
'FirstDelayNet','Task-adapted HOEG','Standalone Transformer','Sequence LSTM','Snapshot LSTM','Observed XGBoost','Observed CatBoost','Case reference (soft)','FirstDelayNet-Case','FirstDelayNet-Subsystem','FirstDelayNet-Multiview','FirstDelayNet-Stats','Observed + context stats','FirstDelayNet-Teacher','Matched case teacher','Subsystem teacher','Multiview teacher','Matched case + logit','Matched case + PCA48','Matched case (hard)','Multiview + logit','Multiview + PCA48','Multiview (hard)','Case reference + logit','Case reference + PCA48','Case reference (hard)'],[
'graph_full_soft','hoeg__teacher_only','standalone_transformer','sequence_lstm','snapshot_lstm','observed_only_hard','catboost_observed19_hard','primary_soft_full','case_soft_control','subsystem_soft_control','multiview_soft_reference','case_soft_plus_context_stats','observed_plus_context_stats','graph__teacher_only','case__teacher_only','subsystem__teacher_only','multiview__teacher_only','case__logit_hard','case__pca48_hard','case__full_hard','multiview__logit_hard','multiview__pca48_hard','multiview__full_hard','logit_hard','pca48_hard','full_hard']))
PLOT_MODELS=['FirstDelayNet','FirstDelayNet-Case','FirstDelayNet-Multiview','FirstDelayNet-Stats','Task-adapted HOEG']
POLICIES={'Snapshot F1':'primary','D5 F1':'D5','1% target':'0.01','2% target':'0.02','5% target':'0.05','10% target':'0.1'}
FACTORS={'momentum_if_event_end':'Station event-flow momentum','observed_transport_global_5m':'Global transport count (5 min)','burstiness_cv_60m_event_end':'Station event-count burstiness (60 min)','active_cases_1h':'Cases with observed activity (60 min)','ewma_if_event_end':'Smoothed station event flow (EWMA)','observed_transport_global_60m':'Global transport count (60 min)'}

def need(ok,msg):
    if not bool(ok):raise ValueError(msg)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def localization(targets,scores,result):
    """DL through earliest positive query inclusive; AC adds all no-target queries."""
    t=ev.normalize_keys(targets);s=ev.align(t,scores)
    need(set(s.columns)==set(ev.KEYS+['prob_'+k for k in ev.NAMES]),'Score inventory')
    y=t.next_static_delay.to_numpy(np.int8);need(t.next_static_delay.isin([0,1]).all(),'Invalid labels')
    positive=t.loc[y==1].groupby('case_seg',observed=True).tau_ts.min()
    first=t.case_seg.map(positive);delayed=first.notna().to_numpy();dl=delayed & t.tau_ts.le(first).to_numpy();ac=dl|~delayed
    need(int(y[dl].sum())==len(positive)==int(y[ac].sum()),'Expected exactly one earliest positive per delayed segment')
    out={}
    for k in ev.NAMES:
        p=s['prob_'+k].to_numpy(float);need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probability')
        yes=p>=result['models'][k]['policies']['primary']['threshold'];out[k]={}
        for name,mask in [('DL',dl),('AC',ac)]:
            yy=y[mask];z=yes[mask];tp=int(((yy==1)&z).sum());fp=int(((yy==0)&z).sum());fn=int(((yy==1)&~z).sum());tn=int(((yy==0)&~z).sum())
            out[k][name]={'rows':int(mask.sum()),'tp':tp,'fp':fp,'fn':fn,'tn':tn,**ev.ratios(tp,fp,fn)}
    return out

def build_tables(result,loc,attribution):
    """Return column headers and rows; use full precision until presentation."""
    need(result.get('independent_holdout') is False and set(result['models'])==set(MODELS.values()),'Expected canonical retrospective 26-arm evaluation')
    c=result['cohort'];need((c['strict_predeadline_queries'],c['query_bearing_segments'],c['positive_intervals'])==(70444,13983,4500),'Canonical cohort mismatch')
    need(sum(len(m['policies']) for m in result['models'].values())==120,'Fixed policy inventory')
    tables={}
    def add(n,h,r):tables[n]=(h,r)
    main=[];horizons=[];secondary=[];counts=[];pol=[];money=[]
    for label,k in MODELS.items():
        m=result['models'][k];p=m['primary'];a=m['policies']['D5'];primary=m['policies']['primary'];z=a['D_horizons_to_ARCHIVED_PLAN']
        main.append([label,primary['threshold'],*[p[x] for x in ('precision','recall','F1','average_precision','AUROC','Brier')]])
        horizons.append([label,a['threshold'],*[z[str(h)]['f1'] for h in ev.HORIZONS],a['clean_case_first_alert_count']])
        d=loc[k];need(d['DL']['rows']==16076 and d['AC']['rows']==56767 and d['DL']['tp']+d['DL']['fn']==4500 and d['AC']['tp']+d['AC']['fn']==4500,'Localization population mismatch')
        secondary.append([label,m['case_equal']['F1'],d['DL']['f1'],d['AC']['f1'],m['ECE']])
        for sub in ('DL','AC'):counts.append([label,sub,*[d[sub][x] for x in ('rows','tp','fp','fn','tn','precision','recall','f1')]])
        for name,policy in POLICIES.items():
            if policy not in m['policies']:continue
            v=m['policies'][policy];r=v['D_horizons_to_ARCHIVED_PLAN']['5'];pol.append([label,name,v['threshold'],r['tp']+r['fp'],r['tp'],100*v['clean_case_first_alert_count']/v['observed_clean_cases'],r['precision'],r['recall'],r['f1']])
    add('test_primary',['Model','threshold','precision','recall','F1','AP','AUROC','Brier'],main)
    add('test_horizons',['Model','threshold','D0','D1','D5','D10','D15','clean_alerts'],horizons)
    add('test_secondary',['Model','case_equal_F1','DL_F1','AC_F1','ECE'],secondary)
    add('localization_counts',['Model','subset','rows','TP','FP','FN','TN','precision','recall','F1'],counts)
    add('fixed_operating_points',['Model','Policy','threshold','alerts','TP','clean_percent','precision','recall','F1'],pol)
    add('graph_operating_points',tables['fixed_operating_points'][0][1:],[r[1:] for r in pol if r[0]=='FirstDelayNet'])
    contrasts=[]
    for label in ('FirstDelayNet-Case','Case reference (soft)','FirstDelayNet-Multiview','Task-adapted HOEG'):
        k=MODELS[label];row=[label]
        for endpoint in ('primary_snapshot','D5_first_alarm'):
            if k=='hoeg__teacher_only':
                b=result['bootstrap'][ev.HOEG][ev.G][endpoint];delta=b['arm_minus_HOEG'];ci=b['arm_minus_HOEG_95pct']
            else:
                b=result['contrasts'][ev.G+'_minus_'+k][endpoint];delta=b['delta'];ci=b['paired_delta_95pct']
            row.extend([delta,*ci])
        contrasts.append(row)
    add('graph_contrasts',['Comparator','query_delta','query_low','query_high','D5_delta','D5_low','D5_high'],contrasts)
    _,fixed=econ.policy_table(result);by={r.model:r for r in fixed.itertuples()};rates=list(econ.RATES.values())
    for label in list(MODELS)+['No additional intervention']:
        r=by[MODELS[label]] if label in MODELS else None
        vals=[0. if r is None else probability*.5*econ.DURATION*rate*r.tp-econ.WAGE*10/60*r.alerts for probability in (.05,.001) for rate in rates]
        money.append([label,*vals])
    add('economic_all',['Model','L_5pct','D_5pct','H_5pct','L_0.1pct','D_0.1pct','H_0.1pct'],money)
    m={r[0]:r[1:] for r in money};selected=['FirstDelayNet','Case reference (soft)','FirstDelayNet-Stats','FirstDelayNet-Multiview','Multiview + PCA48','Task-adapted HOEG','No additional intervention']
    add('economic_examples',['Model','local','direct','comprehensive'],[[k,m[k][0],m[k][1],m[k][5]] for k in selected])
    top=attribution['top_six_named_operational_factors'];need(len(top)==6 and len({r['feature'] for r in top})==6,'Attribution feature inventory')
    # Retain exact feature identifiers for traceability. Readable names are only presentation aliases.
    add('predictive_factors',['Operational input','mean_abs_raw_margin'],[[FACTORS.get(r['feature'],r['feature']),r['mean_abs_raw_margin']] for r in top])
    return tables

def render_figures(result,tables,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h=ev.HORIZONS
    fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained')
    for label in PLOT_MODELS:
        a=result['models'][MODELS[label]]['policies']['D5']['D_horizons_to_ARCHIVED_PLAN'];ax.plot(h,[a[str(v)]['f1'] for v in h],marker='o',label=label)
    ax.set(xticks=h,xlabel='Minimum warning time (minutes)',ylabel='First-alarm F1');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(out/'fixed_warning_horizons.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained')
    for label in PLOT_MODELS:
        rows=[r for r in tables['fixed_operating_points'][1] if r[0]==label];need(len(rows)==6,'Plot policy inventory')
        artist=ax.scatter([r[7] for r in rows],[r[6] for r in rows],label=label);r=next(r for r in rows if r[1]=='D5 F1');ax.scatter(r[7],r[6],s=110,facecolors='none',edgecolors=artist.get_facecolors()[0])
    ax.set(xlabel='D5 recall',ylabel='D5 precision');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(out/'frozen_alarm_operating_points.pdf');plt.close(fig)
    _,fixed=econ.policy_table(result);x=np.linspace(0,8,801);fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained');lines=[]
    names=['FirstDelayNet','Case reference (soft)','Multiview + PCA48','Task-adapted HOEG'];inv={v:k for k,v in MODELS.items()}
    for r in fixed.itertuples():
        y=(x*r.tp-r.alerts)/econ.N;lines.append(y)
        if inv[r.model] in names:ax.plot(x,y,label=inv[r.model])
    ax.plot(x,np.maximum(0,np.max(lines,axis=0)),'--',label='Upper envelope + no intervention');ax.axhline(0,color='gray',linestyle=':')
    for span in econ.upper_envelope(fixed):
        if ev.G in span['models']:
            lo=max(x[0],span['benefit_cost_ratio_low']);hi=min(x[-1],span['benefit_cost_ratio_high'] or x[-1]);
            if hi>lo:ax.axvspan(lo,hi,alpha=.12)
    ax.set(xlabel='Expected benefit / response cost (B/C)',ylabel='Net utility / (response cost × segments)');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(out/'economic_utility_envelope.pdf');plt.close(fig)

def write_outputs(result,loc,attribution,out):
    tables=build_tables(result,loc,attribution);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for name,(header,rows) in tables.items():
        with (out/(name+'.csv')).open('x',encoding='utf8',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
    render_figures(result,tables,out)
    return tables

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',required=True,type=Path);p.add_argument('--scores',required=True,type=Path);p.add_argument('--targets',required=True,type=Path);p.add_argument('--attribution',required=True,type=Path);p.add_argument('--out-dir',required=True,type=Path);p.add_argument('--authorize-private-use',action='store_true');a=p.parse_args();need(a.authorize_private_use,'Private use acknowledgement required')
    out=a.out_dir.resolve();source=Path(__file__).resolve().parents[1];need(not out.exists() and not out.is_relative_to(source) and not any(out.is_relative_to(p.resolve().parent) and out==p.resolve() for p in (a.evaluation,a.scores,a.targets,a.attribution)),'Choose a new private output directory outside source package');result=read(a.evaluation);loc=localization(pd.read_parquet(a.targets),pd.read_parquet(a.scores),result);write_outputs(result,loc,read(a.attribution),a.out_dir)
if __name__=='__main__':main()
