#!/usr/bin/env python3
"""Regenerate historical manuscript display tables from archived aggregate evidence.
Separate from canonical TEST replay. No fitting, inference or timing measurements.
"""
import argparse
import csv
import json
from pathlib import Path
import math
from development_tables import reconstruct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def f1(c):
    n = 2*c['tp']+c['fp']+c['fn']
    return 2*c['tp']/n if n else 0.0


def tables(d, old):
    require(d['schema']=='historical_display_aggregates_v1','Invalid aggregate schema')
    dev = reconstruct(old)
    out = {k:dev[k] for k in ('localization_calibration','seed_sensitivity','tolerance','subsystem')}
    categories = d['category_counts']; total=sum(categories.values())
    require(total==1085913 and set(categories)=={'Transport events','Administration events','User-entry events','Problem events'},'Historical category census')
    out['event_category_distribution'] = (['Category','Count','Share'], [[k,str(n),f'{100*n/total:.{2 if k=="Problem events" else 1}f}%'] for k,n in categories.items()]+[['Total',str(total),'100%']])
    c=d['cohorts']; require(set(c)=={'TRAIN','TEST'},'Cohort inventory')
    def cohort_values(x):
        n,p,segments,intervals,pi,clean=(x[k] for k in ('queries','positive_queries','segments','intervals','positive_intervals','clean_segments'))
        require(0<p<n and 0<pi<=intervals and 0<=clean<=segments,'Cohort counts')
        return [str(n),str(p),str(n-p),f'{100*p/n:.2f}%',str(segments),str(intervals),str(pi),str(clean)]
    out['cohort_clock_comparison']=(['Population','TRAIN','TEST'], [list(x) for x in zip(['Queries','Positive queries','Negative queries','Positive query share','Query-bearing segments','Eligible intervals','Positive intervals','Segments without positive query'],cohort_values(c['TRAIN']),cohort_values(c['TEST']))])
    rows=[]
    for name,x in d['matched_development'].items():
        require(x['snapshot']['tp']+x['snapshot']['fn']==4761 and x['D5']['tp']+x['D5']['fn']==1395,'Development denominators')
        require(0<=x['mean_AP']<=1,'Invalid AP')
        rows.append([name,f'{f1(x["snapshot"]):.4f}',f'{x["mean_AP"]:.4f}',f'{f1(x["D5"]):.4f}'])
    out['matched_development']=(['Model','F1','Mean AP','D5 F1'],rows)
    rows=[]
    for name,x in d['runtime_comparison'].items():
        require(x['samples_1']==x['samples_512']==15 and all(x[k]>0 for k in ('median_1','median_512','throughput_512')),'Historical timing contract')
        rows.append([name,*[f'{x[k]:.1f}' for k in ('median_1','median_512','throughput_512')]])
    out['runtime_comparison']=(['Model','Batch 1 ms','Batch 512 ms','Queries/s 512'],rows)
    rows=[]
    for b,x in d['runtime_reuse'].items():
        require(x['original_samples']==x['reused_samples']==15 and x['p95']>=x['reused']>0 and x['speedup']>0,'Paired timing contract')
        rows.append([b,*[f'{x[k]:.1f}' for k in ('original','reused','p95')],f'{x["speedup"]:.2f}',f'{x["throughput"]:.1f}'])
    out['runtime_reuse']=(['Batch','Original ms','Reused ms','Reused P95 ms','Paired median speedup','Queries/s'],rows)
    return out


def plot_teacher(t,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h=t['history']; best=t['selected_epoch']; ep=[r['epoch'] for r in h]
    require(ep==list(range(1,9)) and best==min(h,key=lambda r:r['stop_bce'])['epoch']==5,'Teacher epoch selection')
    require(t['fit_queries']==67471 and t['early_stop_queries']==12313,'Teacher query census')
    require(all(math.isfinite(r[k]) for r in h for k in ('fit_bce','stop_bce','stop_AP','stop_weighted_AP','stop_AUROC')),'Invalid epoch data')
    f,(a,b)=plt.subplots(1,2,figsize=(11,4.2))
    for key,label in [('fit_bce','Fit BCE'),('stop_bce','Early-stop BCE')]:a.plot(ep,[r[key] for r in h],marker='o',label=label)
    for key,label in [('stop_AP','AP'),('stop_weighted_AP','Weighted AP'),('stop_AUROC','AUROC')]:b.plot(ep,[r[key] for r in h],marker='o',label=label)
    for ax in (a,b):
        ax.axvline(best,color='0.5',ls='--',label='Selected epoch');ax.set_xlabel('Epoch');ax.set_xticks(ep);ax.legend();ax.grid(alpha=.2)
    a.set_ylabel('Loss');b.set_ylabel('Early-stop metric');f.tight_layout();f.savefig(out/'v4427_teacher_training.pdf');plt.close(f)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    d=json.loads((a.evidence_dir/'historical_display_aggregates.json').read_text(encoding='utf-8'));old=json.loads((a.evidence_dir/'development_aggregates.json').read_text(encoding='utf-8'))
    result=tables(d,old);a.out_dir.mkdir(parents=True,exist_ok=False)
    for name,(header,rows) in result.items():
        with (a.out_dir/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
    plot_teacher(d['teacher'],a.out_dir)
    (a.out_dir/'summary.json').write_text(json.dumps({'status':'HISTORICAL_AGGREGATE_OUTPUTS_GENERATED','tables':{k:len(v[1]) for k,v in result.items()},'teacher_epoch_figure_generated':True,'descriptive_boxplot_regenerated':False,'new_model_fit':False,'new_inference':False,'new_timing_measurement':False},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
