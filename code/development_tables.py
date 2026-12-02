#!/usr/bin/env python3
"""Reconstruct published TRAIN-development tables from aggregate evidence.

No model execution, new evaluation, threshold optimization, or case-level data.
P5 is a previously inspected threshold-selection population. Rolling-fold
results are descriptive; subsystem targets are retrospective, not predictors.
Runtime is an archived cached-input benchmark, not a new measurement.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

MODELS = [('primary_soft_full','Teacher--Student (soft)'),('logit_hard','XGBoost (19+logit)'),('full_hard','XGBoost full hard'),('pca48_hard','XGBoost PCA48'),('standalone_transformer','Standalone Transformer'),('sequence_lstm','Sequence LSTM'),('catboost_observed19_hard','Observed-only CatBoost'),('snapshot_lstm','Snapshot LSTM'),('observed_only_hard','Observed-only XGBoost')]
# Manuscript row order for the new comparative tables.
COMPARATIVE = [('primary_soft_full','Soft reference'),('full_hard','Full hard'),('pca48_hard','PCA48'),('logit_hard','19+logit'),('standalone_transformer','Transformer'),('sequence_lstm','Sequence LSTM'),('snapshot_lstm','Snapshot LSTM'),('observed_only_hard','Observed XGB'),('catboost_observed19_hard','CatBoost')]
SEEDS = [arm for arm,_ in COMPARATIVE]
METRICS = [('ap','AP'),('auroc','AUROC'),('brier','Brier'),('fixed_primary_f1','Primary F1'),('fixed_D5_f1','D5 F1')]
HORIZONS = ['0','1','5','10','15']
GROUPS = ['SLS','FTS','ZLS']

def need(ok,msg):
    if not ok: raise ValueError(msg)

def near(a,b): return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)

def div(n,d): return n/d if d else 0.0

def prf(c):
    tp,fp,fn = (c[k] for k in ('tp','fp','fn'))
    if any(not isinstance(v,int) or v<0 for v in (tp,fp,fn)): raise ValueError('invalid confusion counts')
    p,r=div(tp,tp+fp),div(tp,tp+fn)
    return div(2*p*r,p+r),p,r

def reconstruct(d):
    if d['schema']!='train_development_aggregates_v2': raise ValueError('unsupported schema')
    p5=[]; horizon=[]
    for key,label in MODELS:
        m=d['p5'][key]; c=m['counts']; f,p,r=prf(c)
        if sum(c.values())!=6202 or c['tp']+c['fn']!=1661: raise ValueError('P5 cohort mismatch')
        p5.append([label,*[f'{x:.3f}' for x in (f,p,r,m['ap'],m['auroc'])],f"{m['threshold']:.2f}"])
        m=d['development_horizons'][key]
        if not 0<=m['clean_alerts']<=2217: raise ValueError('invalid clean alerts')
        vals=[]
        for h in HORIZONS:
            c=m['horizons'][h]
            if c['tp']+c['fn']!=1395: raise ValueError('development delayed denominator mismatch')
            vals.append(f'{prf(c)[0]:.3f}')
        horizon.append([label,*vals,str(m['clean_alerts'])])
    # Full observation schedule, not the predeadline calibration population.
    loc=[]; loc_details=[]; paired=[]; seed_rows=[]; seed_details=[]; runtime=[]; runtime_details=[]; subgroup=[]; subgroup_details=[]
    arms=set(SEEDS)
    for key in ('localization','calibration','seed_runs','initial_subsystem','target_subsystem'):
        need(set(d[key])==arms,'Nine-model inventory: '+key)
    boot=d['localization_bootstrap']; need(boot['draws']==1200 and boot['matched_case_draws'] is True,'Bootstrap definition mismatch')
    need(set(boot['contrasts'])=={'primary_soft_full_minus_'+a for a in arms-{'primary_soft_full'}},'Missing paired contrasts')
    b=d['runtime']; need(b['query_count']==b['case_count']==512 and b['event_rows']==4075,'Runtime population mismatch')
    need(b['score_parity_abs_tolerance']==1e-5 and b['teacher_charged_independently_for_each_dependent_arm'] and b['batch32_cost_amortized_not_single_request_latency'],'Runtime boundary mismatch')
    need(set(b['timings'])==set(b['native_route_checks'])==arms,'Runtime model inventory mismatch')
    groups=GROUPS+['UNASSIGNED']; n_initial=[1155,930,1527,0]; n_delayed=[435,911,49,0]; n_target=[494,792,109,0]
    drift_passes=[]; decision_passes=[]
    for arm,label in COMPARATIVE:
        row=[label]; ints=[]
        for subset,n in [('DL',5025),('AC',13168)]:
            c=d['localization'][arm][subset]; f,p,r=prf(c)
            need(c['rows']==n and sum(c[k] for k in ('tp','fp','fn','tn'))==n and c['tp']+c['fn']==1395,'Localization population mismatch')
            need(near(f,c['f1']) and near(p,c['precision']) and near(r,c['recall']),'Localization metric mismatch')
            row.append(f'{f:.3f}'); loc_details.append([arm,subset,n,*[c[k] for k in ('tp','fp','fn','tn')],p,r,f])
            if arm=='primary_soft_full':ints.append('--')
            else:
                z=boot['contrasts']['primary_soft_full_minus_'+arm][subset];lo,hi=z['p025'],z['p975'];delta=d['localization']['primary_soft_full'][subset]['f1']-c['f1']
                need(near(delta,z['delta']) and -1<=lo<=hi<=1 and 0<=z['fraction_positive']<=1,'Paired contrast mismatch')
                ints.append(f'[{lo:.4f}, {hi:.4f}]'); paired.append([arm,subset,delta,lo,hi,z['fraction_positive']])
        cal=d['calibration'][arm]; need(cal['rows']==16534 and cal['positive_rows']==4761,'Calibration population mismatch')
        need(all(0<=cal[k]<=1 for k in ('average_precision','brier','ece10')) and math.isfinite(cal['log_loss']) and cal['log_loss']>=0,'Invalid calibration metrics')
        loc.append(row+ints+[f'{cal[k]:.3f}' for k in ('average_precision','brier','ece10','log_loss')])
        # Seed interventions differ by model family. Never infer independent evaluation from these descriptive SDs.
        runs=d['seed_runs'][arm];need(set(runs)=={'42','43','44'},'Seed mismatch');row=[label]
        for k,_ in METRICS:
            x=[runs[str(s)][k] for s in (42,43,44)]
            need(all(math.isfinite(y) and 0<=y<=1 for y in x),'Invalid seed metric')
            row.append(f'{100*mean(x):.2f} ± {100*stdev(x):.2f}')
        ranges=[]
        for k in ('fixed_primary_clean_false_alerts','fixed_D5_clean_false_alerts'):
            x=[runs[str(s)][k] for s in (42,43,44)];need(all(isinstance(y,int) and 0<=y<=811 for y in x),'Invalid seed alarm counts');ranges.append(str(min(x)) if min(x)==max(x) else f'{min(x)}--{max(x)}')
        seed_rows.append(row+['/'.join(ranges)])
        for n in ('42','43','44'):seed_details.append([arm,n,*[runs[n][k] for k,_ in METRICS],runs[n]['fixed_primary_clean_false_alerts'],runs[n]['fixed_D5_clean_false_alerts']])
        native=b['native_route_checks'][arm];need(native['original_tolerance_pass'] and native['max_absolute_difference']==0 and not any(native['threshold_decision_disagreements'].values()),'Native route mismatch')
        durations=[];drifts=[]
        for batch in ('1','32'):
            z=b['timings'][arm][batch];need(z['batch_size']==int(batch) and z['queries_per_pass']==512 and z['warmup_passes']==1 and z['timed_passes']==3,'Runtime pass definition mismatch')
            x=z['median_pass_ms_per_query'];need(x>0 and near(x,sorted(z['pass_ms_per_query'])[1]) and near(z['queries_per_second'],1000/x),'Runtime median/throughput mismatch')
            passes=z['reference_comparison_per_pass_including_warmup'];need(len(passes)==4,'Runtime comparison count')
            drift=max(q['max_absolute_difference'] for q in passes); count=max(q['queries_above_original_tolerance'] for q in passes)
            need(near(drift,z['max_absolute_score_difference_vs_native_reference']) and 0<=count<=512 and ((count==0)==(drift<=1e-5)) and z['cross_batch_original_tolerance_pass']==(drift<=1e-5),'Runtime drift mismatch')
            need(z['max_within_batch_repeat_difference']==0 and all(q['original_tolerance_pass']==(q['max_absolute_difference']<=1e-5) for q in passes),'Runtime repeat mismatch')
            flips=z['max_threshold_decision_disagreements'];need(all(flips[k]==max(q['threshold_decision_disagreements'][k] for q in passes) for k in ('primary','D5')),'Runtime disagreement mismatch')
            drift_passes.append(drift<=1e-5);decision_passes.append(not any(flips.values()))
            durations.append(f'{x:.3f}');drifts.append(f'{drift:.2g} ({count})');runtime_details.append([arm,batch,x,z['queries_per_second'],z['batch_wall_ms_p50'],z['batch_wall_ms_p95'],drift,count,flips['primary'],flips['D5']])
        runtime.append([label,*durations,*drifts])
        # Initial subsystem and realized first delayed subsystem are distinct groupings.
        initial=d['initial_subsystem'][arm];target=d['target_subsystem'][arm];need(set(initial)==set(target)==set(groups),'Subsystem inventory')
        initial_cells=[];target_cells=[]
        for g,n,nd,nt in zip(groups,n_initial,n_delayed,n_target):
            i=initial[g];t=target[g];clean=n-nd;ca=i['first_alert_clean_case_false_alerts']
            need(i['cases']==n and i['observed_delayed_cases']==nd and i['observed_no_target_cases']==clean and 0<=ca<=clean,'Initial group census')
            need(t['cases']==nt and sum(t['states'].values())==nt,'Target group census')
            if clean:need(near(i['clean_case_alarm_rate'],ca/clean),'Clean alarm rate mismatch')
            else:need(i['clean_case_alarm_rate'] is None,'Empty clean cohort rate must be null')
            for h,z in i['strict_first_alert'].items():
                f,p,r=prf(z);need(z['tp']+z['fn']==nd and near(f,z['f1']) and near(p,z['precision']) and near(r,z['recall']),'Initial subgroup metric mismatch')
            for h,z in t['horizons'].items():
                tp,opp=z['true_positives'],z['clock_opportunity_cases'];need(0<=tp<=opp<=nt and tp+z['false_negatives']==nt,'Target subgroup count mismatch')
                if nt:need(near(z['conditional_recall'],tp/nt) and near(z['opportunity_fraction'],opp/nt),'Target recall mismatch')
                else:need(z['conditional_recall'] is None and z['opportunity_fraction'] is None,'Empty target group rates must be null')
                if opp:need(near(z['conditional_recall_given_clock_opportunity'],tp/opp),'Opportunity-conditioned recall mismatch')
                else:need(z['conditional_recall_given_clock_opportunity'] is None,'Empty opportunity rate must be null')
            if g!='UNASSIGNED':
                initial_cells.append('/'.join(f'{i["strict_first_alert"][h]["f1"]:.3f}' for h in ('5','10')))
                target_cells.append('/'.join(f'{t["horizons"][h]["conditional_recall"]:.3f}' for h in ('5','10')))
                for h in ('5','10'):
                    z=i['strict_first_alert'][h];u=t['horizons'][h];subgroup_details.append([arm,g,h,n,nd,clean,ca,z['tp'],z['fp'],z['fn'],z['f1'],nt,u['true_positives'],u['clock_opportunity_cases'],u['conditional_recall'],u['conditional_recall_given_clock_opportunity']])
        for h in ('0','5','10','15'):
            full=d['development_horizons'][arm]['horizons'][h]
            for k in ('tp','fp','fn'):need(sum(initial[g]['strict_first_alert'][h][k] for g in groups)==full[k],'Initial group conservation')
            need(sum(target[g]['horizons'][h]['true_positives'] for g in groups)==full['tp'],'Target true-positive conservation')
        need(sum(initial[g]['first_alert_clean_case_false_alerts'] for g in groups)==d['development_horizons'][arm]['clean_alerts'],'Clean alert conservation')
        subgroup.append([label,*initial_cells,*target_cells])
    need(all(drift_passes)==b['cross_batch_original_tolerance_pass_all'] and all(decision_passes)==b['cross_batch_decision_agreement_all'],'Runtime status mismatch')
    tol=[]
    for s in ('0','30','60','300'):
        m=d['tolerance'][s]; n=m['same']; u=m['unknown']
        if n+u!=1395 or min(n,u)<0: raise ValueError('tolerance counts do not conserve cases')
        tol.append([s,str(n),f'{100*n/1395:.2f}%',str(u)])
    return {
        'p5':(['Model','F1','Precision','Recall','AP','AUROC','threshold'],p5),
        'development_horizons':(['Model','D0','D1','D5','D10','D15','Clean alerts'],horizon),
        'localization_calibration':(['Model','DL F1','AC F1','DL 95% interval','AC 95% interval','AP','Brier','ECE','Log loss'],loc),
        'localization_counts':(['model','subset','rows','tp','fp','fn','tn','precision','recall','f1'],loc_details),
        'localization_bootstrap':(['comparator','subset','reference_minus_comparator','p025','p975','fraction_positive'],paired),
        'seed_sensitivity':(['Model',*[l+' (x100)' for _,l in METRICS],'Clean alarms primary/D5'],seed_rows),
        'seed_metrics':(['model','seed',*[k for k,_ in METRICS],'primary_clean_alarms','D5_clean_alarms'],seed_details),
        'runtime':(['Model','Batch 1 ms/query','Batch 32 ms/query','Drift (1)','Drift (32)'],runtime),
        'runtime_details':(['model','batch','ms_per_query','queries_per_second','batch_p50_ms','batch_p95_ms','max_drift','queries_over_tolerance','primary_disagreements','D5_disagreements'],runtime_details),
        'tolerance':(['Tolerance (s)','Same first delay','Share','Later status unknown'],tol),
        'subsystem':(['Model','Initial SLS F1 D5/D10','Initial FTS F1 D5/D10','Initial ZLS F1 D5/D10','Target SLS recall D5/D10','Target FTS recall D5/D10','Target ZLS recall D5/D10'],subgroup),
        'subsystem_details':(['model','subsystem','horizon','initial_cases','initial_delayed','initial_clean','initial_clean_alarms','initial_tp','initial_fp','initial_fn','initial_f1','target_delayed','target_tp','target_opportunity','target_recall','target_recall_given_opportunity'],subgroup_details),
    }

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aggregates',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    tables=reconstruct(json.loads(a.aggregates.read_text(encoding='utf-8')))
    a.out_dir.mkdir(parents=True,exist_ok=False)
    for name,(header,rows) in tables.items():
        with (a.out_dir/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    (a.out_dir/'summary.json').write_text(json.dumps({'status':'ARCHIVED_DEVELOPMENT_TABLES_GENERATED','tables':{k:len(v[1]) for k,v in tables.items()},'training_performed':False,'new_model_inference':False,'independent_evaluation':False},indent=2)+'\n')

if __name__=='__main__':main()
