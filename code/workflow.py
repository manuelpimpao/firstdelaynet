#!/usr/bin/env python3
"""Connect recovered preprocessing and frozen evaluation interfaces.

Private, compatible input contracts only. Retrospective targets never enter the
predictor builders. Historical development recipes and canonical assessment
remain separate. No implicit training or publication.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import fd_preprocess as obs
import fd_teacher_preprocess as teacher
import fd_prepare_clock as clock
import fd_prepare_teacher_train as train_prefix
import fd_development_roles as roles
import fd_history as history

KEYS = list(obs.KEYS)
EVENT_COLS = teacher.EVENT_KEY + ['concept:name'] + teacher.EVENT_FEATURES
ANCHORS = KEYS + ['t0', 'station']
QUERY_COLS = ANCHORS + ['observed_event_count', 'last_event_global_index', 'last_event_timestamp'] + teacher.QUERY_FEATURES + obs.OBS19
PARENT = 'case:concept:name'
FIT, STOP, STUDENT = roles.ROLES


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def norm_keys(frame):
    d = frame.copy().reset_index(drop=True)
    d['case_seg'] = d.case_seg.astype('string').str.strip()
    d['tau_ts'] = obs.utc(d.tau_ts)
    k = pd.to_numeric(d.k_idx, errors='raise')
    need(k.notna().all() and k.ge(0).all() and k.mod(1).eq(0).all(), 'Invalid query index')
    d['k_idx'] = k.astype('int64')
    need(len(d)>0 and not d[KEYS].isna().any().any() and not d.case_seg.eq('').any() and not d.duplicated(KEYS).any(), 'Invalid query keys')
    return d


def exact_join(left, right, keys=KEYS):
    """One-to-one join with identical key sets; preserve left order."""
    need(not left.duplicated(keys).any() and not right.duplicated(keys).any() and len(left)==len(right), 'Join cardinality')
    extra = (set(left.columns) & set(right.columns)) - set(keys)
    need(not extra, 'Ambiguous overlapping fields')
    z = left.merge(right, on=keys, how='left', sort=False, validate='one_to_one', indicator=True)
    need(z._merge.eq('both').all(), 'Missing joined keys')
    return z.drop(columns='_merge')


def prepare_assessment(context, anchors, calendar_offsets=None):
    """Rebuild all predictor tables from observed context and recorded anchors.

    The anchor station is supplied because the preserved query station token
    namespace may differ from the context end-location namespace. The OBS19
    builder independently uses the observed end location at t0. No evaluation
    label, archived plan, future completion or fitted score is read here.
    """
    raw = context[history.SOURCE].copy()
    q = norm_keys(anchors[ANCHORS])
    q['t0'] = obs.utc(q.t0)
    need(q.t0.notna().all() and q.tau_ts.ge(q.t0).all(), 'Invalid observed anchors')
    x = obs.observed_features(raw, q)
    e, p = teacher.teacher_inputs(raw, q, calendar_offsets)
    result = exact_join(exact_join(q, p), x)[QUERY_COLS]
    need(len(e)>0 and np.isfinite(result[teacher.QUERY_FEATURES + obs.OBS19].to_numpy(float)).all(), 'Invalid reconstructed inputs')
    return raw, e[EVENT_COLS], result


def approved_development_roles(context):
    """Time-only role assignment and original parent-order purge."""
    raw = context[[*history.SOURCE, *(['event_end'] if 'event_end' in context else [])]].copy()
    raw['case_seg'] = raw.case_seg.astype('string')
    raw[PARENT] = raw[PARENT].astype('string')
    out = roles.outer_roles(raw)
    inner = roles.assign_teacher_inner(out)
    sets = {r:set(inner.loc[inner.teacher_inner_role.eq(r),'case_seg'].astype(str)) for r in (FIT,STOP)}
    sets[STUDENT] = set(out.loc[out.part.eq(STUDENT),'case_seg'].astype(str))
    ids = set.union(*sets.values())
    scoped, _, kept, purge = roles.purge_cross_role_orders(raw.loc[raw.case_seg.isin(ids)], pd.DataFrame({'case_seg':pd.Series([],dtype='string')}), sets)
    need(all(kept.values()), 'Empty approved role')
    return scoped, kept, purge


def prepare_development(context, target_events, *, max_rows=2_000_000):
    """Prepare original three approved TRAIN roles, not VAL/TEST or assessment.

    Context is the whole observed TRAIN split. Targets are supplied separately
    ONLY for the approved role cases. They must match the complete event keys
    and observed category, including nontransport events. No target fields are
    admitted to the event or numeric predictor builders.
    """
    scoped, sets, purge = approved_development_roles(context)
    ids = set.union(*sets.values())
    t = target_events[obs.EVENT_COLS].copy()
    t['case_seg'] = t.case_seg.astype('string')
    need(set(t.case_seg)==ids and len(t)==len(scoped), 'Target-event scope mismatch')
    k = ['case_seg','time:timestamp','category']
    a = scoped[k].copy(); b = t[k].copy()
    for d in (a,b):
        d['case_seg'] = d.case_seg.astype('string'); d['time:timestamp'] = obs.utc(d['time:timestamp']); d['category'] = d.category.astype('string').str.strip().str.lower()
    need(not a.isna().any().any() and not b.isna().any().any() and not a.duplicated(k[:2]).any() and not b.duplicated(k[:2]).any(), 'Ambiguous target event identity')
    need(a.sort_values(k).reset_index(drop=True).equals(b.sort_values(k).reset_index(drop=True)), 'Target-event keys differ from observed scope')
    full = context.copy(); full['case_seg'] = full.case_seg.astype('string')
    if 'event_end' not in full: full['event_end'] = full['event:end']
    meta, lab, feats = clock.prepare_clock(t, full, max_rows=max_rows)
    meta = norm_keys(meta); lab = norm_keys(lab); feats = norm_keys(feats)
    sup = exact_join(meta.drop(columns='y_next_delay'), lab)
    need(np.array_equal(meta.y_next_delay, sup.y_next_delay), 'Label join mismatch')
    rolemap = {case:r for r, group in sets.items() for case in group}
    parent = scoped[['case_seg',PARENT]].drop_duplicates().set_index('case_seg')[PARENT]
    need(parent.index.is_unique, 'Ambiguous parent relation')
    sup['raw_order_id'] = sup.case_seg.map(parent).astype(str)
    sup['role'] = sup.case_seg.map(rolemap)
    need(sup.role.notna().all(), 'Unassigned query')
    sup['part'] = np.where(sup.role.eq(STUDENT), STUDENT, 'teacher_fit')
    sup['selected_weight'] = sup.weight_full_clock
    qcounts = {r:int(sup.role.eq(r).sum()) for r in (FIT,STOP,STUDENT)}
    need(all(qcounts.values()), 'Empty development query role')
    tt = sup.loc[sup.role.ne(STUDENT)].copy()
    st = sup.loc[sup.role.eq(STUDENT)].copy()
    ass, _, counts, err = roles.student_periods(st, scoped)
    st['period'] = st.case_seg.map(ass)
    # Full approved histories are retained for fit transforms; separate
    # views have local prefix pointers in the original float64 contract.
    all_e = train_prefix.full_training_events(full, ids)
    te, tq = train_prefix.prepare_training_view(all_e, tt, sets[FIT]|sets[STOP])
    se, sq = train_prefix.prepare_training_view(all_e, st, sets[STUDENT])
    tt = exact_join(tt, tq); st = exact_join(st, sq)
    tt['inner_role'] = tt.role
    student_features = feats.loc[feats.case_seg.isin(sets[STUDENT])].copy()
    st = exact_join(st, student_features)
    teacher_roles = pd.DataFrame({'case_seg':sorted(sets[FIT]|sets[STOP])})
    teacher_roles['case_seg'] = teacher_roles.case_seg.astype('string')
    teacher_roles['raw_order_id'] = teacher_roles.case_seg.map(parent).astype(str)
    teacher_roles['teacher_inner_role'] = teacher_roles.case_seg.map(rolemap)
    student_teacher_roles = tt.groupby(['case_seg','raw_order_id','role'],observed=True).agg(first_query=('tau_ts','min'),last_query=('tau_ts','max'),last_target=('t_next','max')).reset_index()
    # Predictor/target views are returned in memory. Persist separately by CLI.
    return {'scoped_context':scoped[history.SOURCE], 'teacher_events':te,'teacher_queries':tt,
            'student_events':se,'student_queries':st,'teacher_roles':teacher_roles,
            'student_teacher_roles':student_teacher_roles,'observed_features':feats,
            'supervision':sup,'summary':{'queries':qcounts,'events':len(all_e),
              'orders_purged':purge['unique_raw_orders_removed'],'student_stage_counts':counts,
              'student_interval_weight_max_abs_difference':err}}


def fit_only_contract(prepared):
    """Original V4.553 fit-only vocabulary and own-prefix normalizers."""
    import fd_context as ctx
    import teacher_recipes as recipes
    r = prepared['teacher_roles']; q = prepared['teacher_queries']; e = prepared['teacher_events']
    ids = set(r.loc[r.teacher_inner_role.eq(FIT),'case_seg'])
    raw = prepared['scoped_context']; fitraw = raw.loc[raw.case_seg.isin(ids)]
    ordered = ctx.ordered_raw(history,fitraw)
    vocab = [{v:i+2 for i,v in enumerate(sorted(set(s.dropna().astype(str))))} for s in ctx.fields(ordered)]
    _, _, _, base = recipes.fit_transforms(e,q,r,4096)
    return base, vocab


def graph_teacher_loaders(prepared):
    """Build lag-1 graph arrays from the original permitted FIT/STOP scopes."""
    import fd_context as ctx
    import fd_graph as graph
    import teacher_recipes as recipes
    base, vocab = fit_only_contract(prepared)
    r = prepared['teacher_roles']; q = prepared['teacher_queries']; raw = prepared['scoped_context']
    ids = set(r.case_seg); traw = raw.loc[raw.case_seg.isin(ids)]
    contexts = {}
    for role in (FIT,STOP):
        fr = q.loc[q.inner_role.eq(role)].reset_index(drop=True)
        allowed = set(r.loc[r.teacher_inner_role.eq(FIT),'case_seg']) if role==FIT else ids
        b = ctx.Context(history,traw.loc[traw.case_seg.isin(allowed)],vocab)
        contexts[role] = (fr[KEYS], graph.cached_graph_context(ctx,b,fr,1))
    loaders, actual = recipes.prepare_teacher_loaders(prepared['teacher_events'],q,r,contexts,
                    student_first_query=prepared['student_queries'].tau_ts.min())
    need(actual==base, 'Fit-only preprocessing contract drift')
    return loaders, base, vocab


def fit_graph_teacher(prepared, device):
    """New development-only fit using original graph architecture and training rule.

    This API does not assert identical historical random-number or minibatch
    execution. The caller must not substitute its new checkpoint for a frozen
    assessment model or select it using the assessment outcomes.
    """
    import fd_context as ctx
    import fd_graph as graph
    import fd_teacher as v
    import teacher_recipes as recipes
    import training_core as core
    import torch
    loaders, base, vocab = graph_teacher_loaders(prepared)
    config = dict(vocab_size=base['vocab_size'],d_model=192,nhead=4,layers=2,dropout=.1,max_len=100)
    sizes = [len(z)+2 for z in vocab]
    core.seed_all(42)
    model = graph.GraphTeacher(v.Teacher(**config),sizes).to(device)
    # Original matched base initialization check and seed sequence.
    core.seed_all(42)
    reference = ctx.MultiTeacher(v.Teacher(**config),sizes)
    need(all(torch.equal(x.cpu(),reference.base.state_dict()[k]) for k,x in model.base.state_dict().items()),'Base initialization mismatch')
    del reference
    state, metrics = recipes.fit_prepared_context_teacher(model,loaders,mode='graph',device=device)
    return model, state, config, base, vocab, metrics


def fit_graph_student(prepared, model, base, vocab, device, *, batch_size=512):
    """Explicit new development-only fit using a disjoint prepared graph teacher.

    Caller must supply the teacher trained on the matching FIT/STOP roles.
    Returned in-memory student/PCA/calibrator/policies are new-fit objects,
    not authenticated frozen assets or independent scientific results.
    """
    import fd_context as ctx
    import fd_graph as graph
    import fd_inference as inference
    import fd_teacher as v
    import training_recipes as recipes
    q = prepared['student_queries'].copy().reset_index(drop=True)
    e = prepared['student_events']; raw = prepared['scoped_context']
    en, qn, ec = inference.transform_student(ctx,v,q,e,base)
    b = ctx.Context(history,raw,vocab); logits=[]; embeds=[]
    need(1<=batch_size<=4096,'Invalid batch size')
    for i in range(0,len(q),batch_size):
        fr = q.iloc[i:i+batch_size].reset_index(drop=True)
        arr = graph.cached_graph_context(ctx,b,fr,1)
        z,x = inference.infer(ctx,v,model,'graph',fr,en,qn[i:i+len(fr)],ec,arr,device)
        logits.append(z); embeds.append(x)
    q = pd.concat([q,pd.DataFrame({'teacher_logit':np.concatenate(logits)}),pd.DataFrame(np.concatenate(embeds),columns=inference.EMBED)],axis=1)
    q = q.loc[q.period.ne('PURGED')].reset_index(drop=True)
    return recipes.fit_prepared_student(q,prepared['student_teacher_roles'],'graph_full_soft',teacher_mode='graph')


def compare_table(a,b,keys):
    """Exact value comparisons after key alignment, not float tolerance widening."""
    need(list(a.columns)==list(b.columns), 'Table schema mismatch')
    a = a.copy(); b = b.copy()
    for d in (a,b):
        d['case_seg'] = d.case_seg.astype('string')
        for c in ('tau_ts','t0','time:timestamp','last_event_timestamp'):
            if c in d: d[c] = obs.utc(d[c])
    need(not a.duplicated(keys).any() and not b.duplicated(keys).any() and len(a)==len(b),'Table cardinality')
    need(a[keys].reset_index(drop=True).equals(b[keys].reset_index(drop=True)), 'Table key/order mismatch')
    a=a.reset_index(drop=True);b=b.reset_index(drop=True)
    return {c:int((~(a[c].eq(b[c]).fillna(False)|(a[c].isna()&b[c].isna()))).sum()) for c in a.columns if c not in keys}


def assessment_from_release(root):
    context = pd.read_parquet(root/'context_events.parquet',columns=history.SOURCE)
    anchors = pd.read_parquet(root/'prediction_queries.parquet',columns=ANCHORS)
    return prepare_assessment(context,anchors)


def verify_assessment(root):
    raw,e,q = assessment_from_release(root)
    ec = compare_table(e,pd.read_parquet(root/'teacher_events.parquet'),teacher.EVENT_KEY)
    qc = compare_table(q,pd.read_parquet(root/'prediction_queries.parquet'),KEYS)
    need(not any(ec.values()) and not any(qc.values()), 'Rebuilt assessment input differs')
    return {'context_events':len(raw),'teacher_events':len(e),'queries':len(q),
            'event_column_mismatches':ec,'query_column_mismatches':qc}


def fresh_output(path,*protected):
    out=Path(path).resolve()
    need(not out.exists() and all(not out.is_relative_to(Path(p).resolve()) and not Path(p).resolve().is_relative_to(out) for p in protected),'Choose a new private output outside inputs and source package')
    return out


def write_json(path, data):
    with Path(path).open('x',encoding='utf8') as f: json.dump(data,f,indent=2,allow_nan=False)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for name in ('verify-assessment','replay'):
        a=sub.add_parser(name);a.add_argument('--release-dir',required=True,type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--authorize-private-use',action='store_true')
        if name=='replay': a.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a.add_argument('--include-runtime',action='store_true')
    a=sub.add_parser('prepare-assessment');a.add_argument('--context',required=True,type=Path);a.add_argument('--anchors',required=True,type=Path);a.add_argument('--calendar-offsets',type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--authorize-private-use',action='store_true')
    a=sub.add_parser('prepare-development');a.add_argument('--context',required=True,type=Path);a.add_argument('--target-events',required=True,type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--authorize-private-use',action='store_true')
    a=p.parse_args();need(a.authorize_private_use,'Explicit private-use authorization required')
    source=Path(__file__).resolve().parents[1]
    if a.command=='prepare-assessment':
        out=fresh_output(a.out,source,a.context,a.anchors,*([a.calendar_offsets] if a.calendar_offsets else []))
        context=pd.read_parquet(a.context,columns=history.SOURCE)
        anchors=pd.read_parquet(a.anchors,columns=ANCHORS)
        offsets=pd.read_parquet(a.calendar_offsets,columns=teacher.EVENT_KEY+['utc_offset_minutes']) if a.calendar_offsets else None
        _,e,q=prepare_assessment(context,anchors,offsets)
        out.mkdir(parents=True,exist_ok=False)
        e.to_parquet(out/'teacher_events.parquet',index=False);q.to_parquet(out/'prediction_queries.parquet',index=False)
        return
    if a.command=='prepare-development':
        out=fresh_output(a.out,source,a.context,a.target_events)
        context=pd.read_parquet(a.context,columns=history.SOURCE)
        # Filter target reads to the time-only, parent-purged TRAIN scope.
        _, sets, _=approved_development_roles(context); ids=sorted(set.union(*sets.values()))
        target=pd.read_parquet(a.target_events,columns=obs.EVENT_COLS,filters=[('case_seg','in',ids)])
        d=prepare_development(context,target);base,vocab=fit_only_contract(d)
        out.mkdir(parents=True,exist_ok=False)
        # Observed events and features are separate from outcome-bearing metadata.
        for name in ('scoped_context','teacher_events','student_events','observed_features','teacher_roles','student_teacher_roles','supervision'):
            d[name].to_parquet(out/(name+'.parquet'),index=False)
        for name in ('teacher_queries','student_queries'):
            cols=KEYS+['t0','observed_event_count','last_event_global_index','last_event_timestamp']+teacher.QUERY_FEATURES
            d[name][cols].to_parquet(out/(name+'_observed.parquet'),index=False)
            rest=[c for c in d[name] if c not in cols or c in KEYS+['t0']]
            d[name][rest].to_parquet(out/(name+'_supervision_and_roles.parquet'),index=False)
        write_json(out/'fit_only_contract_PRIVATE.json',{'base_transforms':base,'context_vocab':vocab})
        write_json(out/'preparation_summary.json',d['summary']);return
    root=a.release_dir.resolve();out=fresh_output(a.out,source,root)
    if a.command=='verify-assessment':
        write_json(out,verify_assessment(root));return
    # Verify regeneration first, then score the matching persisted input contract.
    # Separate subprocesses reproduce the previously verified numerical-library
    # environment. Forced BLAS/OMP threads during inference can perturb PCA/tree
    # split decisions; the evaluator retains its original four-thread settings.
    import os
    summary=verify_assessment(root)
    need(summary['queries']>0,'Empty verified assessment')
    out.mkdir(parents=True,exist_ok=False)
    thread_keys=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')
    inference_env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON') and k not in thread_keys}
    inference_env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    evaluation_env={**inference_env,**{k:'4' for k in thread_keys}}
    cli="import sys,runpy; from pathlib import Path; p=Path(sys.argv[1]); sys.path.insert(0,str(p.parent)); sys.argv=[str(p)]+sys.argv[2:]; runpy.run_path(str(p),run_name='__main__')"
    def run(name,*args,env=inference_env):
        subprocess.run([sys.executable,'-I','-B','-c',cli,str(source/'code'/name),*map(str,args)],cwd=out,env=env,check=True)
    scores=out/'scores_PRIVATE.parquet'; result=out/'evaluation.json'; attr=out/'attribution.json'
    run('reproduce.py','--release-dir',root,'--out',scores,'--device',a.device)
    run('evaluate.py','--release-dir',root,'--scores',scores,'--out',result,env=evaluation_env)
    run('economic_sensitivity.py','--evaluation',result,'--out-dir',out/'economics')
    run('attribution.py','--release-dir',root,'--out',attr,'--device',a.device)
    run('manuscript_outputs.py','--evaluation',result,'--scores',scores,'--targets',root/'evaluation_targets.parquet','--attribution',attr,'--out-dir',out/'manuscript_outputs','--authorize-private-use')
    if a.include_runtime:
        run('runtime_benchmark.py','--release-dir',root,'--out',out/'runtime.json','--device',a.device)
    # Read only schema/census for the run summary, never substitute archived scores.
    score_frame=pd.read_parquet(scores)
    need(len(score_frame)==summary['queries'] and set(KEYS).issubset(score_frame.columns),'Score census mismatch')
    write_json(out/'run_summary.json',{'queries':summary['queries'],'configurations':len(score_frame.columns)-len(KEYS),'model_fit':False,'independent_holdout':False,'private_only':True})

if __name__=='__main__':main()
