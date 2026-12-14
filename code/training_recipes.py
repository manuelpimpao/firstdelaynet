"""Development-only prepared-input student and policy recipes.

This module does not load historical datasets, regenerate the historical splits,
prove as-of provenance, or rebuild the teacher embeddings. The caller must
supply the original prepared student-fit cohort after cross-role/order purging,
chronological P0-P5 assignment, correct as-of features, and frozen out-of-sample
teacher representations. Teacher role summaries are required to check declared
separation; they cannot authenticate the teacher weights or upstream data.
Never pass assessment/TEST rows. No file writing or replacement of frozen models.
The returned fitted objects are a new development fit, not the archived models.
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import training_core as core
from training_core import need, ensure, canonical_frame


KEYS = ['case_seg', 'k_idx', 'tau_ts']

BASE = ['starts_5m_event_end', 'burstiness_cv_5m_event_end', 'starts_15m_event_end', 'burstiness_cv_15m_event_end', 'starts_60m_event_end', 'burstiness_cv_60m_event_end', 'new_cases_1h', 'active_cases_1h', 'ewma_if_event_end', 'momentum_if_event_end', 'observed_transport_5m_event_end', 'observed_transport_15m_event_end', 'observed_transport_60m_event_end', 'observed_transport_global_5m', 'observed_transport_global_15m', 'observed_transport_global_60m', 'observed_transport_count_case_at_tau', 'seconds_since_last_observed_transport', 'seconds_since_observed_transport_t0']

EMBED = [f'teacher_embed_{i:03d}' for i in range(192)]

PC = [f'teacher_pca_{i:02d}' for i in range(48)]

HORIZONS = (0, 1, 5, 10, 15)

THRESHOLDS = tuple((i / 100 for i in range(1, 101)))

def case_alarm_state(frame, pred):
    ensure(len(frame) == len(pred), 'Score/key length mismatch')
    d = frame[KEYS + ['y_next_delay', 'next_static_plan']].copy()
    d['p'] = np.asarray(pred, dtype=np.float64)
    ensure(np.isfinite(d.p).all() and d.p.between(0, 1).all(), 'Invalid alarm probability')
    d = d.sort_values(['case_seg', 'tau_ts', 'k_idx'], kind='stable').reset_index(drop=True)
    ids = d.case_seg.astype(str).to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    first_case_ids = ids[starts]
    labels = d.y_next_delay.to_numpy(dtype=np.int8)
    has = np.maximum.reduceat(labels, starts).astype(bool)
    lead = (d.next_static_plan - d.tau_ts).dt.total_seconds().to_numpy(dtype=np.float64)
    return (d.p.to_numpy(dtype=np.float64), starts, labels, has, lead, first_case_ids)

def rate(tp, fp, fn):
    return {'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'precision': float(tp / (tp + fp)) if tp + fp else 0.0, 'recall': float(tp / (tp + fn)) if tp + fn else 0.0, 'f1': float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0}

def alarm_metrics(state, threshold, return_matrices=False):
    scores, starts, labels, has, lead, ids = state
    ensure(0 < threshold <= 1 and np.isfinite(threshold), 'Invalid alarm threshold')
    n = len(scores)
    first = np.minimum.reduceat(np.where(scores >= threshold, np.arange(n), n), starts)
    alerted = first < n
    interval_correct = np.zeros(len(starts), dtype=bool)
    lead_first = np.full(len(starts), np.nan)
    if alerted.any():
        ii = first[alerted]
        interval_correct[alerted] = labels[ii] == 1
        lead_first[alerted] = lead[ii]
    good = alerted & has & interval_correct & np.isfinite(lead_first) & (lead_first > 0)
    d_metrics = {}
    b_metrics = {}
    mat = {}
    bmat = {}
    for horizon in HORIZONS:
        hit = good & (lead_first >= 60 * horizon)
        tp = int(hit.sum())
        fp = int((alerted & ~hit).sum())
        fn = int((has & ~hit).sum())
        d_metrics[str(horizon)] = rate(tp, fp, fn)
        bfp = int((has & alerted & ~hit).sum())
        b_metrics[str(horizon)] = rate(tp, bfp, fn)
        mat[horizon] = np.stack([hit, alerted & ~hit, has & ~hit], axis=1).astype(np.int8)
        bmat[horizon] = np.stack([hit, has & alerted & ~hit, has & ~hit], axis=1).astype(np.int8)
    out = {'strict_D': d_metrics['0'], 'D_horizons': {str(h): d_metrics[str(h)] for h in HORIZONS if h}, 'strict_B_delayed_cases_only': b_metrics['0'], 'B_horizons': {str(h): b_metrics[str(h)] for h in HORIZONS if h}, 'query_bearing_cases': int(len(starts)), 'observed_delayed_cases': int(has.sum()), 'observed_no_target_cases': int((~has).sum()), 'first_alert_cases': int(alerted.sum()), 'clean_case_false_alerts': int((alerted & ~has).sum()), 'wrong_interval_first_alerts': int((alerted & has & ~interval_correct).sum()), 'late_correct_interval_first_alerts': int((alerted & has & interval_correct & ~good).sum()), 'delayed_cases_without_first_alert': int((has & ~alerted).sum())}
    ensure(out['strict_D']['tp'] == out['strict_B_delayed_cases_only']['tp'] and out['strict_D']['fn'] == out['strict_B_delayed_cases_only']['fn'] and (out['strict_D']['fp'] == out['strict_B_delayed_cases_only']['fp'] + out['clean_case_false_alerts']), 'B/D conservation failed')
    return (out, {'D': mat, 'B': bmat}, ids.copy()) if return_matrices else out

def threshold_on_freeze(frame, scores, *, objective):
    ensure(objective in ('strict_D', 'D_ge5'), 'Threshold criterion not preregistered')
    st = case_alarm_state(frame, scores)
    best = None
    for thr in THRESHOLDS:
        m = alarm_metrics(st, thr)
        val = m['strict_D']['f1'] if objective == 'strict_D' else m['D_horizons']['5']['f1']
        if best is None or val > best[1] + 1e-12 or (abs(val - best[1]) <= 1e-12 and thr > best[0]):
            best = (thr, val)
    return (float(best[0]), float(best[1]))

def snapshot_threshold(v, frame, p):
    mask = frame.is_predeadline.astype(bool).to_numpy()
    y = frame.y_next_delay.to_numpy(np.int8)[mask]
    p = np.asarray(p)[mask]
    need(len(y) > 0 and set(y) == {0, 1} and np.isfinite(p).all(), 'Invalid primary threshold selection population')
    best = None
    for thr in v.THRESHOLDS:
        hit = p >= thr
        c = v.rate(int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum()), int((~hit & (y == 1)).sum()))
        if best is None or c['f1'] > best[1]['f1'] + 1e-12 or (abs(c['f1'] - best[1]['f1']) <= 1e-12 and thr > best[0]):
            best = (float(thr), c)
    return best

BUDGETS = (0.01, 0.02, 0.05, 0.1)

SPECS = {'observed_plus_context_stats': (None, 'stats_hard'), 'case_soft_plus_context_stats': ('case', 'stats_soft'), 'graph_full_soft': ('graph', 'full_soft'), **{f'{mode}__{kind}': (mode, kind) for mode in ('case', 'multiview') for kind in ('logit_hard', 'pca48_hard', 'full_hard')}, **{f'{mode}__teacher_only': (mode, 'teacher_only') for mode in ('case', 'subsystem', 'multiview', 'graph')}}

def columns(v, kind, stats):
    if kind == 'teacher_only':
        return ['teacher_logit']
    return list(v.BASE) + (['teacher_logit'] if kind in ('logit_hard', 'full_hard', 'full_soft', 'stats_soft') else []) + (list(v.PC) if kind in ('pca48_hard', 'full_hard', 'full_soft', 'stats_soft') else []) + (list(stats) if kind in ('stats_hard', 'stats_soft') else [])

def features(v, fr, cols, pca):
    if pca is None:
        x = fr[cols].to_numpy(np.float32)
    else:
        core = list(v.BASE) + ['teacher_logit'] + list(v.PC)
        z = pd.DataFrame(canonical_frame(fr, pca, v, core), columns=core, index=fr.index)
        z = pd.concat([z, fr[[c for c in cols if c not in z]].astype(np.float32)], axis=1)
        x = z[cols].to_numpy(np.float32)
    x = np.ascontiguousarray(x, dtype=np.float32)
    need(np.isfinite(x).all(), 'Invalid features')
    return x

def policy(v, st, threshold):
    if threshold is None:
        st = (np.zeros_like(st[0]), *st[1:])
        threshold = 1.0
    return v.alarm_metrics(st, threshold, return_matrices=True)

def budget_policy(v, st, budget):
    clean = int((~st[3]).sum())
    need(clean > 0, 'No clean cases for budget selection')
    best = (0, 0, 2.0)
    chosen = None
    for th in v.THRESHOLDS:
        met, _, _ = policy(v, st, th)
        if met['clean_case_false_alerts'] > budget * clean + 1e-12:
            continue
        key = (met['D_horizons']['5']['tp'], -met['first_alert_cases'], float(th))
        if key > best:
            best = key
            chosen = float(th)
    return chosen

def teacher_probability(frame):
    return 1 / (1 + np.exp(-np.clip(frame.teacher_logit.to_numpy(np.float64), -60, 60)))


# Three previously frozen matched soft students plus thirteen comparator arms.
RECIPES = dict(SPECS, case_soft_control=('case','full_soft'),
               subsystem_soft_control=('subsystem','full_soft'),
               multiview_soft_reference=('multiview','full_soft'))
V = SimpleNamespace(KEYS=KEYS, BASE=BASE, EMBED=EMBED, PC=PC,
                    THRESHOLDS=THRESHOLDS, rate=rate, alarm_metrics=alarm_metrics)


def expected_statistics(activity_count):
    """Column order from the original four-view context-statistics builder."""
    need(isinstance(activity_count,int) and 0<=activity_count<=16,'Invalid fit-only activity count')
    names=[]
    for view in ('subsystem','source','destination','material'):
        p='ocstat_'+view+'_'
        names.extend([p+'recent_count',p+'window_present'])
        for field in ('age','same_order_repeat','cross_view_membership'):
            names.extend(p+field+'_'+s for s in ('mean','max','min'))
        for field in ('activity','subsystem','source','destination','material'):
            names.extend([p+field+'_distinct_encoded',p+field+'_unknown_count'])
        names.extend(p+f'fit_activity_{i:02d}_count' for i in range(activity_count))
        for field in ('events','starts','finishes','other'):
            names.extend(p+f'bin{i}_{field}' for i in range(8))
    return names


def prepared_parts(frame, teacher_roles):
    """Validate already prepared roles; do not generate or repair assignments.

    frame: query-level student_fit rows, including case_seg, raw_order_id,
    part, period (P0-P5), k_idx, tau_ts, t0, t_next, next_static_plan,
    y_next_delay, is_predeadline, weight_predeadline, and predictor columns.
    teacher_roles: one row per teacher segment, with case_seg, raw_order_id,
    role (teacher_weights_fit/teacher_early_stop), first_query, last_query,
    last_target. These must describe the actual teacher preparation. No role
    metadata or retrospective supervision is admitted to the predictor matrix.
    """
    q=frame.copy().reset_index(drop=True); t=teacher_roles.copy().reset_index(drop=True)
    req=KEYS+['raw_order_id','part','period','t0','t_next','next_static_plan','y_next_delay','is_predeadline','weight_predeadline']
    tr=['case_seg','raw_order_id','role','first_query','last_query','last_target']
    need(q.columns.is_unique and t.columns.is_unique and set(req)<=set(q) and set(tr)<=set(t),'Missing or duplicate prepared columns')
    need(len(q)>0 and len(t)>0 and not q[[x for x in req if x!='weight_predeadline']].isna().any().any() and not t[tr].isna().any().any(),'Missing prepared metadata')
    need(q.part.eq('student_fit').all(),'Only original student_fit role is allowed')
    need(set(q.period)==set('P'+str(i) for i in range(6)),'Require original six nonempty development periods')
    need(set(t.role)=={'teacher_weights_fit','teacher_early_stop'} and not t.case_seg.duplicated().any(),'Invalid teacher roles')
    for x in (q,t):
        for c in ('case_seg','raw_order_id'):
            need(x[c].map(lambda z:isinstance(z,str) and bool(z)).all(),'Require nonempty string identity')
    for c in ('tau_ts','t0','t_next','next_static_plan'):
        q[c]=pd.to_datetime(q[c],utc=True,errors='raise',format='mixed')
    for c in ('first_query','last_query','last_target'):
        t[c]=pd.to_datetime(t[c],utc=True,errors='raise',format='mixed')
    need(not q[KEYS].duplicated().any(),'Duplicate normalized query key')
    need(q.tau_ts.ge(q.t0).all() and q.tau_ts.lt(q.t_next).all(),'Invalid query chronology')
    need(t.first_query.le(t.last_query).all() and t.last_query.lt(t.last_target).all(),'Invalid teacher chronology')
    need(q.is_predeadline.isin([True,False,0,1]).all() and np.array_equal(q.is_predeadline.astype(bool),q.tau_ts.lt(q.next_static_plan)),'Predeadline flag mismatch')
    need(q.y_next_delay.isin([0,1]).all(),'Invalid binary labels')
    g=q.groupby(['case_seg','k_idx'],observed=True)
    need(g.y_next_delay.nunique().eq(1).all() and g.y_next_delay.first().groupby(level=0).sum().le(1).all(),'First-delay label inconsistency')
    need(q.groupby('case_seg',observed=True).raw_order_id.nunique().eq(1).all() and q.groupby('case_seg',observed=True).period.nunique().eq(1).all(),'Segment identity or period overlap')
    need(q.groupby('raw_order_id',observed=True).period.nunique().eq(1).all(),'Cross-period raw-order overlap')
    a=t.loc[t.role.eq('teacher_weights_fit')]; b=t.loc[t.role.eq('teacher_early_stop')]
    for c in ('case_seg','raw_order_id'):
        need(set(a[c]).isdisjoint(b[c]) and set(t[c]).isdisjoint(q[c]),'Teacher/student role overlap')
    need(a.last_target.max()<b.first_query.min() and b.last_target.max()<q.tau_ts.min(),'Teacher labels cross later role boundary')
    parts={'fit':q.loc[q.period.isin(['P0','P1','P2','P3'])].copy(),
           'calibration':q.loc[q.period.eq('P4')].copy(),
           'selection':q.loc[q.period.eq('P5')].copy()}
    for left,right in [('fit','calibration'),('calibration','selection')]:
        need(parts[left].t_next.max()+pd.Timedelta(hours=2)<parts[right].t0.min(),'Original two-hour label-resolution embargo failed')
    for k in ('fit','calibration'):
        p=parts[k].loc[parts[k].is_predeadline.astype(bool)]
        w=p.weight_predeadline.to_numpy(float)
        need(set(p.y_next_delay)=={0,1} and np.isfinite(w).all() and (w>0).all(),'Invalid predeadline fitting or calibration population')
    p=parts['selection'].loc[parts['selection'].is_predeadline.astype(bool)]
    need(set(p.y_next_delay)=={0,1},'Selection requires both predeadline classes')
    return parts


def fit_prepared_student(frame, teacher_roles, arm, *, teacher_mode, activity_count=None):
    """Explicit in-memory fit on caller-supplied development data only.

    The mode argument describes the provenance of the provided teacher
    representations; this module cannot authenticate that provenance. Preserve
    source row order and fit-only activity vocabulary. The optional statistics
    arm uses exactly the original ordered statistics columns. Fitting and
    calibration use predeadline rows; selection uses the full clock for first
    alert policies and the predeadline subset for snapshot F1. No assessment.
    """
    need(arm in RECIPES,'Unknown prepared student recipe')
    mode,kind=RECIPES[arm];need(teacher_mode==mode,'Teacher-mode mismatch')
    parts=prepared_parts(frame,teacher_roles)
    fit=parts['fit'].loc[parts['fit'].is_predeadline.astype(bool)]
    cal=parts['calibration'].loc[parts['calibration'].is_predeadline.astype(bool)]
    sel=parts['selection']
    stats=expected_statistics(activity_count) if kind in ('stats_hard','stats_soft') else []
    if stats:
        need(set(c for c in frame.columns if c.startswith('ocstat_'))==set(stats),'Prepared context-statistics inventory mismatch')
    cols=columns(V,kind,stats)
    needed=[c for c in cols if c not in PC]
    if any(c in PC for c in cols): needed+=EMBED+[c for c in BASE+['teacher_logit'] if c not in needed]
    if kind.endswith('_soft') and 'teacher_logit' not in needed:needed+=['teacher_logit']
    for f in (fit,cal,sel):
        need(set(needed)<=set(f),'Missing predictor columns')
        need(np.isfinite(f[needed].to_numpy(np.float32)).all(),'Nonfinite predictors')
    pca=None; model=None
    if kind=='teacher_only':
        rc=teacher_probability(cal);rs=teacher_probability(sel)
    else:
        if any(c in PC for c in cols):pca=core.fit_pca(fit,V,48)
        X={k:features(V,f,cols,pca) for k,f in [('fit',fit),('calibration',cal),('selection',sel)]}
        y=fit.y_next_delay.to_numpy(np.int8)
        target=core.soft_training_labels(y,fit.teacher_logit.to_numpy(float)) if kind.endswith('_soft') else y
        model=core.xgb_native_fit(X['fit'],target,fit.weight_predeadline.to_numpy(float),params=dict(core.XGB_CONFIG))
        rc=core.xgb_native_probability(model,X['calibration']);rs=core.xgb_native_probability(model,X['selection'])
    pl=core.platt_train(rc,cal.y_next_delay.to_numpy(np.int8),cal.weight_predeadline.to_numpy(float))
    p=core.platt_predict(pl,rs)
    primary,_=snapshot_threshold(V,sel,p)
    d5,_=threshold_on_freeze(sel,p,objective='D_ge5')
    st=case_alarm_state(sel,p)
    budgets={str(b):budget_policy(V,st,b) for b in BUDGETS}
    return {'model':model,'pca':pca,'calibrator':pl,'features':cols,
            'policies':{'primary':primary,'D5':d5,'clean_alert_budgets':budgets},
            'scope':'P5 development selection only; not independent assessment'}

