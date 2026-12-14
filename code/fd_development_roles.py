"""Historical development role reconstruction from processed TRAIN events and archived clock metadata.
Time-based membership only; outcomes are used solely for student weight validation.
Does not construct the historical TRAIN clock, certify event receipt/plan provenance, or train models.
"""
import numpy as np
import pandas as pd
PARTS=('teacher_fit','student_fit','prob_calibration','threshold_selection','internal_assessment')
KEYS=['case_seg','k_idx','tau_ts']
ROLES=['teacher_weights_fit','teacher_early_stop','student_fit']
Q=(.32,.45,.58,.72,.86)
def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
check=must=require=need


def _utc(s):
    """Normalize all UTC timestamps to nanoseconds (including Arrow us Parquets).

    Pandas 2.x preserves datetime64[us, UTC] when reading Parquet.  An as-of
    merge cannot compare that against datetime64[ns, UTC].  Always normalize
    both sides without modifying timestamp values or timezone semantics.
    """
    t = pd.to_datetime(s, utc=True, errors='coerce')
    if isinstance(t, (pd.Series, pd.DatetimeIndex)):
        return t.astype('datetime64[ns, UTC]')
    if isinstance(t, pd.Timestamp):
        return t.as_unit('ns')
    return t

def prepare_spans(events: pd.DataFrame) -> pd.DataFrame:
    required = {'case_seg', 'time:timestamp'}
    if not required.issubset(events.columns):
        raise ValueError('TRAIN events missing: ' + repr(sorted(required - set(events.columns))))
    e = events[['case_seg', 'time:timestamp']].copy()
    e['case_seg'] = e['case_seg'].astype('string')
    e['time:timestamp'] = _utc(e['time:timestamp'])
    if e.isna().any().any():
        raise ValueError('Null TRAIN event case or timestamp')
    s = e.groupby('case_seg', observed=True, sort=False)['time:timestamp'].agg(first_ts='min', last_ts='max').reset_index()
    s = s.sort_values(['first_ts', 'case_seg'], kind='mergesort').reset_index(drop=True)
    if s['case_seg'].duplicated().any() or (s['last_ts'] < s['first_ts']).any():
        raise AssertionError('Invalid case spans')
    if len(s) < 100:
        raise ValueError('Fewer than 100 TRAIN event cases; cannot attempt five partitions')
    return s

def assign_outer_spans(spans: pd.DataFrame, fractions: tuple[float, ...], purge_days: int):
    if len(fractions) != 5 or any((x <= 0 for x in fractions)) or (not np.isclose(sum(fractions), 1.0)):
        raise ValueError('Five strictly positive fractions summing to 1 required')
    if purge_days < 0:
        raise ValueError('Negative purge days')
    n = len(spans)
    boundaries = []
    old = None
    for f in np.cumsum(fractions)[:-1]:
        ix = int(np.floor(n * float(f)))
        if ix <= 0 or ix >= n:
            raise ValueError('Invalid case quantile boundary')
        b = spans.at[ix, 'first_ts']
        if old is not None and b <= old:
            eligible = spans.loc[spans['first_ts'] > old, 'first_ts']
            if eligible.empty:
                raise ValueError('Too few distinct first-event timestamps')
            b = eligible.iloc[0]
        if b <= spans['first_ts'].min():
            raise ValueError('First partition empty before purge')
        boundaries.append(b)
        old = b
    idx = np.zeros(n, dtype=np.int8)
    for b in boundaries:
        idx += (spans['first_ts'] >= b).to_numpy(dtype=np.int8)
    s = spans.copy()
    s['candidate_part'] = pd.Categorical.from_codes(idx.astype(int), PARTS)
    s['part'] = s['candidate_part'].astype('string')
    embargo = pd.Timedelta(days=purge_days)
    for i, b in enumerate(boundaries):
        invalid = (idx == i) & (s['last_ts'] >= b - embargo)
        s.loc[invalid, 'part'] = 'PURGED'
    return s

def assign_teacher_inner(manifest, embargo_hours=24):
    """Time-only (not label-optimized) 85/15 teacher early-stop split proposal."""
    t = manifest.loc[manifest['part'].eq('teacher_fit'), ['case_seg', 'first_ts', 'last_ts']].copy()
    t = t.sort_values(['first_ts', 'case_seg'], kind='mergesort').reset_index(drop=True)
    n = len(t)
    check(n >= 500, 'Teacher fit cohort too small for an early-stop subpartition')
    first_tail = min(n - 1, max(1, int(np.floor(n * 0.85))))
    boundary = t.iloc[first_tail]['first_ts']
    embargo = pd.Timedelta(hours=embargo_hours)
    earlier = t['first_ts'].lt(boundary)
    valid_fit = earlier & t['last_ts'].lt(boundary - embargo)
    tail = ~earlier
    t['teacher_inner_role'] = np.where(valid_fit, 'teacher_weights_fit', np.where(tail, 'teacher_early_stop', 'PURGED_INNER'))
    a = t[t['teacher_inner_role'].eq('teacher_weights_fit')]
    b = t[t['teacher_inner_role'].eq('teacher_early_stop')]
    check(len(a) and len(b), 'Inner teacher fit or early-stop cohort empty')
    gap = b['first_ts'].min() - a['last_ts'].max()
    check(gap > embargo, 'Teacher inner complete-case embargo failed')
    return t

def norm(s):
    x = s.astype('string').str.strip()
    return x.mask(x.str.lower().isin(['', 'nan', 'none', 'null', '<na>', 'nat']))

def purge_cross_role_orders(e, q, sets):
    roles = list(sets)
    require(e.groupby('case_seg')['case:concept:name'].nunique(dropna=False).max() == 1, 'Ambiguous raw order per segment')
    require(not e[['case_seg', 'case:concept:name']].isna().any().any(), 'Missing raw identity')
    e = e.copy()
    q = q.copy()
    e['case_seg'] = norm(e['case_seg'])
    e['case:concept:name'] = norm(e['case:concept:name'])
    q['case_seg'] = norm(q['case_seg'])
    require(not e[['case_seg', 'case:concept:name']].isna().any().any() and (not q.case_seg.isna().any()), 'Invalid normalized identity')
    rawsets = {r: set(e.loc[e.case_seg.isin(sets[r]), 'case:concept:name']) for r in roles}
    overlap = {f'{r}__{z}': len(rawsets[r] & rawsets[z]) for i, r in enumerate(roles) for z in roles[i + 1:]}
    bad = set.union(set(), *(rawsets[r] & rawsets[z] for i, r in enumerate(roles) for z in roles[i + 1:]))
    dropseg = set(e.loc[e['case:concept:name'].isin(bad), 'case_seg'])
    kept = {r: sets[r] - dropseg for r in roles}
    counts = {r: {'removed_segments': len(sets[r] & dropseg), 'removed_events': int(e.case_seg.isin(sets[r] & dropseg).sum()), 'removed_queries': int(q.case_seg.isin(sets[r] & dropseg).sum()), 'retained_segments': len(kept[r])} for r in roles}
    e = e.loc[~e.case_seg.isin(dropseg)].copy()
    q = q.loc[~q.case_seg.isin(dropseg)].copy()
    require(set(e.case_seg) == set.union(*kept.values()) and set(q.case_seg).issubset(set(e.case_seg)), 'Purge scope mismatch')
    after = {r: set(e.loc[e.case_seg.isin(kept[r]), 'case:concept:name']) for r in roles}
    residual = {f'{r}__{z}': len(after[r] & after[z]) for i, r in enumerate(roles) for z in roles[i + 1:]}
    require(not any(residual.values()), 'Residual raw order overlap')
    return (e, q, kept, {'overlap_before': overlap, 'overlap_after': residual, 'unique_raw_orders_removed': len(bad), 'role_removal_counts': counts})

QUANTILES = (0.32, 0.45, 0.58, 0.72, 0.86)

PERIODS = ('P0', 'P1', 'P2', 'P3', 'P4', 'P5')

ROLLS = ((('P0',), 'P1', 'P2', 'P3'), (('P0', 'P1'), 'P2', 'P3', 'P4'), (('P0', 'P1', 'P2'), 'P3', 'P4', 'P5'))

EMBARGO_HOURS = 2

def chrono_periods(data, *, embargo_hours=EMBARGO_HOURS, expected_cases=None):
    """Cut solely on case first t0; exclude crossing boundary cases.

    last_tnext is retrospective completion metadata *only for offline split
    membership*, NEVER a prediction input. All queries for a case remain in
    the same period or are excluded. Gaps apply to both boundary sides.
    """
    must(embargo_hours >= 2, 'Do not reduce chronology embargo')
    must({'case_seg', 't0', 't_next', 'tau_ts'}.issubset(data.columns), 'Missing split source columns')
    g = data.groupby('case_seg', observed=True, sort=False).agg(first_t0=('t0', 'min'), last_tnext=('t_next', 'max')).sort_values(['first_t0'], kind='stable')
    if expected_cases is not None:
        must(len(g) == expected_cases, 'TRAIN student_fit cohort changed')
    must(not g[['first_t0', 'last_tnext']].isna().any().any(), 'Case start or case completion missing')
    must(g.last_tnext.ge(g.first_t0).all(), 'Case has impossible event order')
    n = len(g)
    must(n >= 48, 'Too few student-fit cases for chronological test')
    cutoffs = [g.iloc[int(n * q)]['first_t0'] for q in QUANTILES]
    must(all((a < b for a, b in zip(cutoffs, cutoffs[1:]))), 'Quantile boundaries have identical timestamps')
    d = pd.Timedelta(hours=embargo_hours)
    selectors = []
    for i, p in enumerate(PERIODS):
        left = pd.Timestamp.min.tz_localize('UTC') if i == 0 else cutoffs[i - 1]
        right = pd.Timestamp.max.tz_localize('UTC') if i == len(PERIODS) - 1 else cutoffs[i]
        good = (g.first_t0.gt(left + d) if i > 0 else pd.Series(True, index=g.index)) & (g.last_tnext.lt(right - d) if i < len(PERIODS) - 1 else pd.Series(True, index=g.index))
        selectors.append(good.rename(p))
    memberships = pd.concat(selectors, axis=1)
    must(memberships.sum(axis=1).le(1).all(), 'A case belongs to multiple chronological periods')
    assignment = pd.Series('PURGED', index=g.index, dtype='string')
    for p in PERIODS:
        assignment.loc[memberships[p]] = p
    must((assignment != 'PURGED').sum() + int((assignment == 'PURGED').sum()) == len(g), 'Case count conservation failed')
    for i, pa in enumerate(PERIODS[:-1]):
        pb = PERIODS[i + 1]
        a = g.loc[assignment == pa]
        b = g.loc[assignment == pb]
        must(len(a) > 0 and len(b) > 0, f'Empty period {pa}/{pb}')
        must(b.first_t0.min() - a.last_tnext.max() > pd.Timedelta(hours=embargo_hours), f'Chronology/embargo violation: {pa}->{pb}')
    for fit, cal, thr, ev in ROLLS:
        names = [*fit, cal, thr, ev]
        must(len(names) == len(set(names)), 'Fold stage period reused')
        for p in names:
            must((assignment == p).any(), f'Fold missing {p}')
    return (assignment, cutoffs, g)

def periods(d):
    case = d.groupby('case_seg', sort=False, observed=True).agg(start=('t0', 'min'), end=('t_next', 'max'))
    need(case.notna().all().all() and (case.end >= case.start).all(), 'Invalid case chronology')
    starts = sorted(case.start.tolist())
    cuts = [starts[int(len(starts) * q)] for q in Q]
    need(all((a < b for a, b in zip(cuts, cuts[1:]))), 'Duplicate cutoff')
    gap = pd.Timedelta(hours=2)
    out = []
    for a, b in zip(case.start, case.end):
        matches = [p for j, p in enumerate(PERIODS) if (j == 0 or a > cuts[j - 1] + gap) and (j == 5 or b < cuts[j] - gap)]
        need(len(matches) <= 1, 'Ambiguous period')
        out.append(matches[0] if matches else 'PURGED')
    assignment = pd.Series(out, index=case.index, dtype='string')
    return (assignment, cuts, case)

def weightcheck(d):
    early = d.tau_ts < d.next_static_plan
    need(np.array_equal(early, d.is_predeadline.astype(bool)), 'Predeadline flag drift')
    need(d.y_next_delay.isin([0, 1]).all() and (d.tau_ts >= d.t0).all() and (d.tau_ts < d.t_next).all(), 'Label/time invalid')
    need(d.groupby(KEYS[:2], observed=True).y_next_delay.nunique().eq(1).all(), 'Interval labels vary')
    counts = early.astype(int).groupby([d.case_seg, d.k_idx], observed=True).transform('sum').to_numpy()
    expected = np.where(early, 1.0 / np.maximum(counts, 1), 0.0)
    err = float(np.max(np.abs(expected - d.weight_predeadline.to_numpy(float))))
    need(err <= 1e-12, 'Interval weight drift')
    return err

def outer_roles(events):
    return assign_outer_spans(prepare_spans(events),(.30,.25,.15,.15,.15),1)

def student_periods(frame, parent_relation):
    """Independent replay of original P0-P5 assignment; metadata is not a predictor."""
    d=frame.copy()
    for c in ('tau_ts','t0','t_next','next_static_plan'):
        d[c]=pd.to_datetime(d[c],utc=True,format='mixed',errors='raise').astype('datetime64[ns, UTC]')
    need(not d[KEYS].isna().any().any() and not d.duplicated(KEYS).any(),'Invalid keys')
    need(d[['t0','t_next','next_static_plan']].notna().all().all(),'Missing retrospective timing')
    need(d.is_predeadline.isin([True,False,0,1]).all(),'Invalid deadline flag')
    need(np.isfinite(d.weight_predeadline.to_numpy(float)).all(),'Invalid weight')
    err=weightcheck(d)
    assign,cuts,_=periods(d);ref,refcuts,_=chrono_periods(d)
    need(assign.sort_index().equals(ref.sort_index()) and cuts==refcuts,'Independent period mismatch')
    rel=parent_relation[['case_seg','case:concept:name']].drop_duplicates().set_index('case_seg')
    need(rel.index.is_unique,'Parent relation ambiguous')
    parents=assign.rename('period').to_frame().join(rel)
    need(parents['case:concept:name'].notna().all(),'Missing parent')
    need(parents.loc[parents.period.ne('PURGED')].groupby('case:concept:name').period.nunique().le(1).all(),'Parent crosses periods')
    d['period']=d.case_seg.map(assign);need(d.period.notna().all(),'Missing period')
    parts={'fit':d.loc[d.period.isin(PERIODS[:4])],'calibration':d.loc[d.period.eq('P4')],'selection':d.loc[d.period.eq('P5')]}
    need(all(len(x)>0 for x in parts.values()),'Empty stage')
    need(all(a.t_next.max()+pd.Timedelta(hours=2)<b.t0.min() for a,b in [(parts['fit'],parts['calibration']),(parts['calibration'],parts['selection'])]),'Target resolution embargo')
    counts={k:{'full_rows':len(z),'predeadline_rows':int(z.is_predeadline.sum()),'predeadline_cases':int(z.loc[z.is_predeadline.astype(bool),'case_seg'].nunique())} for k,z in parts.items()}
    return assign,cuts,counts,err
