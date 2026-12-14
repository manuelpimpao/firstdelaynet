#!/usr/bin/env python3
"""Processed-event preprocessing for the recorded completion-clock task.
Input is an already cleaned, consistently pseudonymized, segmented split event
log, not a raw industrial extract. Preserve source order for timestamp ties.
Full split context must include cases with no scored queries. The clock uses
archived outcomes retrospectively, not as online predictors. Feature inputs
are physically restricted to observed fields and anchor times. No model fit.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

EVENT_COLS = ['case_seg', 'time:timestamp', 'category', 'is_delayed',
              'is_delayed_dyn', 'planned:timestamp']

def check(ok, message):
    if not bool(ok):
        raise RuntimeError(message)

def utc(s):
    return pd.to_datetime(s, utc=True, errors='coerce', format='mixed').astype('datetime64[ns, UTC]')

def normalize_events(ev):
    check(not set(EVENT_COLS).difference(ev), 'Missing event columns')
    e = ev[EVENT_COLS].copy()
    e['case_seg'] = e.case_seg.astype('string')
    e['time:timestamp'] = utc(e['time:timestamp'])
    e['planned:timestamp'] = utc(e['planned:timestamp'])
    e['category'] = e.category.astype('string').str.strip().str.lower()
    for c in ['is_delayed', 'is_delayed_dyn']:
        e[c] = pd.to_numeric(e[c], errors='coerce')
    check(e.case_seg.notna().all() and e['time:timestamp'].notna().all(),
          'Events have missing case/timestamp')
    return e

def build_intervals(events):
    """Raw event-order static next delay and first-delay risk set.

    Mirrors the V4.67 source's transport-only interval construction:
    chronological transport index k, next transport, static delay, and
    cumulative prior delayed state (including t0). Stable sort is required.
    No event after tau is ever a predictor; this is retrospective audit only.
    """
    e = normalize_events(events)
    tr = e.loc[e.category.eq('transport')].copy()
    check(len(tr) > 0, 'No transport events')
    tr = tr.sort_values(['case_seg', 'time:timestamp'], kind='stable')
    tr['k_idx'] = tr.groupby('case_seg', sort=False, observed=True).cumcount().astype('int64')
    g = tr.groupby('case_seg', sort=False, observed=True)
    tr['t0_src'] = tr['time:timestamp']
    tr['t_next_src'] = g['time:timestamp'].shift(-1)
    tr['next_archived_plan'] = g['planned:timestamp'].shift(-1)
    tr['next_static_delay'] = g['is_delayed'].shift(-1)
    tr['next_dynamic_delay'] = g['is_delayed_dyn'].shift(-1)
    # Missing current delays prohibit definitive first-delay eligibility.
    bad = ~tr['is_delayed'].isin([0, 1])
    tr['prior_unknown'] = bad.groupby(tr.case_seg, sort=False).cumsum().gt(0)
    tr['prior_delayed'] = tr['is_delayed'].eq(1).groupby(tr.case_seg, sort=False).cumsum().gt(0)
    tr['risk_clean'] = ~tr.prior_delayed & ~tr.prior_unknown
    tr['first_delay_next_static'] = tr.risk_clean & tr.next_static_delay.eq(1)
    intervals = tr.loc[tr.t_next_src.notna(), [
        'case_seg', 'k_idx', 't0_src', 't_next_src', 'next_archived_plan',
        'next_static_delay', 'next_dynamic_delay', 'prior_unknown',
        'prior_delayed', 'risk_clean', 'first_delay_next_static'
    ]].copy()
    check(not intervals.duplicated(['case_seg', 'k_idx']).any(), 'Repeated event interval key')
    return intervals, {'transport_events': int(len(tr)),
                       'transport_intervals': int(len(intervals)),
                       'transport_events_missing_static_delay': int(bad.sum()),
                       'cases_with_transport_events': int(tr.case_seg.nunique())}

WIN=(5,15,60)

NS_MIN=60_000_000_000

NS_HOUR=60*NS_MIN

KEYS=('case_seg','k_idx','tau_ts')

OBS19=[f'{v}_{w}m_event_end' for w in WIN for v in ('starts','burstiness_cv')]+[
 'new_cases_1h','active_cases_1h','ewma_if_event_end','momentum_if_event_end']+[
 f'observed_transport_{w}m_event_end' for w in WIN]+[
 f'observed_transport_global_{w}m' for w in WIN]+[
 'observed_transport_count_case_at_tau','seconds_since_last_observed_transport',
 'seconds_since_observed_transport_t0']

TAU_REQUIRED=list(KEYS)+['station','t0']

def ns(x)->np.ndarray:
    d=pd.to_datetime(x,utc=True,errors='raise')
    a=d.to_numpy(dtype='datetime64[ns]')
    if np.isnat(a).any():raise ValueError('Null timestamps')
    return a.view('i8')

def win_counts(sorted_times:np.ndarray, query_times:np.ndarray, w:int)->np.ndarray:
    hi=np.searchsorted(sorted_times,query_times,side='right')
    lo=np.searchsorted(sorted_times,query_times-int(w)*NS_MIN,side='right')
    return (hi-lo).astype(np.int32)

def window_counts_cv(sorted_times:np.ndarray, queries:np.ndarray)->dict:
    """Faithful 60 one-minute-bin implementation; (tau-W,tau] endpoints."""
    t=np.sort(np.asarray(sorted_times,dtype=np.int64))
    q=np.asarray(queries,dtype=np.int64)
    out={}
    for w in WIN:
        out[f'starts_{w}m_event_end']=np.zeros(len(q),dtype=np.int32)
        out[f'burstiness_cv_{w}m_event_end']=np.zeros(len(q),dtype=np.float32)
    for beg in range(0,len(q),1024):
        block=q[beg:beg+1024]
        edges=block[:,None]-np.arange(61,dtype=np.int64)[None,:]*NS_MIN
        cum=np.searchsorted(t,edges,side='right')
        minute_bins=cum[:,:-1]-cum[:,1:]
        for w in WIN:
            v=minute_bins[:,:w].astype(np.float64)
            mu=v.mean(axis=1)
            std=v.std(axis=1,ddof=1)
            cv=np.divide(std,mu,out=np.zeros_like(std),where=mu>0)
            out[f'starts_{w}m_event_end'][beg:beg+len(block)]=(cum[:,0]-cum[:,w]).astype(np.int32)
            out[f'burstiness_cv_{w}m_event_end'][beg:beg+len(block)]=cv.astype(np.float32)
    return out

def reconstruct(events:pd.DataFrame,tau:pd.DataFrame)->dict[str,np.ndarray]:
    if tau.empty:raise ValueError('Empty query sample')
    if tau.duplicated(list(KEYS)).any():raise ValueError('Duplicate tau key')
    event_t=ns(events['time:timestamp'])
    query_t=ns(tau['tau_ts'])
    ev_st=events['event_end'].fillna('').to_numpy(dtype=str)
    q_st=tau.station.fillna('').to_numpy(dtype=str)
    ev_case=events.case_seg.to_numpy(dtype=str)
    out={name:np.zeros(len(tau),dtype=np.float32 if ('cv_' in name or name.startswith(('ewma','momentum','seconds_'))) else np.int32) for name in OBS19}
    # Source-grounded station event counts, CV and query-invariant event-clock EWMA.
    for station in np.unique(q_st):
        idx=np.flatnonzero(q_st==station)
        t=np.sort(event_t[(ev_st==station)&(ev_st!='')])
        values=window_counts_cv(t,query_t[idx])
        for name,arr in values.items():out[name][idx]=arr
        if not len(t):continue
        ticks=np.unique(t)
        past_hour=win_counts(t,ticks,60).astype(np.float64)
        smoothed=pd.Series(past_hour).ewm(alpha=.3,adjust=False).mean().to_numpy()
        momentum=np.diff(smoothed,prepend=smoothed[0])
        last=np.searchsorted(ticks,query_t[idx],side='right')-1
        valid=last>=0
        out['ewma_if_event_end'][idx[valid]]=smoothed[last[valid]].astype(np.float32)
        out['momentum_if_event_end'][idx[valid]]=momentum[last[valid]].astype(np.float32)
    # First-observed timestamp per case, and distinct active cases in prior hour.
    first=pd.DataFrame({'case':ev_case,'event_t':event_t}).groupby('case',sort=False).event_t.min().to_numpy(dtype=np.int64)
    first.sort()
    out['new_cases_1h']=win_counts(first,query_t,60)
    ev_order=np.argsort(event_t,kind='stable')
    et=event_t[ev_order];ec=ev_case[ev_order]
    q_order=np.argsort(query_t,kind='stable')
    live=defaultdict(int);left=right=0
    active=np.zeros(len(tau),dtype=np.int32)
    for ix in q_order:
        t=query_t[ix]
        while right<len(et) and et[right]<=t:
            live[ec[right]]+=1;right+=1
        while left<right and et[left]<=t-NS_HOUR:
            key=ec[left]
            live[key]-=1
            if not live[key]:del live[key]
            left+=1
        active[ix]=len(live)
    out['active_cases_1h']=active
    # Observed TRANSPORT-only counts, not scheduled arrivals.
    is_tr=events.category.eq('transport').fillna(False).to_numpy(dtype=bool)
    tr=event_t[is_tr]
    for station in np.unique(q_st):
        idx=np.flatnonzero(q_st==station)
        station_tr=np.sort(event_t[is_tr&(ev_st==station)])
        for w in WIN:
            out[f'observed_transport_{w}m_event_end'][idx]=win_counts(station_tr,query_t[idx],w)
    tr.sort()
    for w in WIN:
        out[f'observed_transport_global_{w}m']=win_counts(tr,query_t,w)
    tr_case=ev_case[is_tr]
    # Group transport timestamp histories only for cases in sampled queries.
    want=set(tau.case_seg.to_numpy(dtype=str))
    grouped_transport=pd.DataFrame({'case':tr_case,'time_ns':event_t[is_tr]})
    grouped_transport=grouped_transport.loc[grouped_transport.case.isin(want)]
    by_case={str(case):np.sort(g.time_ns.to_numpy(dtype=np.int64))
             for case,g in grouped_transport.groupby('case',sort=False)}
    counts=out['observed_transport_count_case_at_tau']
    age=np.full(len(tau),-1.,dtype=np.float32)
    for case,indices in tau.groupby('case_seg',sort=False).indices.items():
        t=by_case.get(str(case))
        if t is None or not len(t):continue
        q=query_t[indices]
        cut=np.searchsorted(t,q,side='right')
        counts[indices]=cut.astype(np.int32)
        ok=cut>0
        age[indices[ok]]=(q[ok]-t[cut[ok]-1])/1_000_000_000
    out['seconds_since_last_observed_transport']=age
    dt=(query_t-ns(tau.t0))/1_000_000_000
    if np.any(dt<0):raise ValueError('TRAIN tau precedes t0; cannot compute age safely')
    out['seconds_since_observed_transport_t0']=dt.astype(np.float32)
    for name,x in out.items():
        if len(x)!=len(tau) or not np.isfinite(x).all():raise ValueError(f'Invalid feature {name}')
    return out

def compare(df:pd.DataFrame,rec:dict[str,np.ndarray],cols:list[str])->dict:
    results={};exact_all=True
    for name in cols:
        truth=pd.to_numeric(df[name],errors='coerce').to_numpy(dtype=np.float64)
        predicted=rec[name].astype(np.float64)
        ok=np.isfinite(truth)&np.isfinite(predicted)
        # Float32 source, tolerate roundoff; counts require exact equality.
        isfloat=any(x in name for x in ('burstiness_cv','ewma','momentum','seconds_'))
        same=np.isclose(truth,predicted,rtol=1e-5,atol=1e-4) if isfloat else truth==predicted
        passcol=bool(ok.all() and same.all())
        exact_all &= passcol
        delta=np.abs(truth[ok]-predicted[ok])
        results[name]={
          'rows_compared':int(len(truth)),
          'finite_rows':int(ok.sum()),
          'matching_rows':int(np.count_nonzero(same&ok)),
          'max_absolute_difference':float(delta.max()) if len(delta) else None,
          'mean_absolute_difference':float(delta.mean()) if len(delta) else None,
          'parity_pass':passcol,
        }
    return {'all_features_parity_pass':bool(exact_all),'features_passed':sum(v['parity_pass'] for v in results.values()),
            'features_total':len(cols),'per_feature':results}

OBSERVED_EVENT_COLS = ['case_seg', 'time:timestamp', 'category', 'event_end']
ANCHORS = list(KEYS) + ['t0']
TARGETS = ANCHORS + ['t_next', 'next_archived_plan', 'next_static_delay']
STEP_NS = 300_000_000_000


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def build_recorded_clock(events, max_rows=2_000_000):
    """Reconstruct all five-minute completion-clock points, then offline mask.

    This is the audited retrospective estimand: risk clean including t0,
    next static label known, t0 <= tau < next completion, then tau < archived
    deadline for the primary cohort. Do not use any of the target columns
    as predictor inputs or interpret the offline mask as a live decision.
    """
    intervals, _ = build_intervals(events[EVENT_COLS])
    e = intervals.loc[intervals.risk_clean & intervals.next_static_delay.isin([0,1]) &
                      intervals.t_next_src.gt(intervals.t0_src)].copy().reset_index(drop=True)
    require(len(e)>0, 'No eligible recorded transport intervals')
    n = ((ns(e.t_next_src)-ns(e.t0_src)-1)//STEP_NS+1).astype(np.int64)
    total = int(n.sum())
    require(0 < total <= max_rows, 'Clock exceeds configured row limit')
    idx = np.repeat(np.arange(len(e),dtype=np.int64),n)
    ticks = np.arange(total,dtype=np.int64)-np.repeat(np.cumsum(n)-n,n)
    x = e.iloc[idx].reset_index(drop=True)
    t0 = utc(x.t0_src)
    full = pd.DataFrame({'case_seg':x.case_seg.astype('string'),
        'k_idx':x.k_idx.astype('int64'), 'tau_ts':t0+pd.to_timedelta(ticks*300,unit='s'),
        't0':t0, 't_next':utc(x.t_next_src),
        'next_archived_plan':utc(x.next_archived_plan),
        'next_static_delay':x.next_static_delay.astype('int8')})[TARGETS]
    require(not full.duplicated(list(KEYS)).any(), 'Duplicate clock key')
    require(full.tau_ts.ge(full.t0).all() and full.tau_ts.lt(full.t_next).all(), 'Invalid clock bounds')
    known=full.next_archived_plan.notna()
    require(full.loc[known,'next_static_delay'].eq(full.loc[known,'t_next'].gt(full.loc[known,'next_archived_plan']).astype('int8')).all(), 'Archived plan and static label disagree')
    pre=full.loc[known & full.tau_ts.lt(full.next_archived_plan)].reset_index(drop=True)
    return full, pre


def observed_features(events, anchors):
    """Return keys plus the 19 original numerical channels, in input order.

    Station anchor is the t0 transport end location from the observed log.
    The location namespace need not match a separately fitted teacher vocab.
    Both the original event_end alias and event:end are supported. If both
    exist they must agree after normalization. No target fields are used.
    """
    e=None if 'event_end' not in events else events[OBSERVED_EVENT_COLS].copy()
    if 'event_end' not in events:
        require('event:end' in events, 'Missing end-location field')
        e=events[['case_seg','time:timestamp','category','event:end']].rename(columns={'event:end':'event_end'}).copy()
    if 'event_end' in events and 'event:end' in events:
        a=events['event_end'].astype('string').str.strip(); b=events['event:end'].astype('string').str.strip()
        require((a.eq(b).fillna(False)|(a.isna()&b.isna())).all(), 'End-location aliases differ')
    e.case_seg=e.case_seg.astype('string').str.strip()
    e['time:timestamp']=utc(e['time:timestamp'])
    e.event_end=e.event_end.astype('string').str.strip()
    e.category=e.category.astype('string').str.strip().str.lower()
    q=anchors[ANCHORS].copy().reset_index(drop=True)
    q.case_seg=q.case_seg.astype('string').str.strip()
    for c in ('tau_ts','t0'):q[c]=utc(q[c])
    k=pd.to_numeric(q.k_idx,errors='raise')
    require(k.notna().all() and k.ge(0).all() and k.mod(1).eq(0).all(), 'Invalid k_idx')
    q.k_idx=k.astype('int64')
    require(len(e)>0 and len(q)>0 and not e[['case_seg','time:timestamp']].isna().any().any() and not q.isna().any().any(), 'Missing required event or query values')
    require(not e.case_seg.eq('').any() and not q.case_seg.eq('').any() and not q.duplicated(list(KEYS)).any(), 'Invalid or duplicate query keys')
    require(q.tau_ts.ge(q.t0).all(), 'Query precedes observed anchor')
    tr=e.loc[e.category.eq('transport'),['case_seg','time:timestamp','event_end']].sort_values(['case_seg','time:timestamp'],kind='stable').copy()
    tr['k_idx']=tr.groupby('case_seg',observed=True).cumcount().astype('int64')
    tr=tr.rename(columns={'time:timestamp':'source_t0','event_end':'station'})
    j=q.merge(tr,on=list(KEYS[:2]),how='left',validate='many_to_one',indicator=True,sort=False)
    require(j._merge.eq('both').all() and j.t0.eq(j.source_t0).all(), 'Observed transport anchor mismatch')
    # No target, next completion, deadline or labels enter the original code.
    vals=reconstruct(e[OBSERVED_EVENT_COLS],j[TAU_REQUIRED])
    return q[list(KEYS)].assign(**vals)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--events',required=True,type=Path,help='Complete processed split event Parquet')
    p.add_argument('--out-dir',required=True,type=Path,help='New output directory')
    p.add_argument('--anchors',type=Path,help='Existing query keys and t0; if omitted build retrospective clock')
    p.add_argument('--max-rows',type=int,default=2_000_000)
    a=p.parse_args()
    require(not a.out_dir.exists(), 'Choose a new output directory')
    # Read only requested columns; the feature-only route cannot load targets.
    import pyarrow.parquet as pq
    schema=pq.ParquetFile(a.events).schema_arrow.names
    end='event_end' if 'event_end' in schema else 'event:end'
    cols=['case_seg','time:timestamp','category',end]
    if 'event_end' in schema and 'event:end' in schema:cols.append('event:end')
    if a.anchors is None:cols=list(dict.fromkeys(cols+EVENT_COLS))
    events=pd.read_parquet(a.events,columns=cols)
    if a.anchors is None:
        full,pre=build_recorded_clock(events,a.max_rows)
        anchors=pre[ANCHORS]
    else:
        anchors=pd.read_parquet(a.anchors,columns=ANCHORS)
    observed=observed_features(events,anchors)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    anchors.to_parquet(a.out_dir/'query_anchors.parquet',index=False)
    observed.to_parquet(a.out_dir/'observed_features.parquet',index=False)
    if a.anchors is None:
        full.to_parquet(a.out_dir/'full_clock_targets.parquet',index=False)
        pre.to_parquet(a.out_dir/'predeadline_targets.parquet',index=False)


if __name__=='__main__':main()
