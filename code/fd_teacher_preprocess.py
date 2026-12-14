#!/usr/bin/env python3
"""Rebuild the frozen own-event teacher prefix input from a complete processed split.
Do not use a query-only case subset for station windows. Events must already be
cleaned/segmented, with stable observed activity and station identities. The
optional local-calendar offset table is keyed by case and event timestamp; it
is an explicit input contract for shifted timestamps, not inferred from targets.
No model fitting, outcome columns or physical timestamp restoration here.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

EVENT_KEY=['case_seg','time:timestamp']
KEYS=['case_seg','k_idx','tau_ts']
CORE=['case_seg','time:timestamp','concept:name','event:end']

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

def reconstruct_prefix(x:pd.DataFrame)->pd.DataFrame:
    if not set(CORE).issubset(x.columns):
        raise ValueError(f'Missing columns {sorted(set(CORE)-set(x.columns))}')
    d=x[CORE].copy().reset_index(drop=True)
    d['_orig_order']=np.arange(len(d),dtype=np.int64)
    d['_ts']=_utc(d['time:timestamp'])
    if d['_ts'].isna().any():raise ValueError('missing timestamps in input')
    if d['case_seg'].isna().any():raise ValueError('missing case_seg')
    # Row order determines same-timestamp ordering. We flag ties separately:
    # this is not evidence that order equals original source ordering.
    d=d.sort_values(['case_seg','_ts','_orig_order'],kind='mergesort').reset_index(drop=True)
    cid=d['case_seg']
    g=d.groupby('case_seg',sort=False,observed=True)
    iet=g['_ts'].diff().dt.total_seconds().fillna(0).astype(np.float32)
    d['inter_event_time']=iet
    gi=d.groupby('case_seg',sort=False,observed=True)['inter_event_time']
    d['roll_ie_mean']=gi.transform(lambda s:s.rolling(3,min_periods=1).mean()).astype(np.float32)
    d['roll_ie_min']=gi.transform(lambda s:s.rolling(3,min_periods=1).min()).astype(np.float32)
    d['roll_ie_max']=gi.transform(lambda s:s.rolling(3,min_periods=1).max()).astype(np.float32)
    n=g.cumcount()+1
    d['prefix_length']=n.astype(np.int32)
    d['case_length_prefix']=n.astype(np.int32)
    d['case_mean_iet_prefix']=(gi.cumsum()/n).astype(np.float32)
    # The original group's unique station count ignores missing end locations.
    first=(d.groupby(['case_seg','event:end'],observed=True,dropna=True).cumcount()==0).fillna(False)
    d['unique_stations_so_far']=first.groupby(cid,observed=True).cumsum().astype(np.int32)
    repeated=d.groupby(['case_seg','concept:name'],observed=True,dropna=True).cumcount()>0
    d['concept:name_repeat_flag']=repeated.fillna(False).astype(np.int8)
    d['time_since_start']=(d['_ts']-g['_ts'].transform('min')).dt.total_seconds().astype(np.float32)
    loc=d['_ts'].dt.tz_convert('Europe/Berlin')
    d['hour_of_day_local']=loc.dt.hour.astype(np.int8)
    d['hour_of_day_utc']=d['_ts'].dt.hour.astype(np.int8)
    for i in range(7):
        d[f'weekday_{i}_utc']=(d['_ts'].dt.weekday==i).astype(np.int8)
        d[f'weekday_{i}_local']=(loc.dt.weekday==i).astype(np.int8)
    minute=loc.dt.hour*60+loc.dt.minute
    d['schichtwechsel']=(minute.between(360,420) |minute.between(840,900)|minute.between(1320,1380)).astype(np.int8)
    return d

def require(v, why):
    if not bool(v):
        raise RuntimeError(why)

def event_rolling_from_times(case_events: pd.DataFrame):
    """All observed events (including current), sorted per case; no later events."""
    part = case_events.sort_values(EVENT_KEY, kind='stable').copy()
    gr = part.groupby('case_seg', sort=False, observed=True)
    delta = gr['time:timestamp'].diff().dt.total_seconds().fillna(0).astype('float32')
    part['_inter_event_s'] = delta
    gd = part.groupby('case_seg', sort=False, observed=True)['_inter_event_s']
    for col, op in [('roll_ie_mean', 'mean'), ('roll_ie_min', 'min'),
                    ('roll_ie_max', 'max')]:
        part[col] = gd.transform(lambda s: getattr(s.rolling(3, min_periods=1), op)()).astype('float32')
    part['case_length_prefix'] = (gr.cumcount() + 1).astype('float32')
    # Numerator and denominator only include current and earlier observed events.
    gr_delta = part.groupby('case_seg', sort=False, observed=True)['_inter_event_s']
    part['case_mean_iet_prefix'] = (gr_delta.cumsum() /
                                   (gr_delta.cumcount() + 1)).astype('float32')
    return part

def station_window_counts(all_events: pd.DataFrame, target: pd.DataFrame):
    """V4.67 reconstruct_teacher_numeric strict (t-window,t] in NANOSECONDS.

    Explicit conversion is essential: pandas DatetimeArray.asi8 uses the
    array's storage unit, which is microseconds for the revised Parquet data.
    """
    res = target.copy()
    res['service_rate_event_end_1h'] = np.zeros(len(res), dtype=np.int32)
    res['in_flight_event_end_1h'] = np.zeros(len(res), dtype=np.int32)
    res['starts_5m_event_end'] = np.zeros(len(res), dtype=np.int32)
    res['starts_15m_event_end'] = np.zeros(len(res), dtype=np.int32)
    # Build indices from ALL TRAIN event rows, not only sampled query cases.
    groups = {}
    tns = all_events['time:timestamp'].to_numpy(dtype='datetime64[ns]').astype('int64')
    for station, positions in all_events.groupby('event_end', sort=False, observed=True).indices.items():
        if str(station).strip():
            groups[str(station)] = np.sort(tns[positions])
    qns = res['time:timestamp'].to_numpy(dtype='datetime64[ns]').astype('int64')
    for station, positions in res.groupby('event_end', sort=False, observed=True).indices.items():
        seq = groups.get(str(station))
        if seq is None or not len(seq):
            continue
        query = qns[positions]
        end = np.searchsorted(seq, query, side='right')
        counts = {}
        for minutes in (5, 15, 60):
            start = np.searchsorted(seq, query - minutes * 60 * 1_000_000_000,
                                    side='right')
            counts[minutes] = (end - start).astype('int32')
        for col, n in [('starts_5m_event_end', 5),
                       ('starts_15m_event_end', 15),
                       ('service_rate_event_end_1h', 60),
                       ('in_flight_event_end_1h', 60)]:
            res.iloc[positions, res.columns.get_loc(col)] = counts[n]
    return res

EVENT_FEATURES=[
 'inter_event_time','roll_ie_mean','roll_ie_min','roll_ie_max','hour_of_day',
 *[f'weekday_{i}' for i in range(7)],'case_length_prefix',
 'case_mean_iet_prefix','concept:name_repeat_flag','prefix_length',
 'schichtwechsel','time_since_start','unique_stations_so_far',
 'service_rate_event_end_1h','in_flight_event_end_1h',
 'starts_5m_event_end','starts_15m_event_end',
]

QUERY_FEATURES=['query_seconds_since_last_event',
                'query_seconds_since_observed_transport_t0','is_query_token']

CALENDAR=['hour_of_day',*[f'weekday_{i}' for i in range(7)],'schichtwechsel']
POINTERS=['observed_event_count','last_event_global_index','last_event_timestamp']+QUERY_FEATURES
OBSERVED_COLUMNS=['case_seg','time:timestamp','concept:name','event:end']

def teacher_inputs(events, queries, calendar_offsets=None):
    """Return own-prefix events and query pointers in supplied query row order.

    calendar_offsets, when supplied, contains only EVENT_KEY and
    utc_offset_minutes. Its source must preserve original observed local clock
    semantics under the pseudonymization time transform (whole-week shift).
    """
    if not set(OBSERVED_COLUMNS).issubset(events) or not set(KEYS+['t0']).issubset(queries):
        raise ValueError('Missing required observed event/query columns')
    all_e=events[OBSERVED_COLUMNS+(['event_end'] if 'event_end' in events else [])].copy()
    all_e['case_seg']=all_e.case_seg.astype('string').str.strip()
    all_e['time:timestamp']=_utc(all_e['time:timestamp'])
    if all_e[['case_seg','time:timestamp','concept:name']].isna().any().any() or all_e.case_seg.eq('').any():
        raise ValueError('Missing event identity or time')
    all_e['event_end']=(all_e['event_end'] if 'event_end' in all_e else all_e['event:end']).astype('string').str.strip().fillna('')
    q=queries[KEYS+['t0']].copy().reset_index(drop=True)
    q['case_seg']=q.case_seg.astype('string').str.strip()
    q['tau_ts']=_utc(q['tau_ts']);q['t0']=_utc(q['t0'])
    if q.isna().any().any() or q.duplicated(KEYS).any() or not q.t0.le(q.tau_ts).all() or q.empty:
        raise ValueError('Invalid query anchors')
    cutoff=all_e.case_seg.map(q.groupby('case_seg',observed=True).tau_ts.max())
    local=all_e.loc[cutoff.notna() & all_e['time:timestamp'].le(cutoff)].copy()
    if local.empty or local.duplicated(EVENT_KEY).any():raise ValueError('Empty or ambiguous own-prefix event history')
    local=local.sort_values(EVENT_KEY,kind='stable').reset_index(drop=True)
    p=reconstruct_prefix(local)
    p['hour_of_day']=p['hour_of_day_local']
    for i in range(7):p[f'weekday_{i}']=p[f'weekday_{i}_local']
    # The canonical implementation reconstructs the corrected nine channels
    # with the original nanosecond station windows on the full split.
    derived=event_rolling_from_times(local)
    derived=station_window_counts(all_e,derived)
    if not p[EVENT_KEY].equals(derived[EVENT_KEY]):raise ValueError('Prefix ordering mismatch')
    for c in ['roll_ie_mean','roll_ie_min','roll_ie_max','case_length_prefix','case_mean_iet_prefix','service_rate_event_end_1h','in_flight_event_end_1h','starts_5m_event_end','starts_15m_event_end']:
        p[c]=derived[c].to_numpy()
    if calendar_offsets is not None:
        a=calendar_offsets[EVENT_KEY+['utc_offset_minutes']].copy()
        a.case_seg=a.case_seg.astype('string');a['time:timestamp']=_utc(a['time:timestamp'])
        if a.duplicated(EVENT_KEY).any() or len(a)!=len(p):raise ValueError('Calendar key mismatch')
        x=p[EVENT_KEY].merge(a,on=EVENT_KEY,how='left',validate='one_to_one')
        off=x.utc_offset_minutes.to_numpy(dtype=float)
        if not np.isfinite(off).all() or not np.equal(off,np.floor(off)).all() or (np.abs(off)>14*60).any():raise ValueError('Invalid calendar offsets')
        loc=p['time:timestamp']+pd.to_timedelta(off,unit='min')
        p['hour_of_day']=loc.dt.hour.astype('int8')
        for i in range(7):p[f'weekday_{i}']=loc.dt.weekday.eq(i).astype('int8')
        minute=loc.dt.hour*60+loc.dt.minute
        p['schichtwechsel']=(minute.between(360,420)|minute.between(840,900)|minute.between(1320,1380)).astype('int8')
    e=p[EVENT_KEY+['concept:name']+EVENT_FEATURES].copy()
    if not np.isfinite(e[EVENT_FEATURES].to_numpy(float)).all():raise ValueError('Nonfinite teacher channels')
    e=e.reset_index(drop=True)
    e['_global']=np.arange(len(e),dtype=np.int64)
    e['_count']=e.groupby('case_seg',observed=True).cumcount()+1
    q['_order']=np.arange(len(q),dtype=np.int64)
    right=e[EVENT_KEY+['_global','_count']].rename(columns={'time:timestamp':'last_event_timestamp'})
    z=pd.merge_asof(q.sort_values(['tau_ts','case_seg'],kind='stable'),right.sort_values(['last_event_timestamp','case_seg'],kind='stable'),left_on='tau_ts',right_on='last_event_timestamp',by='case_seg',direction='backward',allow_exact_matches=True).sort_values('_order').reset_index(drop=True)
    if z['_global'].isna().any():raise ValueError('Query has no observed event prefix')
    z['last_event_global_index']=z['_global'].astype('int64');z['observed_event_count']=z['_count'].astype('int64')
    # Preserve the original query adapter's float32 storage contract.
    gaps=(z.tau_ts.array.asi8-z.last_event_timestamp.array.asi8)/1e9
    z['query_seconds_since_last_event']=np.asarray(gaps,dtype='float32')
    z['query_seconds_since_observed_transport_t0']=((z.tau_ts-z.t0).dt.total_seconds()).astype('float32')
    z['is_query_token']=np.ones(len(z),dtype='float32')
    if not np.isfinite(z[QUERY_FEATURES].to_numpy(float)).all() or not z[QUERY_FEATURES[:2]].ge(0).all().all():
        raise ValueError('Invalid query elapsed channels')
    return e.drop(columns=['_global','_count']),z[KEYS+POINTERS]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--events',required=True,type=Path);a.add_argument('--queries',required=True,type=Path);a.add_argument('--calendar-offsets',type=Path);a.add_argument('--out-dir',required=True,type=Path);x=a.parse_args()
    # Only observed projections; do not decode labels or archived plans.
    import pyarrow.parquet as pq
    cols=OBSERVED_COLUMNS+(['event_end'] if 'event_end' in pq.ParquetFile(x.events).schema.names else [])
    e,q=teacher_inputs(pd.read_parquet(x.events,columns=cols),pd.read_parquet(x.queries,columns=KEYS+['t0']),pd.read_parquet(x.calendar_offsets,columns=EVENT_KEY+['utc_offset_minutes']) if x.calendar_offsets else None)
    x.out_dir.mkdir(parents=True,exist_ok=False)
    e.to_parquet(x.out_dir/'teacher_events.parquet',index=False);q.to_parquet(x.out_dir/'query_prefixes.parquet',index=False)
if __name__=='__main__':main()
