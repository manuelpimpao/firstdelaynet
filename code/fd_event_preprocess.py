#!/usr/bin/env python3
"""Historical event cleaning and outer split preparation.
Input: complete source event log before segmentation, or the documented
historical source CSV schema. Output includes retrospective targets: never
use an implicit all-numeric predictor selector. Not a database extractor.
Preserve stable row order for tied timestamps. This implementation preserves
historical semantics, including the legacy optional missing-plan fallback.
It does not establish receipt-time or plan-version provenance.
"""
from __future__ import annotations
import argparse, contextlib, io, json
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
try:
    import pyarrow
    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

def _default_dtypes() -> Dict[str, str]:
    str_type = 'string[pyarrow]' if _HAS_PYARROW else 'string'
    return {'transportorderrecords_id': str_type, 'transportorderevents_id': str_type, 'orderid': str_type, 'factory_name': str_type, 'eventkey': str_type, 'category': str_type, 'subsystem': str_type, 'subsystemtype': str_type, 'event_sourcelocation': str_type, 'event_destinationlocation': str_type, 'event_sachnr_karte': str_type, 'record_sourcelocation': str_type, 'record_destinationlocation': str_type, 'TERRITORY': str_type, 'ORDERTYPE': str_type, 'vehicle_id': str_type, 'subsystem_finished_ts': str_type, 'last_event_start_timestamp': str_type}

class HistoricalCSVLoader:
    schema = "pm4py"
    enrich_for_teacher = False
    def _read_csv_file(self, path: str, sep: str, dtypes: Optional[Dict[str, str]]=None) -> pd.DataFrame:
        if dtypes is None:
            dtypes = _default_dtypes()
        engine = 'pyarrow' if _HAS_PYARROW else 'c'
        read_kwargs = dict(sep=sep, engine=engine, dtype=dtypes)
        if engine == 'c':
            read_kwargs['usecols'] = lambda c: True
            read_kwargs['low_memory'] = False
        return pd.read_csv(path, **read_kwargs)

    def _postprocess_df(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        df = df_raw.copy()
        if 'eventdate' in df.columns:
            df['time:timestamp'] = pd.to_datetime(df.get('eventdate'), errors='coerce', utc=True)
        elif 'time:timestamp' in df.columns:
            df['time:timestamp'] = pd.to_datetime(df['time:timestamp'], errors='coerce', utc=True)
            df['eventdate'] = df['time:timestamp'].dt.tz_convert('UTC')
        else:
            df['time:timestamp'] = pd.NaT
        planned_raw = pd.to_datetime(df.get('lateststartdate'), errors='coerce', utc=True)
        ts = df['time:timestamp']
        rebuild_mask = planned_raw.isna()
        planned_rebuilt = ts.dt.normalize() + planned_raw.dt.hour.fillna(0).astype('Int64').astype('timedelta64[h]') + planned_raw.dt.minute.fillna(0).astype('Int64').astype('timedelta64[m]') + planned_raw.dt.second.fillna(0).astype('Int64').astype('timedelta64[s]')
        df['planned:timestamp'] = planned_raw.where(~rebuild_mask, planned_rebuilt)
        if 'subsystem_finished_ts' in df.columns:
            end_ts = pd.to_datetime(df['subsystem_finished_ts'], errors='coerce', utc=True)
        elif 'last_event_start_timestamp' in df.columns:
            end_ts = pd.to_datetime(df['last_event_start_timestamp'], errors='coerce', utc=True)
        else:
            end_ts = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns, UTC]')
        df['last_event_start_timestamp'] = end_ts
        for c in ('category', 'subsystemtype', 'TERRITORY', 'ORDERTYPE'):
            if c in df.columns:
                df[c] = df[c].astype('category')
        if 'TARGETDATE' in df.columns:
            df['TARGETDATE'] = pd.to_datetime(df['TARGETDATE'], errors='coerce', utc=True)
        if 'vehicle_id' in df.columns:
            try:
                df['vehicle_id'] = df['vehicle_id'].astype('category')
            except Exception:
                df['vehicle_id'] = df['vehicle_id'].astype('string').astype('category')
        else:
            df['vehicle_id'] = pd.Series(pd.NA, index=df.index, dtype='string').astype('category')
        if self.enrich_for_teacher:
            df = self._ensure_teacher_columns(df)
        if self.schema == 'passthrough':
            if 'transportorderevents_id' in df.columns:
                df = df.rename(columns={'transportorderevents_id': 'event_id'})
            return df
        df = df.rename(columns={'transportorderrecords_id': 'case:concept:name', 'transportordereventts_id': 'event_id', 'subsystem': 'concept:name', 'record_sourcelocation': 'case:start', 'record_destinationlocation': 'case:end', 'event_sourcelocation': 'event:start', 'event_destinationlocation': 'event:end', 'event_sachnr_karte': 'sachnummer', 'transportorderevents_id': 'event_id'})
        pm_cols = ['case:concept:name', 'event_id', 'concept:name', 'time:timestamp', 'planned:timestamp', 'case:start', 'case:end', 'event:start', 'event:end', 'sachnummer', 'eventkey', 'last_event_start_timestamp']
        for col in pm_cols:
            if col not in df.columns:
                df[col] = pd.Series(pd.NA, index=df.index)
        for col in ['case:start', 'case:end', 'event:start', 'event:end', 'concept:name', 'sachnummer', 'eventkey', 'event_id']:
            if col in df.columns:
                try:
                    df[col] = df[col].astype('category')
                except Exception:
                    df[col] = df[col].astype('string').astype('category')
        other_cols = [c for c in df.columns if c not in pm_cols]
        df = df[pm_cols + other_cols]
        return df

class EventPreparation:
    cid = "case_seg"
    filter_activities = None
    drop_na = True
    def compute_case_splits(self, df: pd.DataFrame, test_size: float=0.2, val_size: float=0.1, purge_days: int=3):
        cid = self.cid
        ts_col = 'time:timestamp'
        case_first_ts = df.groupby(cid, observed=True)[ts_col].min().rename('first_ts')
        meta = case_first_ts.sort_values().reset_index()
        n_cases = len(meta)
        n_test = max(1, int(round(test_size * n_cases)))
        n_val = max(1, int(round(val_size * n_cases)))
        test_start_idx = n_cases - n_test
        val_start_idx = n_cases - n_test - n_val
        purge_gap = pd.Timedelta(days=purge_days)
        t_val_boundary = meta.loc[val_start_idx, 'first_ts']
        t_test_boundary = meta.loc[test_start_idx, 'first_ts']
        train_cases = meta.loc[meta['first_ts'] < t_val_boundary - purge_gap, cid]
        val_mask = (meta['first_ts'] >= t_val_boundary) & (meta['first_ts'] < t_test_boundary - purge_gap)
        val_cases = meta.loc[val_mask, cid]
        if len(val_cases) == 0:
            val_cases = meta.loc[(meta['first_ts'] >= t_val_boundary) & (meta['first_ts'] < t_test_boundary), cid]
        test_cases = meta.loc[meta['first_ts'] >= t_test_boundary, cid]
        return (set(train_cases), set(val_cases), set(test_cases))

_V8_RAW_EVENT_COLUMNS = ('case:concept:name', 'event_id', 'concept:name', 'subsystemtype', 'sachnummer', 'time:timestamp', 'planned:timestamp', 'case:start', 'case:end', 'event:start', 'event:end', 'eventkey', 'category', 'vehicle_id')

_V5_EVENT_KEEP = ['case_seg', 'case:concept:name', 'segment_id', 'event_id', 'time:timestamp', 'planned:timestamp', 'is_delayed', 'is_delayed_dyn', 'category', 'concept:name', 'event:start', 'event:end', 'event_end', 'case:start', 'case:end', 'subsystemtype', 'eventkey', 'sachnummer', 'vehicle_id', 'route']

def _v8_transform_core_events(source: pd.DataFrame, pre) -> pd.DataFrame:
    """Reproduce source event selection/segmentation/static targets without legacy merges.

    Returns only metadata needed by six-dataset generation. Never constructs
    station backlog, lookahead plan, future label or other derived legacy X's.
    Dynamic delay is computed solely for the NON-FEATURE target audit.
    """
    required = {'case:concept:name', 'event_id', 'concept:name', 'time:timestamp', 'planned:timestamp', 'case:start', 'case:end', 'event:start', 'event:end', 'category', 'eventkey'}
    absent = sorted(required - set(source.columns))
    if absent:
        raise KeyError(f'Core event transform missing columns: {absent}')
    select = [col for col in _V8_RAW_EVENT_COLUMNS if col in source.columns]
    df = source.loc[:, select].copy()
    n_in = len(df)
    for col in ('case:concept:name', 'event_id'):
        df[col] = df[col].astype('string').str.strip()
        if df[col].isna().any() or df[col].eq('').any():
            raise ValueError(f'Core event transform has missing or empty {col}')
    for col in ('event:start', 'event:end', 'case:start', 'case:end'):
        df[col] = df[col].astype('string').str.strip().str.upper().replace({'': pd.NA})
    df['category'] = df['category'].astype('string').str.strip().str.lower().replace({'': pd.NA})
    df['time:timestamp'] = pd.to_datetime(df['time:timestamp'], utc=True, errors='coerce')
    df['planned:timestamp'] = pd.to_datetime(df['planned:timestamp'], utc=True, errors='coerce')
    if pre.filter_activities:
        df = df.loc[df['concept:name'].isin(pre.filter_activities)].copy()
    null_ts = df['time:timestamp'].isna() | df['planned:timestamp'].isna()
    bad_cases = df.loc[null_ts, 'case:concept:name'].dropna().unique()
    if pre.drop_na and len(bad_cases):
        df = df.loc[~df['case:concept:name'].isin(bad_cases)].copy()
    elif null_ts.any():
        raise ValueError('Null timestamps cannot be retained in raw-first split')
    if df.empty:
        raise ValueError('All source events excluded for missing timestamps')
    df = df.sort_values(['case:concept:name', 'time:timestamp'], kind='stable').reset_index(drop=True)
    prior = df.groupby('case:concept:name', sort=False, observed=True)['event_id'].shift(1)
    adjacent = df['event_id'].eq(prior).fillna(False).to_numpy(dtype=bool)
    dropped_adjacent = int(adjacent.sum())
    if dropped_adjacent:
        df = df.loc[~adjacent].reset_index(drop=True)
    remaining_duplicates = df.duplicated(['case:concept:name', 'event_id'], keep=False)
    if remaining_duplicates.any():
        raise ValueError(f'Non-adjacent repeated event_id within case: {int(remaining_duplicates.sum())} rows. Cannot silently resolve event history revisions; investigate source.')
    g = df.groupby('case:concept:name', sort=False, observed=True)
    gap = g['time:timestamp'].diff()
    new_seg = gap.isna() | (gap < pd.Timedelta(0)) | (gap > pd.Timedelta(hours=168))
    df['segment_id'] = new_seg.groupby(df['case:concept:name'], sort=False).cumsum().astype('int32')
    df['case_seg'] = df['case:concept:name'].astype(str) + '||SEG=' + df['segment_id'].astype(str)
    if df[['case_seg', 'event_id']].duplicated().any():
        raise RuntimeError('Core transform produced repeated event identities')
    df['event_end'] = df['event:end']
    df['is_delayed'] = (df['time:timestamp'] > df['planned:timestamp']).astype('int8')
    s = df.groupby('case_seg', sort=False, observed=True)
    prev_time = s['time:timestamp'].shift(1)
    prev_plan = s['planned:timestamp'].shift(1)
    adjusted = prev_time + (df['planned:timestamp'] - prev_plan)
    dyn = df['planned:timestamp'].where(prev_time.isna() | (prev_time <= prev_plan), adjusted)
    df['is_delayed_dyn'] = (df['time:timestamp'] > dyn).astype('int8')
    df['route'] = df['case:start'].astype(str) + '→' + df['case:end'].astype(str)
    if 'vehicle_id' in df:
        df['vehicle_id'] = df['vehicle_id'].astype('string').str.strip().replace({'': pd.NA})
    if not df['category'].eq('transport').any():
        raise ValueError('No transport events retained after core transform')
    pre.cid = 'case_seg'
    pre._v8_source_report = {'method': 'LEAN_CORE_EVENT_ONLY__NO_LEGACY_FEATURE_MERGES', 'input_event_rows': int(n_in), 'retained_event_rows': int(len(df)), 'whole_cases_excluded_due_to_null_timestamps': int(len(bad_cases)), 'consecutive_duplicate_events_removed': dropped_adjacent, 'retained_case_segments': int(df['case_seg'].nunique()), 'timestamp_ties_within_segments': int(df.duplicated(['case_seg', 'time:timestamp']).sum()), 'target': 'STATIC_PLAN_REALIZED_LATE__dynamic_delay_audit_only', 'warning': 'Historic recorded plan may not be as-of available at event or tau; this routine does not certify receipt/plan provenance.'}
    print('[V4.61] Event-only transform: ', len(df), 'retained rows;', dropped_adjacent, 'adjacent duplicates removed;', len(bad_cases), 'source cases removed due to missing times. No legacy numerical merges.', flush=True)
    return df

def _v5_case_splits(events: pd.DataFrame, pre, test_size: float, val_size: float, purge_days: int):
    if events.empty:
        raise ValueError('Legacy event transformation returned no rows')
    expected = {'case_seg', 'time:timestamp', 'is_delayed_dyn', 'is_delayed', 'planned:timestamp', 'event_end', 'category', 'concept:name'}
    missing = expected.difference(events.columns)
    if missing:
        raise RuntimeError(f'Legacy transform missing columns needed by V4: {sorted(missing)}')
    if events['case_seg'].isna().any():
        raise RuntimeError('Null case_seg keys after legacy transformation')
    if events['time:timestamp'].isna().any():
        raise RuntimeError('Null event timestamps after legacy transformation')
    pre.cid = 'case_seg'
    train_cases, val_cases, test_cases = pre.compute_case_splits(events, test_size=test_size, val_size=val_size, purge_days=purge_days)
    timestamps = pd.to_datetime(events['time:timestamp'], utc=True, errors='raise')
    spans = events.assign(_event_timestamp_check=timestamps).groupby('case_seg', observed=True)['_event_timestamp_check'].agg(['min', 'max'])
    if not len(train_cases) or not len(val_cases) or (not len(test_cases)):
        raise RuntimeError('Empty start-time split; do not relax the purge silently')
    first_val = spans.loc[list(val_cases), 'min'].min()
    first_test = spans.loc[list(test_cases), 'min'].min()
    embargo = pd.Timedelta(days=purge_days)
    train_cases = {c for c in train_cases if spans.at[c, 'max'] < first_val - embargo}
    val_cases = {c for c in val_cases if spans.at[c, 'max'] < first_test - embargo}
    if not train_cases or not val_cases:
        raise RuntimeError('No TRAIN or VAL cases remain after complete-case temporal embargo. Adjust the source interval or holdout strategy; never fall back to time-overlapping cases.')
    if not (spans.loc[list(train_cases), 'max'].max() < first_val - embargo and spans.loc[list(val_cases), 'max'].max() < first_test - embargo):
        raise RuntimeError('Complete-case temporal embargo invariant FAILED')
    print(f"[RAW-FIRST V4] Complete-case chronology PASS; TRAIN end={spans.loc[list(train_cases), 'max'].max()}; VAL start={first_val}, end={spans.loc[list(val_cases), 'max'].max()}; TEST start={first_test}; required purge={purge_days} days", flush=True)
    ids = [train_cases, val_cases, test_cases]
    for i in range(3):
        for j in range(i + 1, 3):
            if not ids[i].isdisjoint(ids[j]):
                raise RuntimeError('Chronological split contains overlapping cases')
    if any((len(cases) == 0 for cases in ids)):
        raise RuntimeError('Empty chronological split. Review raw window, fractions and purge-days.')
    selected = {n: events.loc[events['case_seg'].isin(cases)].copy() for n, cases in zip(('train', 'val', 'test'), ids)}
    for name, frame in selected.items():
        selected[name] = frame[[c for c in _V5_EVENT_KEEP if c in frame.columns]].copy()
        if selected[name]['time:timestamp'].isna().any():
            raise RuntimeError(f'Null timestamps in {name}')
    return selected

RAW_REQUIRED = {'transportorderrecords_id','transportorderevents_id','eventdate',
                'lateststartdate','category','eventkey','subsystem',
                'event_sourcelocation','event_destinationlocation',
                'record_sourcelocation','record_destinationlocation'}


def load_historical_csv(path, *, acknowledge_missing_plan_fallback=False):
    """Use the original parser, without optional caching or enrichment."""
    loader=HistoricalCSVLoader()
    raw=loader._read_csv_file(str(path), ',')
    if not RAW_REQUIRED.issubset(raw.columns):
        raise ValueError('Historical source CSV schema is incomplete')
    if raw.empty: raise ValueError('Empty CSV')
    actual=pd.to_datetime(raw['eventdate'],errors='coerce',utc=True)
    plan=pd.to_datetime(raw['lateststartdate'],errors='coerce',utc=True)
    missing=plan.isna()
    if missing.any() and not acknowledge_missing_plan_fallback:
        raise ValueError('Original parser would rebuild missing plans; explicit historical reproduction acknowledgement required')
    normalized=loader._postprocess_df(raw)
    info={'raw_rows':int(len(raw)), 'raw_missing_or_unparsed_actual_rows':int(actual.isna().sum()),
          'raw_missing_or_unparsed_plan_rows':int(missing.sum()),
          'legacy_missing_plan_reconstructed_rows':int((missing & normalized['planned:timestamp'].notna()).sum())}
    return normalized,info


def prepare_event_splits(normalized):
    """Original whole-case exclusion, deduplication, 168h split, and 3-day outer purge."""
    pre=EventPreparation()
    # Original routines print timing boundaries; keep the public entry point aggregate-only.
    with contextlib.redirect_stdout(io.StringIO()):
        transformed=_v8_transform_core_events(normalized,pre)
        splits=_v5_case_splits(transformed,pre,.2,.1,3)
    report={k:int(v) for k,v in pre._v8_source_report.items() if isinstance(v,int)}
    report['excluded_after_outer_split_rows']=int(len(transformed)-sum(len(x) for x in splits.values()))
    return splits,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--normalized-events',type=Path,help='Complete pre-segmentation event log in normalized Parquet schema')
    g.add_argument('--historical-csv',type=Path,help='Original source CSV schema')
    p.add_argument('--acknowledge-missing-plan-fallback',action='store_true')
    p.add_argument('--out-dir',type=Path,required=True,help='New private output directory')
    a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError('Refusing to overwrite an existing output')
    source_info={}
    if a.historical_csv:
        normalized,source_info=load_historical_csv(a.historical_csv,acknowledge_missing_plan_fallback=a.acknowledge_missing_plan_fallback)
    else:
        normalized=pd.read_parquet(a.normalized_events)
    splits,cleaning=prepare_event_splits(normalized)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    for name,frame in splits.items():
        frame.to_parquet(a.out_dir/(name+'_processed_events_with_retrospective_targets.parquet'),index=False)
    with (a.out_dir/'preparation_summary.json').open('x',encoding='utf-8') as f:
        json.dump({'source':source_info,'cleaning':cleaning,'split_rows':{k:len(v) for k,v in splits.items()},
                   'contains_retrospective_targets':True,'historical_asof_unverified':True},f,indent=2)

if __name__=='__main__':main()
