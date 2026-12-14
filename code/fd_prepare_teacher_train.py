"""Prepare historical development teacher events and as-of query pointers.

Use the complete observed split for station-window counts. Retain complete
histories of approved development segments for historical FIT preprocessing;
query pointers always end at or before tau. This is intentionally distinct
from the truncated assessment event sidecar. No outcome fields are consumed.
"""
import numpy as np
import pandas as pd
from fd_teacher_preprocess import (EVENT_KEY, KEYS, EVENT_FEATURES, QUERY_FEATURES,
    OBSERVED_COLUMNS, _utc, reconstruct_prefix, event_rolling_from_times,
    station_window_counts)


def need(ok, msg):
    if not bool(ok):
        raise ValueError(msg)


def full_training_events(events, approved_cases):
    """Rebuild all 23 event channels on complete approved case histories."""
    need(set(OBSERVED_COLUMNS + ['event_end']) <= set(events), 'Missing observed columns')
    all_e = events[OBSERVED_COLUMNS + ['event_end']].copy()
    all_e['case_seg'] = all_e.case_seg.astype('string').str.strip()
    all_e['time:timestamp'] = _utc(all_e['time:timestamp'])
    need(not all_e[EVENT_KEY + ['concept:name']].isna().any().any(), 'Missing event identity')
    need(not all_e.case_seg.eq('').any() and not all_e.duplicated(EVENT_KEY).any(), 'Invalid event keys')
    all_e['event_end'] = all_e.event_end.astype('string').str.strip().fillna('')
    cases = set(approved_cases)
    need(bool(cases) and cases <= set(all_e.case_seg), 'Invalid approved case scope')
    local = all_e.loc[all_e.case_seg.isin(cases)].sort_values(EVENT_KEY, kind='stable').reset_index(drop=True)
    p = reconstruct_prefix(local)
    p['hour_of_day'] = p['hour_of_day_local']
    for i in range(7):
        p[f'weekday_{i}'] = p[f'weekday_{i}_local']
    derived = station_window_counts(all_e, event_rolling_from_times(local))
    need(p[EVENT_KEY].equals(derived[EVENT_KEY]), 'Prefix ordering mismatch')
    for c in ['roll_ie_mean', 'roll_ie_min', 'roll_ie_max', 'case_length_prefix',
              'case_mean_iet_prefix', 'service_rate_event_end_1h',
              'in_flight_event_end_1h', 'starts_5m_event_end', 'starts_15m_event_end']:
        p[c] = derived[c].to_numpy()
    out = p[EVENT_KEY + ['concept:name'] + EVENT_FEATURES].reset_index(drop=True)
    need(np.isfinite(out[EVENT_FEATURES].to_numpy(float)).all(), 'Nonfinite teacher channels')
    return out


def training_query_pointers(events, anchors):
    """Original float64 historical query gaps and local event-array indices.

    The archived development index stored float64 seconds. Models subsequently
    cast these to float32. Never use assessment float32 storage as this contract.
    Event-array indices refer to the returned ordered view, not another split.
    """
    e = events[EVENT_KEY].copy().reset_index(drop=True)
    e['case_seg'] = e.case_seg.astype('string').str.strip()
    e['time:timestamp'] = _utc(e['time:timestamp'])
    need(not e.isna().any().any() and not e.duplicated(EVENT_KEY).any(), 'Invalid event keys')
    need(e.equals(e.sort_values(EVENT_KEY, kind='stable').reset_index(drop=True)), 'Events must be sorted')
    q = anchors[KEYS + ['t0']].copy().reset_index(drop=True)
    q['case_seg'] = q.case_seg.astype('string').str.strip()
    q['k_idx'] = q.k_idx.astype('int64')
    q['tau_ts'] = _utc(q.tau_ts); q['t0'] = _utc(q.t0)
    need(len(q) and not q.isna().any().any() and not q.duplicated(KEYS).any() and q.t0.le(q.tau_ts).all(), 'Invalid anchors')
    e['last_event_global_index'] = np.arange(len(e), dtype=np.int64)
    e['observed_event_count'] = e.groupby('case_seg', observed=True).cumcount() + 1
    e = e.rename(columns={'time:timestamp': 'last_event_timestamp'})
    q['_order'] = np.arange(len(q), dtype=np.int64)
    z = pd.merge_asof(q.sort_values(['tau_ts','case_seg'], kind='stable'),
        e.sort_values(['last_event_timestamp','case_seg'], kind='stable'),
        left_on='tau_ts', right_on='last_event_timestamp', by='case_seg',
        direction='backward', allow_exact_matches=True).sort_values('_order').reset_index(drop=True)
    need(z.last_event_timestamp.notna().all() and z.last_event_timestamp.le(z.tau_ts).all(), 'Missing or future prefix')
    for c in ['last_event_global_index','observed_event_count']:
        z[c] = z[c].astype('int64')
    z[QUERY_FEATURES[0]] = (z.tau_ts-z.last_event_timestamp).dt.total_seconds()
    z[QUERY_FEATURES[1]] = (z.tau_ts-z.t0).dt.total_seconds()
    z[QUERY_FEATURES[2]] = np.ones(len(z), dtype=np.float32)
    return z[KEYS + ['observed_event_count','last_event_global_index','last_event_timestamp'] + QUERY_FEATURES]


def prepare_training_view(full_events, anchors, approved_cases):
    """Return sorted event and query tables for one explicit development view.

    For historical teacher training, supply FIT and STOP together; for student
    distillation, supply the student cases separately. A caller must first
    validate chronological roles and parent-order purge. No fitting here.
    """
    ids = set(approved_cases)
    need(bool(ids) and ids <= set(full_events.case_seg), 'Invalid view scope')
    e = full_events.loc[full_events.case_seg.isin(ids)].sort_values(EVENT_KEY, kind='stable').reset_index(drop=True)
    q = anchors.loc[anchors.case_seg.isin(ids), KEYS+['t0']].copy()
    return e, training_query_pointers(e, q)
