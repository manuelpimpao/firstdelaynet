"""Rebuild a recorded completion clock, separated supervision and OBS19 inputs.

Input events must be cleaned and segmented. Supply the entire split's observed
context separately from the authorized target-event cases. No outcome field is
passed to the numerical feature builder. The retrospective deadline mask is
not a live eligibility signal. No model fitting is performed here.
"""
import numpy as np
import pandas as pd
from fd_preprocess import build_recorded_clock, observed_features
KEYS=['case_seg','k_idx','tau_ts']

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

def _verify_label_weighting(meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    x = meta[KEYS + ['y_next_delay', 'next_static_plan', 'tau_ts']].copy()
    x = x.loc[:, ~x.columns.duplicated()]
    if x.duplicated(KEYS).any():
        raise AssertionError('Duplicated τ key')
    group_cols = ['case_seg', 'k_idx']
    interval = x.groupby(group_cols, observed=True, sort=False)['y_next_delay']
    if interval.nunique().gt(1).any():
        raise AssertionError('Nonconstant label within completed-next interval')
    x['n_clock'] = x.groupby(group_cols, observed=True)['tau_ts'].transform('size').astype('int64')
    x['weight_full_clock'] = (1.0 / x['n_clock']).astype('float64')
    plan = _utc(x['next_static_plan'])
    x['is_predeadline'] = plan.notna() & (_utc(x['tau_ts']) < plan)
    x['n_predeadline'] = x['is_predeadline'].astype('int64').groupby([x['case_seg'], x['k_idx']], observed=True).transform('sum')
    x['weight_predeadline'] = np.where(x['is_predeadline'] & x['n_predeadline'].gt(0), 1.0 / x['n_predeadline'].clip(lower=1), 0.0).astype('float64')
    if not np.allclose(x.groupby(group_cols, observed=True)['weight_full_clock'].sum().to_numpy(), 1.0, atol=1e-12):
        raise AssertionError('Every completed interval must contribute unit full-clock mass')
    win = x.loc[x['is_predeadline']].groupby(group_cols, observed=True)['weight_predeadline'].sum()
    if len(win) and (not np.allclose(win.to_numpy(), 1.0, atol=1e-12)):
        raise AssertionError('Every predeadline-eligible interval must contribute unit predeadline mass')
    rep = {'completed_intervals': int(len(interval)), 'full_clock_rows': int(len(x)), 'positive_clock_rows': int(x['y_next_delay'].sum()), 'predeadline_rows': int(x['is_predeadline'].sum()), 'postdeadline_rows': int((~x['is_predeadline']).sum()), 'positive_intervals': int(interval.first().sum()), 'weight_sum_full_clock': float(x['weight_full_clock'].sum()), 'weight_sum_predeadline': float(x['weight_predeadline'].sum())}
    cols = KEYS + ['y_next_delay', 'weight_full_clock', 'weight_predeadline', 'is_predeadline', 'n_clock', 'n_predeadline']
    return (x[cols], rep)


def prepare_clock(target_events, observed_context, max_rows=2_000_000):
    """Return retrospective metadata, separate weights/labels, observed features."""
    full, _ = build_recorded_clock(target_events, max_rows=max_rows)
    meta=full.rename(columns={'next_archived_plan':'next_static_plan','next_static_delay':'y_next_delay'})
    labels, _ = _verify_label_weighting(meta)
    obs=observed_features(observed_context, meta[KEYS+['t0']])
    if not labels[KEYS].equals(meta[KEYS]) or not obs[KEYS].equals(meta[KEYS]):
        raise ValueError('Prepared clock key alignment failed')
    return meta, labels, obs
