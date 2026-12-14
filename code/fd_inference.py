"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from threadpoolctl import threadpool_limits
import xgboost as xgb

KEYS=["case_seg","k_idx","tau_ts"]
BASE = ['starts_5m_event_end', 'burstiness_cv_5m_event_end', 'starts_15m_event_end', 'burstiness_cv_15m_event_end', 'starts_60m_event_end', 'burstiness_cv_60m_event_end', 'new_cases_1h', 'active_cases_1h', 'ewma_if_event_end', 'momentum_if_event_end', 'observed_transport_5m_event_end', 'observed_transport_15m_event_end', 'observed_transport_60m_event_end', 'observed_transport_global_5m', 'observed_transport_global_15m', 'observed_transport_global_60m', 'observed_transport_count_case_at_tau', 'seconds_since_last_observed_transport', 'seconds_since_observed_transport_t0']

EMBED = [f'teacher_embed_{i:03d}' for i in range(192)]

PC = [f'teacher_pca_{i:02d}' for i in range(48)]

def ensure(ok, message):
    if not bool(ok):
        raise AssertionError(message)

def probabilities(scores):
    p = np.asarray(scores, dtype=np.float64)
    ensure(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probability')
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return np.log(p / (1 - p)).reshape(-1, 1)

def platt_predict(model, raw):
    out = model.predict_proba(probabilities(raw))[:, 1]
    ensure(np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all(), 'Nonfinite calibrated score')
    return out

def xgb_native_probability(model, x):
    xx = np.asarray(x, dtype=np.float32)
    probs = model.predict(xgb.DMatrix(xx))
    ensure(probs.shape == (len(xx),) and np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1)), 'Invalid XGBoost native prediction')
    return probs
def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def transform_student(t, v, q, ev, prep):
    need(prep['event_feature_names'] == v.EVENT_FEATURES and prep['query_feature_names'] == v.QUERY_FEATURES, 'Feature contract drift')
    x = v.signlog(ev[v.EVENT_FEATURES].to_numpy(np.float32))
    en = np.clip((x - np.asarray(prep['event_mean'], np.float32)) / np.asarray(prep['event_std'], np.float32), -12, 12).astype(np.float32)
    z = np.log1p(q[v.QUERY_FEATURES[:2]].to_numpy(np.float32))
    qn = np.clip((z - np.asarray(prep['query_log1p_mean'], np.float32)) / np.asarray(prep['query_log1p_std'], np.float32), -12, 12).astype(np.float32)
    ec = np.array([prep['vocab'].get(x, v.UNK) for x in ev['concept:name'].astype(str)], dtype=np.int32)
    need(np.isfinite(en).all() and np.isfinite(qn).all(), 'Invalid transforms')
    return (en, qn, ec)

def prefix(t, q, ev):
    ev = ev.sort_values(['case_seg', 'time:timestamp'], kind='stable').reset_index(drop=True)
    q = q.copy().reset_index(drop=True)
    need(not ev.duplicated(['case_seg', 'time:timestamp']).any() and (not q.duplicated(KEYS).any()), 'Duplicate prefix key')
    first = ev.reset_index().drop_duplicates('case_seg').set_index('case_seg')['index']
    cnt = ev.groupby('case_seg', observed=True).size()
    n = q.observed_event_count.to_numpy(int)
    available = q.case_seg.map(cnt).to_numpy(int)
    need((n >= 1).all() and (n <= available).all(), 'Prefix outside case')
    end = q.case_seg.map(first).to_numpy(int) + n - 1
    et = t.ns(ev['time:timestamp'])
    qt = t.ns(q.tau_ts)
    has = n < available
    need(np.array_equal(ev.case_seg.to_numpy(dtype=str)[end], q.case_seg.to_numpy(dtype=str)) and np.array_equal(et[end], t.ns(q.last_event_timestamp)) and (et[end] <= qt).all() and (et[end[has] + 1] > qt[has]).all(), 'Prefix pointer parity failed')
    # Canonical prepared query channels are float32. Match the audited V4.632
    # elapsed-feature contract; timestamp and prefix checks above remain exact.
    elapsed = ((qt - et[end]) / 1000000000.0).astype(np.float32)
    stored = q.query_seconds_since_last_event.to_numpy(np.float32)
    need(np.isfinite(stored).all() and np.array_equal(elapsed, stored), 'Elapsed mismatch in canonical float32 channel')
    q['last_event_global_index'] = end
    q['y_next_delay'] = 0.0
    q['selected_weight'] = 1.0
    return (q, ev)

@torch.no_grad()
def infer(t, v, model, mode, q, en, qn, ec, ctx, device):
    model.eval()
    ls = []
    es = []
    captured = []

    def hook(module, args):
        captured.append(args[0].detach())
    handle = model.base.head.register_forward_pre_hook(hook)
    try:
        for batch in t.loader(v, q, en, qn, ec, ctx, False):
            captured.clear()
            logit, _, _ = t.batch_forward(model, batch, mode, device)
            need(bool(captured), 'Missing final head embedding')
            emb = captured[-1]
            handle.remove()
            reconstructed = model.base.head(emb).squeeze(-1)
            handle = model.base.head.register_forward_pre_hook(hook)
            need(torch.allclose(logit, reconstructed, atol=1e-06, rtol=1e-05), 'Embedding/logit parity failure')
            ls.append(logit.cpu().numpy())
            es.append(emb.cpu().numpy())
    finally:
        handle.remove()
    l = np.concatenate(ls)
    e = np.concatenate(es)
    need(len(l) == len(q) and e.shape[0] == len(q) and np.isfinite(l).all() and np.isfinite(e).all(), 'Invalid output')
    return (l, e)

def canonical_frame(frame, pca, v, cols):
    x = np.ascontiguousarray(frame[v.EMBED].to_numpy(dtype=np.float32))
    pca.components_ = np.ascontiguousarray(pca.components_)
    pca.mean_ = np.ascontiguousarray(pca.mean_)
    with threadpool_limits(limits=1, user_api='blas'):
        pcs = pca.transform(x)
    need(np.isfinite(pcs).all(), 'Nonfinite PCA transform')
    out = frame[v.BASE + ['teacher_logit']].copy()
    for i in range(pcs.shape[1]):
        out[v.PC[i]] = pcs[:, i].astype(np.float32)
    return np.ascontiguousarray(out[cols].to_numpy(dtype=np.float32))
def context_statistics(q, ctx, activity_codes):
    """Fixed summaries of exactly the tensors visible to the learned context branch.
    Activity IDs are categorical equality tests, never ordinal magnitudes.
    Masked slots contribute zero. Fit-only vocabulary/histogram selection.
    """
    codes, nums, mask, bins, bmask = ctx
    need(len(q) == len(codes) and (not q.duplicated(KEYS).any()), 'Context key mismatch')
    need(codes.shape[1:] == (4, 32, 5) and nums.shape[1:] == (4, 32, 3) and (bins.shape[1:] == (4, 8, 4)), 'Tensor contract drift')
    cols = {}
    for j, view in enumerate(('subsystem', 'source', 'destination', 'material')):
        prefix = 'ocstat_' + view + '_'
        m = mask[:, j]
        n = m.sum(1)
        bm = bmask[:, j]
        x = nums[:, j]
        cols[prefix + 'recent_count'] = n
        cols[prefix + 'window_present'] = bm.any(1).astype(int)
        for k, field in enumerate(('age', 'same_order_repeat', 'cross_view_membership')):
            vals = x[:, :, k]
            cols[prefix + field + '_mean'] = np.where(m, vals, 0).sum(1) / np.maximum(n, 1)
            cols[prefix + field + '_max'] = np.where(m, vals, 0).max(1)
            cols[prefix + field + '_min'] = np.where(n > 0, np.where(m, vals, np.inf).min(1), 0)
        for k, field in enumerate(('activity', 'subsystem', 'source', 'destination', 'material')):
            ids = codes[:, j, :, k]
            ordered = np.sort(np.where(m, ids, 0), axis=1)
            distinct = ((ordered[:, 1:] != ordered[:, :-1]) & (ordered[:, 1:] > 0)).sum(1) + (ordered[:, 0] > 0)
            cols[prefix + field + '_distinct_encoded'] = distinct
            cols[prefix + field + '_unknown_count'] = ((ids == 1) & m).sum(1)
        for k, code in enumerate(activity_codes):
            cols[prefix + f'fit_activity_{k:02d}_count'] = ((codes[:, j, :, 0] == code) & m).sum(1)
        for k, field in enumerate(('events', 'starts', 'finishes', 'other')):
            for i in range(8):
                cols[prefix + f'bin{i}_{field}'] = np.where(bm[:, i], bins[:, j, i, k], 0)
    arr = pd.DataFrame(cols, dtype=np.float32)
    need(np.isfinite(arr.to_numpy()).all(), 'Invalid summary values')
    return (pd.concat([q[KEYS].reset_index(drop=True), arr], axis=1), list(cols))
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
