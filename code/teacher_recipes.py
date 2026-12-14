"""Prepared development-only teacher loaders and HOEG calibration.

Caller supplies authenticated, already-purged teacher roles, observed own-prefix
features, correctly aligned one-minute-lag context arrays, and the original
fit-only context vocabulary. This module cannot establish upstream as-of
provenance, rebuild raw extraction or guarantee exact historical refitting.
No file I/O or replacement of frozen weights. Never supply assessment rows.
"""
import hashlib
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import training_core as core
import training_recipes as recipes
from training_core import need


KEYS = ['case_seg', 'k_idx', 'tau_ts']

EVENT_FEATURES = ['inter_event_time', 'roll_ie_mean', 'roll_ie_min', 'roll_ie_max', 'hour_of_day', *[f'weekday_{i}' for i in range(7)], 'case_length_prefix', 'case_mean_iet_prefix', 'concept:name_repeat_flag', 'prefix_length', 'schichtwechsel', 'time_since_start', 'unique_stations_so_far', 'service_rate_event_end_1h', 'in_flight_event_end_1h', 'starts_5m_event_end', 'starts_15m_event_end']

QUERY_FEATURES = ['query_seconds_since_last_event', 'query_seconds_since_observed_transport_t0', 'is_query_token']

PAD, UNK, QUERY = (0, 1, 2)

SPECIAL = ['<PAD>', '<UNK>', '<QUERY>']

def require(ok, msg):
    if not bool(ok):
        raise AssertionError(msg)

def digest(values):
    return hashlib.sha256('\n'.join(sorted(map(str, values))).encode()).hexdigest()

def signlog(x):
    return np.sign(x) * np.log1p(np.abs(x))

def fit_transforms(events, index, inner, max_vocab):
    fitting = set(inner.loc[inner.teacher_inner_role.eq('teacher_weights_fit'), 'case_seg'])
    e_mask = events.case_seg.isin(fitting).to_numpy()
    q_mask = index.inner_role.eq('teacher_weights_fit').to_numpy()
    require(e_mask.any() and q_mask.any(), 'No teacher fitting cases')
    raw = events[EVENT_FEATURES].to_numpy(dtype=np.float32)
    transformed = signlog(raw)
    mu = transformed[e_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = transformed[e_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd < 1e-05, 1.0, sd)
    scaled = np.clip((transformed - mu) / sd, -12.0, 12.0).astype(np.float32)
    qvals = np.stack([index[n].to_numpy(dtype=np.float32) for n in QUERY_FEATURES[:2]], axis=1)
    qr = np.log1p(qvals)
    qmu = qr[q_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    qsd = qr[q_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    qsd = np.where(qsd < 1e-05, 1.0, qsd)
    query_scaled = np.clip((qr - qmu) / qsd, -12.0, 12.0).astype(np.float32)
    counts = Counter(events.loc[e_mask, 'concept:name'].astype(str))
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:max_vocab - len(SPECIAL)]
    vocab = {s: i for i, s in enumerate(SPECIAL)}
    for name, _ in items:
        if name not in vocab:
            vocab[name] = len(vocab)
    evcat = np.array([vocab.get(s, UNK) for s in events['concept:name'].astype(str)], dtype=np.int32)
    require(np.isfinite(scaled).all() and np.isfinite(query_scaled).all(), 'Nonfinite fitted numerical transformations')
    return (scaled, query_scaled, evcat, {'event_feature_names': EVENT_FEATURES, 'query_feature_names': QUERY_FEATURES, 'event_mean': mu.tolist(), 'event_std': sd.tolist(), 'query_log1p_mean': qmu.tolist(), 'query_log1p_std': qsd.tolist(), 'transform': 'event sign(x)*log1p(abs(x)) then standardize and clip ±12; query gaps log1p then standardize ±12', 'vocab': vocab, 'vocab_fitted_only_on': 'teacher_weights_fit', 'numeric_fitted_only_on': 'teacher_weights_fit', 'vocab_size': len(vocab), 'teacher_inner_case_digest': digest(fitting), 'num_teacher_inner_fit_cases': len(fitting)})

class OwnQueries(Dataset):

    def __init__(self, index, ev_numeric, q_numeric, ev_cat, max_len):
        self.keys = index[KEYS].reset_index(drop=True)
        self.end = index.last_event_global_index.to_numpy(dtype=np.int64)
        self.count = index.observed_event_count.to_numpy(dtype=np.int64)
        self.y = index.y_next_delay.to_numpy(dtype=np.float32)
        self.w = index.selected_weight.to_numpy(dtype=np.float32)
        self.evnum = ev_numeric
        self.qnum = q_numeric
        self.evcat = ev_cat
        self.max_len = max_len

    def __len__(self):
        return len(self.end)

    def __getitem__(self, idx):
        end = int(self.end[idx])
        k = min(int(self.count[idx]), self.max_len - 1)
        first = end - k + 1
        cats = np.full(self.max_len, PAD, dtype=np.int64)
        nums = np.zeros((self.max_len, 26), dtype=np.float32)
        valid = np.zeros(self.max_len, dtype=bool)
        cats[-k - 1:-1] = self.evcat[first:end + 1]
        nums[-k - 1:-1, :23] = self.evnum[first:end + 1]
        cats[-1] = QUERY
        nums[-1, 23:25] = self.qnum[idx]
        nums[-1, 25] = 1.0
        valid[-k - 1:] = True
        return (torch.from_numpy(cats), torch.from_numpy(nums), torch.from_numpy(valid), torch.tensor(self.y[idx]), torch.tensor(self.w[idx]))

class Queries(Dataset):

    def __init__(self, v, frame, evnum, qnum, evcat, context):
        self.base = v.Queries(frame, evnum, qnum, evcat, 100)
        self.context = context
        need(all((len(x) == len(self.base) for x in context)), 'Context/query alignment mismatch')

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return (*self.base[i], *(torch.from_numpy(a[i]) for a in self.context))

def loader(v, frame, evnum, qnum, evcat, ctx, shuffle):
    g = torch.Generator().manual_seed(42)
    return DataLoader(Queries(v, frame, evnum, qnum, evcat, ctx), batch_size=128, shuffle=shuffle, generator=g, num_workers=0, pin_memory=torch.cuda.is_available())

BUDGETS = (0.01, 0.02, 0.05, 0.1)

def prob(fr):
    return 1 / (1 + np.exp(-np.clip(fr.teacher_logit.to_numpy(float), -60, 60)))

def budget_policies(v, sel, p):
    st = v.case_alarm_state(sel, p)
    clean = int((~st[3]).sum())
    need(clean > 0, 'Missing clean cases')
    out = {}
    for b in BUDGETS:
        best = (0, 0, 2.0)
        choice = None
        for th in v.THRESHOLDS:
            a = v.alarm_metrics(st, th)
            if a['clean_case_false_alerts'] > b * clean + 1e-12:
                continue
            k = (a['D_horizons']['5']['tp'], -a['first_alert_cases'], float(th))
            if k > best:
                best = k
                choice = float(th)
        a = v.alarm_metrics(st, choice) if choice is not None else v.alarm_metrics((np.zeros_like(st[0]), *st[1:]), 1.0)
        need(a['clean_case_false_alerts'] <= b * clean + 1e-12, 'Budget violation')
        out[str(b)] = {'threshold': choice, 'P5_selection_clean_cases': clean, 'P5_selection_clean_alerts': a['clean_case_false_alerts'], 'P5_selection_D5': a['D_horizons']['5']}
    return out


ROLE_FIT='teacher_weights_fit'
ROLE_STOP='teacher_early_stop'


def prepare_teacher_loaders(events, queries, roles, contexts, *, student_first_query):
    """Fit original own-prefix transforms and build original full-clock loaders.

    roles: one row per teacher segment with case_seg, raw_order_id,
    teacher_inner_role. queries: teacher_fit part, inner_role, raw_order_id,
    original pointer/time/label/weight fields and two query gap features.
    contexts: dict keyed by role; each value is (query_keys, five arrays),
    in the exact original order. FIT context must be FIT-only; STOP context
    must be FIT+STOP with strict event-time < tau-1 minute. Caller must prove
    these properties and original cross-role raw-order purge independently.
    student_first_query is the actual earliest subsequent student query.
    No student labels needed. Returned metadata is private unless screened.
    """
    e=events.copy().reset_index(drop=True);q=queries.copy().reset_index(drop=True);r=roles.copy().reset_index(drop=True)
    req=KEYS+['part','inner_role','raw_order_id','t_next','last_event_global_index','observed_event_count','last_event_timestamp','y_next_delay','selected_weight','weight_full_clock','is_predeadline','weight_predeadline','next_static_plan']+QUERY_FEATURES[:2]
    er=['case_seg','time:timestamp','concept:name']+EVENT_FEATURES
    rr=['case_seg','raw_order_id','teacher_inner_role']
    for df,cols in [(e,er),(q,req),(r,rr)]:
        need(len(df)>0 and df.columns.is_unique and set(cols)<=set(df),'Missing prepared teacher fields')
        need(not df[[c for c in cols if c!='weight_predeadline']].isna().any().any(),'Missing teacher values')
    need(q.part.eq('teacher_fit').all() and set(q.inner_role)=={ROLE_FIT,ROLE_STOP},'Teacher development roles only')
    need(set(r.teacher_inner_role)=={ROLE_FIT,ROLE_STOP} and not r.case_seg.duplicated().any(),'Invalid teacher role assignment')
    for df in (q,r):
        for c in ('case_seg','raw_order_id'):
            need(df[c].map(lambda v:isinstance(v,str) and bool(v)).all(),'Require nonempty string identities')
    need(r.groupby('raw_order_id').teacher_inner_role.nunique().eq(1).all(),'Teacher raw order overlap')
    lookup=r.set_index('case_seg');# The historical FIT manifest includes complete case histories even when
    # a case has no eligible prediction query. Keep these events in the
    # fit-only transforms and context, but require every query to belong.
    need(set(e.case_seg)==set(r.case_seg) and set(q.case_seg)<=set(r.case_seg),'Teacher event/query/role mismatch')
    need(q.case_seg.map(lookup.teacher_inner_role).eq(q.inner_role).all() and q.case_seg.map(lookup.raw_order_id).eq(q.raw_order_id).all(),'Teacher role metadata disagreement')
    for c in ('tau_ts','t_next','last_event_timestamp','next_static_plan'):q[c]=pd.to_datetime(q[c],utc=True,errors='raise',format='mixed')
    e['time:timestamp']=pd.to_datetime(e['time:timestamp'],utc=True,errors='raise',format='mixed')
    boundary=pd.to_datetime(student_first_query,utc=True,errors='raise')
    need(pd.notna(boundary) and not q.duplicated(KEYS).any() and q.tau_ts.lt(q.t_next).all(),'Invalid teacher query clock')
    fm=q.inner_role.eq(ROLE_FIT).to_numpy();sm=~fm
    need(q.loc[fm,'t_next'].max()<q.loc[sm,'tau_ts'].min() and q.loc[sm,'t_next'].max()<boundary,'Teacher target-resolution chronology violation')
    need(q.y_next_delay.isin([0,1]).all() and q.is_predeadline.isin([True,False,0,1]).all() and np.array_equal(q.is_predeadline.astype(bool),q.tau_ts.lt(q.next_static_plan)),'Invalid teacher target/diagnostic flag')
    w=q.selected_weight.to_numpy(float);need(np.isfinite(w).all() and (w>0).all() and np.array_equal(w,q.weight_full_clock.to_numpy(float)),'Teacher must use full-clock interval weights')
    need(q.groupby(['case_seg','k_idx']).selected_weight.sum().between(1-1e-5,1+1e-5).all(),'Interval mass mismatch')
    group=q.groupby(['case_seg','k_idx']);need(group.y_next_delay.nunique().eq(1).all() and group.y_next_delay.first().groupby(level=0).sum().le(1).all(),'First-delay label inconsistency')
    pre=q.is_predeadline.astype(bool);pw=q.loc[pre,'weight_predeadline'].to_numpy(float);need(np.isfinite(pw).all() and (pw>0).all(),'Invalid diagnostic weights')
    for mask in (fm,sm):
        need(set(q.loc[mask,'y_next_delay'])=={0,1} and set(q.loc[mask&pre.to_numpy(),'y_next_delay'])=={0,1},'Both classes required in teacher role')
    need(not e.duplicated(['case_seg','time:timestamp']).any() and e.equals(e.sort_values(['case_seg','time:timestamp'],kind='stable').reset_index(drop=True)),'Original sorted event order required')
    need(np.isfinite(e[EVENT_FEATURES].to_numpy(float)).all() and np.isfinite(q[QUERY_FEATURES[:2]].to_numpy(float)).all() and q[QUERY_FEATURES[:2]].ge(0).all().all(),'Invalid own-prefix channels')
    cnt=e.groupby('case_seg').size();starts=e.reset_index().drop_duplicates('case_seg').set_index('case_seg')['index']
    n=q.observed_event_count.to_numpy(float);ends=q.last_event_global_index.to_numpy(float)
    available=q.case_seg.map(cnt).to_numpy(int)
    need(np.isfinite(n).all() and np.isfinite(ends).all() and (n==n.astype(int)).all() and (ends==ends.astype(int)).all() and (n>=1).all() and (n<=available).all(),'Invalid prefix count/pointer')
    n=n.astype(int);ends=ends.astype(int)
    need(np.array_equal(ends,q.case_seg.map(starts).to_numpy(int)+n-1),'Own prefix pointer mismatch')
    et=e['time:timestamp'].astype('datetime64[ns, UTC]').astype('int64').to_numpy();qt=q.tau_ts.astype('datetime64[ns, UTC]').astype('int64').to_numpy();last=q.last_event_timestamp.astype('datetime64[ns, UTC]').astype('int64').to_numpy();has=n<available
    need(np.array_equal(et[ends],last) and (et[ends]<=qt).all() and (et[ends[has]+1]>qt[has]).all(),'Own event-time cutoff failed')
    need(np.allclose((qt-et[ends])/1e9,q[QUERY_FEATURES[0]].to_numpy(float),rtol=0,atol=1e-6),'Elapsed query mismatch')
    en,qn,ec,prep=fit_transforms(e,q,r,4096)
    need(set(contexts)=={ROLE_FIT,ROLE_STOP},'Require two teacher context roles')
    out={}
    for role,mask in ((ROLE_FIT,fm),(ROLE_STOP,sm)):
        fr=q.loc[mask].reset_index(drop=True);keys,arrays=contexts[role]
        keys=keys[KEYS].copy().reset_index(drop=True);keys['tau_ts']=pd.to_datetime(keys.tau_ts,utc=True,errors='raise',format='mixed')
        need(keys.equals(fr[KEYS].reset_index(drop=True)),'Context/query order mismatch')
        need(len(arrays)==5 and all(isinstance(a,np.ndarray) and len(a)==len(fr) for a in arrays),'Invalid prepared context arrays')
        codes,numbers,valid,bins,bmask=arrays
        need(codes.ndim==4 and numbers.ndim==4 and valid.ndim==3 and bins.ndim==4 and bmask.ndim==3 and codes.shape[:3]==numbers.shape[:3]==valid.shape and bins.shape[:3]==bmask.shape and codes.shape[:2]==bins.shape[:2],'Context shape mismatch')
        need(np.issubdtype(codes.dtype,np.integer) and (codes>=0).all() and valid.dtype==bool and bmask.dtype==bool and np.isfinite(numbers).all() and np.isfinite(bins).all(),'Invalid context tensors')
        out[role]=(loader(SimpleNamespace(Queries=OwnQueries),fr,en,qn[mask],ec,arrays,role==ROLE_FIT),fr)
    return out,prep


def fit_prepared_context_teacher(model, loaders, *, mode, device):
    """Caller constructs original architecture and seeded initial weights.
    Uses original 12-epoch weighted-BCE checkpoint rule; no output files.
    """
    need(mode in ('case','subsystem','multiview','graph'),'Unsupported context teacher mode')
    need(set(loaders)=={ROLE_FIT,ROLE_STOP},'Missing teacher roles')
    fit,_=loaders[ROLE_FIT];stop,stop_frame=loaders[ROLE_STOP]
    return core.train_context_teacher(model,fit,stop,stop_frame,device,mode=mode,epochs=12)


def calibrate_prepared_hoeg(frame, teacher_roles):
    """Original HOEG fixed-comparator calibration on P4 and policies on P5.
    Caller supplies logits from the original task-adapted HOEG training recipe
    (selected historical width 128, lr .01), not assessment predictions.
    Return a new calibrator in memory; no refit/serialization parity claim.
    """
    parts=recipes.prepared_parts(frame,teacher_roles)
    cal=parts['calibration'].loc[parts['calibration'].is_predeadline.astype(bool)];sel=parts['selection']
    for df in (cal,sel):need('teacher_logit' in df and np.isfinite(df.teacher_logit.to_numpy(float)).all(),'Missing/nonfinite prepared HOEG logits')
    rc=prob(cal);rs=prob(sel)
    model=core.platt_train(rc,cal.y_next_delay.to_numpy(np.int8),cal.weight_predeadline.to_numpy(float));p=core.platt_predict(model,rs)
    primary,_=recipes.snapshot_threshold(recipes.V,sel,p);d5,_=recipes.threshold_on_freeze(sel,p,objective='D_ge5')
    v=SimpleNamespace(case_alarm_state=recipes.case_alarm_state,THRESHOLDS=recipes.THRESHOLDS,alarm_metrics=recipes.alarm_metrics)
    return {'calibrator':model,'primary_threshold':primary,'D5_threshold':float(d5),'prior_stage_budget_policies':budget_policies(v,sel,p),'scope':'P5 development selection only'}

