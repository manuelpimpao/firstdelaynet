"""Training primitives for prepared development inputs (not an end-to-end retraining pipeline).

The caller must supply the original chronological, disjoint FIT, early-stop,
student FIT and calibration roles, as-of context, fitted preprocessing, and
out-of-sample teacher representations. Never pass historical assessment/TEST
rows to fitting, calibration or checkpoint selection. Teacher weights use
full-clock interval supervision; student fitting and calibration use predeadline
rows and interval weights. Nothing here loads datasets or selects alarm policies.
The frozen inference pipeline is separate; these functions do not reproduce the
historical source extraction, split/purge, or exact model refit by themselves.
"""
import random
import numpy as np
import torch
from torch import nn
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

def need(ok, msg):
    if not bool(ok): raise RuntimeError(msg)



def ensure(ok, message):
    if not bool(ok):
        raise AssertionError(message)

XGB_CONFIG = dict(n_estimators=400, max_depth=5, min_child_weight=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.9, reg_lambda=2.0, reg_alpha=0.0, objective='binary:logistic', tree_method='hist', eval_metric='logloss', random_state=42, n_jobs=4)

DISTILL_LAMBDA = 0.25

DISTILL_TEMPERATURE = 2.0

def probabilities(scores):
    p = np.asarray(scores, dtype=np.float64)
    ensure(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probability')
    p = np.clip(p, 1e-06, 1 - 1e-06)
    return np.log(p / (1 - p)).reshape(-1, 1)

def platt_train(raw, y, weights):
    ensure(set(np.unique(y)) == {0, 1}, 'Calibration label support incomplete')
    ensure(np.isfinite(weights).all() and np.all(weights > 0), 'Invalid Platt weights')
    lr = LogisticRegression(C=1000, solver='lbfgs', max_iter=1000, random_state=42)
    lr.fit(probabilities(raw), np.asarray(y, dtype=np.int8), sample_weight=weights)
    ensure(float(lr.coef_[0, 0]) > 0, 'Platt calibration slope reversal')
    return lr

def platt_predict(model, raw):
    out = model.predict_proba(probabilities(raw))[:, 1]
    ensure(np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all(), 'Nonfinite calibrated score')
    return out

def soft_training_labels(hard_labels, teacher_logits, *, alpha=DISTILL_LAMBDA, temp=DISTILL_TEMPERATURE):
    """Blend ONLY train targets. Teacher logits come from disjoint OOS Teacher.

    No retrospective label, completion time or final plan enters Student X.
    """
    ensure(alpha == DISTILL_LAMBDA and temp == DISTILL_TEMPERATURE, 'Distillation strength/temperature are locked; no tuning allowed')
    y = np.asarray(hard_labels, dtype=np.float64)
    logits = np.asarray(teacher_logits, dtype=np.float64)
    ensure(y.shape == logits.shape and y.ndim == 1 and (len(y) > 0), 'Teacher soft target and hard target shape mismatch')
    ensure(np.isfinite(y).all() and np.isfinite(logits).all(), 'Nonfinite Student supervision')
    ensure(np.isin(y, [0.0, 1.0]).all(), 'Nonbinary HARD first-delay labels')
    scaled = np.clip(logits / temp, -60.0, 60.0)
    t = 1.0 / (1.0 + np.exp(-scaled))
    out = (1 - alpha) * y + alpha * t
    ensure(np.isfinite(out).all() and np.all((out > 0) & (out < 1)), 'Invalid blended Teacher soft target')
    return out

def xgb_native_fit(x, target, weights, params=XGB_CONFIG):
    """Native XGBoost binary logistic supports soft labels in [0,1].

    With all-0/1 targets and these matched parameters, native fits reproduce
    sklearn XGBClassifier's probabilities; this is explicitly self-tested.
    """
    xx = np.asarray(x, dtype=np.float32)
    yy = np.asarray(target, dtype=np.float32)
    ww = np.asarray(weights, dtype=np.float64)
    ensure(xx.ndim == 2 and xx.shape[0] == len(yy) == len(ww) and (xx.shape[1] > 0), 'Malformed student model training arrays')
    ensure(np.isfinite(xx).all() and np.isfinite(yy).all() and np.isfinite(ww).all(), 'Nonfinite Student training data')
    ensure(np.all((yy >= 0) & (yy <= 1)) and np.all(ww > 0), 'Invalid binary/soft label or interval-unit train weights')
    ensure(params['objective'] == 'binary:logistic' and params['tree_method'] == 'hist', 'Distillation must preserve original binary XGB model family')
    cfg = {k: v for k, v in params.items() if k not in ('n_estimators', 'n_jobs', 'random_state')}
    cfg.update(nthread=params['n_jobs'], seed=params['random_state'])
    dm = xgb.DMatrix(xx, label=yy, weight=ww)
    model = xgb.train(cfg, dm, num_boost_round=params['n_estimators'])
    return model

def xgb_native_probability(model, x):
    xx = np.asarray(x, dtype=np.float32)
    probs = model.predict(xgb.DMatrix(xx))
    ensure(probs.shape == (len(xx),) and np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1)), 'Invalid XGBoost native prediction')
    return probs

def require(ok, message):
    if not bool(ok):
        raise AssertionError(message)

def fit_pca(train, v, npcs=48):
    require(1 <= npcs <= 48, 'Invalid PCA component request')
    require(set(v.EMBED).issubset(train.columns), 'Missing original 192 teacher embeddings')
    x = train[v.EMBED].to_numpy(np.float32)
    require(len(x) > npcs, 'Insufficient fold-only PCA fit rows')
    model = PCA(n_components=npcs, svd_solver='randomized', random_state=42)
    model.fit(x)
    require(np.isfinite(model.components_).all(), 'Teacher PCA did not converge')
    return model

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

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def batch_forward(model, batch, mode, device):
    cat, num, valid, y, w, codes, numbers, mask, bins, bmask = (x.to(device, non_blocking=True) for x in batch)
    logits = model(cat, num, valid, codes.long(), numbers, mask, bins, bmask, mode)
    return (logits, y, w)

def measures(logit, y, w, stop):
    loss = np.logaddexp(0.0, logit) - y * logit
    pr = 1 / (1 + np.exp(-np.clip(logit, -500, 500)))
    first = stop.tau_ts.eq(stop.groupby(['case_seg', 'k_idx'], observed=True).tau_ts.transform('min')).to_numpy() & (y == 1)
    pre = stop.is_predeadline.astype(bool).to_numpy()
    pw = stop.weight_predeadline.to_numpy(dtype=float)
    need(first.any() and (y == 0).any() and (np.unique(y[pre]).size == 2) and (pw[pre] > 0).all(), 'Missing metric support')
    return {'weighted_BCE': float(np.average(loss, weights=w)), 'weighted_AP': float(average_precision_score(y, pr, sample_weight=w)), 'weighted_Brier': float(np.average((pr - y) ** 2, weights=w)), 'pure_first_positive_BCE': float(loss[first].mean()), 'negative_only_weighted_BCE': float(np.average(loss[y == 0], weights=w[y == 0])), 'predeadline_weighted_AP': float(average_precision_score(y[pre], pr[pre], sample_weight=pw[pre])), 'predeadline_weighted_BCE': float(np.average(loss[pre], weights=pw[pre]))}

@torch.no_grad()
def evaluate(model, ld, mode, device, stop):
    model.eval()
    l = []
    ys = []
    ws = []
    for batch in ld:
        logit, y, w = batch_forward(model, batch, mode, device)
        l.append(logit.cpu().numpy())
        ys.append(y.cpu().numpy())
        ws.append(w.cpu().numpy())
    logit = np.concatenate(l).astype(float)
    y = np.concatenate(ys)
    w = np.concatenate(ws)
    need(np.array_equal(y, stop.y_next_delay.to_numpy()) and np.allclose(w, stop.selected_weight.to_numpy(), atol=1e-06), 'Evaluation alignment changed')
    ans = measures(logit, y, w, stop)
    need(all(np.isfinite(list(ans.values()))), 'Nonfinite metrics')
    return ans

def training(model, ld, mode, device, opt, epoch):
    model.train()
    mass = total = 0.0
    for i, batch in enumerate(ld):
        seed_all(42 + 100000 + epoch * 10000 + i)
        z, y, w = batch_forward(model, batch, mode, device)
        loss = (nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none') * w).sum() / w.sum().clamp_min(1e-08)
        need(torch.isfinite(loss).item(), 'Nonfinite objective')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ww = float(w.sum())
        total += float(loss.detach()) * ww
        mass += ww
    return total / mass

def batches(n, shuffle=False, epoch=0):
    ix = np.random.default_rng(SEED + epoch).permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, BATCH):
        yield ix[i:i + BATCH]

@torch.no_grad()
def infer(model, graphs, device):
    model.eval()
    out = []
    for ix in batches(len(graphs.records)):
        out.append(model(*graphs.batch(ix, device)).cpu().numpy())
    z = np.concatenate(out)
    need(np.isfinite(z).all(), 'Nonfinite logits')
    return z

def weighted_loss(z, y, w):
    return (nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none') * w).sum() / w.sum()

def quality(z, graphs):
    y = graphs.y
    w = graphs.w
    p = 1 / (1 + np.exp(-np.clip(z.astype(float), -60, 60)))
    return {'weighted_BCE': float(np.average(np.logaddexp(0, z.astype(float)) - y * z, weights=w)), 'weighted_AP': float(average_precision_score(y, p, sample_weight=w))}

BATCH = 64

EPOCHS = 30

PATIENCE = 4

SEED = 42

def train_context_teacher(model, fit_loader, stop_loader, stop, device, mode="graph", epochs=12):
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    best = float('inf')
    bad = 0
    state = None
    history = []
    for epoch in range(1, epochs + 1):
        loss = training(model, fit_loader, mode, device, opt, epoch)
        met = evaluate(model, stop_loader, mode, device, stop)
        history.append({'epoch': epoch, 'train_BCE': loss, 'stop': met})
        print(f"Graph epoch {epoch}: BCE={met['weighted_BCE']:.6f} AP={met['weighted_AP']:.6f}", flush=True)
        if met['weighted_BCE'] < best - 1e-05:
            best = met['weighted_BCE']
            bad = 0
            bestepoch = epoch
            state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    need(state is not None, 'No graph checkpoint')
    model.load_state_dict(state)
    return (state, {'selected_epoch': bestepoch, 'history': history, 'lag1': evaluate(model, stop_loader, mode, device, stop)})

def train_hoeg(model_factory, fit, stop, width, lr, device):
    seed_all(SEED)
    model = model_factory(fit.dims, width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    history = []
    stale = 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for ix in batches(len(fit.records), True, ep):
            y = torch.as_tensor(fit.y[ix], device=device)
            w = torch.as_tensor(fit.w[ix], device=device)
            opt.zero_grad(set_to_none=True)
            loss = weighted_loss(model(*fit.batch(ix, device)), y, w)
            need(torch.isfinite(loss).item(), 'Nonfinite loss')
            loss.backward()
            opt.step()
        met = quality(infer(model, stop, device), stop)
        history.append({'epoch': ep, **met})
        print(f"  width={width} lr={lr} epoch={ep} STOP BCE={met['weighted_BCE']:.6f}", flush=True)
        if best is None or met['weighted_BCE'] < best['weighted_BCE'] - 1e-08:
            best = {'epoch': ep, **met, 'state': {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    state = best.pop('state')
    return (state, {'width': width, 'lr': lr, 'selected': best, 'epochs': history, 'parameters': sum((x.numel() for x in model.parameters()))})
