"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

CAP=32
BINS=8
MIN=60_000_000_000
WINDOW=120
FIELDS = ['activity', 'concept:name', 'event:start', 'event:end', 'sachnummer']

N_NUM = 3

N_BIN = 4

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def ns(s):
    return pd.to_datetime(s, utc=True, format='mixed', errors='raise').astype('datetime64[ns, UTC]').astype('int64').to_numpy()

def ordered_raw(m, raw):
    e = raw.copy()
    for c in m.SOURCE:
        if c != 'time:timestamp':
            e[c] = m.norm(e[c])
    e['time:timestamp'] = pd.to_datetime(e['time:timestamp'], utc=True, errors='raise')
    return e.sort_values(['time:timestamp', 'event_id'], kind='stable').reset_index(drop=True)

def fields(e):
    a = e.category.fillna('').astype(str) + '\x1f' + e.eventkey.fillna('').astype(str)
    return [a] + [e[c] for c in FIELDS[1:]]

def encode(e, vocab):
    return np.column_stack([s.map(v).fillna(1).to_numpy(dtype=np.int32) for s, v in zip(fields(e), vocab)])

class Context:

    def __init__(self, m, raw, vocab):
        self.h = m.Histories(raw[m.SOURCE])
        e = ordered_raw(m, raw[m.SOURCE])
        h = self.h
        need(np.array_equal(ns(e['time:timestamp']), h.t) and np.array_equal(e.case_seg.astype(str), h.seg), 'Context alignment mismatch')
        self.codes = encode(e, vocab)
        cat = e.category.fillna('').astype(str).to_numpy()
        key = e.eventkey.fillna('').astype(str).to_numpy()
        self.start = (cat == 'transport') & (key == 'subsystem_started')
        self.finish = (cat == 'transport') & (key == 'subsystem_finished')

    def one(self, seg, tau, lag):
        h = self.h
        cut = int(tau) - lag * MIN
        lo = cut - WINDOW * MIN
        selected, valid, counts, ties, has_anchor = h.history(seg, tau, lag)
        codes = np.zeros((4, CAP, 5), np.int32)
        nums = np.zeros((4, CAP, N_NUM), np.float32)
        masks = np.zeros((4, CAP), bool)
        bins = np.zeros((4, BINS, N_BIN), np.float32)
        bm = np.zeros((4, BINS), bool)
        if not has_anchor:
            return (codes, nums, masks, bins, bm)
        own = h.own[str(seg)]
        last = own[np.searchsorted(h.t[own], cut, 'left') - 1]
        order = h.ordercode[last]
        view_membership = {}
        for j, r in enumerate(selected):
            for k in np.unique(h.ordercode[r]):
                view_membership[int(k)] = view_membership.get(int(k), 0) | 1 << j
        for j, r in enumerate(selected):
            if not valid[j]:
                continue
            allr = h.lookup[j][int(h.fields[last, j])]
            ts = h.t[allr]
            a = np.searchsorted(ts, lo, 'left')
            b = np.searchsorted(ts, cut, 'left')
            rr = allr[a:b]
            rr = rr[h.ordercode[rr] != order]
            need(len(rr) == counts[j], 'V4.552 history count parity failure')
            if len(rr):
                need((h.t[rr] < cut).all() and (h.t[rr] >= lo).all(), 'Full-window cutoff violation')
                k = ((h.t[rr] - lo) // (15 * MIN)).astype(int)
                need((k >= 0).all() and (k < BINS).all(), 'Bin index outside window')
                n = np.bincount(k, minlength=BINS)
                s = np.bincount(k, weights=self.start[rr], minlength=BINS)
                f = np.bincount(k, weights=self.finish[rr], minlength=BINS)
                bins[j] = np.log1p(np.stack([n, s, f, n - s - f], axis=-1)).astype(np.float32) / 8.0
                bm[j] = True
            if len(r):
                n = len(r)
                codes[j, :n] = self.codes[r]
                masks[j, :n] = True
                _, inverse, count = np.unique(h.ordercode[r], return_inverse=True, return_counts=True)
                nums[j, :n, 0] = np.log1p((int(tau) - h.t[r]) / MIN) / np.log1p(WINDOW + 5)
                nums[j, :n, 1] = np.log1p(count[inverse] - 1) / np.log1p(CAP)
                nums[j, :n, 2] = [(bin(view_membership[int(k)]).count('1') - 1) / 3 for k in h.ordercode[r]]
        return (codes, nums, masks, bins, bm)

    def build(self, q, lag):
        n = len(q)
        out = (np.empty((n, 4, CAP, 5), np.int32), np.empty((n, 4, CAP, N_NUM), np.float32), np.empty((n, 4, CAP), bool), np.empty((n, 4, BINS, N_BIN), np.float32), np.empty((n, 4, BINS), bool))
        for i, (seg, tau) in enumerate(zip(q.case_seg.astype(str), ns(q.tau_ts))):
            for a, x in zip(out, self.one(seg, tau, lag)):
                a[i] = x
            if (i + 1) % 10000 == 0:
                print(f'  context lag={lag}: {i + 1}/{n}', flush=True)
        return out

class MultiTeacher(nn.Module):

    def __init__(self, base, sizes):
        super().__init__()
        self.base = base
        d = 64
        self.cats = nn.ModuleList((nn.Embedding(s, 12, padding_idx=0) for s in sizes))
        self.event_proj = nn.Linear(5 * 12 + N_NUM, d)
        self.bin_proj = nn.Linear(N_BIN, d)
        self.bin_pos = nn.Embedding(BINS, d)
        self.kind = nn.Embedding(2, d)
        self.view = nn.Embedding(4, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.query_proj = nn.Linear(base.head.in_features, d)
        self.fusion = nn.MultiheadAttention(d, 4, dropout=0.0, batch_first=True)
        self.project = nn.Linear(d, base.head.in_features, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, cat, num, valid, codes, numbers, mask, bins, bmask, mode):
        logit, emb = self.base(cat, num, valid)
        if mode == 'case':
            return logit
        if mode == 'subsystem':
            codes = codes[:, :1]
            numbers = numbers[:, :1].clone()
            numbers[..., 2] = 0.0
            mask = mask[:, :1]
            bins = bins[:, :1]
            bmask = bmask[:, :1]
        b, v, k, _ = codes.shape
        active = mask.any(-1) | bmask.any(-1)
        query_active = active.any(-1)
        if not bool(query_active.any()):
            return logit
        x = self.event_proj(torch.cat([z(codes[..., i]) for i, z in enumerate(self.cats)] + [numbers], dim=-1)) + self.kind.weight[0]
        z = self.bin_proj(bins) + self.bin_pos.weight[None, None, :, :] + self.kind.weight[1]
        x = torch.cat([x, z], dim=2) + self.view.weight[None, :v, None, :]
        vm = torch.cat([mask, bmask], dim=2)
        flat = x.reshape(b * v, k + BINS, -1)
        fm = vm.reshape(b * v, k + BINS)
        ok = active.flatten()
        y = self.encoder(flat[ok], src_key_padding_mask=~fm[ok])
        weights = fm[ok].unsqueeze(-1)
        pooled = (y * weights).sum(1) / weights.sum(1).clamp_min(1)
        views = x.new_zeros((b * v, 64))
        views[ok] = pooled
        views = views.reshape(b, v, 64)
        query = self.query_proj(emb[query_active]).unsqueeze(1)
        fused, _ = self.fusion(query, views[query_active], views[query_active], key_padding_mask=~active[query_active], need_weights=False)
        delta = self.project(fused.squeeze(1)) * torch.sigmoid(self.gate)
        updated = emb.clone()
        updated[query_active] = updated[query_active] + delta
        return self.base.head(updated).squeeze(-1)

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

def batch_forward(model, batch, mode, device):
    cat, num, valid, y, w, codes, numbers, mask, bins, bmask = (x.to(device, non_blocking=True) for x in batch)
    logits = model(cat, num, valid, codes.long(), numbers, mask, bins, bmask, mode)
    return (logits, y, w)
