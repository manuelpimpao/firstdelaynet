"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import time

BATCH=64
SEED=42
REL = ((0, 0),) + tuple(((j, 0) for j in range(1, 6))) + tuple(((j, j) for j in range(1, 6)))

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def normalize(x):
    return x / np.maximum(x.sum(1, keepdims=True), 1.0)

def split(x):
    return np.concatenate([np.maximum(x, 0), np.maximum(-x, 0)], axis=-1)

class PackedGraphs:
    """Construct the V4.574 graph once per query, cache only compact local arrays.
    No learned order IDs, no plans, labels or future event attributes in graph.
    Event context uses same five fit-only categorical fields via activity and
    typed object incidence. Own prefix supplies original 23 observed channels.
    Query supplies two original observed elapsed channels; all histories causal.
    """

    def __init__(self, pre, r, t, raw, q, ev, en, qn, vocab):
        self.builder = pre.GraphBuilder(r, raw)
        h = self.builder.h
        e = t.ordered_raw(r, raw[r.SOURCE])
        need(np.array_equal(t.ns(e['time:timestamp']), h.t) and np.array_equal(e.case_seg.astype(str), h.seg), 'Raw alignment')
        self.codes = t.encode(e, vocab)
        self.dims = [len(vocab[0]) + 2 + 4 + 46 + 4, 5] + [len(x) + 2 + 4 for x in vocab[1:]]
        keys = pd.MultiIndex.from_arrays([e.case_seg.astype(str), h.t])
        ek = pd.MultiIndex.from_arrays([ev.case_seg.astype(str), t.ns(ev['time:timestamp'])])
        need(keys.is_unique and ek.is_unique, 'Nonunique event key')
        loc = ek.get_indexer(keys)
        self.en = np.zeros((len(e), 23), np.float32)
        self.has = loc >= 0
        self.en[self.has] = en[loc[self.has]]
        self.qn = np.asarray(qn, np.float32)
        self.records = []
        self.tau = t.ns(q.tau_ts)
        self.count = np.asarray(q.observed_event_count, int)
        last = t.ns(ev['time:timestamp'])[q.last_event_global_index.to_numpy(int)]
        need(len(q) == len(qn) and len(en) == len(ev), 'Input alignment')
        start = time.monotonic()
        for i, (seg, tau, count, lt) in enumerate(zip(q.case_seg, self.tau, self.count, last)):
            g = self.builder.one(str(seg), tau, 1, int(count), int(lt))
            rows = g['rows']
            n = len(rows)
            own = np.isin(rows, g['target'])
            need(self.has[rows[own]].all(), 'Missing own event channels')
            objects = np.asarray(g['objects'], np.int64).reshape(-1, 2)
            oc = np.zeros(len(objects), np.int32)
            ids = [np.flatnonzero(objects[:, 0] == j) for j in range(5)]
            olocal = np.empty(len(objects), np.int32)
            for j, ix in enumerate(ids):
                olocal[ix] = np.arange(len(ix))
            inc = np.asarray(g['incidence'], np.int32).reshape(-1, 3)
            for a, b, j in inc:
                if a == n or j == 0:
                    continue
                code = self.codes[rows[a], j]
                need(oc[b] in (0, code), 'Object category mapping conflict')
                oc[b] = code
            need((oc[objects[:, 0] > 0] > 0).all(), 'Unobserved category object')
            age = np.log1p((tau - h.t[rows]) / 1000000000.0).astype(np.float32)
            need(np.isfinite(age).all() and (age >= 0).all(), 'Future event')
            obs = inc[inc[:, 0] < n]
            oi = obs[:, 1]
            ei = obs[:, 0]
            num = len(objects)
            degree = np.bincount(oi, minlength=num)
            need((degree > 0).all(), 'Query-only object')
            recent = np.full(num, np.inf, np.float32)
            np.minimum.at(recent, oi, age[ei])
            mean = np.bincount(oi, weights=age[ei], minlength=num) / degree
            own_degree = np.bincount(oi, weights=own[ei], minlength=num)
            objnum = np.column_stack([np.log1p(degree), recent, mean, np.log1p(own_degree)]).astype(np.float32)
            dfg = np.asarray(g['df'] + g['query_edges'] + [(k, k) for k in range(n + 1)], np.int32).reshape(-1, 2).T
            edge = [dfg]
            for j in range(5):
                x = inc[inc[:, 2] == j]
                edge.append(np.stack([olocal[x[:, 1]], x[:, 0]]))
            for j in range(5):
                z = np.arange(len(ids[j]), dtype=np.int32)
                edge.append(np.stack([z, z]))
            need(n + 1 < 32768 and len(objects) < 32768, 'Local index overflow')
            self.records.append((rows.astype(np.int32), own, age, tuple((oc[ix].astype(np.int32) for ix in ids)), tuple((objnum[ix] for ix in ids)), tuple((x.astype(np.int16) for x in edge))))
            if (i + 1) % 5000 == 0:
                print(f'  graph cache {i + 1}/{len(q)} ({time.monotonic() - start:.0f}s)', flush=True)
        self.y = q.y_next_delay.to_numpy(np.float32) if 'y_next_delay' in q else None
        self.w = q.selected_weight.to_numpy(np.float32) if 'selected_weight' in q else None
        need(len(self.records) == len(q), 'Cache count mismatch')
        del self.builder

    def batch(self, indices, device):
        xs = [[] for _ in self.dims]
        edges = [[] for _ in REL]
        offset = np.zeros(6, np.int64)
        reads = []
        for i in indices:
            rows, own, age, oc, on, ee = self.records[i]
            n = len(rows)
            ad = self.dims[0] - 54
            x = np.zeros((n + 1, self.dims[0]), np.float32)
            x[np.arange(n), self.codes[rows, 0]] = 1.0
            x[n, 0] = 1.0
            x[:n, ad] = age
            x[:n, ad + 1] = own
            x[n, ad + 2] = 1.0
            x[:n, ad + 3] = ~own
            x[:n, ad + 4:ad + 50] = split(self.en[rows]) * own[:, None]
            x[n, ad + 50:ad + 54] = split(self.qn[i:i + 1])[0]
            local = [normalize(x)]
            for j in range(5):
                o = np.zeros((len(oc[j]), self.dims[j + 1]), np.float32)
                o[:, -4:] = on[j]
                if len(o):
                    o[np.arange(len(o)), oc[j]] = 1.0
                local.append(normalize(o))
            reads.append(int(offset[0] + n))
            for j, x0 in enumerate(local):
                xs[j].append(x0)
            for j, (s, d) in enumerate(REL):
                edges[j].append(ee[j].astype(np.int64) + np.array([[offset[s]], [offset[d]]]))
            offset += np.array([len(z) for z in local])
        x = [torch.as_tensor(np.concatenate(a, axis=0), device=device) for a in xs]
        ee = [torch.as_tensor(np.concatenate(a, axis=1), device=device) for a in edges]
        return (x, ee, torch.as_tensor(reads, dtype=torch.long, device=device))

class RelationConv(nn.Module):
    """GraphConv equation: W_neigh SUM(x_j) + b + W_root x_i.
    Separate parameters per relation, sum relation outputs, as to_hetero(sum).
    """

    def __init__(self, src, dst, width):
        super().__init__()
        self.neighbor = nn.Linear(src, width, bias=True)
        self.root = nn.Linear(dst, width, bias=False)

    def forward(self, x, y, edge):
        agg = x.new_zeros((len(y), x.shape[1]))
        agg.index_add_(0, edge[1], x[edge[0]])
        return self.neighbor(agg) + self.root(y)

class Layer(nn.Module):

    def __init__(self, dims, width):
        super().__init__()
        self.ops = nn.ModuleList([RelationConv(dims[s], dims[d], width) for s, d in REL])
        self.act = nn.ModuleList([nn.PReLU() for _ in dims])

    def forward(self, x, edges):
        out = [None] * len(x)
        for op, (s, d), e in zip(self.ops, REL, edges):
            z = op(x[s], x[d], e)
            out[d] = z if out[d] is None else out[d] + z
        return [a(z) for a, z in zip(self.act, out)]

class HOEG(nn.Module):

    def __init__(self, dims, width):
        super().__init__()
        self.first = Layer(dims, width)
        self.second = Layer([width] * 6, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x, edge, read):
        z = self.second(self.first(x, edge), edge)[0][read]
        return self.head(z).squeeze(-1)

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
