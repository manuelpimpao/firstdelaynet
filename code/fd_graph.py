"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def relation_matrices(numbers, mask):
    b = mask.shape[0]
    valid = mask.reshape(b, -1)
    ids = numbers[..., 3:].reshape(b, -1, 2).long()
    pair = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(valid.shape[1], dtype=torch.bool, device=mask.device)[None]
    same_event = (ids[:, :, 0, None] == ids[:, None, :, 0]) & pair & ~eye
    same_order = (ids[:, :, 1, None] == ids[:, None, :, 1]) & pair & ~eye & ~same_event

    def normalize(a):
        z = a.to(numbers.dtype)
        return z / z.sum(-1, keepdim=True).clamp_min(1.0)
    return (normalize(same_event), normalize(same_order))

class GraphTeacher(nn.Module):

    def __init__(self, base, sizes):
        super().__init__()
        self.base = base
        d = 64
        self.cats = nn.ModuleList((nn.Embedding(s, 12, padding_idx=0) for s in sizes))
        self.event_proj = nn.Linear(63, d)
        self.role = nn.Embedding(4, d)
        self.bin_proj = nn.Linear(4, d)
        self.bin_pos = nn.Embedding(8, d)
        self.role_updates = nn.ModuleList((nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d)) for _ in range(2)))
        self.event_updates = nn.ModuleList((nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.LayerNorm(d)) for _ in range(2)))
        self.query_proj = nn.Linear(base.head.in_features, d)
        self.fusion = nn.MultiheadAttention(d, 4, dropout=0.0, batch_first=True)
        self.project = nn.Linear(d, base.head.in_features, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, cat, num, valid, codes, numbers, mask, bins, bmask, mode):
        logit, emb = self.base(cat, num, valid)
        b, v, k, _ = codes.shape
        active = mask.any(-1) | bmask.any(-1)
        query_active = active.any(-1)
        if not bool(query_active.any()):
            return logit
        codes = torch.where(mask[..., None], codes, 0)
        vals = torch.where(mask[..., None], numbers[..., :3], 0.0)
        ev = self.event_proj(torch.cat([z(codes[..., i]) for i, z in enumerate(self.cats)] + [vals], -1)) * mask[..., None]
        bz = self.bin_proj(torch.where(bmask[..., None], bins, 0.0)) + self.bin_pos.weight[None, None, :, :]
        bh = (bz * bmask[..., None]).sum(2) / bmask.sum(2, keepdim=True).clamp_min(1)
        role = self.role.weight[None].expand(b, -1, -1) * active[..., None]
        ae, ao = relation_matrices(numbers, mask)
        for ru, eu in zip(self.role_updates, self.event_updates):
            mean = ev.sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
            role = ru(torch.cat([role, mean, bh], -1)) * active[..., None]
            flat = ev.reshape(b, v * k, -1)
            me = torch.bmm(ae, flat).reshape(b, v, k, -1)
            mo = torch.bmm(ao, flat).reshape(b, v, k, -1)
            ev = eu(torch.cat([ev, role[:, :, None, :].expand(-1, -1, k, -1), me, mo], -1)) * mask[..., None]
        roles = role + ev.sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
        query = self.query_proj(emb[query_active]).unsqueeze(1)
        fused, _ = self.fusion(query, roles[query_active], roles[query_active], key_padding_mask=~active[query_active], need_weights=False)
        updated = emb.clone()
        updated[query_active] += self.project(fused.squeeze(1)) * torch.sigmoid(self.gate)
        return self.base.head(updated).squeeze(-1)
def cached_graph_context(t, b, q, lag=1):
    c, n, m, bins, bm = b.build(q, lag)
    extra = np.zeros((*m.shape, 2), np.float32)
    for i, (seg, tau) in enumerate(zip(q.case_seg.astype(str), t.ns(q.tau_ts))):
        rows, *_ = b.h.history(seg, tau, lag)
        allrows = np.concatenate(rows)
        _, ei = np.unique(allrows, return_inverse=True)
        _, oi = np.unique(b.h.ordercode[allrows], return_inverse=True)
        k = 0
        for j, rr in enumerate(rows):
            z = len(rr)
            need(z == int(m[i, j].sum()), 'Graph token alignment drift')
            need(np.array_equal(c[i, j, :z], b.codes[rr]), 'Graph code mismatch')
            extra[i, j, :z, 0] = ei[k:k + z] + 1
            extra[i, j, :z, 1] = oi[k:k + z] + 1
            k += z
    need(np.array_equal(extra[..., 0] > 0, m) and np.array_equal(extra[..., 1] > 0, m), 'Graph padding mismatch')
    return (c, np.concatenate([n, extra], axis=-1), m, bins, bm)
