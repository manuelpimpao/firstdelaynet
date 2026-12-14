"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import fd_teacher as bridge
from torch.nn.utils.rnn import pack_padded_sequence
from fd_inference import need

check=need
require=need
class SnapshotLSTM(nn.Module):
    """Prespecified T=1 three-layer LSTM; NOT event-history sequence learning."""

    def __init__(self, dim=19, hidden=128, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(dim, hidden, num_layers=3, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        check(x.ndim == 2 and x.shape[1] == 19, 'Invalid T=1 feature input')
        _, (h, _) = self.rnn(x[:, None, :])
        return self.head(h[-1]).squeeze(-1)

class SequenceLSTM(nn.Module):
    """True variable event prefixes; query-specific token is last valid step."""

    def __init__(self, vocab_size, hidden=128, embed_dim=32, dropout=0.2):
        super().__init__()
        self.cat = nn.Embedding(vocab_size, embed_dim, padding_idx=bridge.PAD)
        self.rnn = nn.LSTM(embed_dim + 26, hidden, num_layers=3, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, cat, num, valid):
        check(cat.ndim == 2 and num.shape[:2] == cat.shape and (num.shape[2] == 26) and (valid.shape == cat.shape), 'Invalid query LSTM inputs')
        check(bool(valid[:, -1].all()), 'Missing last-position τ query token')
        lengths = valid.sum(1).to(dtype=torch.long)
        t = cat.shape[1]
        offsets = (t - lengths).unsqueeze(1)
        source = (torch.arange(t, device=cat.device).unsqueeze(0) + offsets).clamp(max=t - 1)
        ids = cat.gather(1, source)
        nums = num.gather(1, source.unsqueeze(-1).expand(-1, -1, num.shape[-1]))
        positions = torch.arange(t, device=cat.device).unsqueeze(0)
        active = positions < lengths.unsqueeze(1)
        ids = ids.masked_fill(~active, bridge.PAD)
        nums = nums.masked_fill(~active.unsqueeze(-1), 0.0)
        terminal = ids.gather(1, (lengths - 1).view(-1, 1)).squeeze(1)
        check(bool((terminal == bridge.QUERY).all()), 'Terminal LSTM token is not τ query')
        x = torch.cat((self.cat(ids), nums), dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.rnn(packed)
        return self.head(hn[-1]).squeeze(-1)
def apply_frozen_transform(e, q, pre, teacher):
    need(pre['event_feature_names'] == teacher.EVENT_FEATURES, 'Event channel contract changed')
    need(pre['query_feature_names'] == teacher.QUERY_FEATURES, 'Query channel contract changed')
    z = teacher.signlog(e[teacher.EVENT_FEATURES].to_numpy(np.float32))
    mu = np.asarray(pre['event_mean'], dtype=np.float32)
    sd = np.asarray(pre['event_std'], dtype=np.float32)
    need(z.shape[1] == len(mu) == len(sd) == 23 and np.all(sd > 0), 'Bad event scaler contract')
    evnum = np.clip((z - mu) / sd, -12.0, 12.0).astype(np.float32)
    qraw = np.stack([q[n].to_numpy(np.float32) for n in teacher.QUERY_FEATURES[:2]], axis=1)
    need(np.isfinite(qraw).all() and (qraw >= 0).all(), 'Invalid query time inputs')
    qm = np.asarray(pre['query_log1p_mean'], dtype=np.float32)
    qs = np.asarray(pre['query_log1p_std'], dtype=np.float32)
    need(qm.shape == (2,) and qs.shape == (2,) and np.all(qs > 0), 'Bad query scaler')
    qnum = np.clip((np.log1p(qraw) - qm) / qs, -12.0, 12.0).astype(np.float32)
    vocabulary = pre['vocab']
    need(len(vocabulary) == pre['vocab_size'], 'Vocab size changed')
    need(all((vocabulary.get(s) == i for i, s in enumerate(teacher.SPECIAL))), 'Special token vocabulary differs from original teacher')
    evcat = np.array([vocabulary.get(s, teacher.UNK) for s in e['concept:name'].astype(str)], dtype=np.int32)
    need(np.isfinite(evnum).all() and np.isfinite(qnum).all() and (evcat.min() >= 0) and (evcat.max() < len(vocabulary)), 'Nonfinite/out-of-range transformed inputs')
    return (evnum, qnum, evcat)

def infer(teacher, model, arm, q, evnum, qnum, evcat, batch, device, max_len):
    clean = q.copy()
    clean['y_next_delay'] = 0.0
    clean['selected_weight'] = 1.0
    ds = teacher.Queries(clean, evnum, qnum, evcat, max_len)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
    logits = []
    embs = []
    with torch.inference_mode():
        for cat, num, valid, _dummy_y, _dummy_w in dl:
            if arm == 'binary_control':
                l, h = model(cat.to(device), num.to(device), valid.to(device))
            else:
                l, h = model.base(cat.to(device), num.to(device), valid.to(device))
            logits.append(l.detach().cpu().to(torch.float32).numpy())
            embs.append(h.detach().cpu().to(torch.float32).numpy())
    logit = np.concatenate(logits)
    embedding = np.concatenate(embs)
    need(len(logit) == len(q) and embedding.shape == (len(q), model.base.head.in_features if arm == 'multitask' else model.head.in_features), 'Teacher batch output dimension mismatch')
    need(np.isfinite(logit).all() and np.isfinite(embedding).all(), 'Nonfinite OOS teacher prediction')
    return (logit, embedding)
def make_frame_with_pcs(frame, pca, v):
    out = frame[v.BASE + ['teacher_logit']].copy()
    pcs = pca.transform(frame[v.EMBED].to_numpy(np.float32))
    require(np.isfinite(pcs).all(), 'Teacher PCA transform generated nonfinite values')
    for i in range(pcs.shape[1]):
        out[v.PC[i]] = pcs[:, i].astype(np.float32)
    return out
