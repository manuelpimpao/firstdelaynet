"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

KEYS = ['case_seg', 'k_idx', 'tau_ts']

EVENT_FEATURES = ['inter_event_time', 'roll_ie_mean', 'roll_ie_min', 'roll_ie_max', 'hour_of_day', *[f'weekday_{i}' for i in range(7)], 'case_length_prefix', 'case_mean_iet_prefix', 'concept:name_repeat_flag', 'prefix_length', 'schichtwechsel', 'time_since_start', 'unique_stations_so_far', 'service_rate_event_end_1h', 'in_flight_event_end_1h', 'starts_5m_event_end', 'starts_15m_event_end']

QUERY_FEATURES = ['query_seconds_since_last_event', 'query_seconds_since_observed_transport_t0', 'is_query_token']

PAD, UNK, QUERY = (0, 1, 2)

SPECIAL = ['<PAD>', '<UNK>', '<QUERY>']

def require(ok, msg):
    if not bool(ok):
        raise AssertionError(msg)

def signlog(x):
    return np.sign(x) * np.log1p(np.abs(x))

class Queries(Dataset):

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

class Teacher(nn.Module):

    def __init__(self, vocab_size, d_model=192, nhead=4, layers=2, dropout=0.1, max_len=100):
        super().__init__()
        require(d_model % nhead == 0, 'd_model must be divisible by nhead')
        self.cat = nn.Embedding(vocab_size, 64, padding_idx=PAD)
        self.fuse = nn.Linear(64 + 26, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=dropout, activation='gelu', batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, cat, num, valid):
        b, t = cat.shape
        require(bool(valid[:, -1].all()), 'Query token must be valid in every sequence')
        pos = torch.arange(t, device=cat.device).unsqueeze(0)
        inp = torch.cat((self.cat(cat), num), dim=-1)
        x = self.fuse(inp) + self.pos(pos)
        h = self.encoder(x, src_key_padding_mask=~valid)
        emb = h[:, -1, :]
        return (self.head(emb).squeeze(-1), emb)
