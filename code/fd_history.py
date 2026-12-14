"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd

SOURCE = ['case_seg', 'case:concept:name', 'event_id', 'time:timestamp', 'category', 'eventkey', 'concept:name', 'event:start', 'event:end', 'sachnummer']

VIEWS = ['subsystem', 'source_location', 'destination_location', 'material_type']

ROLECOLS = SOURCE[6:]

def require(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def norm(s):
    x = s.astype('string').str.strip()
    return x.mask(x.str.lower().isin(['', 'nan', 'none', 'null', '<na>', 'nat']))

def ns(s):
    return pd.to_datetime(s, utc=True, errors='raise').astype('datetime64[ns, UTC]').astype('int64').to_numpy()

class Histories:

    def __init__(self, source):
        require(list(source.columns) == SOURCE, 'Source projection mismatch')
        e = source.copy()
        for c in SOURCE:
            if c != 'time:timestamp':
                e[c] = norm(e[c])
        require(not e[SOURCE[:4]].isna().any().any(), 'Missing key/time')
        require(not e.duplicated(['case:concept:name', 'event_id']).any(), 'Duplicate raw order-event identity')
        require(e.groupby('case_seg')['case:concept:name'].nunique().max() == 1, 'Ambiguous raw order per segment')
        e['time:timestamp'] = pd.to_datetime(e['time:timestamp'], utc=True, errors='raise')
        e = e.sort_values(['time:timestamp', 'event_id'], kind='stable').reset_index(drop=True)
        self.t = ns(e['time:timestamp'])
        self.seg = e.case_seg.astype(str).to_numpy()
        self.order = e['case:concept:name'].astype(str).to_numpy()
        self.ordercode = pd.factorize(self.order)[0]
        self.fields = np.column_stack([pd.factorize(e[c], sort=False)[0] for c in ROLECOLS])
        self.act = pd.factorize(pd.MultiIndex.from_arrays([e.category.fillna(''), e.eventkey.fillna('')]))[0]
        self.own = {str(k): np.asarray(v, dtype=np.int64) for k, v in e.groupby('case_seg', sort=False).indices.items()}
        self.lookup = []
        for j in range(len(VIEWS)):
            ix = pd.Series(self.fields[:, j])
            self.lookup.append({int(k): np.asarray(v, dtype=np.int64) for k, v in ix.groupby(ix, sort=False).indices.items() if k >= 0})

    def history(self, seg, tau, lag):
        """Returns anchor-role masks and event row IDs for four streams.
        Strictly before tau-lag. Equal-time events remain a set; never infer
        ordering within ties. Drop the whole boundary timestamp group if needed.
        Excludes every segment of the target raw order from context.
        """
        own = self.own.get(str(seg))
        require(own is not None, 'Query segment absent')
        cut = int(tau) - lag * MIN
        lo = cut - WINDOW * MIN
        end = np.searchsorted(self.t[own], cut, 'left')
        empty = np.empty(0, dtype=np.int64)
        if end == 0:
            return ([empty] * 4, np.zeros(4, dtype=bool), np.zeros(4, dtype=int), np.zeros(4, dtype=bool), False)
        recent = own[end - 1]
        start = np.searchsorted(self.t[own], self.t[recent], 'left')
        anchors = own[start:end]
        values = self.fields[recent]
        valid = (self.fields[anchors] == values).all(axis=0) & (values >= 0)
        ownorder = self.ordercode[recent]
        out = []
        counts = []
        ties = []
        for j, val in enumerate(values):
            if not valid[j]:
                out.append(empty)
                counts.append(0)
                ties.append(False)
                continue
            rows = self.lookup[j][int(val)]
            ts = self.t[rows]
            a = np.searchsorted(ts, lo, 'left')
            b = np.searchsorted(ts, cut, 'left')
            r = rows[a:b]
            r = r[self.ordercode[r] != ownorder]
            counts.append(len(r))
            dropped = False
            if len(r) > CAP:
                start = len(r) - CAP
                if self.t[r[start - 1]] == self.t[r[start]]:
                    start = np.searchsorted(self.t[r], self.t[r[start]], 'right')
                    dropped = True
                r = r[start:]
            require(len(r) <= CAP and (self.t[r] < cut).all() and (self.ordercode[r] != ownorder).all(), 'Context leakage or capacity failure')
            out.append(r)
            ties.append(dropped)
        return (out, valid, np.asarray(counts), np.asarray(ties), True)

    def token_signature(self, rows, tau):
        return [(int(tau - self.t[r]), str(self.order[r]), int(self.act[r]), tuple(self.fields[r])) for r in rows]

WINDOW=120
CAP=32
MIN=60_000_000_000
