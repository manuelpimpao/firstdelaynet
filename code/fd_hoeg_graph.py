"""Frozen inference routines for the FirstDelayNet retrospective assessment."""
from __future__ import annotations
import numpy as np
import pandas as pd
from collections import defaultdict, Counter

TYPES = ('transport_order', 'subsystem', 'source_location', 'destination_location', 'material_type')

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

class GraphBuilder:

    def __init__(self, r, source):
        self.r = r
        self.h = r.Histories(source)
        h = self.h
        self.keys = np.column_stack([h.ordercode, h.fields])
        order = pd.Series(h.ordercode)
        self.lookup = [{int(k): np.asarray(v, dtype=np.int64) for k, v in order.groupby(order, sort=False).indices.items()}, *h.lookup]

    def one(self, seg, tau, lag=1, expected_count=None, expected_last=None):
        h = self.h
        r = self.r
        tau = int(tau)
        cut = tau - lag * r.MIN
        own = h.own[str(seg)]
        end = int(np.searchsorted(h.t[own], tau, 'right'))
        need(end > 0, 'Missing observed target event')
        if expected_count is not None:
            need(end == expected_count, 'Own prefix count mismatch')
        if expected_last is not None:
            need(h.t[own[end - 1]] == expected_last, 'Own prefix last event mismatch')
        target = own[max(0, end - 99):end]
        if len(target) < end:
            need(h.t[own[end - 100]] < h.t[target[0]], 'Own prefix cap splits tie')
        views, valid, _, _, _ = h.history(seg, tau, lag)
        other = np.unique(np.concatenate(views))
        ownorder = h.ordercode[target[-1]]
        need((h.t[target] <= tau).all() and (h.t[other] < cut).all() and (h.ordercode[other] != ownorder).all(), 'Timestamp/order scope violation')
        rows = np.union1d(target, other)
        loc = {int(x): i for i, x in enumerate(rows)}
        n = len(rows)
        qid = n
        need(len(rows) == len(target) + len(other), 'Cross-order and target event overlap')
        keys = self.keys[rows]
        groups = defaultdict(list)
        for i, k in enumerate(keys):
            for typ, value in enumerate(k):
                if value >= 0:
                    groups[typ, int(value)].append(i)
        qkeys = [(0, int(ownorder))]
        ae = int(np.searchsorted(h.t[own], cut, 'left'))
        if ae:
            anchor = self.keys[own[ae - 1], 1:]
            qkeys.extend(((j + 1, int(anchor[j])) for j in range(4) if valid[j]))
        for k in qkeys:
            groups[k].append(qid)
        objects = sorted(groups)
        objids = {k: i for i, k in enumerate(objects)}
        incidence = []
        df = set()
        relcount = Counter()
        skipped = 0
        candidate = 0
        for k, members in groups.items():
            typ, value = k
            oi = objids[k]
            incidence.extend(((i, oi, typ) for i in members))
            rr = self.lookup[typ][value]
            tt = h.t[rr]
            for i in members:
                if i == qid:
                    continue
                ts = h.t[rows[i]]
                b = int(np.searchsorted(tt, ts, 'left'))
                if not b:
                    continue
                a = int(np.searchsorted(tt, tt[b - 1], 'left'))
                for prev in rr[a:b]:
                    candidate += 1
                    j = loc.get(int(prev))
                    if j is None:
                        skipped += 1
                        continue
                    need(h.t[rows[j]] < ts, 'Non-strict event edge')
                    df.add((j, i))
                    relcount[TYPES[typ]] += 1
        query_edges = [(loc[int(x)], qid) for x in target[h.t[target] == h.t[target[-1]]]]
        need(len(incidence) == len(set(incidence)), 'Duplicate incidence edge')
        need(all((0 <= i <= n and 0 <= j < len(objects) and (objects[j][0] == typ) for i, j, typ in incidence)), 'Invalid incidence')
        need(all((0 <= a < n and 0 <= b < n and (h.t[rows[a]] < h.t[rows[b]]) for a, b in df)), 'Invalid DFG')
        neighbors = defaultdict(list)
        for i, j, _ in incidence:
            oid = n + 1 + j
            neighbors[i].append(oid)
            neighbors[oid].append(i)
        for i, j in [*df, *query_edges]:
            neighbors[i].append(j)
            neighbors[j].append(i)
        seen = {qid}
        queue = [qid]
        for i in queue:
            for j in neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
        reachable = sum((loc[int(x)] in seen for x in other))
        return {'rows': rows, 'target': target, 'other': other, 'objects': objects, 'incidence': sorted(incidence), 'df': sorted(df), 'query_edges': query_edges, 'counts': {'own_events': len(target), 'other_events': len(other), 'event_nodes': n, 'object_nodes': len(objects), 'total_nodes_including_query': n + len(objects) + 1, 'incidence_edges': len(incidence), 'df_edges': len(df), 'df_edges_skipped_missing_predecessor_occurrences': skipped, 'df_candidate_predecessor_occurrences': candidate, 'query_edges': len(query_edges), 'reachable_other_events': reachable, 'view_token_occurrences': sum(map(len, views)), **{f'objects_{v}': sum((k[0] == j for k in objects)) for j, v in enumerate(TYPES)}, **{f'df_relation_occurrences_{v}': int(relcount[v]) for v in TYPES}}}
