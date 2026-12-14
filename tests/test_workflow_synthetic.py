import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import pandas as pd,numpy as np
import workflow as w
import fd_development_roles as r
import fd_history as h
import fd_preprocess as obs
import fd_teacher_preprocess as tp
import training_recipes as tr
T=pd.Timestamp('2023-01-01T00:00:00Z')
rows=[]
for i in range(2100):
    start=T+pd.Timedelta(hours=3*i)
    # Two independent event-time anchors, fractional seconds on first event.
    for j in range(1 if i%5==1 else 2):
        rows.append([f'case{i:05}',f'parent{i:05}',f'event{i:05}-{j}',start+pd.Timedelta(minutes=11*j,microseconds=123456 if j==0 else 0),'transport','subsystem_started' if j==0 else 'subsystem_finished','A' if j==0 else 'B','S','E','M',int(j==1 and i%3==0),int(j==1 and i%3==0),start+pd.Timedelta(minutes=(9 if i%3==0 else 15) if j else 0)])
raw=pd.DataFrame(rows,columns=h.SOURCE+['is_delayed','is_delayed_dyn','planned:timestamp'])
context=raw[h.SOURCE].copy()
_,sets,purge=w.approved_development_roles(context)
ids=set.union(*sets.values());target=raw.loc[raw.case_seg.isin(ids),obs.EVENT_COLS]
a=w.prepare_development(context,target)
print('DEV',a['summary'],flush=True)
base,vocab=w.fit_only_contract(a);print('TRANSFORM',len(base['vocab']),list(map(len,vocab)),flush=True)
assert set(a['teacher_events'].case_seg) > set(a['teacher_queries'].case_seg); assert base['num_teacher_inner_fit_cases'] > a['teacher_queries'].loc[a['teacher_queries'].inner_role.eq(w.FIT),'case_seg'].nunique()
q=a['student_queries'];q=q.loc[q.period.ne('PURGED')];parts=tr.prepared_parts(q,a['student_teacher_roles']);print('STUDENT PARTS',list(parts),flush=True)
loaders,base2,vocab2=w.graph_teacher_loaders(a);assert base2==base and vocab2==vocab
for role,(ld,frame) in loaders.items():
    batch=next(iter(ld));print('LOADER',role,len(frame),len(batch),flush=True)
anchors=a['teacher_queries'][w.KEYS+['t0']].iloc[:20].assign(station='separate_namespace')
raw2,e,q=w.prepare_assessment(context,anchors);assert len(q)==20 and len(e)>0
assert q[w.KEYS].equals(w.norm_keys(anchors)[w.KEYS]);assert q.station.eq('separate_namespace').all()
assert q.query_seconds_since_last_event.dtype==np.dtype('float32');assert a['teacher_queries'].query_seconds_since_last_event.dtype==np.dtype('float64')
assert not any(w.compare_table(q,q.copy(),w.KEYS).values())
nullable=anchors.copy();nullable.loc[nullable.index[0],'station']=None
_,_,nullable_q=w.prepare_assessment(context,nullable);assert pd.isna(nullable_q.station.iloc[0])
bad=q.copy();bad.loc[0,'starts_5m_event_end']+=1;assert w.compare_table(q,bad,w.KEYS)['starts_5m_event_end']==1
try: w.prepare_development(context,pd.concat([target,raw.loc[~raw.case_seg.isin(ids),obs.EVENT_COLS].iloc[:1]]))
except ValueError: pass
else: raise AssertionError('bad role scope passed')
try: w.prepare_assessment(context,pd.concat([anchors,anchors.iloc[:1]]))
except ValueError: pass
else: raise AssertionError('duplicate key passed')
print('ALL SYNTHETIC INTEGRATION CHECKS PASS',flush=True)
