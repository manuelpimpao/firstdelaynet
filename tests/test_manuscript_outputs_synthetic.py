"""Synthetic localization gate; no real records, model, or output artifact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import pandas as pd
import manuscript_outputs as m

def main():
    t=pd.DataFrame({'case_seg':['a','a','a','b','b'],'k_idx':[0,0,0,0,0],'tau_ts':pd.to_datetime(['2024-01-01 00:00','2024-01-01 00:05','2024-01-01 00:10','2024-01-01 00:00','2024-01-01 00:05'],utc=True),'next_static_delay':[0,1,1,0,0]})
    s=t[m.ev.KEYS].copy();r={'models':{}}
    for k in m.ev.NAMES:
        s['prob_'+k]=[.8,.9,.99,.1,.7];r['models'][k]={'policies':{'primary':{'threshold':.5}}}
    x=m.localization(t,s.iloc[::-1],r)
    assert len(x)==26 and x[m.ev.G]['DL']['rows']==2 and x[m.ev.G]['AC']['rows']==4 and x[m.ev.G]['DL']['tp']==1 and x[m.ev.G]['DL']['fp']==1 and x[m.ev.G]['AC']['fp']==2
    for bad in (pd.concat([s,s.iloc[:1]]),s.assign(prob_graph_full_soft=1.1)):
        try:m.localization(t,bad,r)
        except (ValueError,RuntimeError):pass
        else:raise AssertionError('Invalid score input accepted')
    print('Synthetic localization and negative controls passed.')
if __name__=='__main__':main()
