"""Audit the stored scores and recompute dashboard totals without refitting."""
from pathlib import Path
import pandas as pd
import numpy as np
from policy import choose, evaluate
root=Path(__file__).resolve().parent/'outputs'
d=pd.read_csv(root/'test_scores.csv')
assert d.id.is_unique and len(d)==120000 and d.y.sum()==471
assert d.groupby('day').size().eq(3000).all()
assert d.p.between(0,1).all()
assert np.isclose(d.loc[d.y==1,'amount'].sum(),133134.37)
scenarios=pd.read_csv(root/'scenarios.csv')
assert len(scenarios)==252
for s in scenarios.itertuples():
    pick=choose(d,s.policy,s.budget,s.fee,s.fric,s.recover,0.20075441518530146)
    assert d.loc[pick].groupby('day').size().max()<=s.budget*3 or not pick.any()
    vals=evaluate(d,pick,s.fee,s.fric,s.recover)
    for k in ['tp','fp','alerts','cost','dollars']:
        assert abs(vals[k]-getattr(s,k))<.011,(s.policy,k,vals[k],getattr(s,k))
b=evaluate(d,choose(d,'benefit'))
assert (b['alerts'],b['tp'],b['fp'],b['cost'])==(521,160,361,58336.87)
assert evaluate(d,choose(d,'probability'))['cost']==66282.21
assert evaluate(d,d.p.values>=.0549219627708082,original=True)['cost']==26734.98
print('Verified all 252 scenarios and principal report totals.')
