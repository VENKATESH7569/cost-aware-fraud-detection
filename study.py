"""CIS 480. Recreate the synthetic population, train models and evaluate policies."""
import os
os.environ["OMP_NUM_THREADS"]="3"
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import time, platform, sys, resource
import numpy as np, pandas as pd, duckdb, sklearn, xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score as ap, brier_score_loss as bs
from scipy.special import logit
from policy import evaluate, choose, tune
out=Path("outputs")
out.mkdir(exist_ok=True)
start=time.perf_counter()
seed=480
rng=np.random.default_rng(seed)
N=600000
per=3000
C=2000
M=400
# Exactly 3,000 chronologically ordered purchases per day. Seconds never tie.
day=np.arange(N)//per+1
sec=(day-1)*86400+(np.arange(N)%per)*28+rng.integers(0,28,N)
hr=sec//3600%24
card=rng.integers(C,size=N)
typical=rng.lognormal(np.log(40),.6,C)
pref=rng.integers(M,size=(C,12))
fav=pref[card,rng.integers(12,size=N)]
merchant=np.where(rng.random(N)<.82,fav,rng.integers(M,size=N))
online=rng.random(N)<.32
amt=typical[card]*rng.lognormal(0,.86,N)
# Fraud origin is latent and is never a feature. Type 3 mimics normal activity.
fraud=rng.random(N)<.004
mode=rng.choice([1,2,3],N,p=[.55,.30,.15])*fraud
high=mode==1
small=mode==2
amt[high]=rng.lognormal(np.log(360),.82,high.sum())
amt[small]=rng.lognormal(np.log(9),.68,small.sum())
unusual=high|small
merchant[unusual]=rng.integers(M,size=unusual.sum())
online[unusual]=rng.random(unusual.sum())<.85
a=np.round(np.maximum(.01,amt),2)
raw=pd.DataFrame(dict(id=np.arange(1,N+1),day=day,sec=sec,hr=hr,card=card,merchant=merchant,
                      online=online.astype(int),amount=a,y=fraud.astype(int)))
con=duckdb.connect()
con.execute("SET threads=3")
con.execute("COPY raw TO 'outputs/raw.parquet' (FORMAT PARQUET)")
con.execute("CREATE VIEW tx AS SELECT * FROM 'outputs/raw.parquet'")
quality=con.sql("""SELECT count(*),count(distinct id),count(distinct sec),count(distinct card),
count(distinct merchant),count(*) filter(where y not in (0,1) or amount<=0 or day not between 1 and 200
or card not between 0 and 1999 or merchant not between 0 and 399) FROM tx""").fetchall()[0]
assert quality==(N,N,N,C,M,0) and not raw.isnull().any().any()
print('integrity',quality)
# Trailing windows exclude the current purchase. Use 40 as a preset cold-start amount.
query="""WITH prior AS (
 SELECT *, count(*) over w1 n1h, count(*) over w2 n24h, count(*) over w3 n7d,
 coalesce(avg(amount) over w4,40) mean30, coalesce(stddev_pop(amount) over w4,0) sd30,
 coalesce(sec-lag(sec) over (partition by card order by sec),2592000) gap,
 (row_number() over (partition by card,merchant order by sec)=1)::int new_merchant,
 count(*) over (partition by card order by sec rows between unbounded preceding and 1 preceding) history
 FROM tx WINDOW
 w1 AS (partition by card order by sec range between 3600 preceding and 1 preceding),
 w2 AS (partition by card order by sec range between 86400 preceding and 1 preceding),
 w3 AS (partition by card order by sec range between 604800 preceding and 1 preceding),
 w4 AS (partition by card order by sec range between 2592000 preceding and 1 preceding))
 SELECT *, amount/mean30 ratio FROM prior ORDER BY id"""
con.execute("COPY ("+query+") TO 'outputs/features.parquet' (FORMAT PARQUET)")
df=con.execute("SELECT * FROM 'outputs/features.parquet' ORDER BY id").df()
assert len(df)==N and (df.id==raw.id).all() and not df.isna().any().any()
# Independent spot check against slices of original histories.
g=raw.groupby('card').indices
for i in np.random.default_rng(seed).choice(N,500,replace=False):
    indices=g[card[i]]
    j=indices[indices<i]
    dt=sec[i]-sec[j]
    w=a[j[dt<=2592000]]
    truth=[sum(dt<=t) for t in [3600,86400,604800]]+[w.mean() if len(w) else 40,w.std() if len(w) else 0,
        dt[-1] if len(dt) else 2592000,int(merchant[i] not in merchant[j]),len(j),a[i]/(w.mean() if len(w) else 40)]
    assert np.allclose(df.loc[i,'n1h':'ratio'].to_numpy(float),truth)
print('profile',raw.amount.describe(), 'frauds by mode',np.bincount(mode),'ETL seconds',time.perf_counter()-start)
y=raw.y.values
fit=day<=130
cal=(day>130)&(day<=145)
val=(day>145)&(day<=160)
test=day>160
for k in (fit,cal,val,test):
    print(k.sum(),y[k].sum(),a[k&fraud].sum(),a[k].sum(),np.bincount(mode[k]))
features=['amount','hr','online','n1h','n24h','n7d','mean30','sd30','gap','new_merchant','history','ratio']
X=df[features].astype(float).copy()
for c in set(features)-{'online','hr','new_merchant'}: X[c]=np.log1p(X[c])
X=X.to_numpy()
sc=StandardScaler().fit(X[fit])
Z=sc.transform(X)
# Interpolate only between fraud cases in the scaled training space (5 neighbors).
pos=Z[fit&fraud]
nn=NearestNeighbors(n_neighbors=5).fit(pos).kneighbors(return_distance=False)
ix=rng.integers(len(pos),size=(fit&~fraud).sum()//10-len(pos))
other=nn[ix,rng.integers(5,size=len(ix))]
synth=pos[ix]+rng.random((len(ix),1))*(pos[other]-pos[ix])
def boost():
    return xgb.XGBClassifier(n_estimators=140,max_depth=4,learning_rate=.07,min_child_weight=5,
                subsample=.9,colsample_bytree=.9,tree_method='hist',n_jobs=3,random_state=seed)
models={'Amount':a}
models['Isolation']=-IsolationForest(n_estimators=100,max_samples=1024,n_jobs=3,random_state=seed).fit(X[fit]).score_samples(X)
for name in ['Logistic','Weighted','SMOTE','Forest','RawBoost','Boost']:
    F=X
    if name in ['Logistic','Weighted','SMOTE']:
        clf=LogisticRegression(max_iter=500,class_weight='balanced' if name=='Weighted' else None)
        F=Z
    elif name=='Forest':
        clf=RandomForestClassifier(n_estimators=100,min_samples_leaf=8,n_jobs=3,random_state=seed)
    else:
        clf=boost()
        if name=='RawBoost': F=X[:,:3]
    if name=='SMOTE':
        clf.fit(np.vstack([F[fit],synth]),np.r_[y[fit],np.ones(len(ix))])
    else:
        clf.fit(F[fit],y[fit])
    models[name]=clf.predict_proba(F)[:,1].astype(float)
    print(name, time.perf_counter()-start)
rawp=models['Boost']
def logits(p): return logit(np.clip(p,1e-8,1-1e-8)).reshape(-1,1)
reg=LogisticRegression(C=1e6).fit(logits(rawp[cal]),y[cal])
p=reg.predict_proba(logits(rawp))[:,1]
models['Calibrated']=p
print('slope,intercept',reg.coef_,reg.intercept_)
D=pd.DataFrame(dict(id=raw.id,day=day,y=y,amount=a,p=p))
V=D[val].reset_index(drop=True)
T=D[test].reset_index(drop=True)
T.to_csv(out/'test_scores.csv',index=False)
results=[]
for name,pr in models.items():
    th=tune(V,pr[val],original=True)
    pick=pr[test]>=th
    costs=evaluate(T,pick,original=True)
    results.append(dict(model=name,validation_ap=ap(y[val],pr[val]),ap=ap(y[test],pr[test]),
        brier=bs(y[test],pr[test]) if name not in ['Amount','Isolation'] else None,threshold=th,
        **costs))
frame=pd.DataFrame(results)
print(frame.to_string(index=False))
frame.to_csv(out/'models.csv',index=False)
# Two cost conventions, deliberately reported separately.
for original in [True,False]:
    for fee in [1,5,20]:
        th=tune(V,p[val],fee=fee,original=original)
        for t in [th,.5]:
            print('threshold',original,fee,t,evaluate(T,p[test]>=t,fee=fee,original=original))
th=tune(V,p[val])
rows=[]
for budget in [1,5,10,20]:
    for fee,fric,recover in [(5,20,.8),(1,20,.8),(20,20,.8),(5,0,.8),(5,10,.8),(5,50,.8),(5,20,.25),(5,20,.5),(5,20,1)]:
        for policy in ['amount','probability','benefit','threshold','default','fill_benefit','none']:
            pick=choose(T,policy,budget,fee,fric,recover,th)
            assert np.bincount(T.day[pick],minlength=201).max()<=budget*3
            rows.append(dict(budget=budget,fee=fee,fric=fric,recover=recover,policy=policy,
                  **evaluate(T,pick,fee,fric,recover)))
R=pd.DataFrame(rows)
R.to_csv(out/'scenarios.csv',index=False)
print(R.query('fee==5 and fric==20 and recover==0.8').to_string(index=False))
print(R.query("budget==5 and policy=='benefit'").to_string(index=False))
b=choose(T,'benefit')
q=choose(T,'probability')
print('overlap',sum(b&q))
for s in [b&~q,q&~b,b&q]:
    print('differing',s.sum(),T.y[s].sum(),T.amount[s&(T.y==1)].sum())
for date in [161,171,181,191]:
    s=(T.day>=date)&(T.day<date+10)
    print('block',date,ap(T.y[s],T.p[s]),evaluate(T[s],b[s]),evaluate(T[s],q[s])['cost'])
contrib=clf.get_booster().predict(xgb.DMatrix(X[test]),pred_contribs=True)
importance=pd.Series(np.abs(contrib[:,:-1]).mean(axis=0),index=features).sort_values(ascending=False)
importance.to_csv(out/'importance.csv')
print(importance)
# Day-level resampling, paired across policies. Positive is cheaper for benefit.
daily=pd.DataFrame({'day':T.day})
for name,s in [('benefit',b),('prob',q),('amount',choose(T,'amount'))]:
    daily[name]=T.y*T.amount*(1-.8*s)+5*s+20*s*(1-T.y)
daily=daily.groupby('day').sum()
daily.to_csv(out/'days.csv')
ids=np.random.default_rng(seed).integers(40,size=(10000,40))
for name in ['prob','amount']:
    delta=daily[name]-daily.benefit
    print(name,'sum',delta.sum(),'days cheaper',(delta>0).sum(),'interval',np.quantile(delta.values[ids].sum(1),[.025,.975]))
print('test by mode',np.bincount(mode[test][b]),np.bincount(mode[test][q]))
print('capacity distribution',np.unique(np.bincount(T.day[b])[161:],return_counts=True))
print('runtime',time.perf_counter()-start,'peak RSS KiB on Linux',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print('environment',platform.platform(),sys.version,np.__version__,pd.__version__,duckdb.__version__,sklearn.__version__,xgb.__version__)
# Supporting checks: equal daily queue sizes and impact of probability calibration.
equal=np.zeros(len(T),dtype=bool)
for indices in T.groupby('day').indices.values():
    slots=b[indices].sum()
    rank=indices[np.argsort(-T.p.values[indices],kind='stable')]
    equal[rank[:slots]]=True
print("daily size matched probability",evaluate(T,equal))
U=T.copy()
U['p']=rawp[test]
print("uncalibrated benefit",evaluate(U,choose(U,'benefit')))
for startp,endp in zip([0,.01,.05,.2,.5],[.01,.05,.2,.5,1.01]):
    v=T.loc[(T.p>=startp)&(T.p<endp)]
    print('calibration',startp,len(v),v.p.mean(),v.y.mean())
print("audit end",time.perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
