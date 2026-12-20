"""Economic assumptions apply only in this simulation."""
import numpy as np
def choose(d,policy,budget=5,fee=5,fric=20,recover=.8,th=.5):
    p=d.p.to_numpy()
    a=d.amount.to_numpy()
    benefit=p*a*recover-fee-(1-p)*fric
    score={'none':p,'amount':a,'probability':p,'benefit':benefit,'threshold':p,'default':p,'fill_benefit':benefit}[policy]
    eligible={'none':p<0,'benefit':benefit>0,'threshold':p>=th,'default':p>=.5}.get(policy,np.ones(len(p),bool))
    keep=np.zeros(len(d),bool)
    for j in d.groupby('day').indices.values():
        ix=j[eligible[j]]
        rank=ix[np.argsort(-score[ix],kind='stable')]
        keep[rank[:int(len(j)*budget/1000)]]=True
    return keep
def evaluate(d,pick,fee=5,fric=20,recover=.8,original=False):
    y=d.y.to_numpy().astype(bool)
    a=d.amount.to_numpy()
    k=int(pick.sum())
    tp=int(sum(pick&y))
    fp=k-tp
    dollars=a[pick&y].sum()
    exposure=a[y].sum()
    cost=exposure-dollars+fee*fp if original else exposure-recover*dollars+fee*k+fric*fp
    return dict(alerts=k,tp=tp,fp=fp,precision=round(tp/k,6) if k else None,recall=round(float(tp/y.sum()),6),
        dollars=round(float(dollars),2),share=round(float(dollars/exposure),6),cost=round(float(cost),2))
def tune(d,s,fee=5,fric=20,recover=.8,original=False):
    """Maximize validation savings over all distinct uncapped cutoffs; ties favor fewer reviews."""
    y=d.y.to_numpy()
    a=d.amount.to_numpy()
    gain=y*a-fee*(1-y) if original else y*a*recover-fee-fric*(1-y)
    order=np.argsort(-s,kind='stable')
    stop=np.r_[s[order][1:]!=s[order][:-1],True]
    saved=np.cumsum(gain[order])[stop]
    return s[order][stop][saved.argmax()] if saved.max()>0 else np.inf
