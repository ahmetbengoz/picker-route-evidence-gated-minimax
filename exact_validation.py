"""Exact tour benchmarks for small instances."""
import functools,itertools
import numpy as np

def held_karp(mat):
    n=len(mat)-1
    @functools.lru_cache(None)
    def dp(mask,last):
        if mask==(1<<last):return float(mat[0,last+1])
        prev=mask^(1<<last)
        return min(dp(prev,j)+float(mat[j+1,last+1]) for j in range(n) if prev&(1<<j))
    return min(dp((1<<n)-1,j)+float(mat[j+1,0]) for j in range(n))

def sample_strata(data,groups,n):
    result=[]
    for lo,hi in groups:
        g=data[data.n_stops.between(lo,hi)].sort_values('waveNumber')
        result.extend(g.sample(min(n,len(g)),random_state=2026).waveNumber.astype(int).tolist())
    return set(result)

def robust_enumeration(mats,ref,nominal):
    n=len(mats[0])-1;perms=np.asarray([p for p in itertools.permutations(range(1,n+1)) if p[0]<p[-1]],dtype=int)
    path=np.column_stack([np.zeros(len(perms),int),perms,np.zeros(len(perms),int)])
    allcost=mats[:,path[:,:-1],path[:,1:]].sum(axis=2)
    obj=(allcost/ref[:,None]).max(axis=0)
    optimum=float(obj.min());eligible=np.flatnonzero(obj<=optimum+1e-12)
    nc=nominal[path[:,:-1],path[:,1:]].sum(axis=1)
    best=eligible[np.argmin(nc[eligible])]
    return optimum,float(nc[best]),int(len(perms))
