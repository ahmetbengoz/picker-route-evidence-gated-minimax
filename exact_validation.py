#!/usr/bin/env python3
"""Independent exact nominal DP and exhaustive robust checks, plus saved-tour audit."""
import functools,itertools,json,time
import numpy as np
import pandas as pd
from io_helpers import output_path,output_text
from analysis import ROOT,OUT,point_data,costs,matrices,ANCHORS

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

def main():
    start=time.perf_counter();d=pd.read_csv(output_path(OUT/'route_decisions.csv'));d=d[d.primary];p,sl,lookup,anchors=point_data()
    saved={o['waveNumber']:o for o in map(json.loads,output_text(OUT/'primary_tours.jsonl').splitlines())}
    if set(saved)!=set(d.waveNumber):raise AssertionError('Saved primary tours incomplete')
    frames={w:g for w,g in p.groupby('waveNumber',sort=False)}
    index=d.set_index('waveNumber');maxerr=0
    for w,o in saved.items():
        # Reconstruct independently from the original CSV and compare serialized tours.
        pts=np.asarray(list(dict.fromkeys(lookup[c][:2] for c in frames[w].locations)),float)
        if not np.array_equal(pts,np.asarray(o['horizontal_points'])):raise AssertionError('Source point mismatch')
        mats,labels=matrices(pts,anchors);nom,_=matrices(pts,anchors,(1.,));nom=nom[1]
        for name in ['nn','nominal_2opt','single_minimax','minimax']:
            if sorted(o[name])!=list(range(len(pts))):raise AssertionError('Invalid visiting sequence')
        ref=costs(o['nn'],mats);cand=costs(o['minimax'],mats)
        gain=float((1-cand/ref).min());maxerr=max(maxerr,abs(gain-index.loc[w,'minimax_min_gain']))
        if not np.allclose(cand,o['minimax_corner_costs'],atol=1e-9,rtol=0):raise AssertionError('Stored certificate mismatch')
        if gain<-1e-9:raise AssertionError('Dominance certificate violated')
    nominal_ids=sample_strata(d,[(2,3),(4,5),(6,7),(8,9),(10,10)],50)
    robust_ids=sample_strata(d,[(2,3),(4,5),(6,7),(8,8)],25)
    nominal_rows=[];robust_rows=[]
    for w in sorted(nominal_ids|robust_ids):
        o=saved[w];pts=np.asarray(o['horizontal_points']);mats,_=matrices(pts,anchors);nom,_=matrices(pts,anchors,(1.,));nom=nom[1];ref=costs(o['nn'],mats)
        if w in nominal_ids:
            exact=held_karp(nom);nn=float(costs(o['nn'],nom[None])[0]);opt=float(costs(o['nominal_2opt'],nom[None])[0])
            if opt<exact-1e-8:raise AssertionError('Heuristic beats exact nominal optimum')
            nominal_rows.append({'waveNumber':w,'n_stops':len(pts),'exact_nominal':exact,'nn_gap_pct':100*(nn/exact-1),'two_opt_gap_pct':100*(opt/exact-1)})
        if w in robust_ids:
            obj,nval,count=robust_enumeration(mats,ref,nom);single=float((costs(o['single_minimax'],mats)/ref).max());two=float((costs(o['minimax'],mats)/ref).max())
            if min(single,two)<obj-1e-9:raise AssertionError('Heuristic beats exhaustive robust optimum')
            robust_rows.append({'waveNumber':w,'n_stops':len(pts),'exact_worst_ratio':obj,'exact_worst_gain_pct':100*(1-obj),'exact_nominal_tiebreak':nval,
              'single_worst_ratio':single,'two_start_worst_ratio':two,'single_gap_pp':100*(single-obj),'two_start_gap_pp':100*(two-obj),'tours_enumerated':count})
    ndf=pd.DataFrame(nominal_rows);rdf=pd.DataFrame(robust_rows);ndf.to_csv(OUT/'exact_nominal.csv',index=False);rdf.to_csv(OUT/'exact_robust.csv',index=False)
    report={'nominal_n':len(ndf),'nominal_nn_mean_gap_pct':float(ndf.nn_gap_pct.mean()),'nominal_2opt_mean_gap_pct':float(ndf.two_opt_gap_pct.mean()),
       'nominal_2opt_exact_count':int((ndf.two_opt_gap_pct.abs()<1e-8).sum()),'nominal_2opt_max_gap_pct':float(ndf.two_opt_gap_pct.max()),
       'robust_n':len(rdf),'robust_max_stops':int(rdf.n_stops.max()),'single_exact_objective_count':int((rdf.single_gap_pp.abs()<1e-8).sum()),
       'two_start_exact_objective_count':int((rdf.two_start_gap_pp.abs()<1e-8).sum()),'single_mean_gap_pp':float(rdf.single_gap_pp.mean()),
       'two_start_mean_gap_pp':float(rdf.two_start_gap_pp.mean()),'two_start_max_gap_pp':float(rdf.two_start_gap_pp.max()),
       'exact_1pct_possible':int((rdf.exact_worst_gain_pct>=1-1e-8).sum()),'heuristic_1pct_found':int((100*(1-rdf.two_start_worst_ratio)>=1-1e-8).sum()),
       'serialized_tours_checked':len(saved),'max_recomputed_gain_error':maxerr,'elapsed_seconds':time.perf_counter()-start}
    (OUT/'exact_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
