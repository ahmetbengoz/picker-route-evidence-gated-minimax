#!/usr/bin/env python3
"""Deterministic exact benchmark of nominal NN and NN+2opt, only <=10 stops."""
from pathlib import Path
import functools, json
import numpy as np
import pandas as pd
from reproduce_robust_routes import load, near_neighbor, two_opt, edges, OUT
from robust_ensemble import AN


def held_karp(points, anchor):
    n=len(points)
    arr=np.array([anchor]+list(points),float)
    d=np.abs(arr[:,None,:2]-arr[None,:,:2]).sum(axis=2)
    @functools.lru_cache(maxsize=None)
    def dp(mask,last):
        if mask == (1<<last):return d[0,last+1]
        prv=mask^(1<<last)
        return min(dp(prv,j)+d[j+1,last+1] for j in range(n) if (prv>>j)&1)
    return min(dp((1<<n)-1,j)+d[j+1,0] for j in range(n))


def main():
    source=Path(__file__).parent/'source'/'Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company'
    picks=load('Picking_Wave.csv');picks.locations=picks.locations.str.strip()
    sl=load('Storage_Location.csv',',');v=dict(zip(sl.originalLocation,list(zip(sl.x.astype(float),sl.y.astype(float),sl.z.astype(float)))))
    sup=load('Support_Points_Navigation.csv')
    nav={r.labels:tuple(map(float,str(r.points_specified).strip('()').split(','))) for _,r in sup.iterrows()}
    anchor=nav['CC-17']
    dec=pd.read_csv(OUT/'wave_route_decisions.csv');valid=dec[(dec.strict_evidence)&(dec.n_unique_locations<=10)].copy()
    valid['bucket']=pd.cut(valid.n_unique_locations,bins=[1,3,5,7,9,10],labels=['2-3','4-5','6-7','8-9','10'])
    sample=pd.concat([g.sample(min(50,len(g)),random_state=2026) for _,g in valid.groupby('bucket',observed=True)])
    targets=set(sample.waveNumber.astype(int));rows=[]
    for id,frame in picks.groupby('waveNumber',sort=False):
        if id not in targets:continue
        seen=set();points=[]
        for loc in frame.locations:
            if v[loc] not in seen:seen.add(v[loc]);points.append(v[loc])
        nn=near_neighbor(points,anchor); opt=two_opt(nn,points,anchor)
        val=held_karp(points,anchor)
        a=edges(nn,points,anchor);b=edges(opt,points,anchor)
        if val>b+1e-8:raise AssertionError('Exact DP exceeds heuristic')
        rows.append({'waveNumber':id,'n_stops':len(points),'exact_optimum':val,
                     'nearest_neighbor':a,'two_opt':b,'nn_optimality_gap_pct':100*(a/val-1),
                     'two_opt_gap_pct':100*(b/val-1)})
    out=pd.DataFrame(rows);out.to_csv(OUT/'exact_small_wave_benchmark.csv',index=False)
    report={'sample_n':len(out),'max_n_stops':int(out.n_stops.max()),
            'nn_mean_gap_pct':float(out.nn_optimality_gap_pct.mean()),
            'two_opt_mean_gap_pct':float(out.two_opt_gap_pct.mean()),
            'two_opt_exact_match_count':int(np.sum(out.two_opt_gap_pct < 1e-8)),
            'two_opt_exact_match_pct':100*float(np.mean(out.two_opt_gap_pct < 1e-8)),
            'two_opt_max_gap_pct':float(out.two_opt_gap_pct.max())}
    (OUT/'exact_benchmark_report.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
