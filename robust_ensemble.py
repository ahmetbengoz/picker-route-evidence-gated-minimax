#!/usr/bin/env python3
"""Minimax-relative-regret 2-opt vs fixed nearest-neighbour tour under 27 hypothetical model settings."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from reproduce_robust_routes import SOURCE,OUT,near_neighbor,two_opt,edges,load

AN=['LC-17','CC-17','RC-17']; AW=[.5,1.,2.]; ZZ=[0.,100.,300.]

def minimax_tour(points,anchors):
    n=len(points)
    nominal=near_neighbor(points,anchors['CC-17']); optimized=two_opt(nominal,points,anchors['CC-17'])
    models=[]
    for key in AN:
        anchor=anchors[key]
        for ax in AW:
            for z in ZZ:
                cr=np.asarray([anchor]+list(points),float)
                d=np.abs(cr[:,None,:]-cr[None,:,:]);mat=d[:,:,0]*ax+d[:,:,1]+d[:,:,2]*z
                models.append(mat)
    mats=np.asarray(models)
    nomidx=AN.index('CC-17')*9+AW.index(1)*3+ZZ.index(0.)
    def cost(seq):
        path=[0]+[j+1 for j in seq]+[0];return np.array([mat[path[:-1],path[1:]].sum() for mat in mats])
    nn_cost=cost(nominal)
    s=nominal.copy(); current=nn_cost.copy(); orign=float(nn_cost[nomidx]);
    for t in range(3*n*n+20):
        rbest=float(np.max(current/nn_cost)); nbest=current[nomidx];choice=None;best_delta=None
        for i in range(n-1):
            a=0 if i==0 else s[i-1]+1;b=s[i]+1
            for k in range(i+1,n):
                c=s[k]+1;d=0 if k==n-1 else s[k+1]+1
                delta=mats[:,a,c]+mats[:,b,d]-mats[:,a,b]-mats[:,c,d]
                next_cost=current+delta
                rr=float(np.max(next_cost/nn_cost)); nn=float(next_cost[nomidx])
                if rr < rbest-1e-10 or (abs(rr-rbest)<=1e-10 and nn<nbest-1e-9):
                    choice=(i,k);best_delta=delta;rbest=rr;nbest=nn
        if choice is None:break
        a,b=choice;s[a:b+1]=s[a:b+1][::-1];current+=best_delta
    else: raise AssertionError('minimax search failed to converge')
    gains=100*(nn_cost-current)/nn_cost
    nominal_route=cost(optimized)
    return {'nominal_nn':orign,'nominal_2opt':float(nominal_route[nomidx]),
            'robust_opt_nominal':float(current[nomidx]),
            'robust_min_gain_pct':float(np.min(gains)),
            'robust_nominal_gain_pct':float(gains[nomidx]),
            'robust_gate':bool(np.min(gains)>=1-1e-10),
            'nominal_2opt_negative_scenarios':int(np.sum((nn_cost-nominal_route)<-1e-9)),
            'robust_opt_negative_scenarios':int(np.sum((nn_cost-current)<-1e-9)),
            'nominal_2opt_min_gain_pct':float(np.min(100*(nn_cost-nominal_route)/nn_cost)),
            'n_stops':int(n), 'robust_opt_tour':s}


def main(limit=None):
    p=load('Picking_Wave.csv');p['locations']=p.locations.astype(str).str.strip()
    sl=load('Storage_Location.csv',',');v=dict(zip(sl.originalLocation,list(zip(sl.x.astype(float),sl.y.astype(float),sl.z.astype(float)))))
    sup=load('Support_Points_Navigation.csv')
    nav={r.labels:tuple(map(float,str(r.points_specified).strip('()').split(','))) for _,r in sup.iterrows()}
    anchors={k:nav[k] for k in AN}
    decisions=pd.read_csv(OUT/'wave_route_decisions.csv')
    cohort=set(decisions.loc[decisions.strict_evidence,'waveNumber'].astype(int))
    records=[];start=time.time()
    for id,frame in p.groupby('waveNumber',sort=False):
        if id not in cohort:continue
        seen=set();points=[]
        for loc in frame.locations:
            if v[loc] not in seen:seen.add(v[loc]);points.append(v[loc])
        t=minimax_tour(points,anchors)
        records.append({'waveNumber':id,**{k:val for k,val in t.items() if k!='robust_opt_tour'}})
        if len(records)%300==0:print('DONE',len(records),'elapsed',time.time()-start,flush=True)
        if limit is not None and len(records)>=limit:break
    out=pd.DataFrame(records)
    if limit is None:
        out.to_csv(OUT/'robust_minimax_routes.csv',index=False)
        allwin=out['nominal_nn'].sum()
        report={
            'waves':len(out), 'nominal_2opt_reduction_pct':100*(allwin-out.nominal_2opt.sum())/allwin,
            'minimax_all_nominal_reduction_pct':100*(allwin-out.robust_opt_nominal.sum())/allwin,
            'minimax_1pct_gate_waves':int(out.robust_gate.sum()),
            'minimax_1pct_gate_share_pct':100*out.robust_gate.mean(),
            'minimax_1pct_gate_reduction_pct':100*(out.loc[out.robust_gate,'nominal_nn']-out.loc[out.robust_gate,'robust_opt_nominal']).sum()/allwin,
            'nominal_2opt_reversal_count':int((out.nominal_2opt_negative_scenarios>0).sum()),
            'minimax_reversal_count':int((out.robust_opt_negative_scenarios>0).sum()),
            'minimax_min_gain_median_pct':float(out.robust_min_gain_pct.median()),
            'minimax_positive_all_count':int((out.robust_min_gain_pct>0).sum())
        }
        import json
        (OUT/'minimax_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    else:print(out.head().to_string(index=False), 'elapsed',time.time()-start)
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else None
    main(n)
