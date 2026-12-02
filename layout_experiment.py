"""Paired geometry-transfer experiment. Run in the directory containing the source data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from registration import register
from aisle_network import DEPOT,read_network
from analysis import ROOT, OUT, audit_data, costs, nominal_two_opt, minimax_two_opt, handling_cap
from exact_validation import robust_enumeration, sample_strata, held_karp

EPS=1e-10
TAU=.01
NAMES=('planar','aisle','joint')
MODELS=('p05','p20','g05','g20')


def nearest_matrix(mat):
    rest=list(range(len(mat)-1)); tour=[]; current=0
    while rest:
        j=min(rest,key=lambda i:(mat[current,i+1],i))
        rest.remove(j);tour.append(j);current=j+1
    return tour


def best_of_two(ref, seed, mats, nominal):
    b=costs(ref,mats)
    routes=[ref,seed]
    for start in (ref,seed):
        routes.append(minimax_two_opt(start,mats,b,nominal)[0])
    return min(routes,key=lambda t:(round(max(costs(t,mats)/b),12),costs(t,nominal[None])[0]))


def main():
    audit,waves,_,report=audit_data()
    supports,access,idx,edges,h,v,segs=read_network()
    mx,my,registration=register()
    (OUT/'registration.json').write_text(json.dumps(registration,indent=2))
    depot=supports[DEPOT]
    primary=audit[audit.primary].reset_index().rename(columns={'n_horizontal_stops':'n_stops'})
    exact_ids=sample_strata(primary,[(2,3),(4,5),(6,7),(8,8)],25)
    nominal_ids=sample_strata(primary,[(2,3),(4,5),(6,7),(8,9),(10,10)],50)
    records=[]; saved=[]; exact=[];nom_exact=[]
    for row in primary.itertuples():
        w=row.waveNumber; points=waves[w]; xy=np.vstack([depot,points])
        ph,pv=np.moveaxis(np.abs(xy[:,None,:]-xy[None,:,:]),2,0)
        ids=[idx[depot]]+[idx[access[tuple(p)]] for p in points]
        # Integer nanometres per coordinate unit make exact ties reproducible across BLAS builds.
        sx,sy=round(mx*1e9),round(my*1e9)
        ph_nm,pv_nm=sx*ph,sy*pv
        gh_nm,gv_nm=sx*h[np.ix_(ids,ids)],sy*v[np.ix_(ids,ids)]
        integer_mats=np.array([.5*ph_nm+pv_nm,2*ph_nm+pv_nm,.5*gh_nm+gv_nm,2*gh_nm+gv_nm])
        graph_nm=gh_nm+gv_nm
        plane_nm=ph_nm+pv_nm
        ph,pv=mx*ph,my*pv
        gh,gv=mx*h[np.ix_(ids,ids)],my*v[np.ix_(ids,ids)]
        aisle_points=np.array([depot]+[access[tuple(p)] for p in points])
        ah,av=np.moveaxis(np.abs(aisle_points[:,None,:]-aisle_points[None,:,:]),2,0)
        projected=np.array([.5*mx*ah+my*av,2*mx*ah+my*av])
        raw_graph=h[np.ix_(ids,ids)]+v[np.ix_(ids,ids)]
        mats=np.array([.5*ph+pv,2*ph+pv,.5*gh+gv,2*gh+gv])
        gn=gh+gv; pn=ph+pv
        ref=nearest_matrix(graph_nm); seed=nominal_two_opt(ref,graph_nm)
        # Both optimizers and both distance models see exactly the same jobs and reference.
        b=costs(ref,mats); data={'waveNumber':w,'date':row.date,'n_stops':len(points),
           'raw_match':row.raw_line_match,'n_access':len(set(ids[1:])),'ref_aisle':float(costs(ref,gn[None])[0]),
           'ref_plane':float(costs(ref,pn[None])[0])}
        rr={name:best_of_two(ref,seed,ms,graph_nm) for name,ms in zip(NAMES,(integer_mats[:2],integer_mats[2:],integer_mats))}
        r={'ref':ref,'seed':seed,**rr}
        for name,t in r.items():
            assert sorted(t)==list(range(len(points)))
            c=costs(t,mats)
            data[name+'_ag']=float(min(1-costs(t,projected)/costs(ref,projected)))
            data[name+'_rawg']=float(costs(t,raw_graph[None])[0])
            for k,cn in enumerate(MODELS):data[name+'_'+cn]=c[k]
            data[name+'_aisle']=float(costs(t,gn[None])[0])
            data[name+'_plane']=float(costs(t,pn[None])[0])
            gains=1-c/b
            data[name+'_pg']=float(gains[:2].min())
            data[name+'_gg']=float(gains[2:].min())
            data[name+'_jg']=float(gains.min())
        assert data['joint_jg']>=-EPS
        data['headroom']=handling_cap(b,costs(rr['joint'],mats))
        # Conventional NN + first-improvement 2-opt at the registered depot.
        cr=nearest_matrix(plane_nm); cs=nominal_two_opt(cr,plane_nm)
        for tag,mat in (('p',pn),('g',gn)):
            data['std_nn_'+tag]=float(costs(cr,mat[None])[0])
            data['std_2opt_'+tag]=float(costs(cs,mat[None])[0])
        data['source_first_aisle']=float(costs(list(range(len(points))),gn[None])[0])
        records.append(data)
        saved.append({'waveNumber':int(w),'shelf_xy':points.astype(int).tolist(),
             'access_xy':[access[tuple(p)] for p in points],**r})
        if w in exact_ids:
            opt,_,count=robust_enumeration(mats,b,gn)
            exact.append({'waveNumber':w,'n':len(points),'ratio_exact':opt,'ratio_joint':1-data['joint_jg'],'enumerated':count})
        if w in nominal_ids:
            optimum=held_karp(gn)
            nom_exact.append({'waveNumber':w,'n':len(points),'exact_aisle':optimum,'seed_cost':data['seed_aisle']})
    df=pd.DataFrame(records);df.to_csv(OUT/'layout_waves.csv',index=False)
    with (OUT/'layout_tours.jsonl').open('w') as f:
        for record in saved:f.write(json.dumps(record,separators=(',',':'))+'\n')
    pd.DataFrame(exact).to_csv(OUT/'layout_exact_joint.csv',index=False)
    pd.DataFrame(nom_exact).to_csv(OUT/'layout_exact_nominal.csv',index=False)
    pd.DataFrame([(*a,*b) for a,b in edges],columns=['x1','y1','x2','y2']).to_csv(OUT/'layout_edges.csv',index=False)
    pd.DataFrame([(*a,*b) for a,b in access.items()],columns=['shelf_x','shelf_y','access_x','access_y']).to_csv(OUT/'layout_access.csv',index=False)
    print(f'{len(df)} reconciled waves; {len(idx)} connected nodes; {len(edges)} rack-clear links')


if __name__=='__main__':main()
