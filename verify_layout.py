"""Reprice the saved tours using a fresh sparse graph and an alternative CAD registration."""
import json
from itertools import pairwise
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from analysis import ROOT, OUT, SOURCE,point_data
from registration import register

def main():
    mx,my,_=register()
    e=pd.read_csv(OUT/'layout_edges.csv')
    nodes=sorted(set(zip(e.x1,e.y1))|set(zip(e.x2,e.y2)))
    ix={xy:i for i,xy in enumerate(nodes)}
    origin=(403,631)
    start=[ix[a] for a in zip(e.x1,e.y1)];end=[ix[a] for a in zip(e.x2,e.y2)]
    def linear(v,axis):return v*(mx if axis=='x' else my)
    lab=pd.read_csv(ROOT/'routing_layout'/'cad_level1_labels.csv')
    labels=lab[~lab.location.duplicated(keep=False)].merge(pd.read_csv(SOURCE/'Storage_Location.csv'),left_on='location',right_on='originalLocation')
    def interpolated(query,axis):
        ser=labels.groupby(axis)['cad_'+axis+'_in'].median().sort_index()
        key=ser.index.to_numpy();val=ser.to_numpy()*.0254
        assert np.all(np.diff(val)>0)
        q=np.array(query)
        return np.interp(q,key,val)+(np.minimum(q-key[0],0)+np.maximum(q-key[-1],0))*(mx if axis=='x' else my)
    def all_models(transform,weights,check_components=False):
        hx=np.abs(transform(e.x2,'x')-transform(e.x1,'x'))
        vy=np.abs(transform(e.y2,'y')-transform(e.y1,'y'))
        def shortest(w):
            return dijkstra(csr_matrix((w,(start,end)),shape=(len(ix),len(ix))),directed=False)
        if check_components:
            assert np.allclose(shortest(hx)+shortest(vy),shortest(hx+vy),atol=1e-9,rtol=0)
        return np.array([shortest(a*hx+vy) for a in weights])
    costs=all_models(linear,[.5,1.,1.375,2.])
    alt=all_models(interpolated,[.5,1.,2.],check_components=True)
    raw,_,loc,_=point_data()
    grouped=raw.groupby('waveNumber').locations
    d=pd.read_csv(OUT/'layout_waves.csv').set_index('waveNumber')
    result=[];checked=0;worst=0.; seen=set()
    with (OUT/'layout_tours.jsonl').open() as f:
        for line in f:
            w=json.loads(line);wid=w['waveNumber']
            assert wid not in seen;seen.add(wid)
            xy=[tuple(p) for p in w['shelf_xy']]
            assert xy==list(dict.fromkeys(loc[c][:2] for c in grouped.get_group(wid)))
            positions=[origin]+[tuple(p) for p in w['access_xy']]
            ids=np.array([ix[p] for p in positions])
            xy=np.vstack([origin,xy])
            alt_points=np.stack([interpolated(xy[:,0],'x'),interpolated(xy[:,1],'y')],axis=1)
            for name in ['ref','seed','planar','aisle','joint']:
                assert sorted(w[name])==list(range(len(xy)-1))
                visit=np.array([0]+[k+1 for k in w[name]]+[0])
                u=ids[visit[:-1]];v=ids[visit[1:]]
                c=costs[:,u,v].sum(axis=1)
                r=d.loc[wid]
                stored=r[[name+'_g05',name+'_aisle',name+'_g20']].to_numpy(dtype=float)
                worst=max(worst,float(np.max(abs(c[[0,1,3]]-stored))))
                assert np.allclose(c[[0,1,3]],stored,rtol=0,atol=1e-8)
                assert abs(c[2]-(c[0]+(1.375-.5)/1.5*(c[-1]-c[0])))<1e-8
                if name in ['ref','planar','joint']:
                    ah,av=np.abs(np.diff(alt_points[visit],axis=0)).sum(axis=0)
                    alt_cost=np.r_[ah*.5+av,ah*2+av,alt[:,u,v].sum(axis=1)]
                    if name=='ref':ref=alt_cost
                    else:
                        gain=1-alt_cost/ref
                        if name=='planar':pg=min(gain[:2]);gg=min(gain[[2,4]])
                        else:result.append((wid,pg,gg,min(gain[[0,1,2,4]]),ref[3]-alt_cost[3],ref[3]))
                checked+=1
    assert seen==set(d.index)
    r=pd.DataFrame(result,columns=['waveNumber','planar_on_plane','planar_on_aisle','joint_gain','joint_delta_m','ref_m']).set_index('waveNumber')
    r.to_csv(OUT/'layout_alternative_registration.csv')
    eps=1e-10
    old_pass=d.joint_jg>=.01-eps;alt_pass=r.joint_gain>=.01-eps
    p=r.planar_on_plane>=.01-eps
    stats={'checked_tours':checked,'max_direct_dijkstra_error_m':worst,'alt_planar_pass':int(p.sum()),
           'alt_planar_fail_transfer':int((p&(r.planar_on_aisle<.01-eps)).sum()),
           'alt_joint_pass':int(alt_pass.sum()),'primary_joint_lost':int((old_pass&~alt_pass).sum()),
           'primary_joint_new':int((~old_pass&alt_pass).sum()),'alt_nominal_saving_pct':100*r.joint_delta_m.where(alt_pass,0.).sum()/r.ref_m.sum()}
    (OUT/'layout_verification.json').write_text(json.dumps(stats,indent=2));print(stats)

if __name__=='__main__':main()
