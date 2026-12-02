"""Wave-level transfers, physical distance summaries and paired date-cluster intervals."""
import json
import numpy as np
import pandas as pd
from analysis import OUT

EPS=1e-10
def main():
    d=pd.read_csv(OUT/'layout_waves.csv')
    a=d.planar_pg>=.01-EPS
    g=d.planar_gg>=.01-EPS
    access_only=d.planar_ag>=.01-EPS
    neg=d.planar_gg<-EPS
    loss=d.planar_aisle>d.ref_aisle+EPS
    policies={'Planar screen':('planar','pg'),'Planar candidate rechecked on aisles':('planar','jg'),
              'Nominal aisle 2-opt, aisle screen':('seed','gg'),
              'Aisle screen':('aisle','gg'),'Joint screen':('joint','jg')}
    out={}
    for name,(method,gate) in policies.items():
        b=d[method+'_'+gate]>=.01-EPS
        delta=(d.ref_aisle-d[method+'_aisle']).where(b,0.)
        out[name]={'accepted':int(sum(b)), 'fail_on_aisles':int(sum(b&(d[method+'_gg']<.01-EPS))),
             'reverse_on_aisles':int(sum(b&(d[method+'_gg']<-EPS))),
             'total_saved_m':delta.sum(),'m_per_wave':delta.mean(),'portfolio_pct':100*delta.sum()/d.ref_aisle.sum(),
             'mean_saved_given_accepted':delta[b].mean()}
    take=d.joint_jg>=.01-EPS
    savings=(d.ref_aisle-d.joint_aisle).where(take,0.)
    serial=d.date.nunique()
    daily=pd.DataFrame({'date':d.date,'cf':(a&~g).astype(int),'cp':a.astype(int),'r':d.ref_aisle,'s':savings,
       'plane_save':(d.ref_aisle-d.planar_aisle).where(a,0.)}).groupby('date').sum().to_numpy()
    rng=np.random.default_rng(20261202)
    arr=daily[rng.integers(serial,size=(2000,serial))].sum(axis=1)
    co={'fail_among_plane_pct':100*arr[:,0]/arr[:,1],'joint_reduction_pct':100*arr[:,3]/arr[:,2],
      'joint_minus_planar_pp':100*(arr[:,3]-arr[:,4])/arr[:,2]}
    tests=pd.read_csv(OUT/'layout_exact_joint.csv')
    assert (tests.ratio_joint+EPS>=tests.ratio_exact).all()
    dn=pd.read_csv(OUT/'layout_exact_nominal.csv');gap=100*(dn.seed_cost/dn.exact_aisle-1)
    assert gap.min()>-EPS
    conf=pd.crosstab(pd.Series(np.where(access_only,'pass','fail'),name='projected_open'),pd.Series(np.where(g,'pass','fail'),name='aisle_graph'),values=a.astype(int),aggfunc='sum')
    conf.to_csv(OUT/'projection_topology.csv')
    stats={'n':len(d),'days':serial,'joint_base_mean_m':d.ref_aisle.mean(),'joint_selected_mean_m':(d.ref_aisle-savings).mean(),
     'methods':out,'transfer':{'plane_pass':int(a.sum()),'also_graph_pass':int((a&g).sum()),'fail_graph':int((a&~g).sum()),
     'reverse_graph':int((a&neg).sum()),'nominal_graph_longer':int((a&loss).sum()),
     'fail_given_planar_pct':100*(a&~g).sum()/a.sum(),
     'projected_pass':int((a&access_only).sum()),'pass_projected_fail_graph':int((a&access_only&~g).sum()),
     'fail_projected_pass_graph':int((a&~access_only&g).sum())},
     'cluster_95':{k:np.quantile(v,[.025,.975]).tolist() for k,v in co.items()},
     'exact':{'joint_n':len(tests),'joint_optima':int(np.isclose(tests.ratio_joint,tests.ratio_exact,atol=EPS,rtol=0).sum()),
       'mean_gap_pp':100*(tests.ratio_joint-tests.ratio_exact).mean(),'max_gap_pp':100*(tests.ratio_joint-tests.ratio_exact).max(),
       'exact_can_pass':int((tests.ratio_exact<=.99+EPS).sum()),'found_pass':int((tests.ratio_joint<=.99+EPS).sum()),
       'nominal_n':len(gap),'nominal_exact':int((gap.abs()<EPS).sum()),'nominal_mean_gap_pct':gap.mean()},
     'joint_by_threshold':{str(t):int((d.joint_jg>=t-EPS).sum()) for t in (0,.005,.01,.02,.05)},
     'raw_size':{'waves':int(d.raw_match.sum()),'planar_eligible':int((a&d.raw_match).sum()),
       'failed_transfer':int((a&~g&d.raw_match).sum()),'joint_eligible':int((take&d.raw_match).sum()),
       'joint_reduction_pct':100*savings[d.raw_match].sum()/d.ref_aisle[d.raw_match].sum()},
     'standard':{'improve_planar':int((d.std_2opt_p<d.std_nn_p-EPS).sum()),
       'reverse_nominal_graph':int(((d.std_2opt_p<d.std_nn_p-EPS)&(d.std_2opt_g>d.std_nn_g+EPS)).sum())},
     'joint_headroom_median_over_ref':(d.headroom/d.ref_aisle)[take].median(),
     'first_appearance_mean_m':d.source_first_aisle.mean(),'access_collisions_waves':int((d.n_access<d.n_stops).sum())}
    (OUT/'layout_summary.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
