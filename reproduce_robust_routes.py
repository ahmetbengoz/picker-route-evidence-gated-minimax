#!/usr/bin/env python3
"""Provenance-gated model-based routing decision audit with WMS-derived workload.
No observed travel, completion times, facility cost, or real path graph is claimed.
Contact: none (anonymous supplementary version).
"""
from pathlib import Path
import hashlib, json, math, sys
import numpy as np
import pandas as pd

SOURCE = Path(__file__).parent / 'source' / 'Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company'
OUT = Path(__file__).parent / 'outputs'
OUT.mkdir(exist_ok=True,parents=True)
SEED = 26012026


def load(name,sep=';'):
    return pd.read_csv(SOURCE/name,sep=sep,low_memory=False)


def edges(order,point,anchor,ax=1.,ay=1.,lz=0.):
    arr=np.array([anchor]+[point[j] for j in order]+[anchor],dtype=float)
    return float((np.abs(np.diff(arr[:,0]))*ax + np.abs(np.diff(arr[:,1]))*ay + np.abs(np.diff(arr[:,2]))*lz).sum())


def near_neighbor(coords,anchor):
    remain=set(range(len(coords))); seq=[];cur=anchor
    while remain:
        idx=min(remain,key=lambda j:(abs(coords[j][0]-cur[0])+abs(coords[j][1]-cur[1]),j))
        seq.append(idx);remain.remove(idx);cur=coords[idx]
    return seq


def two_opt(seq,coords,anchor):
    # Symmetric metric two-opt with depot-connected tour, deterministic first improvement
    seq=list(seq);n=len(seq)
    if n<3:return seq
    for it in range(3000):
        changed=False
        for i in range(n-1):
            a=anchor if i==0 else coords[seq[i-1]]
            b=coords[seq[i]]
            for k in range(i+1,n):
                c=coords[seq[k]]
                d=anchor if k==n-1 else coords[seq[k+1]]
                before=abs(a[0]-b[0])+abs(a[1]-b[1])+abs(c[0]-d[0])+abs(c[1]-d[1])
                after=abs(a[0]-c[0])+abs(a[1]-c[1])+abs(b[0]-d[0])+abs(b[1]-d[1])
                if after+1e-8<before:
                    seq[i:k+1]=seq[i:k+1][::-1];changed=True;break
            if changed:break
        if not changed:break
    else:
        raise AssertionError('2-opt failed to converge in 3000 improvements')
    return seq


def boot_ratio(df,nom=2000):
    # Clustered bootstrap, draws calendar date to address within-day wave dependence.
    daily=df.groupby('order_date',sort=False)[['nn_distance','optimized_distance','robust_distance']].sum().to_numpy(dtype=float)
    if len(daily)<3:return None
    gen=np.random.default_rng(SEED);n=len(daily)
    idx=gen.integers(0,n,size=(nom,n),endpoint=False)
    sums=daily[idx].sum(axis=1)
    sav=(sums[:,0]-sums[:,1])/sums[:,0]
    rob=(sums[:,0]-sums[:,2])/sums[:,0]
    return {'days':int(n),'bootstrap_repetitions':nom,
            'nn2opt_reduction_95pct':list(map(float,np.quantile(sav,[0.025,.975]))),
            'robust_reduction_95pct':list(map(float,np.quantile(rob,[0.025,.975])))}


def main():
    orders=load('Customer_Order.csv'); picks=load('Picking_Wave.csv'); loc=load('Storage_Location.csv',',')
    su=load('Support_Points_Navigation.csv')
    source_hash={s:hashlib.sha256((SOURCE/s).read_bytes()).hexdigest()
                 for s in ['Customer_Order.csv','Picking_Wave.csv','Storage_Location.csv','Support_Points_Navigation.csv']}
    loc['originalLocation']=loc.originalLocation.astype(str).str.strip()
    picks['locations']=picks.locations.astype(str).str.strip()
    xy=dict(zip(loc.originalLocation,list(zip(loc.x.astype(float),loc.y.astype(float),loc.z.astype(float)))))
    labels={row.labels:tuple(map(float,str(row.points_specified).strip('()').split(','))) for _,row in su.iterrows()}
    anchors={k:labels[k] for k in ['LC-17','CC-17','RC-17']}
    assert len(orders)==122370 and len(picks)==215192 and len(loc)==2292
    assert len(xy)==len(loc)
    date=pd.to_datetime(orders.creationDate,dayfirst=True,errors='coerce')
    orders['order_date']=date.dt.date.astype(str)
    ord_s=orders.groupby('waveNumber').agg(ordered_units=('quantity (units)','sum'),
                                          order_date=('order_date','min'),
                                          distinct_orders=('orderNumber','nunique'),
                                          order_lines=('Reference','size'))
    pk_s=picks.groupby('waveNumber').agg(picked_units=('quantityToPick (units)','sum'),
                                         pick_rows=('reference','size'),
                                         missing_locations=('locations',lambda s:int((~s.isin(xy)).sum())),
                                         unique_location_codes=('locations','nunique'))
    audit=ord_s.join(pk_s,how='outer')
    audit['matched_quantity']=(audit.ordered_units==audit.picked_units)
    audit['all_locations_mapped']=(audit.missing_locations==0)
    audit['missing_fraction']=(audit.missing_locations/audit.pick_rows).fillna(1)
    audit.to_csv(OUT/'wave_integrity_audit.csv',index_label='waveNumber')
    inventory= {'n_orders_rows':len(orders),'n_pick_rows':len(picks),'n_storage_locs':len(loc),
                'n_order_waves':int(len(ord_s)),'n_pick_waves':int(len(pk_s)),
                'n_all_geocoded_waves':int((pk_s.missing_locations==0).sum()),
                'n_strict_matched_geocoded':int((audit.matched_quantity & audit.all_locations_mapped).sum()),
                'n_order_waves_absent_from_picks':int(len(ord_s.index.difference(pk_s.index))),
                'n_pick_waves_absent_from_orders':int(len(pk_s.index.difference(ord_s.index))),
                'n_unknown_pick_rows':int((~picks.locations.isin(xy)).sum()),
                'unknown_code_frequency':picks.loc[~picks.locations.isin(xy),'locations'].value_counts().head(15).to_dict(),
                'source_sha256':source_hash}
    records=[]
    wave_count=0
    for wave, frame in picks.groupby('waveNumber',sort=False):
        wave_count+=1
        # First-appearance order is an exported-file order, not an observed picker tour.
        valid=[x for x in frame.locations if x in xy]
        all_geo=len(valid)==len(frame)
        seen=set();points=[]
        for x in valid:
            if xy[x] not in seen:
                points.append(xy[x]);seen.add(xy[x])
        if len(points)<2:continue
        nn=near_neighbor(points,anchors['CC-17']); opt=two_opt(nn,points,anchors['CC-17'])
        nn_n=edges(nn,points,anchors['CC-17']);opt_n=edges(opt,points,anchors['CC-17'])
        if opt_n>nn_n+1e-7: raise AssertionError('2opt regression')
        all_models=[]
        for an,origin in anchors.items():
            for x_weight in [0.5,1.,2.]:
                for level_weight in [0.,100.,300.]:
                    nval=edges(nn,points,origin,ax=x_weight,lz=level_weight)
                    oval=edges(opt,points,origin,ax=x_weight,lz=level_weight)
                    all_models.append({'depot':an,'x_weight':x_weight,'level_penalty':level_weight,
                                       'nn':nval,'opt':oval,'gain_ratio':(nval-oval)/nval})
        margins=np.array([m['gain_ratio'] for m in all_models])
        robust_ok=bool(np.all(margins>=0.01-1e-12)) # at least 1% benefit under every metric/depot sensitivity
        aa=audit.loc[wave] if wave in audit.index else None
        dt=str(aa.order_date) if aa is not None and pd.notna(aa.order_date) else None
        match=bool(aa.matched_quantity) if aa is not None else False
        unit_n=len(frame)
        records.append({'waveNumber':wave,'order_date':dt,'month':dt[:7] if dt else None,
                        'n_pick_units':unit_n,'n_mapped_units':len(valid),
                        'n_unique_locations':len(points),'n_storage_levels':len({p[2] for p in points}),
                        'all_locations_mapped':all_geo,'matched_quantity':match,
                        'strict_evidence':bool(all_geo and match),
                        'nn_distance':nn_n,'optimized_distance':opt_n,
                        'robust_distance':opt_n if robust_ok else nn_n,
                        'nn2opt_gain_pct':100*(nn_n-opt_n)/nn_n,
                        'robust_flag':robust_ok,
                        'min_uncertainty_gain_pct':100*margins.min(),
                        'max_uncertainty_gain_pct':100*margins.max(),
                        'negative_scenario_count':int(np.sum(margins < -1e-12)),
                        'n_scenarios_tested':len(all_models)})
    tab=pd.DataFrame(records)
    tab.to_csv(OUT/'wave_route_decisions.csv',index=False)
    summary=[]
    for tag,group in [('partial_observable',tab),('fully_mapped',tab[tab.all_locations_mapped]),
                      ('strict_matched_mapped',tab[tab.strict_evidence]),
                      ('strict_single_level',tab[tab.strict_evidence & (tab.n_storage_levels==1)]),
                      ('strict_multi_level',tab[tab.strict_evidence & (tab.n_storage_levels>1)])]:
        if len(group)==0:continue
        denom=float(group.nn_distance.sum())
        ob={"cohort":tag,"waves":len(group),"pick_units":int(group.n_pick_units.sum()),
            "mean_unique_stops":float(group.n_unique_locations.mean()),
            "nn_nominal":denom,"2opt_nominal":float(group.optimized_distance.sum()),
            "robust_nominal":float(group.robust_distance.sum()),
            "nominal_2opt_savings_percent":100*(denom-group.optimized_distance.sum())/denom,
            "robust_savings_percent":100*(denom-group.robust_distance.sum())/denom,
            "median_wave_gain_percent":float(group.nn2opt_gain_pct.median()),
            "share_positive_2opt_percent":100*float((group.nn2opt_gain_pct>1e-10).mean()),
            "robust_dispatch_count":int(group.robust_flag.sum()),
            "robust_dispatch_percent":100*float(group.robust_flag.mean()),
            "mean_min_gain_percent":float(group.min_uncertainty_gain_pct.mean()),
            "scenarios_with_negative_gain_count":int((group.negative_scenario_count>0).sum()),
            "bootstrap":boot_ratio(group[group.order_date.notna()])}
        summary.append(ob)
    summ=pd.DataFrame([{k:v for k,v in o.items() if k!='bootstrap'} for o in summary]);summ.to_csv(OUT/'cohort_outcomes.csv',index=False)
    strict=tab[tab.strict_evidence & tab.order_date.notna()].copy()
    strict['stops_bucket']=pd.cut(strict.n_unique_locations,bins=[1,5,10,15,20,99],labels=['2-5','6-10','11-15','16-20','21+'])
    gr=strict.groupby('stops_bucket',observed=True).agg(waves=('waveNumber','size'),
             median_gain_pct=('nn2opt_gain_pct','median'),robust_share=('robust_flag','mean'))
    gr['robust_share']=100*gr.robust_share;gr.to_csv(OUT/'complexity_strata.csv')
    thresholds=[]
    for threshold in [0,0.5,1,2,5]:
        ok=(strict.min_uncertainty_gain_pct>=threshold-1e-12)
        total=float(strict.nn_distance.sum())
        saved=float((strict.loc[ok,'nn_distance']-strict.loc[ok,'optimized_distance']).sum())
        thresholds.append({'min_gain_threshold_pct':threshold,'eligible_waves':int(ok.sum()),
                           'eligible_share_pct':100*float(ok.mean()),
                           'nominal_reduction_all_waves_pct':100*saved/total})
    th=pd.DataFrame(thresholds);th.to_csv(OUT/'threshold_sensitivity.csv',index=False)
    time=strict.groupby('month').agg(waves=('waveNumber','size'),nominal_nn=('nn_distance','sum'),
                   nominal_opt=('optimized_distance','sum'),nominal_rob=('robust_distance','sum'),robust_share=('robust_flag','mean'))
    time['pct_opt_gain']=100*(time.nominal_nn-time.nominal_opt)/time.nominal_nn
    time['pct_rob_gain']=100*(time.nominal_nn-time.nominal_rob)/time.nominal_nn
    time.to_csv(OUT/'monthly_robustness.csv')
    # Statistical test: non-parametric paired Wilcoxon (positive improvements in 2opt by construction) is not meaningful
    # as a superiority test. Use paired effect sizes and block bootstrap uncertainty instead.
    report={'audit':inventory,'cohorts':summary,'threshold_sensitivity':thresholds,'distance_metric':'Manhattan coordinate proxy with a hypothetical storage-level transition penalty, not observed distance',
            'nominal_depot':'CC-17','sensitivity_depots':list(anchors),
            'x_weight_ratios':[.5,1.,2.],'level_transition_penalties':[0,100,300],
            'decision_gate':'1 percent gain relative to nominal NN under all 27 hypothetical depot/anisotropy/level-penalty scenarios',
            'limitations':['Source location list is not a recorded travelled order','Unknown vertical travel is represented only by hypothetical level penalties; no lift/aisle accessibility is modeled',
                           'Coordinate units require physical calibration','Missing picking coordinates may not be missing actual picks',
                           'Inventory files contain generated policies; this study does not claim their observed implementation',
                           'Methods use original public derived WMS workload, not new field observations',
                           'NN+2opt itself has already been published using this public dataset; the contribution here is evidence gating and stress-testing the decision']}
    (OUT/'results_manifest.json').write_text(json.dumps(report,indent=2,default=str))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    cats=['Partial', 'All mapped', 'Strict matched','Strict single level','Strict multi level']
    vals=[r['robust_dispatch_percent'] for r in summary]
    ax.bar(cats,vals);ax.set_ylabel('Robust route-dispatch eligibility (%)');ax.set_ylim(0,100)
    for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center')
    fig.tight_layout();fig.savefig(OUT/'Figure1_Cohort_Robust_Eligibility.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(time.index,time.pct_opt_gain,marker='o',label='Nominal NN+2-opt improvement')
    ax.plot(time.index,time.pct_rob_gain,marker='s',label='Robust-gated improvement')
    ax.set_ylabel('Modelled coordinate-distance reduction (%)');ax.set_xlabel('Order month');ax.tick_params(axis='x',rotation=40)
    ax.legend();fig.tight_layout();fig.savefig(OUT/'Figure2_Monthly_Results.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.7))
    ax.plot(th.min_gain_threshold_pct,th.eligible_share_pct,'o-',label='Eligible waves (%)')
    ax.set_xlabel('Minimum gain required under every scenario (%)')
    ax.set_ylabel('Wave eligibility (%)');ax.set_ylim(0,100)
    ax2=ax.twinx();ax2.plot(th.min_gain_threshold_pct,th.nominal_reduction_all_waves_pct,'s--',label='Nominal reduction (%)')
    ax2.set_ylabel('Nominal modeled reduction across all waves (%)');ax2.set_ylim(0,12)
    fig.tight_layout();fig.savefig(OUT/'Figure3_Threshold_Sensitivity.png',dpi=300);plt.close(fig)
    print(json.dumps({'inventory':inventory,'cohorts':summary,'by_stop':gr.to_dict('index'),'month':time.to_dict('index')},indent=2,default=str))
if __name__=='__main__':main()
