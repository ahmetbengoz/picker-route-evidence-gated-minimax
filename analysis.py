#!/usr/bin/env python3
"""Reproducible baseline-relative robust route certification on public derived WMS data.
All travel costs are horizontal coordinate proxies, not observed physical paths or times.
"""
from pathlib import Path
import hashlib, json, time, platform, sys
import itertools, functools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source'/'Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company'
OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
ANCHORS=('LC-17','CC-17','RC-17')
INTERVAL=(0.5,2.0)
SEED=20261201
TOL=1e-10
SIZE_MAP={float(k):k/10 for k in range(35,126,10)}

def read(name,sep=';'):
    return pd.read_csv(SOURCE/name,sep=sep,low_memory=False)

def point_data():
    p=read('Picking_Wave.csv'); p['locations']=p.locations.str.strip();p['reference']=p.reference.str.strip()
    sl=read('Storage_Location.csv',',');sl['originalLocation']=sl.originalLocation.str.strip()
    if sl.originalLocation.duplicated().any():raise ValueError('Duplicate storage codes')
    lookup={r.originalLocation:(float(r.x),float(r.y),float(r.z)) for r in sl.itertuples()}
    nav=read('Support_Points_Navigation.csv')
    anchors={r.labels:tuple(map(float,str(r.points_specified).strip('()').split(',')))[:2] for r in nav.itertuples()}
    return p,sl,lookup,{a:anchors[a] for a in ANCHORS}

def audit_data():
    orders=read('Customer_Order.csv');orders['Reference']=orders.Reference.str.strip()
    picks,sl,lookup,anchors=point_data()
    orders['date']=pd.to_datetime(orders.creationDate,dayfirst=True,errors='raise').dt.strftime('%Y-%m-%d')
    dates=orders.groupby('waveNumber').date.agg(['min','nunique'])
    if (dates['nunique']!=1).any():raise ValueError('Waves span multiple dates')
    left=orders.groupby('waveNumber')['quantity (units)'].sum()
    right=picks.groupby('waveNumber')['quantityToPick (units)'].sum()
    a=left.to_frame('ordered_units').join(right.rename('pick_units'),how='outer')
    a['total_match']=a.ordered_units.eq(a.pick_units)
    a['date']=dates['min'];a['pick_present']=a.index.isin(right.index)
    a['all_mapped']=picks.groupby('waveNumber').locations.apply(lambda x:x.isin(lookup).all()).reindex(a.index,fill_value=False)
    a['mapped_rows']=picks.assign(mapped=picks.locations.isin(lookup)).groupby('waveNumber').mapped.sum().reindex(a.index,fill_value=0)
    a['pick_rows']=picks.groupby('waveNumber').size().reindex(a.index,fill_value=0)
    # Do not silently reinterpret mixed numeric size codes. Preserve raw and harmonized audits.
    for tag,harmonize in [('raw',False),('harmonized',True)]:
        x=orders.copy();y=picks.copy()
        if harmonize:x['Size (US)']=x['Size (US)'].replace(SIZE_MAP)
        lx=x.groupby(['waveNumber','Reference','Size (US)'],dropna=False)['quantity (units)'].sum()
        ry=y.rename(columns={'reference':'Reference'}).groupby(['waveNumber','Reference','Size (US)'],dropna=False)['quantityToPick (units)'].sum()
        lines=lx.to_frame('ordered_units').join(ry.rename('pick_units'),how='outer').fillna(0)
        lines['equal']=lines.ordered_units.eq(lines.pick_units)
        bad=set(lines.index.get_level_values(0)[~lines.equal])
        a[tag+'_line_match']=~a.index.isin(bad)
        lines.reset_index().to_csv(OUT/(tag+'_line_audit.csv'),index=False)
    records=[]; waves={}
    for wave,frame in picks.groupby('waveNumber',sort=False):
        coords=[lookup[c] for c in frame.locations if c in lookup]
        # A horizontal stop services both reachable shelf levels at the same XY.
        xy=list(dict.fromkeys((c[0],c[1]) for c in coords))
        xyz=list(dict.fromkeys(coords))
        rec={'waveNumber':wave,'n_horizontal_stops':len(xy),'n_shelf_positions':len(xyz),
             'max_shelf_level':max((c[2] for c in coords),default=np.nan)}
        records.append(rec);waves[wave]=np.asarray(xy,float)
    a=a.join(pd.DataFrame(records).set_index('waveNumber'))
    a['manual_levels']=a.max_shelf_level.le(2)&a.all_mapped
    a['primary']=a.harmonized_line_match&a.all_mapped&a.manual_levels&a.n_horizontal_stops.ge(2)
    a.index.name='waveNumber';a.to_csv(OUT/'wave_audit.csv')
    report={'source_rows':{'Customer_Order.csv':len(orders),'Picking_Wave.csv':len(picks),'Storage_Location.csv':len(sl),'Support_Points_Navigation.csv':len(read('Support_Points_Navigation.csv'))},
      'order_waves':len(left),'pick_waves':len(right),'absent_pick_waves':len(left.index.difference(right.index)),
      'all_mapped':int(a.all_mapped.sum()),'mapped_harmonized_line_match':int((a.all_mapped&a.harmonized_line_match).sum()),
      'manual_reconciled':int((a.manual_levels&a.harmonized_line_match).sum()),'primary':int(a.primary.sum()),
      'raw_size_primary':int((a.primary&a.raw_line_match).sum()),
      'raw_line_mismatch_waves':int((~a.raw_line_match).sum()),'harmonized_line_mismatch_waves':int((~a.harmonized_line_match).sum()),
      'size_map':{str(k):v for k,v in SIZE_MAP.items()},'changed_size_rows':int(orders['Size (US)'].isin(SIZE_MAP).sum()),
      'missing_order_size_rows':int(orders['Size (US)'].isna().sum()),
      'unmapped_rows':int((~picks.locations.isin(lookup)).sum()),'unmapped_codes':picks.loc[~picks.locations.isin(lookup),'locations'].value_counts().to_dict(),
      'replenishment_wave_ids':[int(w) for w in a.index[a.all_mapped&a.max_shelf_level.gt(2)]],
      'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in SOURCE.glob('*.csv')}}
    (OUT/'data_audit.json').write_text(json.dumps(report,indent=2))
    return a,waves,anchors,report

def matrices(points,anchors,alphas=INTERVAL):
    mats=[];labels=[]
    for key in ANCHORS:
        coords=np.vstack([anchors[key],points]);dist=np.abs(coords[:,None,:]-coords[None,:,:])
        for alpha in alphas:
            mats.append(alpha*dist[:,:,0]+dist[:,:,1]);labels.append((key,float(alpha)))
    return np.asarray(mats),labels

def costs(tour,mats):
    path=np.asarray([0]+[int(i)+1 for i in tour]+[0]);return mats[:,path[:-1],path[1:]].sum(axis=1)

def nearest(points,anchor):
    remaining=set(range(len(points)));cur=np.asarray(anchor);route=[]
    while remaining:
        j=min(remaining,key=lambda i:(float(np.abs(points[i]-cur).sum()),i))
        route.append(j);remaining.remove(j);cur=points[j]
    return route

def nominal_two_opt(start,mat):
    route=list(start);n=len(route)
    for _ in range(10000):
        changed=False
        for i in range(n-1):
            a=0 if i==0 else route[i-1]+1;b=route[i]+1
            for k in range(i+1,n):
                c=route[k]+1;d=0 if k==n-1 else route[k+1]+1
                if mat[a,c]+mat[b,d]-mat[a,b]-mat[c,d]<-1e-8:
                    route[i:k+1]=route[i:k+1][::-1];changed=True;break
            if changed:break
        if not changed:return route
    raise RuntimeError('Nominal 2-opt iteration cap')

def minimax_two_opt(start,mats,reference,nommat):
    route=list(start);n=len(route);cur=costs(route,mats);nom=float(costs(route,nommat[None])[0]);steps=0
    for _ in range(10000):
        # Vectorize the entire symmetric 2-opt neighborhood. Internal edges cancel.
        ii,kk=np.triu_indices(n,1)
        rr=np.asarray(route)+1
        aa=np.where(ii==0,0,rr[np.maximum(ii-1,0)]);bb=rr[ii];cc=rr[kk]
        dd=np.where(kk==n-1,0,rr[np.minimum(kk+1,n-1)])
        delta=mats[:,aa,cc]+mats[:,bb,dd]-mats[:,aa,bb]-mats[:,cc,dd]
        vals=(cur[:,None]+delta)/reference[:,None];worst=vals.max(axis=0)
        dnom=nommat[aa,cc]+nommat[bb,dd]-nommat[aa,bb]-nommat[cc,dd]
        obj=float((cur/reference).max());minimum=worst.min()
        if minimum<obj-TOL:
            eligible=np.flatnonzero(worst<=minimum+1e-12)
        else:
            eligible=np.flatnonzero((np.abs(worst-obj)<=1e-12)&(dnom<-1e-8))
        if not len(eligible):
            actual=costs(route,mats)
            if not np.allclose(actual,cur,atol=1e-7,rtol=0):raise AssertionError('Incremental edge-cost error')
            return route,actual,steps
        best=eligible[np.argmin(dnom[eligible])];i=int(ii[best]);k=int(kk[best])
        route[i:k+1]=route[i:k+1][::-1];cur+=delta[:,best];nom+=dnom[best];steps+=1
    raise RuntimeError('Minimax 2-opt iteration cap')

def handling_cap(reference,candidate,tau=.01):
    # Uniform total nontravel cost H can be added to both routes.
    return float(np.min((reference-candidate)/tau-reference))

def analyze(audit,waves,anchors):
    rows=[];tours=[];start=time.perf_counter()
    # Route every fully mapped horizontal multistop wave for cohort diagnostics.
    valid=audit.index[audit.all_mapped&audit.n_horizontal_stops.ge(2)]
    for wave in valid:
        pts=waves[wave];mats,labels=matrices(pts,anchors)
        nominal,_=matrices(pts,anchors,(1.,));nommat=nominal[1]
        nn=nearest(pts,anchors['CC-17']);opt=nominal_two_opt(nn,nommat);ref=costs(nn,mats);conv=costs(opt,mats)
        if (ref<=0).any():raise AssertionError('Nonpositive reference distance')
        t0=time.perf_counter();single,sc,ss=minimax_two_opt(nn,mats,ref,nommat)
        second,dc,ds=minimax_two_opt(opt,mats,ref,nommat)
        # Including NN makes no-worse baseline feasibility independent of local convergence.
        choices=[(nn,ref),(single,sc),(second,dc)]
        besttour,bestcost=min(choices,key=lambda v:(float((v[1]/ref).max()),float(costs(v[0],nommat[None])[0])))
        elapsed=time.perf_counter()-t0
        nval=float(costs(nn,nommat[None])[0]);oval=float(costs(opt,nommat[None])[0]);rval=float(costs(besttour,nommat[None])[0])
        gc=float((1-conv/ref).min());gr=float((1-bestcost/ref).min());gs=float((1-sc/ref).min())
        if gr < -1e-8:raise AssertionError('Baseline safety violated')
        # Numerical audit on a dense interval; the proof, rather than sampling, certifies it.
        dense,_=matrices(pts,anchors,tuple(np.linspace(.5,2,31)))
        dense_g=float((1-costs(besttour,dense)/costs(nn,dense)).min())
        if abs(dense_g-gr)>1e-8:raise AssertionError('Vertex and dense-grid disagreement')
        wide,_=matrices(pts,anchors,(.25,4.))
        wide_gain=float((1-costs(besttour,wide)/costs(nn,wide)).min())
        rows.append({'waveNumber':int(wave),'date':audit.loc[wave,'date'],'month':str(audit.loc[wave,'date'])[:7],
           'primary':bool(audit.loc[wave,'primary']),'raw_line_match':bool(audit.loc[wave,'raw_line_match']),
           'harmonized_line_match':bool(audit.loc[wave,'harmonized_line_match']),'manual_levels':bool(audit.loc[wave,'manual_levels']),
           'n_stops':len(pts),'nn_nominal':nval,'nominal_2opt':oval,'single_minimax_nominal':float(costs(single,nommat[None])[0]),
           'minimax_nominal':rval,'conventional_min_gain':gc,'single_min_gain':gs,'minimax_min_gain':gr,
           'conventional_gate':gc>=.01-TOL,'single_gate':gs>=.01-TOL,'minimax_gate':gr>=.01-TOL,
           'handling_cap':handling_cap(ref,bestcost),'handling_cap_over_nominal_nn':handling_cap(ref,bestcost)/nval,
           'dense_certificate_error':abs(dense_g-gr),'wide_min_gain':wide_gain,
           'minimax_seconds':elapsed,'single_iterations':ss,'second_iterations':ds})
        if audit.loc[wave,'primary']:
            tours.append({'waveNumber':int(wave),'horizontal_points':pts.tolist(),'nn':nn,'nominal_2opt':opt,
                          'single_minimax':single,'minimax':besttour,'corner_models':labels,
                          'nn_corner_costs':ref.tolist(),'minimax_corner_costs':bestcost.tolist()})
        if len(rows)%500==0:print('Routed',len(rows),'/',len(valid),'seconds',round(time.perf_counter()-start,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'route_decisions.csv',index=False)
    with (OUT/'primary_tours.jsonl').open('w') as f:
        for row in tours:f.write(json.dumps(row,separators=(',',':'))+'\n')
    return df

def aggregate(df):
    primary=df[df.primary].copy();base=primary.nn_nominal.sum()
    rows=[]
    for name,cost,gain in [('Nominal 2-opt','nominal_2opt','conventional_min_gain'),('Single-start minimax','single_minimax_nominal','single_min_gain'),('Two-start minimax','minimax_nominal','minimax_min_gain')]:
        eligible=primary[gain]>=.01-TOL
        rows.append({'method':name,'waves':len(primary),'ungated_reduction_pct':100*(base-primary[cost].sum())/base,
          'reversal_waves':int((primary[gain]<-TOL).sum()),'accepted_waves':int(eligible.sum()),'accepted_pct':100*eligible.mean(),
          'gated_reduction_pct':100*(primary.loc[eligible,'nn_nominal']-primary.loc[eligible,cost]).sum()/base})
    comparison=pd.DataFrame(rows);comparison.to_csv(OUT/'method_comparison.csv',index=False)
    threshold=[]
    for t in [0,.005,.01,.02,.05]:
        ok=primary.minimax_min_gain>=t-TOL
        threshold.append({'threshold_pct':100*t,'accepted_waves':int(ok.sum()),'accepted_pct':100*ok.mean(),
           'nominal_reduction_pct':100*(primary.loc[ok,'nn_nominal']-primary.loc[ok,'minimax_nominal']).sum()/base})
    pd.DataFrame(threshold).to_csv(OUT/'threshold_sensitivity.csv',index=False)
    cohorts=[]
    for name,co in [('fully_mapped',df),('manual_mapped',df[df.manual_levels]),('harmonized_primary',primary),('raw_size_primary',primary[primary.raw_line_match])]:
        den=co.nn_nominal.sum();ok=co.minimax_min_gain>=.01-TOL
        cohorts.append({'cohort':name,'waves':len(co),'nominal_2opt_reduction_pct':100*(den-co.nominal_2opt.sum())/den,
          'minimax_gated_reduction_pct':100*(co.loc[ok,'nn_nominal']-co.loc[ok,'minimax_nominal']).sum()/den,'accepted_pct':100*ok.mean()})
    pd.DataFrame(cohorts).to_csv(OUT/'cohort_sensitivity.csv',index=False)
    primary['nominal_gated']=primary.nominal_2opt.where(primary.conventional_gate,primary.nn_nominal)
    primary['minimax_gated']=primary.minimax_nominal.where(primary.minimax_gate,primary.nn_nominal)
    monthly=primary.groupby('month').agg(waves=('waveNumber','size'),nn=('nn_nominal','sum'),nominal=('nominal_2opt','sum'),robust=('minimax_gated','sum'),accepted=('minimax_gate','sum'))
    monthly['nominal_pct']=100*(monthly.nn-monthly.nominal)/monthly.nn;monthly['robust_pct']=100*(monthly.nn-monthly.robust)/monthly.nn;monthly.to_csv(OUT/'monthly.csv')
    primary['bucket']=pd.cut(primary.n_stops,[1,5,10,15,20,999],labels=['2-5','6-10','11-15','16-20','21+'])
    st=primary.groupby('bucket',observed=True).agg(waves=('waveNumber','size'),accepted=('minimax_gate','sum'));st['accepted_pct']=100*st.accepted/st.waves;st.to_csv(OUT/'complexity.csv')
    daily=primary.groupby('date')[['nn_nominal','nominal_2opt','nominal_gated','minimax_nominal','minimax_gated']].sum().to_numpy()
    rng=np.random.default_rng(SEED);idx=rng.integers(0,len(daily),size=(2000,len(daily)));sums=daily[idx].sum(axis=1)
    boot={key:[float(v) for v in np.quantile(100*(sums[:,0]-sums[:,j])/sums[:,0],[.025,.975])] for j,key in enumerate(['nn','nominal_2opt','nominal_gated','minimax','minimax_gated']) if j>0}
    diff=100*(sums[:,2]-sums[:,4])/sums[:,0];boot['gated_minimax_minus_gated_nominal_pp']=np.quantile(diff,[.025,.975]).tolist()
    boot['dates']=len(daily);boot['repetitions']=2000;boot['seed']=SEED
    (OUT/'bootstrap.json').write_text(json.dumps(boot,indent=2))
    accepted=primary[primary.minimax_gate]
    handling=[]
    for h in [0,.5,1,2,5]:
        ok=primary.handling_cap_over_nominal_nn>=h-TOL
        handling.append({'nontravel_H_over_nominal_nn':h,'eligible_waves':int(ok.sum()),'eligible_pct':100*ok.mean()})
    pd.DataFrame(handling).to_csv(OUT/'handling_sensitivity.csv',index=False)
    report={'primary_waves':len(primary),'nominal_nn_total':float(base),'methods':rows,'thresholds':threshold,'bootstrap':boot,
      'handling_cap_ratio_quantiles_among_accepted':{str(q):float(accepted.handling_cap_over_nominal_nn.quantile(q)) for q in [.25,.5,.75]},
      'expanded_interval_reversal_waves':int((primary.wide_min_gain<-TOL).sum()),
      'expanded_interval_1pct_accepted':int((primary.wide_min_gain>=.01-TOL).sum()),
      'expanded_interval_reversals_among_main_accepted':int(((primary.wide_min_gain<-TOL)&primary.minimax_gate).sum()),
      'dense_certificate_max_error':float(primary.dense_certificate_error.max()),
      'routing_seconds_quantiles':{str(q):float(primary.minimax_seconds.quantile(q)) for q in [.5,.95,1]},
      'maximum_horizontal_stops':int(primary.n_stops.max()),'minimum_horizontal_stops':int(primary.n_stops.min()),
      'primary_months':list(monthly.index),'handling_sensitivity':handling,
      'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'platform':platform.platform()},
      'nominal_costs':{'nominal_2opt':float(primary.nominal_2opt.sum()),'minimax':float(primary.minimax_nominal.sum()),'minimax_gated':float(primary.minimax_gated.sum())}}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    return report

def main():
    start=time.perf_counter();a,w,anchors,report=audit_data();d=analyze(a,w,anchors);summary=aggregate(d)
    (OUT/'run_metadata.json').write_text(json.dumps({'elapsed_seconds':time.perf_counter()-start,'anchors':anchors,'alpha_interval':INTERVAL,'source_sha256':report['source_sha256']},indent=2))
if __name__=='__main__':main()
