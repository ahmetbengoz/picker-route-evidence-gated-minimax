"""Cohort reconciliation and deterministic symmetric-tour searches."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source'/'Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company'
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)
TOL=1e-10
SIZE_MAP={float(k):k/10 for k in range(35,126,10)}
ANCHORS=('CC-08',)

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

def costs(tour,mats):
    path=np.asarray([0]+[int(i)+1 for i in tour]+[0]);return mats[:,path[:-1],path[1:]].sum(axis=1)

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
