"""Register each CSV axis to matching labelled CAD rack positions (inches)."""
import numpy as np
import pandas as pd
from analysis import ROOT,SOURCE

def register():
    labels=pd.read_csv(ROOT/'routing_layout'/'cad_level1_labels.csv')
    rack=pd.read_csv(SOURCE/'Storage_Location.csv').query('z==1')
    dup=labels.location.duplicated(keep=False)
    links=labels[~dup].merge(rack,left_on='location',right_on='originalLocation',validate='one_to_one')
    report={'matched_unique':len(links),'unmatched_level1':sorted(set(rack.originalLocation)-set(links.location)),
            'duplicate_codes':sorted(labels.loc[dup,'location'].unique().tolist())}
    coeff={}
    for axis in ['x','y']:
        inches='cad_'+axis+'_in'
        z=links.groupby(axis)[inches].median().sort_index()
        a=z.index.to_numpy();b=z.to_numpy()
        # Each coordinate line has the same influence, regardless of the number of labels.
        m,c=np.polyfit(a,b,1)
        mt,ct=np.polyfit(a[::2],b[::2],1)
        err=(b[1::2]-(mt*a[1::2]+ct))*.0254
        coeff[axis]=round(float(m*.0254),9)
        report[axis]={'gridlines':len(a),'holdout_n':len(err),'inches_per_unit':m,
            'intercept_in':c,'meters_per_unit':coeff[axis],'heldout_mae_m':abs(err).mean(),
            'heldout_max_m':abs(err).max(),'full_label_resid_p95_m':float(np.quantile(abs(links[inches]-m*links[axis]-c)*.0254,.95))}
    return coeff['x'],coeff['y'],report
