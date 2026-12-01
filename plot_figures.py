#!/usr/bin/env python3
"""Regenerate four displayed figures from anonymized route-analysis CSV outputs.

Usage from supplementary ZIP root: python plot_figures.py
All modeled distance effects are computational, not observed field savings.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).parent
OUT=ROOT/'outputs'
FIG=ROOT/'figures';FIG.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(OUT/'wave_route_decisions.csv')
b=pd.read_csv(OUT/'robust_minimax_routes.csv')
m=b.merge(a[['waveNumber','month']],on='waveNumber',validate='one_to_one')
assert len(m)==5327
m['minimax_gate_length']=m.robust_opt_nominal.where(m.robust_gate,m.nominal_nn)
m['conventional_gate_length']=a.set_index('waveNumber').loc[m.waveNumber,'robust_distance'].to_numpy()

# Figure 1
fig,ax=plt.subplots(figsize=(12,2.4));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
items=['Source audit\nWMS-derived waves\n& storage codes',
       'Evidence gate\nQuantity matching\n& geocoding',
       'Nominal routing\nNearest neighbor\n& local 2-opt',
       '27-model stress\n3 anchors × 3 x-weights\n× 3 level penalties',
       'Risk-sensitive choice\nMinimax 2-opt\n+ 1% gate']
pos=[.015,.218,.421,.624,.827]
for x,t in zip(pos,items):
    ax.add_patch(FancyBboxPatch((x,.22),.156,.57,
        boxstyle='round,pad=0.012,rounding_size=0.03',
        transform=ax.transAxes,edgecolor='#404040',facecolor='#f4f4f4',linewidth=1))
    ax.text(x+.078,.505,t,ha='center',va='center',fontsize=9.4,transform=ax.transAxes)
for i in range(4):
    ax.annotate('',xy=(pos[i+1]-.01,.505),xytext=(pos[i]+.173,.505),
        xycoords='axes fraction',textcoords='axes fraction',
        arrowprops=dict(arrowstyle='->',lw=1.5))
fig.tight_layout();fig.savefig(FIG/'Figure1_Evidence_Gated_Workflow.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure 2
labels=['NN baseline','Nominal 2-opt','Nominal 2-opt\nwith 27-model gate',
        'Minimax 2-opt','Minimax 2-opt\nwith 27-model gate']
bas=float(m.nominal_nn.sum())
vals=[0,100*(bas-m.nominal_2opt.sum())/bas,
      100*(bas-m.conventional_gate_length.sum())/bas,
      100*(bas-m.robust_opt_nominal.sum())/bas,
      100*(bas-m.minimax_gate_length.sum())/bas]
assert abs(vals[1]-7.2970071875693225)<1e-8
fig,ax=plt.subplots(figsize=(8,4.7));bars=ax.barh(labels,vals)
ax.set_xlim(0,9);ax.set_xlabel('Nominal modeled coordinate-distance reduction (%)');ax.invert_yaxis()
for rect,v in zip(bars,vals):ax.text(v+.08,rect.get_y()+rect.get_height()/2,f'{v:.2f}%',va='center',fontsize=9)
fig.tight_layout();fig.savefig(FIG/'Figure2_Model_Comparison.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure 3
monthly=m.groupby('month').agg(NN=('nominal_nn','sum'),nominal=('nominal_2opt','sum'),
                               robust=('minimax_gate_length','sum'),waves=('waveNumber','size'))
monthly['nominal_pct']=100*(monthly.NN-monthly.nominal)/monthly.NN
monthly['robust_pct']=100*(monthly.NN-monthly.robust)/monthly.NN
fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(monthly.index,monthly.nominal_pct,'o-',label='Nominal 2-opt')
ax.plot(monthly.index,monthly.robust_pct,'s--',label='Minimax with gate')
ax.set_ylabel('Modeled reduction relative to NN (%)');ax.set_xlabel('2023 order month')
ax.tick_params(axis='x',labelrotation=40);ax.legend()
fig.tight_layout();fig.savefig(FIG/'Figure3_Monthly_Stability.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure S1
T=pd.DataFrame([{'threshold_pct':v, 'eligible_pct':100*float((m.robust_min_gain_pct>=v-1e-10).mean())}
                for v in [0,.5,1,2,5]])
fig,ax=plt.subplots(figsize=(7.1,4.4))
ax.plot(T.threshold_pct,T.eligible_pct,'o-');ax.set_xlabel('Minimum gain required under every scenario (%)')
ax.set_ylabel('Eligible waves (%)');ax.set_ylim(0,100)
fig.tight_layout();fig.savefig(FIG/'FigureS1_Gate_Threshold_Sensitivity.png',dpi=300,bbox_inches='tight');plt.close(fig)
print('Regenerated all four figures in',FIG)
