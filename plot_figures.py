#!/usr/bin/env python3
"""Regenerate manuscript figures from computed tables only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from analysis import ROOT,OUT
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':400})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(FIG/(name+'.'+ext),dpi=400,bbox_inches='tight',facecolor='white')
 plt.close(fig)
fig,ax=plt.subplots(figsize=(5.9,5.1));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
items=[(.91,'Source workload\n9,707 generated picking waves'),(.72,'Reconcile product and size quantities\nMap codes and retain manual shelf levels'),(.53,'Primary cohort\n5,251 waves with at least two horizontal stops'),(.34,'Generate routes and certify six endpoints\nThree anchors and continuous α ∈ [0.5, 2]')]
for y,t in items:
 ax.add_patch(FancyBboxPatch((.1,y-.062),.80,.124,boxstyle='round,pad=0.01',facecolor='#f1f4f6',edgecolor='#455a64',lw=.8));ax.text(.5,y,t,ha='center',va='center',fontsize=9)
for i in range(len(items)-1):ax.annotate('',xy=(.5,items[i+1][0]+.075),xytext=(.5,items[i][0]-.075),arrowprops={'arrowstyle':'->','color':'#455a64'})
for x,t,col in [(.25,'Worst gain ≥ 1%\nAccept 2,239 waves','#e1efed'),(.75,'Worst gain < 1%\nRetain NN for 3,012 waves','#f4e9df')]:
 ax.add_patch(FancyBboxPatch((x-.215,.06),.43,.12,boxstyle='round,pad=.01',facecolor=col,edgecolor='#455a64',lw=.8));ax.text(x,.12,t,ha='center',va='center',fontsize=9);ax.annotate('',xy=(x,.19),xytext=(.5,.265),arrowprops={'arrowstyle':'->','color':'#455a64'})
save(fig,'Figure1_Workflow')
c=pd.read_csv(OUT/'method_comparison.csv');fig,ax=plt.subplots(figsize=(5.9,3.8));y=np.arange(3)
ax.barh(y-.18,c.ungated_reduction_pct,height=.33,label='Candidate on every wave',color='#98a6b0');ax.barh(y+.18,c.gated_reduction_pct,height=.33,label='After 1% certificate gate',color='#236c70')
for yy,uu,gg in zip(y,c.ungated_reduction_pct,c.gated_reduction_pct):
 ax.text(uu+.08,yy-.18,f'{uu:.2f}',va='center',fontsize=8);ax.text(gg+.08,yy+.18,f'{gg:.2f}',va='center',fontsize=8)
ax.set_yticks(y,['Nominal 2-opt','Single-start\nminimax','Two-start\nminimax']);ax.invert_yaxis();ax.set_xlim(0,8.5);ax.set_xlabel('Aggregate nominal coordinate-cost reduction (%)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.20),fontsize=8);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);fig.tight_layout();save(fig,'Figure2_Methods')
h=pd.read_csv(OUT/'handling_sensitivity.csv');fig,ax=plt.subplots(figsize=(5.9,3.7));ax.plot(h.nontravel_H_over_nominal_nn,h.eligible_pct,'o-',color='#236c70',lw=1.6)
for x,y in zip(h.nontravel_H_over_nominal_nn,h.eligible_pct):ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
ax.set_xlabel('Assumed common nontravel cost H / nominal NN cost');ax.set_ylabel('Waves meeting a 1% total-cost condition (%)');ax.set_ylim(0,50);ax.grid(alpha=.15);fig.tight_layout();save(fig,'Figure3_Handling')
m=pd.read_csv(OUT/'monthly.csv');fig,ax=plt.subplots(figsize=(5.9,3.7));x=np.arange(len(m));ax.plot(x,m.nominal_pct,'o-',color='#6d7f8a',label='Nominal 2-opt');ax.plot(x,m.robust_pct,'s--',color='#236c70',label='Two-start minimax with gate');ax.set_xticks(x,[t[-2:] for t in m.month]);ax.set_xlabel('2023 order month');ax.set_ylabel('Aggregate nominal reduction (%)');ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15);fig.tight_layout();save(fig,'FigureS1_Monthly')
t=pd.read_csv(OUT/'threshold_sensitivity.csv');fig,ax=plt.subplots(figsize=(5.9,3.7));ax.plot(t.threshold_pct,t.accepted_pct,'o-',color='#236c70');ax.set_xlabel('Minimum reduction over the entire interval (%)');ax.set_ylabel('Certificate eligibility (%)');ax.set_ylim(0,105);ax.grid(alpha=.15);fig.tight_layout();save(fig,'FigureS2_Threshold')
print('Generated five figures in PNG and vector PDF')
