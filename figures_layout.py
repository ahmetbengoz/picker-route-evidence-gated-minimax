"""Generate print-quality geometric reconstruction and a matched reversal example."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from analysis import ROOT, OUT
from aisle_network import read_network,DEPOT
from registration import register

DIR=ROOT/'figures';DIR.mkdir(exist_ok=True)
def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(DIR/(name+'.'+ext),dpi=350,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    support,access,idx,edges,_,_,_=read_network();mx,my,_=register()
    dep=np.array(support[DEPOT]);scale=np.array([mx,my])
    def physical(p):return (np.array(p)-dep)*scale
    fig,ax=plt.subplots(figsize=(6.3,4.35))
    rect=[Rectangle(physical((x-7.5,y-15)),15*mx,30*my) for x,y in access]
    ax.add_collection(PatchCollection(rect,facecolor='#e4e6e8',edgecolor='#b4babd',linewidth=.24))
    ax.add_collection(LineCollection([physical([a,b]) for a,b in edges],colors='#286875',linewidths=.8))
    pts=physical(list(support.values()))
    ax.scatter(*pts.T,s=8,c='#286875',zorder=3)
    ax.scatter(0,0,s=60,c='#b24721',marker='D',edgecolor='white',linewidth=.6,zorder=4)
    ax.annotate('CC-08  I/O',(0,0),xytext=(2,-5.7),fontsize=8.5,color='#8b3116',arrowprops=dict(arrowstyle='-',lw=.8,color='#8b3116'))
    ax.set_aspect('equal');ax.autoscale();ax.set_xlabel('Horizontal displacement from I/O (CAD-estimated m)');ax.set_ylabel('Vertical displacement (m)')
    ax.legend(handles=[Rectangle((0,0),1,1,fc='#e4e6e8',ec='#b4babd',label='Shelf footprint'),Line2D([0],[0],color='#286875',marker='.',label='Aisle centreline')],loc='lower right',frameon=False,fontsize=8)
    save(fig,'Fig1_Aisle_network')
    df=pd.read_csv(OUT/'layout_waves.csv').set_index('waveNumber')
    r=df.loc[42027];fig,ax=plt.subplots(figsize=(6.2,2.45))
    xpos=np.arange(2);width=.28
    for v,color,label,off in [('ref','#697d87','Fixed reference',-width/2),('planar','#b6532a','Candidate',width/2)]:
        values=[r[v+'_plane'],r[v+'_aisle']]
        bars=ax.bar(xpos+off,values,width=width,color=color,label=label)
        ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
    ax.set_xticks(xpos,['Shelf-coordinate model','Aisle network']);ax.set_ylim(0,145);ax.set_ylabel('Estimated route length (m)')
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False)
    save(fig,'Fig2_Reversal')
if __name__=='__main__':main()
