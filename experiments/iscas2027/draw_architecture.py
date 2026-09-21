#!/usr/bin/env python3
"""Vector architecture: mutable expert residency with stable captured execution."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
P=Path(__file__).resolve().parents[1]
def architecture():
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(3.5,3.5));ax.set(xlim=(0,100),ylim=(0,108));ax.axis('off')
    ink='#25394b';blue='#e9f1f8';green='#e6f3ec';orange='#fff0d9'
    def text(x,y,s,size=7.2,weight='normal',color=ink):
        ax.text(x,y,s,fontsize=size,ha='center',va='center',weight=weight,color=color,linespacing=1.25)
    def box(x,y,w,h,s,fc='white',size=7.2):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=1.3',facecolor=fc,edgecolor=ink,linewidth=.65))
        if s:text(x+w/2,y+h/2,s,size)
    def arrow(a,b,style='-',color=ink):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=7,linewidth=.75,linestyle=style,color=color,shrinkA=1,shrinkB=1))
    box(4,65,93,41,'',blue)
    text(50.5,101.5,'OUTSIDE GRAPH  |  before replay',7.4,'bold')
    box(8,82,38,14,'1  Count decode routes\nEMA-LFU selection',size=7)
    box(55,82,38,14,'2  Bound replacement\nMargin + cooldown',size=7)
    arrow((46,89),(55,89))
    box(8,67.5,38,11,'4  Publish slot map\nin stream order',size=7)
    box(55,67.5,38,11,'3  Copy weights\nto spare slots',size=7)
    arrow((74,82),(74,78.5));arrow((55,73),(46,73))
    box(4,46,93,15,'',fc='#f4f5f6')
    text(50.5,57.5,'FIXED ADDRESSES, MUTABLE CONTENTS',7.1,'bold')
    text(27,51,'Layer-expert slot map',7)
    text(74,51,'K active + M spare slots',7)
    arrow((27,67.5),(27,61));arrow((74,67.5),(74,61))
    box(4,1,93,41,'',green)
    text(50.5,37.5,'CAPTURED GRAPH  |  next decode replay',7.1,'bold')
    box(22,27.5,57,6.5,'Route IDs + slot lookup',size=7)
    arrow((50.5,46),(50.5,42))
    box(8,11.5,38,11,'CPU misses (callbacks)\n4 NUMA x 20 workers',orange,size=6.6)
    box(55,11.5,38,11,'NPU: resident\nPacked W4 experts',size=7)
    arrow((33,27.5),(27,22.5));arrow((68,27.5),(74,22.5))
    text(50.5,17,'||',8.5,'bold')
    text(50.5,5.7,'Join CPU + H2D + add outputs',7)
    arrow((27,11.5),(34,7.7));arrow((74,11.5),(67,7.7))
    # Feedback stays outside all boxes; accumulated routes feed the next policy window.
    ax.plot([8,1.5,1.5,8],[17,17,89,89],color=ink,linewidth=.65,linestyle=(0,(2,2)))
    arrow((1.5,89),(8,89),style='--')
    fig.subplots_adjust(left=.01,right=.99,bottom=.005,top=.995)
    for ext in ('pdf','svg','png'):
        fig.savefig(P/f'figures/architecture.{ext}',dpi=220)
    plt.close(fig)
if __name__=='__main__':architecture()
