"""Figures for the analytic frontier, practical projection bound and confirm results."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from control_model import HERE, SCENES, load
from geometry import graph_C

COLORS={'B':'#b45309','U':'#2878b5','F':'#0b3c5d','T':'#7346a6','N':'#6b7280',
        'R':'#33805f','D':'#be4b49','Q0':'#8c564b','A10':'#7a8f33','I2':'#d47b2d','C4':'#397b87'}
OUT=HERE/'figures'


def style():
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'grid.color':'#e5e7eb','grid.linewidth':.6,
                         'pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig,name):
    plt.rcParams['svg.hashsalt']='rotation-frontier-50'
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight',metadata={'Date':None})
    svg=OUT/f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',
                   encoding='utf8',newline='\n')
    fig.savefig(OUT/f'{name}.png',dpi=220,bbox_inches='tight')
    plt.close(fig)


def frontier():
    from theory_audit import schemes
    style();OUT.mkdir(exist_ok=True)
    c=schemes()
    radii=np.linspace(0,1,500)
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for name,(angles,p) in c.items():
        values=np.array([graph_C(angles,p,r) for r in radii])
        ax[0].step(radii,values,where='post',label=name)
    ax[0].axvline(1/np.sqrt(2),color='#111827',ls=':',lw=1)
    ax[0].axvline(np.sqrt(3)/2,color='#6b7280',ls='--',lw=1)
    ax[0].set(xlabel=r'Closed-disk radius $r$',ylabel=r'Worst successor mass $C(r)$',ylim=(-.02,1.02))
    ax[0].legend(frameon=False,fontsize=7,ncol=2)
    normalized={'T_uniform':np.sqrt(3)/2,'U_uniform':np.sqrt(.5),'F_p045':np.sqrt(.5),
                'A10':np.sqrt(.5),'Q0':np.sqrt(.5)}
    from geometry import beta_q
    bhalf={name: beta_q(angles,p,.5) for name,(angles,p) in c.items()}
    names=(('U_uniform','U, F, A10'),('T_uniform','T'),('Q0','Q0'))
    for name,label in names:
        ax[1].scatter(normalized[name],bhalf[name],s=35,color='#0b3c5d')
        ax[1].annotate(label,(normalized[name],bhalf[name]),xytext=(4,4),textcoords='offset points')
    g=np.linspace(0,1,251)
    ax[1].plot(g,np.sqrt(1-g*g),c='#6b7280',lw=1,ls='--',label='Upper bound')
    ax[1].set(xlim=(0,1.06),ylim=(-.04,1.02),xlabel=r'Normalized worst residual margin $g$',
              ylabel=r'Lower closed $1/2$-quantile radius $\beta_{1/2}$')
    ax[1].legend(frameon=False,fontsize=7,ncol=2,loc='lower left')
    fig.tight_layout();save(fig,'geometry_frontier')


def design_plot():
    rows=list(csv.DictReader((HERE/'tables/design_objective_grid.csv').open(encoding='utf8')))
    p=np.array([float(r['p']) for r in rows])
    keys=('Phi_plus','Phi_minus','Psi_minus')
    style();fig,ax=plt.subplots(1,3,figsize=(9,2.8))
    for axis,key in zip(ax,keys):
        axis.plot(p,[float(r[key]) for r in rows],color='#0b3c5d',lw=1.6)
        axis.set(xlabel=r'Opposite-transition probability $p$',ylabel=key)
        axis.axvline(.45,color='#b45309',ls=':',lw=1)
    for key,item in json.loads((HERE/'tables/design_objective_summary.json').read_bytes())['relative_designs'].items():
        for axis in ax: axis.axvline(item['p'],color='#33805f' if key=='Phi_minus' else '#7346a6',ls='--',lw=.8)
    fig.tight_layout();save(fig,'information_objectives')


def bounds_plot(edge_rows):
    model=load();style();fig,axes=plt.subplots(3,2,figsize=(9,8),sharex=True)
    colors={0:'#b45309',-45:'#2878b5',45:'#7346a6'}
    for edge,(receiver,sender) in enumerate(model.links):
        axis=axes.flat[edge]
        for angle in (0,-45,45):
            rows=[r for r in edge_rows if r['arm']=='F' and int(r['sender'])==sender and int(r['angle'])==angle
                  and r['waveform']=='plus' and int(r['packet'])<=60]
            rows=rows[:60]
            axis.plot(np.arange(1,61),[float(r['empirical']) for r in rows],color=colors[angle],lw=1,label=f'{angle}° observed')
            axis.plot(np.arange(1,61),[float(r['cumulative_detect_lower']) for r in rows],color=colors[angle],ls='--',lw=1,label=f'{angle}° bound')
        axis.axvspan(.5,3.5,color='#f3f4f6',zorder=-2)
        axis.set_title(f'{sender}→{receiver}',loc='left',fontsize=9)
        axis.set_ylabel('Detection probability')
        axis.set_ylim(-.03,1.03)
    axes[-1,0].set_xlabel('Attacked packet');axes[-1,1].set_xlabel('Attacked packet')
    axes[0,0].legend(frameon=False,fontsize=6,ncol=2)
    fig.tight_layout();save(fig,'packet_bounds')


def comparison_plot(main_rows,contrast_rows,edge_rows):
    style();OUT.mkdir(exist_ok=True)
    arms=['N','B','I2','C4','T','Q0','A10','U','F','R','D']
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
    for sign,ax in enumerate(axes):
        for arm in arms:
            row=next(row for row in main_rows if row['arm']==arm and row['waveform']==('plus','minus')[sign])
            early=float(row['detect_3'])*100
            ax.bar(arm,early,color=COLORS.get(arm,'#777'),alpha=.88)
            ax.text(arm,early+1,f'{early:.1f}',ha='center',va='bottom',fontsize=6,rotation=90)
        ax.set_ylim(0,110);ax.set_title(('Frozen waveform','Alternating-sign waveform')[sign])
        ax.set_ylabel('Per-link hit by packet 3 (%)');ax.tick_params(axis='x',rotation=45)
    fig.tight_layout();save(fig,'confirmed_early_detection')
    methods=['B','T','U','F','R','D','N']
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    for sign,axis in enumerate(axes):
        for y,arm in enumerate(methods):
            row=next(r for r in main_rows if r['arm']==arm and r['waveform']==('plus','minus')[sign])
            val=float(row['attack60'])
            axis.scatter(val,y,color=COLORS[arm],s=24)
            axis.text(val,y+.12,f'{val:.3g}',fontsize=6)
        axis.set_yticks(np.arange(len(methods)),methods)
        axis.set_xscale('log')
        axis.set_xlabel('Attack-window five-receiver MSE');axis.set_title(('Frozen','Alternating sign')[sign])
    fig.tight_layout();save(fig,'confirmed_attack_mse')
    bounds_plot(edge_rows)


def produce(far,main,contrasts,edge_rows):
    frontier();design_plot();comparison_plot(main,contrasts,edge_rows)
