"""Create the requested 2x2 paired-sensitivity figure and plot-data CSV."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
HERE=Path(__file__).parent
rng=np.random.default_rng(2026120519)
B=5000

def load():
    with (HERE/"sensitivity_paths.csv").open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def resample(rows,col,clustered):
    values=np.array([float(r[col]) for r in rows])
    if clustered:
        strata=sorted({int(r["scene"]) for r in rows})
        means=[]
        for g in strata:
            x=np.array([float(r[col]) for r in rows if int(r["scene"])==g])
            idx=rng.integers(0,len(x),(B,len(x)))
            means.append(x[idx].mean(1))
        sim=np.mean(means,axis=0)
    else:
        ix=rng.integers(0,len(values),(B,len(values)))
        sim=values[ix].mean(1)
    return float(values.mean()),np.quantile(sim,[.025,.975])
def group(data,fam,mode,param,metric):
    return [r for r in data if r["family"]==fam and r["mode"]==mode and
            r["metric"]==metric and float(r["parameter"])==param]
def main():
    data=load();plotrows=[]
    fig,axes=plt.subplots(2,2,figsize=(11,8.2),constrained_layout=True)
    gammas=[.3,.4,.5,.6,.7]
    for col,label,color in [("B0","B0","#3569a8"),("OnlineGuard","Directional projection","#d17a22")]:
        means=[];low=[];high=[]
        for g in gammas:
            r=group(data,"protection","exact",g,"first4")
            m,ci=resample(r,col,True);means.append(m);low.append(ci[0]);high.append(ci[1])
            plotrows.append(dict(panel="protection",parameter=g,method=label,metric="first4_mse",mean=m,lo=ci[0],hi=ci[1]))
        axes[0,0].plot(gammas,means,marker="o",label=label,color=color)
        axes[0,0].fill_between(gammas,low,high,color=color,alpha=.15)
    axes[0,0].set(title="(a) Attack MSE over first four updates",xlabel="Protection threshold / alarm threshold",
                  ylabel="Five-node MSE")
    axes[0,0].legend(frameon=False)
    for col,label,color in [("A0","Original alarm gate","#555555"),("B0","B0","#3569a8"),
                            ("OnlineGuard","Directional projection","#d17a22")]:
        means=[];low=[];high=[]
        for g in gammas:
            r=group(data,"protection","healthy",g,"node0_health")
            m,ci=resample(r,col,False);means.append(m);low.append(ci[0]);high.append(ci[1])
            plotrows.append(dict(panel="health",parameter=g,method=label,metric="node0_mse",mean=m,lo=ci[0],hi=ci[1]))
        axes[0,1].plot(gammas,means,marker="o",label=label,color=color)
        axes[0,1].fill_between(gammas,low,high,color=color,alpha=.12)
    axes[0,1].set(title="(b) Healthy node 0 MSE, updates 20–149",
                  xlabel="Protection threshold / alarm threshold",ylabel="Node 0 MSE")
    axes[0,1].legend(frameon=False,fontsize=8)
    for ax,family,values,title,xlabel in [
        (axes[1,0],"amplitude",[.5,1.,2.],"(c) Attack-amplitude sensitivity","Attack amplitude multiplier"),
        (axes[1,1],"measurement_noise",[.7,1.,1.5],"(d) Measurement-noise sensitivity","Measurement-noise covariance multiplier")]:
        for col,label,color in [("B0","B0","#3569a8"),("OnlineGuard","Directional projection","#d17a22")]:
            means=[];low=[];high=[]
            for v in values:
                r=group(data,family,"exact",v,"full12")
                m,ci=resample(r,col,True);means.append(m);low.append(ci[0]);high.append(ci[1])
                plotrows.append(dict(panel=family,parameter=v,method=label,metric="full12_mse",mean=m,lo=ci[0],hi=ci[1]))
            ax.plot(values,means,marker="o",label=label,color=color)
            ax.fill_between(values,low,high,color=color,alpha=.15)
        ax.set(title=title,xlabel=xlabel,ylabel="Five-node 12-update MSE")
        ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.savefig(HERE/"sensitivity_2x2.png",dpi=240)
    fig.savefig(HERE/"sensitivity_2x2.pdf")
    with (HERE/"sensitivity_plot_data.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=plotrows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(plotrows)
    plt.close(fig)
    print("wrote figure and",len(plotrows),"data rows")
if __name__=="__main__":main()
