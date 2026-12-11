"""Standalone confirmation risk and signed-witness plots."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_platform import ARMS, HERE, SCENES


def main():
    folder=HERE/"confirmation"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    colors=("#506578","#b34f31","#42826e","#9467a5")
    labels=("Weighted + time","Weighted + dual","Passive joint history","Two-state + dual")
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    aligned=[]
    for scene,(_,onset) in enumerate(SCENES):
        with np.load(folder/f"scene_{scene}.npz") as data:
            aligned.append(data["mse"][:,:,onset-3:onset+12].mean(0))
    aligned=np.mean(aligned,axis=0)
    for arm in range(4):
        axes[0].plot(np.arange(-3,12),aligned[arm],color=colors[arm],label=labels[arm])
    axes[0].axvline(0,color=".6",lw=.7)
    axes[0].set(xlabel="Physical ticks from attack onset",ylabel="Five-receiver MSE")
    axes[0].legend(frameon=False,fontsize=7)
    rows=list(csv.DictReader((folder/"trials.csv").open(encoding="utf8")))
    for arm in range(4):
        values=np.sort([float(r["early_mse"]) for r in rows if r["arm"]==ARMS[arm]])
        axes[1].plot(values,np.arange(1,len(values)+1)/len(values),color=colors[arm])
    axes[1].set(xlabel="Three-tick path mean MSE",ylabel="Empirical cumulative probability")
    for arm in range(4):
        count=[]
        for scene,(_,onset) in enumerate(SCENES):
            with np.load(folder/f"scene_{scene}.npz") as data:
                rejected=(data["masks"][:,arm,:,None]&(1<<np.arange(6)))!=0
                count.append(rejected[:,onset+60:onset+70].mean(axis=(0,2)))
        axes[2].plot(np.arange(10),np.mean(count,axis=0),color=colors[arm])
    axes[2].set(xlabel="Physical ticks from first clean packet",ylabel="Rejected link fraction",ylim=(-.02,1.02))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder/"confirmation_risk.pdf",bbox_inches="tight")
    fig.savefig(folder/"confirmation_risk.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    traces=list(csv.DictReader((folder/"witness_traces.csv").open(encoding="utf8")))
    examples=list(dict.fromkeys(r["example"] for r in traces))
    fig,axes=plt.subplots(2,3,figsize=(11,5.5))
    for ax,name in zip(axes.flat,examples):
        group=[r for r in traces if r["example"]==name]
        origin=int(group[0]["stop"] if name.startswith("recovery") else group[0]["onset"])
        for arm in range(2):
            ax.plot([int(r["tick"])-origin for r in group],
                    [float(r[ARMS[arm]+"_mse"]) for r in group],color=colors[arm],label=labels[arm])
        ax.set(xlim=(-3,10),xlabel="Ticks from onset/stop",ylabel="MSE")
        ax.set_title(name.replace("_"," "),fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    axes.flat[0].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    fig.savefig(folder/"signed_witnesses.pdf",bbox_inches="tight")
    plt.close(fig)
    print("Standalone risk and signed-witness figures saved.")


if __name__=="__main__":
    main()
