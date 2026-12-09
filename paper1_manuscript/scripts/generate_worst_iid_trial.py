"""Plot the maximum-IID-error realization replayed from the unified trials."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from manuscript_figure_style import COLORS,GRID,configure_plotting,METHOD_LABELS
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/final_phase_trials_20261208"
FIG=ROOT/"figures"
def main():
 configure_plotting()
 selection=json.loads((DATA/"FIG6_SELECTION.json").read_bytes())
 with (DATA/"FIG6_TRAJECTORY.csv").open(encoding="utf-8",newline="") as stream:
  rows=[r for r in csv.DictReader(stream) if selection["onset"]-10 <= int(r["tick"]) <= selection["stop"]+5]
 tick=[int(r["tick"]) for r in rows]
 iid=[max(float(r["iid_min_score"]),1e-8) for r in rows]
 weighted=[max(float(r["weighted_min_score"]),1e-8) for r in rows]
 yi=[max(float(r["iid_mse"]),1e-10) for r in rows]
 yw=[max(float(r["weighted_mse"]),1e-10) for r in rows]
 yc=[max(float(r["clean_mse"]),1e-10) for r in rows]
 k=int(selection["tick"]);p_iid=float(selection["iid_threshold"]);p_wt=float(selection["weighted_threshold"])
 fig,(top,bottom)=plt.subplots(2,1,figsize=(3.52,3.4),sharex=True,gridspec_kw={"height_ratios":[1,1.08]})
 fig.subplots_adjust(left=.17,right=.98,bottom=.12,top=.84,hspace=.15)
 top.plot(tick,weighted,color=COLORS["Weighted"],lw=1.5,label="Weighted no-repeat")
 top.plot(tick,iid,color="#D9822B",lw=1.3,label="IID axial")
 top.axhline(p_wt,color=COLORS["Weighted"],lw=.75,ls="--");top.axhline(p_iid,color="#D9822B",lw=.75,ls="--")
 top.axvline(selection["onset"],color="#85898D",lw=.58,ls=":");top.axvline(selection["stop"],color="#85898D",lw=.58,ls=":")
 top.axvline(k,color="#5F666B",lw=.62,ls=":")
 idx=tick.index(k);top.scatter([k],[iid[idx]],color="#D9822B",edgecolor="white",linewidth=.45,s=17,zorder=5)
 top.annotate(r"Threshold $\tau$",(tick[1],p_iid),xytext=(2,4),textcoords="offset points",color="#4B5358",fontsize=6.2,bbox=dict(fc="white",ec="none",pad=.4))
 link_label="Key repetition on $" + str(selection["sender"]) + r"\to " + str(selection["receiver"]) + "$ (" + r"$k=" + str(k) + r"$)"
 top.annotate(link_label,(k,iid[idx]),xytext=(-90,8),textcoords="offset points",arrowprops=dict(arrowstyle="->",lw=.65,color="#D9822B"),fontsize=6.1,bbox=dict(fc="white",ec="none",alpha=.9,pad=.65))
 top.set(yscale="log",xlim=(tick[0],tick[-1]),ylabel=r"Minimum link score $\min_e S_{e,k}$")
 bottom.plot(tick,yw,color=COLORS["Weighted"],lw=1.5,label=METHOD_LABELS["Weighted"]);bottom.plot(tick,yi,color="#D9822B",lw=1.3,label=METHOD_LABELS["IID"]);bottom.plot(tick,yc,color="black",lw=1,ls="--",label=METHOD_LABELS["Nominal"])
 bottom.axvline(selection["onset"],color="#85898D",lw=.58,ls=":",label="Attack onset");bottom.axvline(selection["stop"],color="#85898D",lw=.58,ls=":",label="Attack cessation");bottom.axvline(k,color="#5F666B",lw=.62,ls=":")
 bottom.scatter([k],[yi[idx]],color="#D9822B",edgecolor="white",s=15,zorder=5)
 bottom.set(yscale="log",xlim=(40,115),xlabel="Time step $k$",ylabel="Five-receiver MSE")
 handles,labels=bottom.get_legend_handles_labels()
 fig.legend(handles,labels,frameon=False,loc="upper center",ncol=3,fontsize=6.5,handlelength=1.45,columnspacing=.8)
 for ax in (top,bottom):
  ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",color=GRID,lw=.42)
 fig.savefig(FIG/"worst_iid_trial.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
if __name__=="__main__": main()
