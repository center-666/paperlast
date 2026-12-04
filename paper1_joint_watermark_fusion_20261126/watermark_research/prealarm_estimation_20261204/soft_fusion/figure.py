"""Plot paired development contrasts and warning-zone coverage from the exported summaries."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def main():
    main_ci={r["compare"]:r for r in rows("paired_contrasts.csv") if r["metric"]=="mse" and r["block"]=="1"}
    check=json.loads((OUT/"history_ablation.json").read_bytes())
    r=main_ci["A2-A1"]
    intervals=[[float(r[k]) for k in ("relative","relative_lo","relative_hi")],
               check["A2_vs_fake_relative_ci"],check["A2_vs_score_only_108_relative_ci"],check["A2_vs_pooled_relative_ci"]]
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"pdf.fonttype":42})
    fig,(a,b)=plt.subplots(1,2,figsize=(9,2.9),layout="constrained",gridspec_kw={"width_ratios":[1.08,1]})
    for i,(value,lo,hi) in enumerate(intervals):
        a.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt="o",capsize=3,color="#185b83")
    a.axvline(0,lw=1,ls="--",color="#777777");a.grid(axis="x",alpha=.22)
    a.set_yticks(range(4),["Base score table","Unrelated labels","Equal-size score table","History averaged out"])
    a.invert_yaxis();a.set_xlabel("A2 minus comparator: relative MSE (%)")
    a.set_title("Increment from using the realized history")
    eligible=[r for r in rows("early_gray_coverage.csv") if int(r["high_miss3"])>0]
    for i,r in enumerate(eligible):
        n=int(r["high_miss3"]); g=int(r["gray_by_2"])
        b.barh(i,g/n,color="#185b83");b.barh(i,1-g/n,left=g/n,color="#d5dee5")
        b.text(.5*g/n,i,f"{g}/{n}",ha="center",va="center",color="white")
        b.text((1+g/n)/2,i,f"{n-g}/{n}",ha="center",va="center",color="#23303a")
    b.set(yticks=range(len(eligible)),yticklabels=[f"{int(r['angle']):+d}°" for r in eligible],
          xlim=(0,1),xticks=[0,.5,1],xticklabels=["0%","50%","100%"],
          xlabel="High-potential-damage pairs still undetected at packet 3",
          title="Entered the gray zone by packet 2")
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color="#185b83",label="Entered"),Patch(color="#d5dee5",label="Below zone")],
             loc="lower center",bbox_to_anchor=(.5,-.56),ncol=2,frameon=False)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
    for fmt in ["pdf","png"]:
        fig.savefig(OUT/f"history_increment.{fmt}",dpi=180,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__":
    main()

