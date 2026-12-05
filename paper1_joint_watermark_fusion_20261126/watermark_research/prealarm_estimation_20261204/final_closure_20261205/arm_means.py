"""Path-cluster bootstrap intervals for arm means shown in the report."""
import csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
rng=np.random.default_rng(2026120521);B=20000
def load(name):
 with (HERE/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def ci(x,cluster):
 x=np.asarray(x,float);cluster=np.asarray(cluster);gs=np.unique(cluster);out=np.zeros(B)
 for g in gs:
  a=x[cluster==g]
  for start in range(0,B,100):
   m=min(100,B-start);ix=rng.integers(0,len(a),(m,len(a)));out[start:start+m]+=a[ix].mean(1)/len(gs)
 return np.quantile(out,[.025,.975])
def save(rows):
 with (HERE/"arm_mean_intervals.csv").open("w",newline="",encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
def main():
 rows=[]
 for name in ("periodic_paths.csv","unwatermarked_paths.csv","codebook_modelmatched_paths.csv","codebook_paired_paths.csv"):
  data=load(name)
  for mode in sorted(set(r["mode"] for r in data)):
   category="method" if "method" in data[0] else "codebook"
   for meth in sorted(set(r.get(category,"") for r in data if r["mode"]==mode)):
    subset=[r for r in data if r["mode"]==mode and r.get(category,"")==meth]
    if not subset:continue
    for metric in ["early3_edge","mse12","node0_mse","B0_mse12","Online_mse12","node0","unwatermarked_full","B0_full","Online_full",
                   "unwatermarked_node0","unwatermarked_peak","B0_peak","Online_peak","gated_link_updates"]:
     if metric not in subset[0] or not subset[0][metric]:continue
     v=np.array([float(r[metric]) for r in subset]);cl=np.array([int(r["scene"]) for r in subset])
     lo,hi=ci(v,cl);rows.append(dict(file=name,mode=mode,method=meth,metric=metric,n=len(v),
          mean=v.mean(),lo=lo,hi=hi))
 data=load("dropout_paths.csv")
 for rate in sorted(set(r["rate"] for r in data)):
  subset=[r for r in data if r["rate"]==rate]
  for metric in ["B0_mse12","online_mse12","online_node0","first3_edge","first4_edge","drop_rate","online_scalars"]:
   v=np.array([float(r[metric]) for r in subset]);cl=np.array([int(r["scene"]) for r in subset])
   lo,hi=ci(v,cl);rows.append(dict(file="dropout_paths.csv",mode="loss"+rate,method="",metric=metric,n=len(v),
       mean=v.mean(),lo=lo,hi=hi))
 save(rows);print("rows",len(rows))
if __name__=="__main__":main()
