"""Bootstrap summary for the model-matched encoded-domain codebook contrast."""
import csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
rng=np.random.default_rng(2026120522);B=20000
def boot(x,gids):
 out=np.zeros(B)
 for g in np.unique(gids):
  a=x[gids==g]
  for lo in range(0,B,100):
   n=min(100,B-lo);ix=rng.integers(0,len(a),(n,len(a)))
   out[lo:lo+n]+=a[ix].mean(1)/len(np.unique(gids))
 return out
def boot_pair(a,b,gids):
 a=np.asarray(a);b=np.asarray(b);gids=np.asarray(gids);groups=np.unique(gids)
 aa=np.zeros(B);bb=np.zeros(B)
 for g in groups:
  ix0=np.flatnonzero(gids==g);n0=len(ix0)
  for lo in range(0,B,100):
   n=min(100,B-lo);ix=rng.integers(0,n0,(n,n0))
   aa[lo:lo+n]+=a[ix0][ix].mean(1)/len(groups)
   bb[lo:lo+n]+=b[ix0][ix].mean(1)/len(groups)
 return aa,bb
def main():
 rows=list(csv.DictReader((HERE/"codebook_modelmatched_paths.csv").open(encoding="utf8")))
 idx={}
 for x in rows:idx.setdefault((x["mode"],int(x["scene"]),x["codebook"]),[]).append(x)
 out=[]
 for mode in ("exact","j10"):
  for metric in ("mse12","node0_mse","early3_edge","early3_any"):
   a=[];b=[];scene=[];angle=[]
   for sc in range(6):
    x=idx[(mode,sc,"axial")];y=idx[(mode,sc,"rot45")]
    a.extend(float(z[metric]) for z in x);b.extend(float(z[metric]) for z in y)
    scene.extend([sc]*len(x));angle.extend([float(x[0]["angle"])]*len(x))
   a=np.array(a);b=np.array(b);scene=np.array(scene);d=b-a
   sa,sb=boot_pair(a,b,scene);sd=sb-sa
   out.append(dict(mode=mode,metric=metric,paths=len(a),axial=a.mean(),rot45=b.mean(),
        difference=d.mean(),difference_lo=np.quantile(sd,.025),difference_hi=np.quantile(sd,.975),
        relative_pct=100*(b.mean()/a.mean()-1),
        relative_lo=np.quantile(100*(sb/sa-1),.025),relative_hi=np.quantile(100*(sb/sa-1),.975)))
   if metric in ("mse12","early3_edge"):
    for ang in (0.,-45.,45.):
     m=np.array(angle)==ang;aa=a[m];bb=b[m];g=scene[m]
     sa,sb=boot_pair(aa,bb,g);sd=sb-sa
     out.append(dict(mode=mode,metric=f"{metric}_angle_{ang}",paths=len(aa),axial=aa.mean(),rot45=bb.mean(),
        difference=sd.mean(),difference_lo=np.quantile(sd,.025),difference_hi=np.quantile(sd,.975),
        relative_pct=100*(bb.mean()/aa.mean()-1),
        relative_lo=np.quantile(100*(sb/sa-1),.025),relative_hi=np.quantile(100*(sb/sa-1),.975)))
 with (HERE/"codebook_modelmatched_summary.csv").open("w",newline="",encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=out[0].keys(),lineterminator="\n");w.writeheader();w.writerows(out)
 print("saved",len(out))
if __name__=="__main__":main()
