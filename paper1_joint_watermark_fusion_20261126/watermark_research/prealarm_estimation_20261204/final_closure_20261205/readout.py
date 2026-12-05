"""Paired bootstrap tables for closure experiments."""
import csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
RNG=np.random.default_rng(2026120505)
NBOOT=20000

def read(name):
    with (HERE/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def save(name,rows):
    with (HERE/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
def boot_mean(values,clusters,groupids=None):
    values=np.asarray(values,float);clusters=np.asarray(clusters)
    if groupids is None:groupids=np.unique(clusters)
    out=np.empty(NBOOT)
    for lo in range(0,NBOOT,100):
        n=min(100,NBOOT-lo); accum=np.zeros(n)
        for g in groupids:
            x=values[clusters==g]
            ix=RNG.integers(0,len(x),size=(n,len(x)))
            accum+=x[ix].mean(1)/len(groupids)
        out[lo:lo+n]=accum
    return out
def boot_ratio(a,b,clusters,groupids=None):
    a=np.asarray(a,float);b=np.asarray(b,float);clusters=np.asarray(clusters)
    if groupids is None:groupids=np.unique(clusters)
    aa=np.zeros(NBOOT);bb=np.zeros(NBOOT)
    for g in groupids:
        ix0=np.flatnonzero(clusters==g);n0=len(ix0)
        for lo in range(0,NBOOT,100):
            n=min(100,NBOOT-lo);ix=RNG.integers(0,n0,(n,n0))
            aa[lo:lo+n]+=a[ix0][ix].mean(1)/len(groupids)
            bb[lo:lo+n]+=b[ix0][ix].mean(1)/len(groupids)
    return 100*(aa/bb-1)

def main():
    book=read("codebook_paired_paths.csv")
    bkrows=[]; idx={}
    for row in book:
        idx.setdefault((row["mode"],int(row["scene"]),row["codebook"]),[]).append(row)
    for mode in ("exact","j10"):
        for stat in ("mse12","node0_mse","early3_edge","early3_any"):
            base=[];diff=[];scenes=[];angles=[]
            for scene in range(6):
                a=idx[(mode,scene,"axial")];r=idx[(mode,scene,"rot45")]
                aa=np.array([float(x[stat]) for x in a]);rr=np.array([float(x[stat]) for x in r])
                base.extend(aa);diff.extend(rr-aa);scenes.extend([scene]*len(a))
                angles.extend([float(a[0]["angle"])]*len(a))
            base=np.array(base);diff=np.array(diff);scenes=np.array(scenes)
            means=boot_mean(base,scenes); ds=boot_mean(diff,scenes)
            relboots=boot_ratio(base+diff,base,scenes)
            bkrows.append(dict(mode=mode,metric=stat,paths=3072,axial=float(base.mean()),
                rot45=float(base.mean()+diff.mean()),rot45_minus_axial=float(diff.mean()),
                diff_lo=float(np.quantile(ds,.025)),diff_hi=float(np.quantile(ds,.975)),
                rel_pct=float(100*diff.mean()/base.mean()),
                rel_lo=float(np.quantile(relboots,.025)),rel_hi=float(np.quantile(relboots,.975)),
                fwer_lo="",fwer_hi=""))
            if stat in ("mse12","early3_edge"):
                for angle in (0.,-45.,45.):
                    mask=np.array(angles)==angle
                    scsel=scenes[mask]; bb=base[mask]; dd=diff[mask]
                    bm=boot_mean(bb,scsel,groupids=[2*i for i in range(3) if [0.,-45.,45.][i]==angle]+
                                 [2*i+1 for i in range(3) if [0.,-45.,45.][i]==angle])
                    gids=[2*i for i in range(3) if [0.,-45.,45.][i]==angle]+[2*i+1 for i in range(3) if [0.,-45.,45.][i]==angle]
                    db=boot_mean(dd,scsel,groupids=gids)
                    rb=boot_ratio(bb+dd,bb,scsel,groupids=gids)
                    bkrows.append(dict(mode=mode,metric=stat+"_angle_"+str(angle),paths=1024,
                        axial=float(bb.mean()),rot45=float((bb+dd).mean()),rot45_minus_axial=float(dd.mean()),
                        diff_lo=float(np.quantile(db,.025)),diff_hi=float(np.quantile(db,.975)),
                        rel_pct=float(100*dd.mean()/bb.mean()),rel_lo=float(np.quantile(rb,.025)),
                        rel_hi=float(np.quantile(rb,.975)),fwer_lo="",fwer_hi=""))
    for bookname in ("axial","rot45"):
        x=np.array([int(r["health_alarm"]) for r in book if r["mode"]=="healthy" and r["codebook"]==bookname])
        boot=boot_mean(x,np.zeros(len(x),int))
        bkrows.append(dict(mode="healthy",metric="full_path_FWER_"+bookname,paths=4096,
            axial=float(x.mean()),rot45=float(x.mean()),rot45_minus_axial=0.,diff_lo=0.,diff_hi=0.,
            rel_pct=0.,rel_lo=0.,rel_hi=0.,fwer_lo=float(np.quantile(boot,.025)),fwer_hi=float(np.quantile(boot,.975))))
    save("codebook_summary.csv",bkrows)
    # Generic path-paired bootstrap for remaining task results.
    out=[]
    for family,filename,metrics in [
        ("dropout","dropout_paths.csv",["first3_edge","first4_edge","B0_mse12","online_mse12","online_node0","online_scalars"]),
        ("periodic","periodic_paths.csv",["early3_edge","B0_mse12","Online_mse12","node0"]),
        ("sensitivity","sensitivity_paths.csv",["B0","OnlineGuard"]),
    ]:
        try: rows=read(filename)
        except FileNotFoundError:continue
        groups={}
        for r in rows:
            key=(r.get("rate",r.get("mode",r.get("family"))),r.get("parameter",""),r.get("method",""),r.get("metric",""))
            groups.setdefault(key,[]).append(r)
        for key,vals in groups.items():
            for col in metrics:
                if col not in vals[0] or not vals[0][col]:continue
                v=np.array([float(x[col]) for x in vals])
                if family=="sensitivity":
                    clu=np.array([int(x["scene"]) for x in vals])
                    g=np.unique(clu)
                elif "scene" in vals[0] and int(vals[0]["scene"])>=0:
                    clu=np.array([int(x["scene"]) for x in vals]);g=np.unique(clu)
                else:clu=np.zeros(len(vals),int);g=[0]
                b=boot_mean(v,clu,g)
                out.append(dict(family=family,group=str(key),metric=col,n=len(v),mean=v.mean(),
                                low=np.quantile(b,.025),high=np.quantile(b,.975)))
    if out:save("supplementary_summary.csv",out)
    print("wrote codebook_summary.csv",len(bkrows),"rows; supplementary",len(out))
if __name__=="__main__":main()
