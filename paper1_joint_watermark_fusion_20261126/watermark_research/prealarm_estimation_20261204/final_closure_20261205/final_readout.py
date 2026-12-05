"""Paired path-level summaries for closure add-ons."""
import csv
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_confirmation_20261205"))
import numpy as np
HERE=Path(__file__).parent
RNG=np.random.default_rng(2026120517)
NBOOT=20000

def loadcsv(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(name,rows):
    if not rows:return
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
def boot(x,clusters):
    x=np.asarray(x,float);clusters=np.asarray(clusters); groups=np.unique(clusters)
    out=np.zeros(NBOOT)
    for g in groups:
        v=x[clusters==g]
        for lo in range(0,NBOOT,100):
            n=min(100,NBOOT-lo);idx=RNG.integers(0,len(v),(n,len(v)))
            out[lo:lo+n]+=v[idx].mean(1)/len(groups)
    return out
def boot_pair(a,b,clusters):
    a=np.asarray(a,float);b=np.asarray(b,float);clusters=np.asarray(clusters)
    groups=np.unique(clusters);aa=np.zeros(NBOOT);bb=np.zeros(NBOOT)
    for g in groups:
        ix0=np.flatnonzero(clusters==g);n0=len(ix0)
        for lo in range(0,NBOOT,100):
            n=min(100,NBOOT-lo);ix=RNG.integers(0,n0,(n,n0))
            aa[lo:lo+n]+=a[ix0][ix].mean(1)/len(groups)
            bb[lo:lo+n]+=b[ix0][ix].mean(1)/len(groups)
    return aa,bb
def ci(x):return float(np.quantile(x,.025)),float(np.quantile(x,.975))
def row(scenario,metric,n,mean,low,high,reference="",method="",diff="",dlo="",dhi="",relative="",rlo="",rhi="",note=""):
    return dict(scenario=scenario,metric=metric,paths=n,mean=mean,lo=low,hi=high,
                reference=reference,method=method,paired_difference=diff,difference_lo=dlo,
                difference_hi=dhi,relative_pct=relative,relative_lo=rlo,relative_hi=rhi,note=note)

def paired_block(out,scenario,metric,a,b,clusters,ref,method):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b
    boot_a,boot_b=boot_pair(a,b,clusters);boot_d=boot_a-boot_b
    rel=100*(a.mean()/b.mean()-1)
    relboot=100*(boot_a/boot_b-1)
    lo,hi=ci(boot_d);rl,rh=ci(relboot)
    out.append(row(scenario,metric,len(a),float(a.mean()),*ci(boot_a),ref,method,float(d.mean()),lo,hi,
                   float(rel),rl,rh,"difference is method minus reference"))

def main():
    out=[]
    # Protection-factor scan and amplitude/noise scans.
    sens=loadcsv("sensitivity_paths.csv")
    for g in (.30,.40,.50,.60,.70):
        at=[r for r in sens if r["family"]=="protection" and r["mode"]=="exact" and float(r["parameter"])==g]
        cl=np.array([int(r["scene"]) for r in at])
        paired_block(out,f"gamma={g:.2f}","attacked_first4", [float(r["OnlineGuard"]) for r in at],
                     [float(r["B0"]) for r in at],cl,"B0","OnlineGuard")
        h=[r for r in sens if r["family"]=="protection" and r["mode"]=="healthy" and float(r["parameter"])==g]
        cl=np.zeros(len(h),int)
        paired_block(out,f"gamma={g:.2f}","healthy_node0_vs_A0",[float(r["OnlineGuard"]) for r in h],
                     [float(r["A0"]) for r in h],cl,"A0","OnlineGuard")
    for fam,values in [("amplitude",(.5,1.,2.)),("measurement_noise",(.7,1.,1.5))]:
        for v in values:
            rows=[r for r in sens if r["family"]==fam and float(r["parameter"])==v]
            cl=np.array([int(r["scene"]) for r in rows])
            paired_block(out,f"{fam}={v:g}","full12",[float(r["OnlineGuard"]) for r in rows],
                         [float(r["B0"]) for r in rows],cl,"B0","OnlineGuard")
    # Packet drop comparison against zero-drop paths, retaining the original path ID.
    drop=loadcsv("dropout_paths.csv")
    archive=np.load(Path(__file__).parents[1]/"directional_confirmation_20261205"/"new_paths.npz",allow_pickle=False)
    code=loadcsv("codebook_paired_paths.csv")
    codeindex={(int(r["scene"]),int(r["path"])):r for r in code
               if r["mode"]=="exact" and r["codebook"]=="axial"}
    for rate in (.05,.10):
        rows=[r for r in drop if float(r["rate"])==rate]
        cl=np.array([int(r["scene"]) for r in rows])
        zero_b=[];zero_on=[];zero_early=[]
        for r in rows:
            ix=int(r["scene"])*512+int(r["path"])
            zero_b.append(archive["exact_B0"][ix].mean())
            zero_on.append(archive["exact_OnlineGuard"][ix].mean())
            zero_early.append(float(codeindex[(int(r["scene"]),int(r["path"]))]["early3_edge"]))
        zero_b=np.asarray(zero_b);zero_on=np.asarray(zero_on);zero_early=np.asarray(zero_early)
        paired_block(out,f"packet_loss={rate:g}","Online_full12_vs_zero_loss",
                     [float(r["online_mse12"]) for r in rows],zero_on,cl,"zero-loss","drop")
        paired_block(out,f"packet_loss={rate:g}","B0_full12_vs_zero_loss",
                     [float(r["B0_mse12"]) for r in rows],zero_b,cl,"zero-loss","drop")
        paired_block(out,f"packet_loss={rate:g}","early3_edge_vs_zero_loss",
                     [float(r["first3_edge"]) for r in rows],
                     [float(r["zero_first3_edge"]) for r in rows],cl,"zero-loss","drop")
        paired_block(out,f"packet_loss={rate:g}","early4_edge_vs_zero_loss",
                     [float(r["first4_edge"]) for r in rows],
                     [float(r["zero_first4_edge"]) for r in rows],cl,"zero-loss","drop")
        for metric in ("first3_edge","first4_edge","drop_rate","online_scalars"):
            vals=np.array([float(r[metric]) for r in rows])
            b=boot(vals,cl);out.append(row(f"packet_loss={rate:g}",metric,len(vals),float(vals.mean()),*ci(b)))
        sync=sum(int(r["sync_errors"]) for r in rows)
        out.append(row(f"packet_loss={rate:g}","key_sync_errors",len(rows),sync,0.,0.,
                       note="Index-key lookup by original packet sequence; drop consumes its slot."))
    # Periodic and adversarial pre-cancellation conditions.
    try: per=loadcsv("periodic_paths.csv")
    except FileNotFoundError:per=[]
    if per:
        for mode in ("exact","j10","stop"):
            names=sorted({r["method"] for r in per if r["mode"]==mode})
            for metric in ("early3_edge","B0_mse12","Online_mse12","node0","B0_step7","Online_step7"):
                ref=[r for r in per if r["mode"]==mode and r["method"]=="markov_blind"]
                for name in names:
                    if name=="markov_blind":continue
                    other=[r for r in per if r["mode"]==mode and r["method"]==name]
                    lookup={(int(r["scene"]),int(r["path"])):r for r in other}
                    refmap={(int(r["scene"]),int(r["path"])):r for r in ref}
                    ids=sorted(set(lookup)&set(refmap))
                    a=np.array([float(lookup[i][metric]) for i in ids]);b=np.array([float(refmap[i][metric]) for i in ids])
                    cl=np.array([i[0] for i in ids])
                    paired_block(out,f"periodic_{mode}",metric,a,b,cl,"Markov-blind",name)
        h=loadcsv("periodic_health.csv")
        for name in ("markov_FWER","periodic_FWER"):
            x=np.array([int(r[name]) for r in h]);b=boot(x,np.zeros(len(x),int))
            out.append(row("periodic_health",name,len(x),float(x.mean()),*ci(b)))
    # No-watermark innovation-gated robust estimator.
    try: robust=loadcsv("unwatermarked_paths.csv")
    except FileNotFoundError:robust=[]
    if robust:
        for mode in ("exact","j10","stop"):
            rows=[r for r in robust if r["mode"]==mode];cl=np.array([int(r["scene"]) for r in rows])
            for metric,cand,ref in [("full12","unwatermarked_full","B0_full"),
                                    ("full12_online","unwatermarked_full","Online_full"),
                                    ("node0","unwatermarked_node0","B0_node0"),
                                    ("peak","unwatermarked_peak","B0_peak")]:
                paired_block(out,mode,metric,[float(r[cand]) for r in rows],
                             [float(r[ref]) for r in rows],cl,ref,cand)
        h=[r for r in robust if r["mode"]=="healthy"]
        cl=np.zeros(len(h),int)
        paired_block(out,"unwatermarked_healthy","node0_cost",
                     [float(r["unwatermarked_node0"]) for r in h],
                     [float(r["unwatermarked_nogate_node0"]) for r in h],cl,"no-gate","NIS-gate")
        paired_block(out,"unwatermarked_healthy","five_node_cost",
                     [float(r["unwatermarked_full"]) for r in h],
                     [float(r["unwatermarked_nogate_full"]) for r in h],cl,"no-gate","NIS-gate")
        for metric in ("unwatermarked_node0","B0_node0","Online_node0"):
            x=np.array([float(r[metric]) for r in h]);b=boot(x,np.zeros(len(x),int))
            out.append(row("unwatermarked_healthy",metric,len(x),float(x.mean()),*ci(b)))
    save("FINAL_CLOSURE_SUMMARY.csv",out)
    print("rows",len(out))
if __name__=="__main__":main()
