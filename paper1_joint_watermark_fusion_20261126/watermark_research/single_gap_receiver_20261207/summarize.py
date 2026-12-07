"""Summaries and paired, scene-stratified bootstrap on whole physical paths."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv
import json
import math
import numpy as np
from coverage import HERE, write_csv

P=json.loads((HERE/"protocol.json").read_bytes())
METRICS=("usable_slots","opportunity","cum_edge_pod_t1","cum_edge_pod_t2","edge_pod","path_pod","mse4","mse12",
         "node0","path_alarm","health_withheld_received","protection_count","arrivals","triggers","eligible","updated")


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,mid-half), min(1.,mid+half)


def main():
    means,paired,changes,scenes,onset_paired=[],[],[],[],[]
    for role,source in (("healthy","healthy_evaluation"),("development","attack_development"),("confirmation","attack_confirmation")):
        with (HERE/(source+".csv")).open() as f:
            rows=list(csv.DictReader(f))
        for rate in P["dropout_rates"]:
            for mode in ("calibrated","frozen"):
                arms=[]
                for arm in ("full","single_gap"):
                    pick=sorted((r for r in rows if float(r["rate"])==rate and r["mode"]==mode and r["arm"]==arm),
                                key=lambda r:(int(r["scene"]),int(r["path"])))
                    arms.append(pick)
                ids=[[(int(r["scene"]),int(r["path"])) for r in g] for g in arms]
                assert ids[0]==ids[1] and len(set(ids[0]))==len(ids[0])
                labels=np.array([s for s,_ in ids[0]])
                a,b=(np.array([[float(r[m]) for m in METRICS] for r in g]) for g in arms)
                old,new=(np.array([int(r["hit_bits"]) for r in g]) for g in arms)
                gains=np.array([int(v).bit_count() for v in new & ~old])
                losses=np.array([int(v).bit_count() for v in old & ~new])
                np.testing.assert_allclose(b[:,METRICS.index("edge_pod")]-a[:,METRICS.index("edge_pod")],(gains-losses)/6,atol=1e-15)
                key=dict(role=role,mode=mode,rate=rate)
                n=len(old)
                for arm,values in (("full",a),("single_gap",b)):
                    for i,metric in enumerate(METRICS):
                        col=values[:,i]
                        lo,hi=wilson(int(col.sum()),n) if metric in ("path_alarm","path_pod") else ("","")
                        means.append(dict(**key,arm=arm,metric=metric,n=n,mean=col.mean(),low95=lo,high95=hi))
                    for s in np.unique(labels):
                        ix=labels==s
                        scenes.append(dict(**key,scene=s,arm=arm,paths=ix.sum(),
                              **{m:values[ix,i].mean() for i,m in enumerate(METRICS)}))
                delta=np.column_stack([b-a,gains/6,losses/6])
                metrics=(*METRICS,"old_miss_new_hit","old_hit_new_miss")
                B=P["bootstrap_replicates"]
                samples=np.zeros((B,len(metrics)))
                rng=np.random.default_rng(P["bootstrap_seed"])
                for s in np.unique(labels):
                    part=delta[labels==s]
                    for j in range(0,B,100):
                        take=min(100,B-j)
                        # Multinomial counts implement sampling whole paired paths with replacement.
                        counts=rng.multinomial(len(part),np.full(len(part),1/len(part)),size=take)
                        samples[j:j+take]+=counts@part/n
                lo,hi=np.quantile(samples,[.025,.975],axis=0)
                for i,metric in enumerate(metrics):
                    paired.append(dict(**key,metric=metric,n=n,estimate=delta[:,i].mean(),low95=lo[i],high95=hi[i]))
                for onset in ((50,65) if role != "healthy" else ()):
                    keep=np.array([s%2 == int(onset==65) for s in labels])
                    strata=[np.flatnonzero(keep & (labels==s)) for s in np.unique(labels[keep])]
                    for metric in ("opportunity","usable_slots","cum_edge_pod_t1","cum_edge_pod_t2","edge_pod","path_pod","mse4","mse12","node0","eligible","updated"):
                        ix=METRICS.index(metric)
                        effect=float(delta[keep,ix].mean())
                        boot=np.zeros(B)
                        for take in strata:
                            part=delta[take,ix]
                            boot+=part[rng.integers(0,len(part),size=(B,len(part)))].mean(1)/len(strata)
                        low,high=np.quantile(boot,[.025,.975])
                        onset_paired.append(dict(**key,onset=onset,metric=metric,estimate=effect,low95=low,high95=high,
                                                paths=n//2,scenes=3,bootstrap=B))
                for i,(metric,counts) in enumerate((("old_miss_new_hit",gains),("old_hit_new_miss",losses))):
                    changes.append(dict(**key,event=metric,count=int(counts.sum()),edge_paths=n*6,
                                   fraction=counts.mean()/6,low95=lo[len(METRICS)+i],high95=hi[len(METRICS)+i]))
                if rate==0:
                    np.testing.assert_array_equal(delta,0.)
    for name,data in (("summary.csv",means),("paired_contrasts.csv",paired),("detection_changes.csv",changes),
                      ("scene_means.csv",scenes),("onset_contrasts.csv",onset_paired)):
        write_csv(HERE/name,data)
    (HERE/"readout.json").write_text(json.dumps(dict(bootstrap=P["bootstrap_replicates"],seed=P["bootstrap_seed"],
        ci="percentile bootstrap of entire matched paths within fixed scenes; conditional on the calibrated thresholds",
        fwer_ci="Wilson on independent held-out paths",multiplicity="nominal unadjusted 95% intervals"),indent=2)+"\n")


if __name__=="__main__":
    main()
