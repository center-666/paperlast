"""Paired physical-path readout, with all phase and payload-resource strata retained."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from collections import defaultdict
import csv
import gzip
import json
import numpy as np
from scipy.stats import norm
from common import HERE,P,write_csv

METRICS=("attack_mse","attack_peak","stop_mse","recovery_mse","recovery_peak","mse24","healthy_mse",
         "attack_full_update","persistent_full_update","onset_update","stop_update","onset_mse",
         "update_fraction","available_fraction","alarm_path","scalar_updates",
         "transmit_energy_ratio","transmit_range_ratio","encoded_abs_max","clip_fraction")
PAIRED=("attack_mse","attack_peak","stop_mse","recovery_mse","recovery_peak","mse24","healthy_mse","update_fraction")
B=P["bootstrap_replicates"]


def read(role):
    path = HERE/(role+"_paths.csv")
    stream = path.open(encoding="utf8") if path.exists() else gzip.open(str(path)+".gz","rt",encoding="utf8")
    with stream:
        return list(csv.DictReader(stream))


def wilson(k,n):
    z=norm.ppf(.975)
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-radius),min(1.,center+radius)


def main():
    summary=[]
    contrasts=[]
    phase=[]
    bad_phase=[]
    fwers=[]
    for role in ("healthy","exact","jitter10"):
        rows=read(role)
        for fmt in P["formats"]:
            for rate in P["rates"]:
                cells={}
                for arm in P["arms"]:
                    group=sorted((r for r in rows if r["arm"]==arm and r["format"]==fmt and float(r["rate"])==rate),
                                 key=lambda r:(int(r["scene"]),int(r["path"])))
                    ids=[(int(r["scene"]),int(r["path"])) for r in group]
                    if cells:
                        assert ids==cells[next(iter(cells))][0]
                    data=np.array([[float(r[m]) if r[m] else np.nan for m in METRICS] for r in group])
                    cells[arm]=(ids,data)
                    n=len(group)
                    for j,metric in enumerate(METRICS):
                        if role!="healthy" and metric=="healthy_mse":
                            continue
                        col=data[:,j]
                        lo,hi=wilson(int(col.sum()),n) if metric=="alarm_path" else ("","")
                        summary.append(dict(role=role,arm=arm,format=fmt,rate=rate,metric=metric,
                                            paths=n,mean=col.mean(),low95=lo,high95=hi))
                    if role=="healthy":
                        index=METRICS.index("alarm_path")
                        count=int(data[:,index].sum())
                        lo,hi=wilson(count,n)
                        fwers.append(dict(arm=arm,format=fmt,rate=rate,alarms=count,paths=n,FWER=count/n,low95=lo,high95=hi))
                    else:
                        for onset in P["attack_starts"]:
                            choose=[i for i,r in enumerate(group) if int(r["onset"])==onset]
                            out=dict(role=role,arm=arm,format=fmt,rate=rate,onset=onset,phase4=(onset-1)%4,
                                     phase8=(onset-1)%8,paths=len(choose))
                            out.update({m:data[choose,j].mean() for j,m in enumerate(METRICS) if m!="healthy_mse"})
                            phase.append(out)
                ids=cells["identity_guard"][0]
                scenes=np.array([s for s,p in ids])
                n=len(ids)
                rng=np.random.default_rng(np.random.SeedSequence([P["bootstrap_seed"],int(role!="healthy"),int(role=="jitter10"),int(rate*100),int(fmt=="q16")]))
                weights=np.zeros((B,n),np.float64)
                for s in np.unique(scenes):
                    ix=np.flatnonzero(scenes==s)
                    weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)/n
                paired_metrics=[m for m in PAIRED if role=="healthy" or m!="healthy_mse"]
                keep=[METRICS.index(m) for m in paired_metrics]
                for arm in ("block4","block8","block4_unit","block8_unit"):
                    for ref in ("alternating_guard","identity_guard","w5_single_gap"):
                        delta=cells[arm][1][:,keep]-cells[ref][1][:,keep]
                        boot=weights@delta
                        lo,hi=np.quantile(boot,[.025,.975],axis=0)
                        for j,m in enumerate(paired_metrics):
                            contrasts.append(dict(role=role,arm=arm,reference=ref,format=fmt,rate=rate,
                              metric=m,paths=n,difference=delta[:,j].mean(),low95=lo[j],high95=hi[j],
                              bootstrap=B))
                        if role!="healthy":
                            for onset in P["attack_starts"]:
                                ix=(scenes%len(P["attack_starts"])==P["attack_starts"].index(onset))
                                for j,m in enumerate(paired_metrics):
                                    vals=delta[ix,j]
                                    bad_phase.append(dict(role=role,arm=arm,reference=ref,format=fmt,rate=rate,
                                                          onset=onset,phase4=(onset-1)%4,phase8=(onset-1)%8,
                                                          metric=m,paths=ix.sum(),difference=vals.mean()))
    for file,data in (("summary.csv",summary),("paired_contrasts.csv",contrasts),("phase_means.csv",phase),
                      ("phase_contrasts.csv",bad_phase),("healthy_fwer.csv",fwers)):
        write_csv(HERE/file,data)
    print("Readout",len(contrasts),"paired contrasts;",len(phase),"phase means.")

if __name__=="__main__":
    main()
