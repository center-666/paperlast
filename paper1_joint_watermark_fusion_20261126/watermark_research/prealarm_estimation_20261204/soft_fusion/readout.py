"""Rebuild development comparisons from saved posteriors and offline quadratic labels."""
import json
from pathlib import Path
import csv
import numpy as np
from screen import OUT,ARMS,nodes,save_csv,category,weights,CUT,SCENES

def sampled_means(v,block):
    # v axes: scene, path, policy. Preserve common random numbers at every draw.
    S,N,A=v.shape
    x=v.reshape(S,N//block,block,A).mean(2)
    rng=np.random.default_rng(2026120419)
    for _ in range(100):
        idx=rng.integers(x.shape[1],size=(200,S,x.shape[1]))
        yield x[np.arange(S)[None,:,None],idx].mean((1,2))

def intervals(v,block):
    means=np.concatenate(list(sampled_means(v,block)))
    p=v.mean(axis=(0,1))
    result=[]
    for a,b in [(1,0),(2,0),(2,1),(2,3),(3,1)]:
        relative=100*(means[:,a]/means[:,b]-1)
        absolute=means[:,a]-means[:,b]
        result.append(dict(compare=ARMS[a]+"-"+ARMS[b],diff=p[a]-p[b],relative=100*(p[a]/p[b]-1),
                           lo=np.quantile(absolute,.025),hi=np.quantile(absolute,.975),
                           relative_lo=np.quantile(relative,.025),relative_hi=np.quantile(relative,.975)))
    return result

def describe(events,rule,partition):
    edge=events[:,1].astype(int);score=events[:,2];b=events[:,3];a=events[:,6]
    tags=events[:,4].astype(int); fake=events[:,5].astype(int)
    c=category(score,edge,b,rule["medians"])
    g=2*a+b
    side=[]
    for name in ["A1","A2","placebo"]:
        beta=weights(rule,name,score,edge,b,tags,fake)
        binary=(beta>=.5).astype(float)
        loss=lambda z:2*z*a+z*z*b
        side.append(dict(partition=partition,policy=name,opportunities=len(g),interior=int(((beta>0)&(beta<1)).sum()),
                         avg_beta=beta.mean(),MSE_minus_keep=(loss(beta)-loss(1)).mean(),
                         MSE_minus_drop=loss(beta).mean(),MSE_minus_binary=(loss(beta)-loss(binary)).mean()))
    return c,tags,g,side

def standardize(records,rule):
    rows=[]; diag=[]; data={}
    for part,ev in records.items():
        c,t,g,tab=describe(ev,rule,part);diag.extend(tab)
        count=np.bincount(c*3+t,minlength=108).reshape(36,3)
        data[part]=(c,t,g,count)
    train_counts=data["train"][3]; eval_counts=data["evaluate"][3]
    supported=(np.minimum(train_counts,eval_counts)>=5).all(1)
    cw=train_counts.sum(1)*supported; cw=cw/cw.sum()
    run_ci=[]
    for part,ev in records.items():
        c,t,g,count=data[part]
        sums=np.bincount(3*c+t,weights=g,minlength=108).reshape(36,3)
        cell=np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
        avg=(cw[:,None]*cell).sum(0)
        for tag in range(3):
            rows.append(dict(partition=part,history=tag,common_cells=int(supported.sum()),
                             common_events=int(count[supported,tag].sum()),all_events=int(count[:,tag].sum()),
                             standardized_keep_minus_drop=avg[tag]))
        if part=="evaluate":
            # Stratified physical-path bootstrap with fixed training standardization weights.
            # Only 36 base cells, filter to pre-specified common support; record missing-cell draws.
            ids=[]
            with (OUT/"split.csv").open(encoding="utf-8-sig") as stream:
                for r in csv.DictReader(stream):
                    if r["partition"]==part:ids.append((int(r["scene"]),int(r["path"])))
            pos={k:i for i,k in enumerate(ids)}
            features=np.flatnonzero(np.repeat(supported,3))
            counts=np.zeros((768,108)); mass=np.zeros_like(counts)
            idx=np.array([pos[(int(s),int(p))] for s,p in ev[:,[9,10]]])
            np.add.at(counts,(idx,c*3+t),1)
            np.add.at(mass,(idx,c*3+t),g)
            counts=counts[:,features];mass=mass[:,features]
            rng=np.random.default_rng(804125)
            for _ in range(100):
                freq=np.concatenate([rng.multinomial(128,np.full(128,1/128),size=200) for _ in range(6)],axis=1)
                den=freq@counts
                ok=(den>0).all(1)
                means=((freq[ok]@mass)/den[ok]).reshape(-1,supported.sum(),3)
                run_ci.extend((means*cw[None,supported,None]).sum(1))
    run_ci=np.array(run_ci)
    diffs=[]
    for a,b in [(1,0),(2,1),(2,0)]:
        d=run_ci[:,a]-run_ci[:,b]
        diffs.append(dict(compare=f"{a}-{b}",difference=rows[3+a]["standardized_keep_minus_drop"]-rows[3+b]["standardized_keep_minus_drop"],
                          lo=np.quantile(d,.025),hi=np.quantile(d,.975),valid_replicates=len(d)))
    save_csv("conditional_history.csv",rows);save_csv("conditional_contrasts.csv",diffs)
    save_csv("single_step_interpolation.csv",diag)
    return rows,diffs,diag

def main():
    rule={k:np.array(v) for k,v in json.loads((OUT/"weights.json").read_text()).items()}
    with np.load(OUT/"screen_paths.npz") as z:
        batches=z["batch_ids"]; tr=z["post"]; truth=z["truth"]
        early=z["early_by_edge"]; p=z["potential"]; lead=z["early_max2"]
        fit=z["fit_events"]; test=z["eval_events"]
    assert tr.shape==(24,4,2,32,4,5,2)
    values=tr[:,:,0]
    mse=(np.square(values-truth[:,None,:,:,None,:]).sum(-1).mean((-1,-2))).transpose(0,2,1).reshape(6,128,4)
    d4=(np.square(values-tr[:,:,1]).sum(-1).mean(-1).sum(-1)).transpose(0,2,1).reshape(6,128,4)
    healthy=np.load(OUT/"healthy_node_mse.npy")
    alarms=np.genfromtxt(OUT/"healthy_alarms.csv",delimiter=",",skip_header=1)[:,1]
    with (OUT/"fusion_actions.csv").open(encoding="utf-8-sig") as f:
        counts=list(csv.DictReader(f))
    group=[]
    for i,name in enumerate(ARMS):
        r=[r for r in counts if r["policy"]==name]; n=sum(int(k["opportunities"]) for k in r)
        group.append(dict(policy=name,mse=mse[:,:,i].mean(),D4=d4[:,:,i].mean(),
                    healthy_critical=healthy[:,i,0].mean(),healthy_five=healthy[:,i].mean(),MSE_P99=np.quantile(mse[:,:,i],.99),
                    D4_P99=np.quantile(d4[:,:,i],.99),early3=early.mean(),healthy_FWER=alarms.mean(),
                    eligible=n,changed=sum(int(k["changed"]) for k in r),mean_gray_beta=sum(float(k["sum_beta"]) for k in r)/n,
                    total_admitted=sum(int(k["accepted"]) for k in r)))
    save_csv("policy_metrics.csv",group)
    contrasts=[]
    for metric,arr in [("mse",mse),("D4",d4),("healthy_critical",healthy[None,:,:,0]),("healthy_five",healthy.mean(-1)[None])]:
        for block in [1,32]:
            contrasts.extend(dict(metric=metric,block=block,**r) for r in intervals(arr,block))
    save_csv("paired_contrasts.csv",contrasts)
    rows,diffs,diag=standardize({"train":fit,"evaluate":test},rule)
    byscene=[]
    for s,(angle,onset) in enumerate(SCENES):
        for i,name in enumerate(ARMS):
            byscene.append(dict(angle=angle,onset=onset,policy=name,MSE=mse[s,:,i].mean(),D4=d4[s,:,i].mean()))
    save_csv("scene_metrics.csv",byscene)
    # Descriptive lead only. Use same fixed high-damage stratum as previous phase:
    # four-step all-open edge-attributable energy, upper quartile per edge and direction.
    # Cut point learned on the corresponding TRAINING attack path IDs, never on held-out paths.
    with np.load(OUT.parent/"development_records.npz") as orig:
        potential=orig["open_edge"][:,:,2].sum(2)
    from screen import SPLIT
    byangle=[]
    for i,angle in enumerate((0,-45,45)):
        scenes=(2*i,2*i+1)
        cuts=np.quantile(np.concatenate([potential[s].reshape(8,32,6)[SPLIT[s]].reshape(-1,6) for s in scenes]),.75,axis=0)
        idx=np.isin(batches[:,0],scenes)
        high=(p[idx]>=cuts)
        miss=~early[idx]
        m=high&miss
        byangle.append(dict(angle=angle,all_high=int(high.sum()),high_miss3=int(m.sum()),
                            gray_by_2=int((m&(lead[idx]>=CUT/2)).sum()),
                            below_gray_through_2=int((m&(lead[idx]<CUT/2)).sum())))
    save_csv("early_gray_coverage.csv",byangle)
    def get(name,metric):
        return next(r for r in contrasts if r["compare"]==name and r["metric"]==metric and r["block"]==1)
    c1=get("A1-A0","mse"); c2=get("A2-A0","mse"); extra=get("A2-A1","mse")
    passed={}
    for i,c in [(1,c1),(2,c2)]:
        name=ARMS[i];h=get(name+"-A0","healthy_critical")
        passed[name]=bool(c["hi"]<0 and c["relative"]<=-2 and h["relative_hi"]<=2 and group[i]["MSE_P99"]<=1.05*group[0]["MSE_P99"])
    passed["A2_increment"]=bool(passed["A2"] and extra["relative"]<=-.5 and extra["hi"]<0)
    print(json.dumps(dict(policies=group,mse_contrasts=[c1,c2,extra],healthy=[get("A1-A0","healthy_critical"),get("A2-A0","healthy_critical")],
                         history=rows,conditional_diffs=diffs,single_step=diag,gray=byangle,decision=passed),indent=2))
    (OUT/"decision.json").write_text(json.dumps(passed,indent=2)+"\n")
    np.savez_compressed(OUT/"paired_path_metrics.npz",MSE=mse,D4=d4,healthy=healthy,batches=batches)

if __name__=="__main__":
    main()

