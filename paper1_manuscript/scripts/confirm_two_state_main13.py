"""Confirm the two-state event and three-step MSE against the p=0.45 arm."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy.stats import binomtest

import run_unified_benchmark as main
import run_weighted_045 as new
from analyze_review_benchmarks import stratified_paired_bootstrap

OUT=new.ROOT/"results/two_state_main13"


def evaluate(job):
    population,scene,batch,threshold=job
    source,model,generate,estimator,ops,*_=main.setup()
    physical,u=main.base.input_batch(generate,model,population,scene,batch)
    senders=model.links[:,1]
    phase=(u[:,0,senders]>=0.5).astype(int)
    signs=1-2*((phase[:,None,:]+np.arange(150)[None,:,None])%2)
    keys=signs[...,None,None]*np.eye(2)
    raw=physical.y[:,:,senders]
    delta=np.zeros_like(raw)
    angle,onset=main.SCENES[scene]
    if population==2:
        delta[:,onset:onset+60]=(keys[:,onset:onset+60]@
            (0.5*source.rotated_raw_attack(model,angle)[0][50:110])[...,None])[...,0]
    scores=main.base.frozen.exp.receiver.matched(raw+delta,keys,ops)
    if population!=2:
        return dict(maxima=scores[:,5:].max(axis=(1,2)))
    gates=scores>threshold
    gates[:,:5]=False
    mse=main.five_node_error(estimator,model,physical,delta,gates)
    return dict(hits=gates[:,onset:onset+3],early_mse=mse[:,onset:onset+3].mean(axis=1))


def main_run():
    OUT.mkdir(parents=True,exist_ok=True)
    cut=None
    with ProcessPoolExecutor(max_workers=6) as pool:
        for pop in (0,1):
            batches=list(pool.map(evaluate,[(pop,0,b,cut) for b in range(256)],chunksize=2))
            values=np.concatenate([x["maxima"] for x in batches])
            np.savez_compressed(OUT/f"health_{pop}.npz",maxima=values)
            if pop==0:
                cut=float(main.base.frozen.cutoff(values)["threshold"])
            else:
                false=int((values>cut).sum())
        differences,errors,rate,wt_rate,early,wt_early=[],[],[],[],[],[]
        for scene,(_,onset) in enumerate(main.SCENES):
            batches=list(pool.map(evaluate,[(2,scene,b,cut) for b in range(32)],chunksize=2))
            h=np.concatenate([x["hits"] for x in batches])
            e=np.concatenate([x["early_mse"] for x in batches])
            with np.load(new.OUT/f"scene_{scene}.npz") as w:
                wh=w["hits"]
                we=w["mse"][:,onset:onset+3].mean(axis=1)
            trial=np.maximum.accumulate(h,axis=1).mean(axis=2)
            wt=np.maximum.accumulate(wh,axis=1).mean(axis=2)
            differences.append(trial[:,2]-wt[:,2])
            errors.append(e-we)
            rate.append(trial.mean(axis=0))
            wt_rate.append(wt.mean(axis=0))
            early.append(e.mean());wt_early.append(we.mean())
            np.savez_compressed(OUT/f"scene_{scene}.npz",hits=h,early_mse=e)
    ci=stratified_paired_bootstrap(differences,replicates=10000,seed=1318)
    mse_ci=stratified_paired_bootstrap(errors,replicates=10000,seed=1319)
    result=dict(trials=6144,calibration=8192,validation=8192,threshold=cut,far=false/8192,
                far_interval=list(binomtest(false,8192).proportion_ci()),
                event="Link-specific cumulative alarm; links averaged within physical trial; pre-onset alarms do not censor trials.",
                two_state_rate=np.mean(rate,axis=0).tolist(),weighted_rate=np.mean(wt_rate,axis=0).tolist(),
                two_minus_weighted=float(np.mean(differences)),paired_interval=list(ci),
                two_state_early_mse=float(np.mean(early)),weighted_early_mse=float(np.mean(wt_early)),
                mse_difference=float(np.mean(errors)),mse_interval=list(mse_ci),
                mse_definition="Mean of squared vector errors across five receivers and three physical steps onset,onset+1,onset+2, all 6144 attack trials. No per-state or attack-energy normalization.",
                transition_successors=dict(two_state=1,four_state=3),probability_weighted=0.45)
    (OUT/"SUMMARY.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main_run()
