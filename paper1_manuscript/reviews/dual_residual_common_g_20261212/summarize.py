"""Summarize paired whole-path risks, gating changes, recovery and health FWER."""
import argparse
import csv
import gzip
import json
import numpy as np
from scipy.stats import binomtest
from experiment_platform import ARMS, HERE, SCENES, json_save

METRICS = ("early_mse", "attack_mse", "recovery_mse", "first_packet", "first_three",
           "attack_p95_step", "recovery_p95_step", "recovery_peak",
           "post_stop_alarm_first", "post_stop_first8_fraction", "post_stop_leading_reject",
           "post_stop_total_fraction", "post_stop_max_run")


def write_csv(path, rows, zipped=False):
    opener = gzip.open if zipped else open
    with opener(path, "wt", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def unpack(masks):
    return (masks[...,None] & (1 << np.arange(6))) != 0


def lengths(rejected):
    run = np.zeros(rejected.shape[::2],int)
    longest = run.copy()
    for k in range(rejected.shape[1]):
        run = (run+1)*rejected[:,k]
        longest = np.maximum(longest,run)
    leading=np.cumprod(rejected,axis=1).sum(axis=1)
    return leading.mean(axis=1),longest.mean(axis=1)


def main(stage):
    folder=HERE/stage
    protocol=json.loads((HERE/(stage.upper()+"_PROTOCOL.json")).read_bytes())
    thresholds=json.loads((folder/"thresholds.json").read_bytes())
    healthrows, trialrows, scenes, eventrows, scene_rows, mechanism = [], [], [], [], [], []
    with np.load(folder/"health.npz") as health:
        health_gates=unpack(health["masks"])
        for arm,name in enumerate(ARMS):
            alarms=int((health["maxima"][:,arm]>thresholds[name]).sum())
            n=len(health["maxima"])
            ci=binomtest(alarms,n).proportion_ci(confidence_level=.95)
            mse=health["mse"][:,arm,20:].mean(axis=1)
            rejection=health_gates[:,arm,20:].mean(axis=(1,2))
            healthrows.append(dict(arm=name, paths=n, threshold=thresholds[name], alarms=alarms,
                                   fwer=alarms/n, low95=ci.low, high95=ci.high,
                                   healthy_mse=mse.mean(), healthy_mse_p99=np.quantile(mse,.99),
                                   healthy_mse_max=mse.max(), gate_rate=rejection.mean()))
        hdiff=health["mse"][:,1,20:].mean(axis=1)-health["mse"][:,0,20:].mean(axis=1)
        hrng=np.random.default_rng(protocol["bootstrap_seed"]+31)
        hdraws=np.empty(protocol["bootstrap_replicates"])
        for start in range(0,len(hdraws),100):
            size=min(100,len(hdraws)-start)
            hdraws[start:start+size]=hdiff[hrng.integers(len(hdiff),size=(size,len(hdiff)))].mean(axis=1)
        hlo,hhi=np.quantile(hdraws,[.025,.975])
        health_contrast=dict(metric="healthy_mse",difference=float(hdiff.mean()),
                             low95=float(hlo),high95=float(hhi),paths=len(hdiff))
    for scene, (angle,onset) in enumerate(SCENES):
        with np.load(folder/f"scene_{scene}.npz") as data:
            mse=data["mse"]
            stored_masks=data["masks"]
            gate=unpack(stored_masks)
            weighted_time=data["weighted_time"]
            weighted_space=data["weighted_space"]
            candidate=gate[:,1]
            baseline=gate[:,0]
            added=candidate&~baseline
            removed=baseline&~candidate
            state_difference=data["state_difference"]
            update_difference=data["update_difference"]
            combined=[]
            for arm,name in enumerate(ARMS):
                loss=mse[:,arm]
                signal=gate[:,arm]
                after=signal[:,onset+60:]
                leading,longest=lengths(after)
                metrics=np.column_stack((
                    loss[:,onset:onset+3].mean(axis=1),
                    loss[:,onset:onset+60].mean(axis=1),
                    loss[:,onset+60:].mean(axis=1),
                    signal[:,onset].mean(axis=1),
                    signal[:,onset:onset+3].any(axis=1).mean(axis=1),
                    np.quantile(loss[:,onset:onset+60],.95,axis=1),
                    np.quantile(loss[:,onset+60:],.95,axis=1),
                    loss[:,onset+60:].max(axis=1),
                    after[:,0].mean(axis=1),after[:,:8].mean(axis=(1,2)),
                    leading,after.mean(axis=(1,2)),longest))
                combined.append(metrics)
                for j,metric in enumerate(METRICS):
                    column=metrics[:,j]
                    scene_rows.append(dict(scene=scene,angle=angle,onset=onset,arm=name,metric=metric,
                                           paths=len(column),mean=column.mean(),p99=np.quantile(column,.99),
                                           maximum=column.max()))
                for i,row in enumerate(metrics):
                    record=dict(scene=scene,angle=angle,onset=onset,path=i,arm=name)
                    record.update(dict(zip(METRICS,row)))
                    trialrows.append(record)
            scenes.append(np.stack(combined,axis=1))
            for label, sl in (("early",slice(onset,onset+3)),("attack",slice(onset,onset+60)),
                              ("recovery",slice(onset+60,150)),("pre_attack",slice(5,onset))):
                old=baseline[:,sl]
                new=candidate[:,sl]
                mechanism.append(dict(scene=scene,window=label,paths=len(mse),link_times=old.size,
                                      added_alarms=int(added[:,sl].sum()),removed_alarms=int(removed[:,sl].sum()),
                                      old_missed_new_detected=int((new.any(axis=1)&~old.any(axis=1)).sum()),
                                      old_detected_new_missed=int((old.any(axis=1)&~new.any(axis=1)).sum()),
                                      gate_changed_ticks=int((old!=new).any(axis=2).sum()),
                                      update_changed_ticks=int((np.linalg.norm(update_difference[:,sl],axis=(2,3))>1e-12).sum())))
            for i in range(len(mse)):
                for tick in range(5,150):
                    add_bits=int(sum(added[i,tick]*2**np.arange(6)))
                    remove_bits=int(sum(removed[i,tick]*2**np.arange(6)))
                    diff=update_difference[i,tick]
                    state=state_difference[i,tick]
                    eventrows.append(dict(scene=scene,path=i,tick=tick,onset=onset,
                                          baseline_mask=int(stored_masks[i,0,tick]),
                                          candidate_mask=int(stored_masks[i,1,tick]),
                                          added_mask=add_bits,removed_mask=remove_bits,
                                          weighted_time_max=float(weighted_time[i,tick].max()),
                                          weighted_space_max=float(weighted_space[i,tick].max()),
                                          update_difference_norm=float(np.linalg.norm(diff)),
                                          state_difference_norm=float(np.linalg.norm(state))))
    values=np.stack(scenes)
    summaries=[]
    for arm,name in enumerate(ARMS):
        for j,metric in enumerate(METRICS):
            column=values[:,:,arm,j].reshape(-1)
            summaries.append(dict(arm=name,metric=metric,paths=len(column),mean=column.mean(),
                                  p95=np.quantile(column,.95),p99=np.quantile(column,.99),maximum=column.max(),
                                  worst_scene=int(np.argmax(column)//values.shape[1]),
                                  worst_path=int(np.argmax(column)%values.shape[1])))
    rng=np.random.default_rng(protocol["bootstrap_seed"])
    count=protocol["bootstrap_replicates"]
    contrasts=[]
    for left,right in ((1,0),(1,2),(1,3)):
        differences=values[:,:,left,:]-values[:,:,right,:]
        draws=np.empty((count,len(METRICS)))
        n=values.shape[1]
        for start in range(0,count,100):
            size=min(100,count-start)
            indices=rng.integers(n,size=(size,len(SCENES),n))
            draws[start:start+size]=differences[np.arange(len(SCENES))[None,:,None],indices].mean(axis=(1,2))
        low,high=np.quantile(draws,[.025,.975],axis=0)
        for j,metric in enumerate(METRICS):
            diff=differences[:,:,j]
            contrasts.append(dict(arm=ARMS[left],reference=ARMS[right],metric=metric,paths=diff.size,
                                  difference=diff.mean(),low95=low[j],high95=high[j],
                                  worsened=int((diff>0).sum()),improved=int((diff<0).sum()),
                                  bootstrap=count))
    write_csv(folder/"health.csv",healthrows)
    json_save(folder/"health_paired.json",health_contrast)
    write_csv(folder/"trials.csv",trialrows)
    write_csv(folder/"summary.csv",summaries)
    write_csv(folder/"scene_summary.csv",scene_rows)
    write_csv(folder/"mechanism.csv",mechanism)
    write_csv(folder/"paired.csv",contrasts)
    write_csv(folder/"gate_updates.csv.gz",eventrows,zipped=True)
    primary=next(r for r in contrasts if r["reference"]=="weighted_time" and r["metric"]=="early_mse")
    attack=next(r for r in contrasts if r["reference"]=="weighted_time" and r["metric"]=="attack_mse")
    recovery=next(r for r in contrasts if r["reference"]=="weighted_time" and r["metric"]=="recovery_mse")
    if attack["low95"]>0 or recovery["low95"]>0:
        decision="STOP_LATER_HARM"
    elif primary["high95"]<0:
        decision="ADVANCE_TO_CONFIRMATION" if stage=="development" else "RETAIN_RECEIVER_EXTENSION"
    else:
        decision="AUXILIARY_DETECTION_ONLY"
    json_save(folder/"decision.json",dict(stage=stage,decision=decision,primary=primary,
                                           attack=attack,recovery=recovery))
    print(stage, decision, primary, attack, recovery, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("development","confirmation"))
    main(parser.parse_args().stage)
