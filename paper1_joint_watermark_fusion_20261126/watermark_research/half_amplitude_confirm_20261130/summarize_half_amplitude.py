"""Locked analysis of complete namespace42 paths and batch-paired intervals."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta,binomtest

HERE=Path(__file__).resolve().parent
OUT=HERE/"confirm_split42"
ARMS=("no_repeat","iid","no_opposite")
SCENES=6
BATCH=32
BOOT=20000


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows):
    with Path(path).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cp95(events,n):
    lower=0. if events==0 else float(beta.ppf(.025,events,n-events+1))
    upper=1. if events==n else float(beta.ppf(.975,events+1,n-events))
    return [lower,upper]


def pair(left,right):
    left=np.asarray(left,dtype=bool)
    right=np.asarray(right,dtype=bool)
    a=int(np.count_nonzero(left&~right))
    b=int(np.count_nonzero(~left&right))
    return {
        "left_only":a,"right_only":b,
        "both":int(np.count_nonzero(left&right)),
        "neither":int(np.count_nonzero(~left&~right)),
        "mcnemar_exact_two_sided_p":float(binomtest(a,a+b,p=.5).pvalue) if a+b else 1.,
    }


def batch_bootstrap(scene_batch_values,seed):
    rng=np.random.default_rng(np.random.SeedSequence(seed))
    result=np.zeros(BOOT)
    for values in scene_batch_values:
        values=np.asarray(values,dtype=float)
        for start in range(0,BOOT,500):
            size=min(500,BOOT-start)
            indices=rng.integers(0,len(values),size=(size,len(values)))
            result[start:start+size]+=values[indices].mean(axis=1)/len(scene_batch_values)
    return [float(np.quantile(result,.025)),float(np.quantile(result,.975))]


def main():
    lock_path=HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json"
    lock=read_json(lock_path)
    receipt_path=OUT/"HALF_AMPLITUDE_CONFIRM_RECEIPT.json"
    receipt=read_json(receipt_path)
    if lock["status"]!="LOCKED_preconfirmation" or \
       receipt["status"]!="PASS_independent_half_amplitude_confirmation_run":
        raise ValueError("Confirmation lock/runner is incomplete")
    if receipt["lock_sha256"]!=digest(lock_path):
        raise ValueError("Runner receipt references another lock")
    if receipt["runner_sha256"]!=lock["local_freeze_file_hashes"][
            "run_half_amplitude_confirmation.py"]["sha256"]:
        raise ValueError("Runner source hash differs from lock")
    records=receipt["attack_batches"]+receipt["health_batches"]
    archives={}
    for item in records:
        file=OUT/item["file"]
        if not file.is_file() or digest(file)!=item["sha256"]:
            raise ValueError((item["file"],"batch archive SHA mismatch"))
        with np.load(file) as data:
            ids=np.asarray(data["path_id"])
            expected=np.arange(item["path_ids"][0],item["path_ids"][1]+1)
            if not np.array_equal(ids,expected) or len(ids)!=BATCH:
                raise ValueError((item["file"],"path ID/batch mismatch"))
            key=(item["kind"],item.get("scene"),item.get("model"),item["batch"])
            if key in archives:
                raise ValueError(("duplicate batch identity",key))
            archives[key]={name:np.array(data[name]) for name in data.files}
    expected_attack={(scene,batch) for scene in range(SCENES) for batch in range(132)}
    actual_attack={(scene,batch) for kind,scene,model,batch in archives if kind=="attack"}
    expected_health={(model,batch) for model in ("unstable","stable") for batch in range(128)}
    actual_health={(model,batch) for kind,scene,model,batch in archives if kind=="health"}
    if expected_attack!=actual_attack or expected_health!=actual_health:
        raise ValueError(("batch inventory",len(actual_attack),len(actual_health)))

    path_rows=[]
    scene_rows=[]
    edge_pair_rows=[]
    arm_scene={scene:{arm:[] for arm in ARMS} for scene in range(SCENES)}
    diff_batches={name:{scene:[] for scene in range(SCENES)}
                  for name in ("A_minus_B","A_minus_C","C_minus_B")}
    path_metrics={arm:{name:[] for name in ("attack_five_mse","recovery_five_mse",
                                             "late","mse_gt1","registered_tail")}
                  for arm in ARMS}
    for scene in range(SCENES):
        for batch in range(132):
            data=archives[("attack",scene,None,batch)]
            endpoints={}
            masks={}
            for arm in ARMS:
                masks[arm]=data[f"{arm}_early_edge_mask"].astype(np.uint8)
                endpoints[arm]=masks[arm].mean(axis=1)
                arm_scene[scene][arm].extend(endpoints[arm].tolist())
                for metric in ("attack_five_mse","recovery_five_mse"):
                    path_metrics[arm][metric].extend(data[f"{arm}_{metric}"].tolist())
                path_metrics[arm]["late"].extend(
                    data[f"{arm}_late_large_accept_mask"].any(axis=1).astype(int).tolist())
                path_metrics[arm]["mse_gt1"].extend(data[f"{arm}_mse_gt1"].astype(int).tolist())
                path_metrics[arm]["registered_tail"].extend(
                    data[f"{arm}_registered_tail"].astype(int).tolist())
                for local,path_id in enumerate(data["path_id"]):
                    path_rows.append({
                        "scene":scene,
                        "angle":lock["scenario_order"][scene]["angle_degrees"],
                        "onset":lock["scenario_order"][scene]["onset"],
                        "batch":batch,"path_id":int(path_id),"arm":arm,
                        "early_edge_mask":json.dumps(masks[arm][local].tolist()),
                        "early_link_mask_json":json.dumps(masks[arm][local].tolist()),
                        "early_edge_count":int(masks[arm][local].sum()),
                        "early_link_rate":float(endpoints[arm][local]),
                        "report1_cumulative_mask":json.dumps(
                            data[f"{arm}_early_by_report_mask"][local,0].tolist()),
                        "report2_cumulative_mask":json.dumps(
                            data[f"{arm}_early_by_report_mask"][local,1].tolist()),
                        "cumulative_report1_edge_mask_json":json.dumps(
                            data[f"{arm}_early_by_report_mask"][local,0].tolist()),
                        "cumulative_report2_edge_mask_json":json.dumps(
                            data[f"{arm}_early_by_report_mask"][local,1].tolist()),
                        "prior_alarm":int(data[f"{arm}_prior_alarm"][local]),
                        "attack_five_mse":float(data[f"{arm}_attack_five_mse"][local]),
                        "recovery_five_mse":float(data[f"{arm}_recovery_five_mse"][local]),
                        "late_large_accept_path":int(
                            data[f"{arm}_late_large_accept_mask"][local].any()),
                        "mse_gt1":int(data[f"{arm}_mse_gt1"][local]),
                        "registered_tail":int(data[f"{arm}_registered_tail"][local]),
                        "norm_ratio":float(data[f"{arm}_half_scale_norm_ratio"][local]),
                        "energy_ratio":float(data[f"{arm}_half_scale_energy_ratio"][local]),
                        "half_scale_norm_ratio_max_error":abs(
                            float(data[f"{arm}_half_scale_norm_ratio"][local])-0.5),
                        "half_scale_energy_ratio_max_error":abs(
                            float(data[f"{arm}_half_scale_energy_ratio"][local])-0.25),
                    })
            comparisons=(("A_minus_B","no_repeat","iid"),
                         ("A_minus_C","no_repeat","no_opposite"),
                         ("C_minus_B","no_opposite","iid"))
            for name,left,right in comparisons:
                difference=endpoints[left]-endpoints[right]
                diff_batches[name][scene].append(float(difference.mean()))
                l=masks[left].astype(bool);r=masks[right].astype(bool)
                edge_pair_rows.append({
                    "scene":scene,"angle":lock["scenario_order"][scene]["angle_degrees"],
                    "onset":lock["scenario_order"][scene]["onset"],
                    "batch":batch,"comparison":name,
                    "left_only_edge_trials":int(np.count_nonzero(l&~r)),
                    "right_only_edge_trials":int(np.count_nonzero(~l&r)),
                    "both_edge_trials":int(np.count_nonzero(l&r)),
                    "neither_edge_trials":int(np.count_nonzero(~l&~r)),
                    "paired_edge_trials":int(l.size),"paired_paths":len(l),
                })
        for arm in ARMS:
            values=np.asarray(arm_scene[scene][arm],dtype=float)
            scene_rows.append({
                "scene":scene,"angle":lock["scenario_order"][scene]["angle_degrees"],
                "onset":lock["scenario_order"][scene]["onset"],"arm":arm,
                "paths":len(values),"batches":132,
                "early_link_rate":float(values.mean()),
                "path_rate_median":float(np.median(values)),
            })

    arm_rates={arm:float(np.mean([np.mean(arm_scene[s][arm]) for s in range(SCENES)]))
               for arm in ARMS}
    primary_scene_batch=[diff_batches["A_minus_B"][s] for s in range(SCENES)]
    main_point=float(np.mean([np.mean(v) for v in primary_scene_batch]))
    if abs(main_point-(arm_rates["no_repeat"]-arm_rates["iid"]))>1e-12:
        raise AssertionError("Equal-scene paired estimate differs from marginal difference")
    main_ci=batch_bootstrap(primary_scene_batch,lock["analysis"]["bootstrap_seed"])
    comparisons=[]
    for name,left,right in (("A_minus_B","no_repeat","iid"),
                            ("A_minus_C","no_repeat","no_opposite"),
                            ("C_minus_B","no_opposite","iid")):
        batchvalues=[diff_batches[name][s] for s in range(SCENES)]
        estimate=float(np.mean([np.mean(v) for v in batchvalues]))
        ci=main_ci if name=="A_minus_B" else batch_bootstrap(
            batchvalues,[*lock["analysis"]["bootstrap_seed"],
                         1 if name=="A_minus_C" else 2])
        comparisons.append({
            "comparison":name,"left_arm":left,"right_arm":right,
            "difference_left_minus_right":estimate,
            "lower95_pointwise":ci[0],"upper95_pointwise":ci[1],
            "left_equal_scene_rate":arm_rates[left],
            "right_equal_scene_rate":arm_rates[right],
            "paths_per_scene":4224,"batches_per_scene":132,
            "bootstrap_replicates":20000,
            "interval_scope":"Primary pointwise 95% interval for A-B; other comparisons descriptive.",
        })

    healthrows=[]
    healthpairs=[]
    arm_health={model:{arm:[] for arm in ARMS} for model in ("unstable","stable")}
    for model in ("unstable","stable"):
        for batch in range(128):
            data=archives[("health",None,model,batch)]
            for arm in ARMS:
                arm_health[model][arm].extend(data[f"{arm}_path_fwer"].astype(int).tolist())
        for arm in ARMS:
            values=np.asarray(arm_health[model][arm],dtype=int)
            hits=int(values.sum())
            healthrows.append({
                "model":model,"arm":arm,"hits":hits,"paths":len(values),
                "FWER":hits/len(values),"CI95":json.dumps(cp95(hits,len(values))),
                "threshold":lock["thresholds_by_model"][model][arm],
                "source":"new namespace42 full-path healthy holdout; threshold frozen from split22",
            })
        for left,right in (("no_repeat","iid"),("no_repeat","no_opposite"),
                           ("no_opposite","iid")):
            l=np.asarray(arm_health[model][left],dtype=int)
            r=np.asarray(arm_health[model][right],dtype=int)
            healthpairs.append({
                "model":model,"comparison":f"{left}_minus_{right}",
                **pair(l,r),"left_FWER":float(l.mean()),"right_FWER":float(r.mean()),
            })
    u={row["arm"]:row for row in healthrows if row["model"]=="unstable"}
    fairness={
        "A_within_4_6_percent":.04<=u["no_repeat"]["FWER"]<=.06,
        "B_within_4_6_percent":.04<=u["iid"]["FWER"]<=.06,
        "A_B_absolute_point_difference_at_most_1pp":
            abs(u["no_repeat"]["FWER"]-u["iid"]["FWER"])<=.01,
        "C_reported":True,
    }

    mses=[]
    for arm in ARMS:
        attack=np.asarray(path_metrics[arm]["attack_five_mse"],dtype=float)
        recovery=np.asarray(path_metrics[arm]["recovery_five_mse"],dtype=float)
        mses.append({
            "arm":arm,"paths":len(attack),
            "attack_mean":float(attack.mean()),"attack_median":float(np.median(attack)),
            "attack_p99":float(np.quantile(attack,.99)),"attack_max":float(attack.max()),
            "recovery_mean":float(recovery.mean()),
            "late_large_accept_paths":int(sum(path_metrics[arm]["late"])),
            "mse_gt1_paths":int(sum(path_metrics[arm]["mse_gt1"])),
            "registered_tail_paths":int(sum(path_metrics[arm]["registered_tail"])),
        })
    msepaired=[]
    for name,left,right in (("A_minus_B","no_repeat","iid"),
                            ("A_minus_C","no_repeat","no_opposite"),
                            ("C_minus_B","no_opposite","iid")):
        for metric in ("attack_five_mse","recovery_five_mse"):
            bscene=[]
            for scene in range(SCENES):
                diffs=[]
                for batch in range(132):
                    data=archives[("attack",scene,None,batch)]
                    diffs.extend((data[f"{left}_{metric}"]-data[f"{right}_{metric}"]).tolist())
                values=np.asarray(diffs,dtype=float)
                bscene.append([float(values[k*32:(k+1)*32].mean()) for k in range(132)])
            interval=batch_bootstrap(bscene,[20261130,883701,9200,
                                              0 if name=="A_minus_B" else 1 if name=="A_minus_C" else 2,
                                              0 if metric=="attack_five_mse" else 1])
            estimate=float(np.mean([np.mean(x) for x in bscene]))
            msepaired.append({
                "comparison":name,"metric":metric,"left":left,"right":right,
                "difference_left_minus_right":estimate,
                "lower95_pointwise":interval[0],"upper95_pointwise":interval[1],
                "interval_scope":"Descriptive pointwise percentile interval",
            })
    eventpairs=[]
    for name,left,right in (("A_minus_B","no_repeat","iid"),
                            ("A_minus_C","no_repeat","no_opposite"),
                            ("C_minus_B","no_opposite","iid")):
        for metric in ("late","mse_gt1","registered_tail"):
            eventpairs.append({
                "comparison":name,"event":metric,
                **pair(path_metrics[left][metric],path_metrics[right][metric]),
            })

    outputs=(
        ("HALF_AMPLITUDE_CONFIRM_PATHS.csv",path_rows),
        ("HALF_AMPLITUDE_CONFIRM_SCENES.csv",scene_rows),
        ("HALF_AMPLITUDE_CONFIRM_EDGE_PAIRS.csv",edge_pair_rows),
        ("HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv",comparisons),
        ("HALF_AMPLITUDE_CONFIRM_HEALTH.csv",healthrows),
        ("HALF_AMPLITUDE_CONFIRM_HEALTH_PAIRS.csv",healthpairs),
        ("HALF_AMPLITUDE_CONFIRM_MSE.csv",mses),
        ("HALF_AMPLITUDE_CONFIRM_PAIRED_MSE.csv",msepaired),
        ("HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv",eventpairs),
    )
    for name,values in outputs:
        write_csv(OUT/name,values)
    summary={
        "status":"PASS_locked_confirmation_summary","lock_sha256":digest(lock_path),
        "run_receipt_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_RECEIPT.json"),
        "summary_script_sha256":digest(Path(__file__)),
        "main_difference_A_minus_B":main_point,
        "main_CI95":main_ci,
        "arm_rates_equal_scene":arm_rates,
        "health_fairness":fairness,
        "health_fairness_pass":all(v for k,v in fairness.items() if k!="C_reported"),
        "mse_summary":mses,"event_pair_summary":eventpairs,
        "path_rows":len(path_rows),"scene_rows":len(scene_rows),
        "attack_batches":len(receipt["attack_batches"]),
        "health_batches":len(receipt["health_batches"]),
        "paths_per_scene":4224,"bootstrap_replicates":BOOT,
        "confidence_note":"Main pointwise 95% paired batch percentile interval is conditional on split22 frozen thresholds.",
        "outputs":{name:{"sha256":digest(OUT/name),"rows":len(values)}
                   for name,values in outputs},
    }
    summary.update({
        "pathwise_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_PATHS.csv"),
        "scene_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_SCENES.csv"),
        "edge_pairs_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_EDGE_PAIRS.csv"),
        "comparison_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv"),
        "health_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_HEALTH.csv"),
        "health_pairs_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_HEALTH_PAIRS.csv"),
        "mse_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_MSE.csv"),
        "paired_mse_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_PAIRED_MSE.csv"),
        "paired_events_file_sha256":digest(OUT/"HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv"),
    })
    (OUT/"HALF_AMPLITUDE_SUMMARY_RECEIPT.json").write_text(
        json.dumps(summary,ensure_ascii=False,indent=2)+"\n",
        encoding="utf-8",newline="\n")
    print(json.dumps({
        "status":summary["status"],
        "A_minus_B_point_percentage_points":100*main_point,
        "A_minus_B_interval_percentage_points":[100*main_ci[0],100*main_ci[1]],
        "arm_rates_percentage":{arm:100*rate for arm,rate in arm_rates.items()},
        "health_fairness":fairness,
        "health_fairness_pass":summary["health_fairness_pass"],
        "path_rows":len(path_rows),
    },ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
