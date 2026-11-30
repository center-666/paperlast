"""Independent path-table verification for the half-amplitude main contrast."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"confirm_split42"
BOOT=20000


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def pair_bootstrap(batch_values,seed):
    rng=np.random.default_rng(np.random.SeedSequence(seed))
    result=np.zeros(BOOT,dtype=float)
    for values in batch_values:
        x=np.asarray(values,dtype=float)
        for start in range(0,BOOT,500):
            size=min(500,BOOT-start)
            idx=rng.integers(0,len(x),size=(size,len(x)))
            result[start:start+size]+=x[idx].mean(axis=1)/len(batch_values)
    return [float(np.quantile(result,.025)),float(np.quantile(result,.975))]


def main():
    lock=load_json(HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json")
    receipt=load_json(OUT/"HALF_AMPLITUDE_CONFIRM_RECEIPT.json")
    summary_receipt=load_json(OUT/"HALF_AMPLITUDE_SUMMARY_RECEIPT.json")
    if receipt["status"]!="PASS_independent_half_amplitude_confirmation_run":
        raise AssertionError(receipt["status"])
    if summary_receipt["status"]!="PASS_locked_confirmation_summary":
        raise AssertionError(summary_receipt["status"])
    if receipt["lock_sha256"]!=sha(HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json"):
        raise AssertionError("Lock hash")
    if summary_receipt["lock_sha256"]!=receipt["lock_sha256"]:
        raise AssertionError("Summary lock hash")
    for name,key in (
        ("HALF_AMPLITUDE_CONFIRM_PATHS.csv","pathwise_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_SCENES.csv","scene_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_EDGE_PAIRS.csv","edge_pairs_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv","comparison_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_HEALTH.csv","health_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_HEALTH_PAIRS.csv","health_pairs_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_MSE.csv","mse_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_PAIRED_MSE.csv","paired_mse_file_sha256"),
        ("HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv","paired_events_file_sha256"),
    ):
        if sha(OUT/name)!=summary_receipt[key]:
            raise AssertionError((name,"summary receipt hash"))
    rows=read_csv(OUT/"HALF_AMPLITUDE_CONFIRM_PATHS.csv")
    if len(rows)!=6*4224*3:
        raise AssertionError(("path rows",len(rows)))
    arms=("no_repeat","iid","no_opposite")
    groups={(s,a):[] for s in range(6) for a in arms}
    ids={(s,a):set() for s in range(6) for a in arms}
    for row in rows:
        scene=int(row["scene"]);arm=row["arm"];path_id=int(row["path_id"])
        if arm not in arms or not 0<=scene<6:
            raise AssertionError((scene,arm))
        if path_id in ids[scene,arm]:
            raise AssertionError(("duplicate path",scene,arm,path_id))
        ids[scene,arm].add(path_id)
        mask=np.asarray(json.loads(row["early_link_mask_json"]),dtype=int)
        first=np.asarray(json.loads(row["cumulative_report1_edge_mask_json"]),dtype=int)
        second=np.asarray(json.loads(row["cumulative_report2_edge_mask_json"]),dtype=int)
        if mask.shape!=(6,) or first.shape!=(6,) or second.shape!=(6,):
            raise AssertionError("edge mask dimension")
        if np.any(first>second) or np.any(second>mask):
            raise AssertionError(("cumulative alarm mask",scene,arm,path_id))
        endpoint=float(mask.mean())
        if abs(endpoint-float(row["early_link_rate"]))>1e-12:
            raise AssertionError(("path endpoint recomputation",scene,arm,path_id))
        if float(row["half_scale_norm_ratio_max_error"])>1e-12:
            raise AssertionError(("half input norm ratio",scene,arm,path_id))
        if float(row["half_scale_energy_ratio_max_error"])>1e-12:
            raise AssertionError(("half input energy ratio",scene,arm,path_id))
        groups[scene,arm].append((path_id,endpoint))
    for scene in range(6):
        expected=set(range(4224))
        for arm in arms:
            if ids[scene,arm]!=expected:
                raise AssertionError(("incomplete path ID set",scene,arm,len(ids[scene,arm])))
            groups[scene,arm].sort()

    scene_differences=[]
    scene_batch_means=[]
    for scene in range(6):
        a=np.asarray([v for _,v in groups[scene,"no_repeat"]])
        b=np.asarray([v for _,v in groups[scene,"iid"]])
        difference=a-b
        scene_differences.append(float(difference.mean()))
        scene_batch_means.append(np.asarray([
            difference[k*32:(k+1)*32].mean() for k in range(132)]))
    point=float(np.mean(scene_differences))
    ci=pair_bootstrap(scene_batch_means,lock["analysis"]["bootstrap_seed"])
    comparison=next(r for r in read_csv(OUT/"HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv")
                    if r["comparison"]=="A_minus_B")
    if abs(point-float(comparison["difference_left_minus_right"]))>1e-12:
        raise AssertionError(("primary point",point,comparison))
    if max(abs(ci[i]-float(comparison[key])) for i,key in
           enumerate(("lower95_pointwise","upper95_pointwise")))>1e-12:
        raise AssertionError(("primary bootstrap CI",ci,comparison))
    marginal_a=float(np.mean([np.mean([v for _,v in groups[s,"no_repeat"]]) for s in range(6)]))
    marginal_b=float(np.mean([np.mean([v for _,v in groups[s,"iid"]]) for s in range(6)]))
    if abs((marginal_a-marginal_b)-point)>1e-12:
        raise AssertionError("Pathwise and marginal contrasts disagree")
    report={
        "status":"PASS_independent_half_amplitude_pathwise_reconstruction",
        "confirmation_namespace":42,
        "path_rows":len(rows),
        "scene_path_sets_verified":18,
        "path_ids_each_scene_arm":"0..4223, unique and complete",
        "primary_estimate_recomputed":point,
        "primary_bootstrap_interval_recomputed":ci,
        "bootstrap_replicates":BOOT,
        "bootstrap_seed":lock["analysis"]["bootstrap_seed"],
        "A_equal_scene_rate":marginal_a,
        "B_equal_scene_rate":marginal_b,
        "new_random_numbers":0,
        "source_sha256":{
            "confirm_receipt":sha(OUT/"HALF_AMPLITUDE_CONFIRM_RECEIPT.json"),
            "pathwise_csv":sha(OUT/"HALF_AMPLITUDE_CONFIRM_PATHS.csv"),
            "summary_comparison":sha(OUT/"HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv"),
            "verifier":sha(Path(__file__)),
        },
    }
    (HERE/"HALF_AMPLITUDE_FINAL_VERIFY.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",
        encoding="utf-8",newline="\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
