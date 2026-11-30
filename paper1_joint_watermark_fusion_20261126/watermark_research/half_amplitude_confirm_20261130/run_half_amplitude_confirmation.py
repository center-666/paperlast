"""One-way namespace42 execution for the frozen half-amplitude confirmation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
W5=Path(os.environ.get("W5_ROOT",r"D:\paperlast-w5-frozen-b5d2bb9")).resolve()
STUDY=W5/"paper1_watermark_early_detection_20261125/comparators/transfer_validation"
OUT=HERE/"confirm_split42"
LOCK_PATH=HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json"
sys.path.insert(0,str(HERE))
import half_amplitude_study as implementation

ARMS=implementation.ARMS
SCENES=implementation.SCENES
BATCH_SIZE=32
ATTACK_BATCHES=132
HEALTH_BATCHES=128
ATTACK_N=BATCH_SIZE*ATTACK_BATCHES
HEALTH_N=BATCH_SIZE*HEALTH_BATCHES
LOCK_CODE_FILES=(
    ".gitattributes","HALF_AMPLITUDE_LOCK.json",
    "confirm_split41/FAILED_NAMESPACE41_RECEIPT.json",
    "confirm_split41/PROGRESS.json",
    "HALF_AMPLITUDE_PROTOCOL.md","half_amplitude_study.py",
    "build_half_amplitude_lock.py","run_half_amplitude_confirmation.py",
    "summarize_half_amplitude.py","verify_half_amplitude.py",
    "build_confirmation_report.py",
    "verify_namespace.py","build_preconfirm_report.py",
    "TIMING_CORRECTION.md","HALF_AMPLITUDE_GEOMETRY.csv",
    "DEVELOPMENT_PRECHECK.json","DEV_PATHS.csv","DEV_SCENE_PLANNING.csv",
    "DEV_OUTCOME_PATHS.csv","DEV_OUTCOME_SUMMARY.csv","NAMESPACE_AUDIT.json",
    "RESULTS_BEFORE_LOCK_ZH.md",
    "theory/THEORY_OPTIMALITY_ZH.md","theory/PROOF_REVIEW_ZH.md",
    "theory/RESULTS_A2_ZH.md","theory/SOURCES.json","theory/REVIEW.json",
    "theory/check_optimality.py","theory/SVD_CHECKS.csv",
    "theory/EXACT_FACTOR_IDENTITIES.json","theory/BOUNDARY_ALPHA_I.json",
    "theory/BOUNDARY_NONCOMMUTING.json","theory/POLICY_EXAMPLES.json",
    "theory/PAIR_ENTROPY_COUNTEREXAMPLE.json",
    "literature/LITERATURE_DIFFERENCES_ZH.md","literature/LITERATURE_SOURCES.json",
    "literature/PRIOR_ZHOU_FULLTEXT_REVIEW.json",
)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def git(cwd,*args):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True,encoding="utf-8").strip()


def atomic_json(path,data):
    path=Path(path)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",
                         encoding="utf-8",newline="\n")
    temporary.replace(path)


def atomic_npz(path,arrays):
    path=Path(path)
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def expected_ids(batch):
    return np.arange(batch*BATCH_SIZE,(batch+1)*BATCH_SIZE)


def validate_before_rng():
    if not LOCK_PATH.is_file():
        raise FileNotFoundError("Commit the one-way confirmation lock before execution.")
    lock=json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock["status"]!="LOCKED_preconfirmation":
        raise ValueError("Lock status does not permit confirmation.")
    if git(REPO,"status","--porcelain"):
        raise ValueError("Working tree must be clean before any confirmation RNG is created.")
    head=git(REPO,"rev-parse","HEAD")
    branch=git(REPO,"branch","--show-current")
    parent=git(REPO,"rev-parse","HEAD^")
    if parent!=lock["freeze_commit"] or branch!=lock["branch"]:
        raise ValueError("Current HEAD, parent or branch differs from the lock.")
    relative=LOCK_PATH.relative_to(REPO).as_posix()
    indexed=subprocess.check_output(["git","show",f"HEAD:{relative}"],cwd=REPO)
    index_lf=indexed.replace(b"\r\n",b"\n")
    work_lf=LOCK_PATH.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(index_lf).digest()!=hashlib.sha256(work_lf).digest():
        raise ValueError("Indexed lock blob differs from the runtime lock file.")
    if sys.version!=lock["python"]:
        raise ValueError(("Python version mismatch",sys.version,lock["python"]))
    if np.__version__!=lock["numpy"]:
        raise ValueError(("NumPy version mismatch",np.__version__,lock["numpy"]))
    import scipy
    import mpmath
    if scipy.__version__!=lock["scipy"]:
        raise ValueError(("SciPy version mismatch",scipy.__version__,lock["scipy"]))
    if mpmath.__version__!=lock["mpmath"]:
        raise ValueError(("mpmath version mismatch",mpmath.__version__,lock["mpmath"]))
    if git(W5,"rev-parse","HEAD")!=lock["W5_frozen_commit"]:
        raise ValueError("Frozen W5 read-only dependency commit changed.")
    for relative,record in lock["local_freeze_file_hashes"].items():
        if sha(HERE/relative)!=record["sha256"]:
            raise ValueError(("Local frozen file changed",relative))
    for relative,record in lock["W5_source_hashes"].items():
        if sha(W5/relative)!=record["sha256"]:
            raise ValueError(("W5 dependency source changed",relative))
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Namespace41 output already exists. Preserve the prior receipt and use a new namespace.")
    return lock,head


def save_attack_batch(path,scene,batch,results):
    ids=results["no_repeat"]["path_id"]
    if not np.array_equal(ids,expected_ids(batch)):
        raise AssertionError(("path index mapping",scene,batch,ids))
    arrays={
        "path_id":ids.astype(np.int64),
        "scene":np.full(BATCH_SIZE,scene,dtype=np.int16),
        "schedule_batch":np.full(BATCH_SIZE,batch,dtype=np.int16),
    }
    for arm in ARMS:
        record=results[arm]
        arrays[f"{arm}_early_edge_mask"]=record["early_link_mask"].astype(np.uint8)
        arrays[f"{arm}_early_by_report_mask"]=record["early_by_report_mask"].astype(np.uint8)
        arrays[f"{arm}_prior_alarm"]=record["prior_alarm"].astype(np.uint8)
        arrays[f"{arm}_attack_five_mse"]=record["attack_five_mse"]
        arrays[f"{arm}_recovery_five_mse"]=record["recovery_five_mse"]
        arrays[f"{arm}_late_large_accept_mask"]=record["late_large_accept_mask"].astype(np.uint8)
        arrays[f"{arm}_mse_gt1"]=record["mse_gt1"].astype(np.uint8)
        arrays[f"{arm}_registered_tail"]=record["registered_tail"].astype(np.uint8)
        arrays[f"{arm}_half_scale_norm_ratio"]=record["half_scale_norm_ratio"]
        arrays[f"{arm}_half_scale_energy_ratio"]=record["half_scale_energy_ratio"]
    arrays["negative_reference_attack_five_mse"]=results["negative_attack_five_mse"]
    atomic_npz(path,arrays)
    return {
        "file":path.name,"kind":"attack","sha256":sha(path),"bytes":path.stat().st_size,
        "scene":scene,"batch":batch,"path_ids":[int(ids[0]),int(ids[-1])],
        "paths":len(ids),
    }


def save_health_batch(path,model,batch,results):
    ids=results["path_id"]
    if not np.array_equal(ids,expected_ids(batch)):
        raise AssertionError(("health path index mapping",model,batch,ids))
    arrays={"path_id":ids.astype(np.int64),
            "model":np.asarray(model),
            "schedule_batch":np.full(BATCH_SIZE,batch,dtype=np.int16)}
    for arm in ARMS:
        arrays[f"{arm}_path_fwer"]=results[arm].astype(np.uint8)
    atomic_npz(path,arrays)
    return {"file":path.name,"kind":"health","sha256":sha(path),"bytes":path.stat().st_size,
            "model":model,"batch":batch,"path_ids":[int(ids[0]),int(ids[-1])],
            "paths":len(ids)}


def main():
    lock,head=validate_before_rng()
    OUT.mkdir(parents=True,exist_ok=False)
    receipt={
        "status":"RUNNING_namespace42_half_amplitude_confirmation",
        "lock_commit":head,"lock_sha256":sha(LOCK_PATH),
        "runner_sha256":sha(Path(__file__)),
        "namespace_root":lock["seed_namespace_root"],
        "excluded_prior_namespace_attempts":lock.get("prior_failed_namespace41_receipt_sha256"),
        "random_numbers_consumed":False,
        "in_flight_batch":None,"attack_batches":[],"health_batches":[],
    }
    atomic_json(OUT/"PROGRESS.json",receipt)
    try:
        thresholds=lock["thresholds"]
        for scene in lock["scenario_order"]:
            scene_id=int(scene["scene"])
            for batch in range(ATTACK_BATCHES):
                receipt["random_numbers_consumed"]=True
                receipt["in_flight_batch"]={"kind":"attack","scene":scene_id,
                                             "model":"unstable","batch":batch}
                atomic_json(OUT/"PROGRESS.json",receipt)
                values=implementation.run_confirmation_attack_batch(
                    scene_id,batch,BATCH_SIZE,thresholds)
                filename=f"attack_unstable_scene{scene_id:02d}_batch{batch:03d}.npz"
                record=save_attack_batch(OUT/filename,scene_id,batch,values)
                receipt["attack_batches"].append(record)
                receipt["in_flight_batch"]=None
                receipt["completed_attack_batches"]=len(receipt["attack_batches"])
                atomic_json(OUT/"PROGRESS.json",receipt)
            print("half-amplitude attack scene complete",scene_id,flush=True)
        for model in ("unstable","stable"):
            for batch in range(HEALTH_BATCHES):
                receipt["random_numbers_consumed"]=True
                receipt["in_flight_batch"]={"kind":"health","model":model,
                                             "batch":batch}
                atomic_json(OUT/"PROGRESS.json",receipt)
                values=implementation.run_confirmation_health_batch(
                    model,batch,BATCH_SIZE,lock["thresholds_by_model"])
                filename=f"health_{model}_batch{batch:03d}.npz"
                record=save_health_batch(OUT/filename,model,batch,values)
                receipt["health_batches"].append(record)
                receipt["in_flight_batch"]=None
                receipt["completed_health_batches"]=len(receipt["health_batches"])
                atomic_json(OUT/"PROGRESS.json",receipt)
            print("half-amplitude health complete",model,flush=True)
        if len(receipt["attack_batches"])!=6*ATTACK_BATCHES:
            raise AssertionError("Attack batch inventory is incomplete.")
        if len(receipt["health_batches"])!=2*HEALTH_BATCHES:
            raise AssertionError("Health batch inventory is incomplete.")
        receipt["status"]="PASS_independent_half_amplitude_confirmation_run"
        receipt["attack_paths_per_scene"]=ATTACK_N
        receipt["attack_paths_total"]=6*ATTACK_N
        receipt["health_paths_per_model"]=HEALTH_N
        receipt["health_paths_total"]=2*HEALTH_N
        receipt["thresholds"]=thresholds
        receipt["health_thresholds_by_model"]=lock["thresholds_by_model"]
        receipt["path_identity_regression"]={
            "W5_split21_probe_comparison":"exact, checked before lock",
            "new_path_ids":"0..4223 per scene in 132 batches",
        }
        receipt["interpretation"]="New namespace42 paths become confirmation only through this complete success receipt and lock identity."
        atomic_json(OUT/"HALF_AMPLITUDE_CONFIRM_RECEIPT.json",receipt)
        (OUT/"PROGRESS.json").unlink()
        print(json.dumps({"status":receipt["status"],
                          "attack_batches":len(receipt["attack_batches"]),
                          "health_batches":len(receipt["health_batches"]),
                          "attack_paths":receipt["attack_paths_total"],
                          "health_paths":receipt["health_paths_total"]},indent=2))
    except Exception as error:
        failure={
            "status":"FAILED_namespace42_half_amplitude_confirmation",
            "namespace_root":lock["seed_namespace_root"],
            "random_numbers_consumed":receipt["random_numbers_consumed"],
            "completed_attack_batches":len(receipt["attack_batches"]),
            "completed_health_batches":len(receipt["health_batches"]),
            "in_flight_batch":receipt.get("in_flight_batch"),
            "exception_type":type(error).__name__,"error":str(error),
            "lock_sha256":receipt["lock_sha256"],
            "runner_sha256":receipt["runner_sha256"],
            "completed_batch_receipts":receipt["attack_batches"]+receipt["health_batches"],
            "excluded_from_inference":True,
        }
        atomic_json(OUT/"FAILED_NAMESPACE42_RECEIPT.json",failure)
        raise


if __name__=="__main__":
    main()
