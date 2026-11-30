"""Check the fresh namespace42 does not collide with prior research streams."""
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
W5=Path(r"D:\paperlast-w5-frozen-b5d2bb9")
ROOT=(20261130,883701,42)
PRIOR41=(20261130,883701,41)


def main():
    # Compare the full RNG root, not only the integer split label.
    records=[
        W5/"paper1_watermark_early_detection_20261125/comparators/transfer_validation/dev/RUN.json",
        W5/"paper1_watermark_early_detection_20261125/comparators/transfer_validation/confirm/RUN.json",
    ]
    seen=[]
    for path in records:
        run=json.loads(path.read_text(encoding="utf-8"))
        identity=run["identity"]
        namespace=tuple(identity["namespace"])
        if namespace[:3]==ROOT:
            raise AssertionError((path,namespace,"root collision"))
        seen.append({
            "path":str(path),"namespace":list(namespace),
            "paths_per_scene":identity["paths_per_scene"],
            "status":"PREVIOUSLY_OPENED_DEVELOPMENT_OR_THRESHOLD_SOURCE",
        })
    base="paper1_joint_watermark_fusion_20261126/watermark_research/"
    prior_specs=[
        ("split30_failed",base+"FAILED_NAMESPACE30_RECEIPT.json","receipt",30),
        ("split31_failed",base+"FAILED_NAMESPACE31_RECEIPT.json","receipt",31),
        ("split32_failed",base+"FAILED_NAMESPACE32_RECEIPT.json","receipt",32),
        ("split33_failed",base+"FAILED_NAMESPACE33_RECEIPT.json","receipt",33),
        ("split34_reserved",base+"RESERVED_NAMESPACE_NOTE_20261129.json","reserved",34),
        ("split35_reserved",base+"RESERVED_NAMESPACE_NOTE_20261129.json","reserved",35),
        ("split36_rejected_pre_rng",base+"RESERVED_NAMESPACE_NOTE_20261129.json","reserved",36),
        ("split37_reserved",base+"RESERVED_NAMESPACE_NOTE_20261129.json","reserved",37),
        ("split38_rejected_pre_rng",base+"BALDONI_W5_CONFIRM_PROTOCOL_V9_20261129.md","protocol",38),
        ("split39_failed_after_rng",base+"FAILED_NAMESPACE39_RECEIPT.json","receipt",39),
        ("split40_completed",base+"BALDONI_CONFIRM_LOCK_V10.json","lock",40),
    ]
    prior_baldoni=[]
    for label,relative,kind,split in prior_specs:
        if kind in ("receipt","lock"):
            data=json.loads(subprocess.check_output(
                ["git","show",f"HEAD:{relative}"],cwd=REPO))
            full_root=data.get("seed_root",[20261129,558017,split])
        else:
            full_root=[20261129,558017,split]
        prior_baldoni.append({
            "label":label,"split":split,"seed_root":full_root,
            "stream_family":"[20261129,558017,split,...]",
            "namespace_collision_with_new_root":tuple(full_root[:3])==ROOT,
            "source_path":relative,
        })
    if any(row["namespace_collision_with_new_root"] for row in prior_baldoni):
        raise AssertionError("A prior namespace collides with the new root")
    failure_path=HERE/"confirm_split41/FAILED_NAMESPACE41_RECEIPT.json"
    progress_path=HERE/"confirm_split41/PROGRESS.json"
    if not failure_path.is_file() or not progress_path.is_file():
        raise FileNotFoundError("Consumed namespace41 failure evidence is incomplete")
    failure=json.loads(failure_path.read_text(encoding="utf-8"))
    progress=json.loads(progress_path.read_text(encoding="utf-8"))
    if (failure.get("namespace_root")!=list(PRIOR41) or
        failure.get("random_numbers_consumed") is not True or
        failure.get("completed_attack_batches")!=0 or
        not failure.get("excluded_from_inference") or
        progress.get("namespace_root")!=list(PRIOR41) or
        progress.get("random_numbers_consumed") is not True):
        raise AssertionError("namespace41 was not correctly preserved as an excluded consumed failure")
    note={
        "status":"PASS_namespace42_root_audit",
        "new_root":list(ROOT),
        "prior_W5_splits_checked":seen,
        "prior_Baldoni_namespaces_checked":prior_baldoni,
        "prior_half_amplitude_attempts":[{
            "namespace":41,"seed_root":[20261130,883701,41],
            "receipt_path":"confirm_split41/FAILED_NAMESPACE41_RECEIPT.json",
            "progress_path":"confirm_split41/PROGRESS.json",
            "random_numbers_consumed":True,
            "completed_attack_batches":0,
            "excluded_from_inference":True,
        }],
        "new_seed_root_family":"[20261130,883701,42,model,scene,population,batch,component]",
        "reserved_note":"W5 transfer split21/22 and Baldoni split30-40 use separate root families. Namespace41 was consumed during an incomplete batch and is retained as excluded failure; namespace42 is the fresh confirmation root.",
        "new_random_numbers_consumed":False,
    }
    (HERE/"NAMESPACE_AUDIT.json").write_text(
        json.dumps(note,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(note,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
