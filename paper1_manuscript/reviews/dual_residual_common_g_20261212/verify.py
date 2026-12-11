"""Read-only reproducibility checks for protocols, thresholds, results and source snapshots."""
import csv
import json
import numpy as np
from experiment_platform import ARMS, HERE, PROJECT, SCENES, original, sha, json_save


def main():
    confirmations=json.loads((HERE/"CONFIRMATION_PROTOCOL.json").read_bytes())
    fingerprints=json.loads((PROJECT/"results/main13/FILE_SHA256.json").read_bytes())
    fingerprint_gaps=[]
    for name,digest in fingerprints.items():
        if not (PROJECT/name).exists() or sha(PROJECT/name)!=digest:
            fingerprint_gaps.append(name)
    receipt=json.loads((HERE/"SOURCE_INDEX.json").read_bytes())
    for entry in receipt["snapshots"]:
        assert sha(HERE/entry["snapshot"])==entry["sha256"],entry
    reporting=json.loads((HERE/"ANALYSIS_SOURCES.json").read_bytes())
    for name,expected in reporting["sources"].items():
        assert sha(HERE/name)==expected,name
    for name,expected in confirmations["frozen_sources"].items():
        assert sha(HERE/name)==expected,name
    assert sha(HERE/"inputs/original_platform.npz")==receipt["model_arrays_sha256"]
    assert sha(HERE/"inputs/development_reference.npz")==receipt["reference_sha256"]
    old=PROJECT/"reviews/receiver_mechanism_screen_20261211"
    previous={}
    if (old/"FILE_SHA256.json").exists():
        previous=json.loads((old/"FILE_SHA256.json").read_bytes())
        for name,expected in previous.items():
            assert sha(old/name)==expected,name
    assert sha(HERE/"development/decision.json")==confirmations["development_decision_sha256"]
    for name,digest in confirmations["frozen_sources"].items():
        assert sha(HERE/name)==digest,name
    checks={}
    for stage in ("development","confirmation"):
        folder=HERE/stage
        protocol=json.loads((HERE/(stage.upper()+"_PROTOCOL.json")).read_bytes())
        if stage=="confirmation":
            execution=json.loads((folder/"execution.json").read_bytes())
            assert execution["protocol_sha256"]==sha(HERE/(stage.upper()+"_PROTOCOL.json"))
        thresholds=json.loads((folder/"thresholds.json").read_bytes())
        with np.load(folder/"calibration.npz") as data:
            maxima=data["maxima"]
            assert len(maxima)==protocol["calibration"]
            for i,arm in enumerate(ARMS):
                actual=original.base.frozen.cutoff(maxima[:,i])["threshold"]
                np.testing.assert_allclose(actual,thresholds[arm],atol=1e-9,rtol=0)
        with np.load(folder/"health.npz") as data:
            assert len(data["mse"])==protocol["health"]
            health=list(csv.DictReader((folder/"health.csv").open(encoding="utf8")))
            for i,arm in enumerate(ARMS):
                row=health[i]
                assert row["arm"]==arm
                assert int(row["alarms"])==int((data["maxima"][:,i]>thresholds[arm]).sum())
                np.testing.assert_allclose(float(row["healthy_mse"]),data["mse"][:,i,20:].mean(),atol=1e-12)
        per_scene=[]
        for scene,(_,onset) in enumerate(SCENES):
            with np.load(folder/f"scene_{scene}.npz") as data:
                assert len(data["mse"])==protocol["attack_per_scene"]
                gates=(data["masks"][...,None]&(1<<np.arange(6)))!=0
                assert not gates[:,:,:5].any()
                metrics=np.stack((data["mse"][:,1,onset:onset+3].mean(1)-data["mse"][:,0,onset:onset+3].mean(1),
                                  data["mse"][:,1,onset:onset+60].mean(1)-data["mse"][:,0,onset:onset+60].mean(1),
                                  data["mse"][:,1,onset+60:].mean(1)-data["mse"][:,0,onset+60:].mean(1)),axis=1)
                per_scene.append(metrics)
                assert np.isfinite(data["mse"]).all()
        actual=np.concatenate(per_scene).mean(0)
        decision=json.loads((folder/"decision.json").read_bytes())
        expected=[decision[name]["difference"] for name in ("primary","attack","recovery")]
        np.testing.assert_allclose(actual,expected,atol=2e-14)
        checks[stage]=dict(attack_paths=len(np.concatenate(per_scene)),healthy_paths=protocol["health"],
                           maxima_thresholds="verified",paired_mean="verified")
    pairs=json.loads((HERE/"confirmation/all50_witness_verification.json").read_bytes())
    max_state=max(row["state_max_error"] for row in pairs)
    assert max_state<2e-8
    assert json.loads((HERE/"ALGEBRA_AND_CAUSALITY.json").read_bytes())["passed"]
    result=dict(status="PASS",frozen_fingerprints=len(fingerprints),external_reference_fingerprint_gaps=fingerprint_gaps,
                previous_review_fingerprints=len(previous),source_snapshots=len(receipt["snapshots"]),
                confirmation_frozen_sources="verified",stages=checks,witness_all50_max_state_error=max_state)
    json_save(HERE/"VERIFICATION.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
