"""Validate published tables and record the complete experimental hash manifest."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol=json.loads((HERE/"protocol.json").read_bytes())
    provenance=json.loads((HERE/"provenance.json").read_bytes())
    audit_files={}
    for name in ("first_holdout","development_snapshot_domains160_170"):
        folder=HERE/name
        audit_files[name]={p.relative_to(HERE).as_posix():sha(p)
                           for p in sorted(folder.rglob("*")) if p.is_file()}
    (HERE/"development_audits.json").write_text(
        json.dumps(audit_files,indent=2)+"\n",encoding="utf8")
    for name,digest in provenance["inputs"].items():
        assert sha(HERE/"inputs"/name)==digest
    assert sha(HERE/"protocol.json")==provenance["protocol_sha256"]
    parity=json.loads((HERE/"parity.json").read_bytes())
    assert parity["shared_complete_max_error"]==0
    assert parity["independently_rebuilt_complete_error"]<3e-11
    assert parity["gap_svd_oracle_error"]<1e-12
    summaries=read("summary.csv")
    contrast=read("paired_contrasts.csv")
    fwer={(float(r["rate"]),r["arm"]):r for r in summaries if r["role"]=="healthy" and r["mode"]=="calibrated" and r["metric"]=="path_alarm"}
    assert len(fwer)==6
    thresholds=read("thresholds.csv")
    assert len(thresholds)==6
    assert all(float(r["one_sided_fwer_upper"])<=protocol["alarm_fwer_target"] for r in thresholds)
    assert all(float(r["confidence"])==protocol["threshold_fwer_confidence"] for r in thresholds)
    paired={(r["role"],r["mode"],float(r["rate"]),r["metric"]):r for r in contrast}
    for metric in ("edge_pod","mse4","mse12","node0"):
        assert float(paired["confirmation","calibrated",0,metric]["estimate"])==0
    attack=read("attack_confirmation.csv")
    assert len(attack)==protocol["confirmation_paths_per_scene"]*6*3*2*2
    assert {(float(r["rate"]),r["mode"],r["arm"]) for r in attack}=={
        (d,m,a) for d in protocol["dropout_rates"] for m in ("calibrated","frozen") for a in ("full","single_gap")}
    assert all(int(r["path"]) in range(512) for r in attack)
    geometry=read("geometry_summary.csv")
    assert len(geometry)==6*8*8 and all(int(r["rank0"])==int(r["rank1"])==0 and int(r["rank2"])==int(r["words"]) for r in geometry)
    coverage=read("coverage.csv")
    assert [(int(r["lost_no_opportunity"]),int(r["covered"])) for r in coverage]==[(4258,3706),(7564,5521)]
    with np.load(HERE/"geometry_spectra.npz",allow_pickle=False) as spectra:
        gaps=[spectra[k] for k in spectra if k.endswith("_lambda_min") and "_lag0_" not in k]
        assert min(float(x.min()) for x in gaps)>0
    receipt=dict(
        experiment="single-gap timestamp-aware W5 receiver",
        frozen_W5_commit=provenance["historical_commit"],
        prior_opportunity_commit=provenance["historical_opportunity_commit"],
        frozen_backend_commit=provenance["backend_commit"],
        protocol=protocol,
        pinned_source_provenance=provenance,
        parity=parity,
        sample_counts=dict(healthy_calibration_paths_per_rate_arm=2048,healthy_holdout_paths_per_rate_arm=protocol["healthy_evaluation_paths"],
                           attack_development_paths=6*128,attack_confirmation_paths_per_rate_arm=6*512),
        heldout_FWER={f"{rate}:{arm}":{k:float(r[k]) for k in ("n","mean","low95","high95")}
                      for (rate,arm),r in fwer.items()},
        thresholds={f"{r['rate']}:{r['arm']}":{k:float(r[k]) for k in
                     ("threshold","calibration_tail","one_sided_fwer_upper","confidence")}
                    | {"rank":int(r["rank"]),"n":int(r["n"])} for r in thresholds},
        confirmation_contrasts={f"{rate}:{metric}":{k:float(paired["confirmation","calibrated",rate,metric][k]) for k in ("estimate","low95","high95")}
                                for rate in (.05,.1) for metric in ("edge_pod","mse4","mse12","node0")},
        historical_coverage=[{k:(float(r[k]) if k.startswith("fraction") or k=="rate" else int(r[k])) for k in ("rate","all_edge_paths","lost_no_opportunity","covered","fraction_all","fraction_target")} for r in coverage],
        geometry=dict(rows=len(geometry),gap_lambda_min=min(float(x.min()) for x in gaps)),
        csv_rows={f.name:sum(1 for _ in f.open(newline=""))-1 for f in sorted(HERE.glob("*.csv"))},
        development_audits=audit_files,
        artifact_files={p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob("*"))
                        if p.is_file() and p.name!="results.json" and "__pycache__" not in p.parts
                        and not {"first_holdout","development_snapshot_domains160_170"}.intersection(p.parts)})
    (HERE/"results.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(f"Validated {len(attack)} paired attack rows, {len(geometry)} geometry strata and {len(receipt['artifact_files'])} hashed files.")


if __name__=="__main__":
    main()
