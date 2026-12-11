"""Export exact arrays and a hash-addressed snapshot of the original dependencies."""
import inspect
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from experiment_platform import HERE, PROJECT, setup, original, sha, json_save


def main():
    source, model, generate, estimator, operators, spatial, _=setup()
    folder=HERE/"inputs"
    folder.mkdir(exist_ok=True)
    arrays={name:getattr(model,name) for name in (
        "A","Q","H","R","links","receiver_ids","K_lookup","G_lookup","F_lookup","adjacency","Z")}
    arrays["attack_waveforms"]=np.array([
        .5*source.rotated_raw_attack(model,angle)[0][50:110] for angle in (0.,-45.,45.)])
    arrays["rotation_book"]=original.ROT
    for (width,startup),(blocks,ha) in operators.items():
        arrays[f"time_blocks_{width}_{int(startup)}"]=blocks
        arrays[f"time_ha_{width}_{int(startup)}"]=ha
    for edge,(local,remote,cov,scale) in enumerate(spatial):
        arrays[f"spatial_local_{edge}"]=local
        arrays[f"spatial_remote_{edge}"]=remote
        arrays[f"spatial_covariance_{edge}"]=cov
        arrays[f"spatial_scale_{edge}"]=np.array(scale)
    np.savez_compressed(folder/"original_platform.npz",**arrays)
    json_save(folder/"original_configuration.json",model.cfg)
    json_save(folder/"original_gain_rows.json",model.gain_data)
    reference=[]
    for scene in range(6):
        source_folder=PROJECT/"reviews/receiver_mechanism_screen_20261211/results/prototype"
        gate=[]
        for batch in range(4):
            with np.load(source_folder/f"main_exact_{scene}_{batch}.npz") as data:
                gate.append(data["alarms"])
        with np.load(PROJECT/f"results/weighted_045_main13/scene_{scene}.npz") as data:
            reference.append(dict(gates=np.concatenate(gate),mse=data["mse"][:128],
                                  early_scores=data["early_scores"][:128],hits=data["hits"][:128]))
    np.savez_compressed(folder/"development_reference.npz",
                        **{k:np.stack([r[k] for r in reference]) for k in reference[0]})
    roots=(PROJECT.parent,original.base.BACKEND,
           Path(r"D:\paperlast-receiver-aware-schedule"))
    files=set()
    for module in list(sys.modules.values()):
        filename=getattr(module,"__file__",None)
        if not filename:
            continue
        path=Path(filename).resolve()
        if path.suffix==".py" and any(path.is_relative_to(root) for root in roots):
            files.add(path)
    for relative in (
        "paper1_common_g50_gain_acceptance_20261121/gain_table.json",
        "paper1_common_g50_gain_acceptance_20261121/physical_configuration.json",
        "paper1_original50_source_20261121/configuration_snapshot.json",
        "paper1_original50_source_20261121/source/simulation_revised_detection_metrics_complete_v2.py",
        "paper1_watermark_early_detection_20261125/comparators/projection.c",
    ):
        files.add(original.base.BACKEND/relative)
    files.add(original.ARCHIVE/"original_baldoni_runner_v10.py")
    receipt=[]
    for path in sorted(files):
        if path.is_relative_to(HERE):
            continue
        root=next(root for root in roots if path.is_relative_to(root))
        relative=Path("platform_sources")/(sha(path)[:12]+"_"+path.name)
        target=HERE/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        receipt.append(dict(original_path=str(path),snapshot=relative.as_posix(),sha256=sha(path)))
    json_save(HERE/"SOURCE_INDEX.json",dict(
        snapshots=receipt,
        model_arrays_sha256=sha(folder/"original_platform.npz"),
        reference_sha256=sha(folder/"development_reference.npz"),
        source_roles=dict(generator=inspect.getsourcefile(generate),estimator=inspect.getsourcefile(estimator)),
        reconstruction="Use the original D-drive platform paths in the source map, or restore these exact dependency trees under equivalent configured roots. Baseline comparison additionally reads frozen manuscript result archives already in the original project."))
    analysis_names=("summarize.py","verify.py","witnesses.py","plot.py","package.py","baseline_check.py","audit.py","export_sources.py")
    json_save(HERE/"ANALYSIS_SOURCES.json",dict(
        purpose="Post-run audit of final reporting, packaging and verification sources. Confirmation seed and core detector/runner source hashes remain frozen in CONFIRMATION_PROTOCOL.json.",
        sources={name:sha(HERE/name) for name in analysis_names}))
    print("Exported",len(receipt),"source dependencies and original platform arrays.")


if __name__=="__main__":
    main()
