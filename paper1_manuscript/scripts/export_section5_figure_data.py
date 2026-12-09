"""Export the frozen network graph and one existing paired confirmation path."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
W5_ROOT = Path(r"D:\paperlast-w5-frozen-b5d2bb9")
STUDY = (
    Path(r"D:\paperlast-manuscript-control-refinement")
    / "paper1_joint_watermark_fusion_20261126"
    / "watermark_research"
    / "half_amplitude_confirm_20261130"
)
CONFIRMATION = STUDY / "confirm_split42"

sys.path.insert(0, str(STUDY))
import half_amplitude_study as study  # noqa: E402


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_network() -> dict[str, str]:
    config_path = (
        W5_ROOT
        / "paper1_original50_source_20261121"
        / "configuration_snapshot.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    graph = config["graph"]
    positions = graph["positions"]
    adjacency = np.asarray(graph["adjacency"], dtype=int)
    rows = []

    for node in range(config["node_count"]):
        x, y = positions[str(node)]
        rows.append({"kind": "node", "source": node, "target": "", "x": x, "y": y})

    for source, target in zip(*np.where(np.triu(adjacency, k=1) != 0)):
        rows.append({"kind": "edge", "source": source, "target": target, "x": "", "y": ""})

    for item in config["attack_links"]:
        rows.append({
            "kind": "attacked",
            "source": item["sender"],
            "target": item["receiver"],
            "x": "",
            "y": "",
        })

    if len(positions) != 50 or len([row for row in rows if row["kind"] == "edge"]) != graph["edge_count"]:
        raise ValueError("The archived topology does not match its registered graph size.")

    data_path = PROJECT / "figures" / "50node_topology_data.csv"
    write_rows(
        data_path,
        ["kind", "source", "target", "x", "y"],
        rows,
    )
    return {
        "configuration_snapshot_sha256": sha256(config_path),
        "topology_data_sha256": sha256(data_path),
    }


def export_paired_trace() -> dict[str, object]:
    # Select the median IID registered-tail path in scene 0, then reconstruct
    # its time histories from the locked split-42 seed namespace.
    scene = 0
    path_rows = list(csv.DictReader(
        (CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_PATHS.csv").open(
            "r", encoding="utf-8", newline=""
        )
    ))
    iid_tail_paths = sorted(
        (
            row for row in path_rows
            if int(row["scene"]) == scene
            and row["arm"] == "iid"
            and row["registered_tail"] == "1"
        ),
        key=lambda row: float(row["attack_five_mse"]),
    )
    selected = iid_tail_paths[len(iid_tail_paths) // 2]
    batch = int(selected["batch"])
    path_id = int(selected["path_id"])
    local_path = path_id - batch * study.CHUNK
    archived = {
        row["arm"]: row
        for row in path_rows
        if int(row["scene"]) == scene
        and int(row["batch"]) == batch
        and int(row["path_id"]) == path_id
    }
    if set(archived) != {"no_repeat", "iid", "no_opposite"}:
        raise ValueError("The selected path is missing from the confirmation archive.")
    if archived["iid"]["mse_gt1"] != "1" or archived["no_repeat"]["mse_gt1"] != "0":
        raise ValueError("The selected path does not match the registered paired outcomes.")

    run, thresholds = study.load_frozen_thresholds()
    source, model, estimator, operators, physical, uniforms, _ = study.confirmation_inputs(
        scene, population=2, batch=batch, count=study.CHUNK, model_index=0
    )
    angle = study.ANGLES[scene // 2]
    onset = study.ONSETS[scene % 2]
    stop = onset + 60
    display_ticks = range(onset - 10, stop + 6)
    fixture = source.rotated_raw_attack(model, angle)[0][50:110]
    raw = physical.y[:, :, model.links[:, 1]]
    all_scores = {}
    all_mse = {}
    all_displacements = {}
    all_key_codes = {}

    physical_path = SimpleNamespace(
        x=physical.x[local_path:local_path + 1],
        y=physical.y[local_path:local_path + 1],
    )
    clean_delta = np.zeros((1, 150, 6, 2))
    clean_world = estimator(
        model,
        physical_path,
        clean_delta,
        sender_packets=physical_path.y,
        gate_override=np.zeros((1, 150, 6), dtype=bool),
    )
    all_mse["clean"] = np.mean(
        np.sum(
            (clean_world.post - physical_path.x[:, :, None, :]) ** 2,
            axis=-1,
        )[:, :, model.receiver_ids],
        axis=(0, 2),
    )

    for arm in ("no_repeat", "iid"):
        codes = study.frozen.rotation_codes(uniforms, arm)
        keys = study.exp.ROTATION[codes][:, :, model.links[:, 1]]
        delta = np.zeros_like(raw)
        delta[:, onset:stop] = (
            keys[:, onset:stop] @ fixture[None, ..., None]
        )[..., 0] * study.HALF_SCALE
        scores = study.exp.receiver.matched(raw + delta, keys, operators)
        gate = scores > thresholds[arm]
        world = estimator(
            model,
            physical_path,
            delta[local_path:local_path + 1],
            sender_packets=physical_path.y,
            gate_override=gate[local_path:local_path + 1],
        )
        instantaneous = np.mean(
            np.sum(
                (world.post - physical_path.x[:, :, None, :]) ** 2,
                axis=-1,
            )[:, :, model.receiver_ids],
            axis=(0, 2),
        )
        archived_mse = float(archived[arm]["attack_five_mse"])
        reconstructed_mse = float(instantaneous[onset:stop].mean())
        if not np.isclose(reconstructed_mse, archived_mse, rtol=1e-11, atol=1e-12):
            raise ValueError(
                f"{arm} replay mismatch: {reconstructed_mse} vs {archived_mse}"
            )
        all_scores[arm] = scores[local_path]
        all_mse[arm] = instantaneous
        all_displacements[arm] = delta[local_path]
        all_key_codes[arm] = codes[local_path][:, model.links[:, 1]]

    first_crossing = {
        arm: next(
            tick for tick in range(onset, stop)
            if all_scores[arm][tick, 1] > thresholds[arm]
        )
        for arm in ("no_repeat", "iid")
    }
    if first_crossing != {"no_repeat": 52, "iid": 53}:
        raise ValueError(f"The selected path's registered alarm timing changed: {first_crossing}")

    spike_tick = onset + int(np.argmax(all_mse["iid"][onset:stop]))
    spike_links = []
    edge_rows = []
    for arm in ("no_repeat", "iid"):
        for edge, (receiver, sender) in enumerate(model.links):
            score = float(all_scores[arm][spike_tick, edge])
            displacement = float(np.linalg.norm(all_displacements[arm][spike_tick, edge]))
            spike_links.append({
                "policy": arm,
                "sender": int(sender),
                "receiver": int(receiver),
                "score": score,
                "threshold": thresholds[arm],
                "accepted": bool(score <= thresholds[arm]),
                "decoded_displacement_norm": displacement,
                "key_word_ending_at_spike": all_key_codes[arm][spike_tick - 7:spike_tick + 1, edge].tolist(),
            })
            for tick in display_ticks:
                edge_rows.append({
                    "policy": arm,
                    "tick": tick,
                    "sender": int(sender),
                    "receiver": int(receiver),
                    "score": float(all_scores[arm][tick, edge]),
                    "threshold": thresholds[arm],
                    "accepted": int(all_scores[arm][tick, edge] <= thresholds[arm]),
                    "decoded_displacement_norm": float(np.linalg.norm(all_displacements[arm][tick, edge])),
                    "key_code": int(all_key_codes[arm][tick, edge]),
                })
    edge_path = PROJECT / "figures" / "paired_path_link_diagnostics.csv"
    write_rows(edge_path, list(edge_rows[0]), edge_rows)

    rows = []
    for tick in display_ticks:
        rows.append({
            "tick": tick,
            "score_no_repeat_link_3_to_2": all_scores["no_repeat"][tick, 1],
            "score_min_no_repeat": float(all_scores["no_repeat"][tick].min()),
            "threshold_no_repeat": thresholds["no_repeat"],
            "score_iid_link_3_to_2": all_scores["iid"][tick, 1],
            "score_min_iid": float(all_scores["iid"][tick].min()),
            "threshold_iid": thresholds["iid"],
            "mse5_no_repeat": all_mse["no_repeat"][tick],
            "mse5_iid": all_mse["iid"][tick],
            "mse5_clean": all_mse["clean"][tick],
        })

    data_path = PROJECT / "figures" / "typical_paired_path_data.csv"
    write_rows(
        data_path,
        [
            "tick",
            "score_no_repeat_link_3_to_2",
            "score_min_no_repeat",
            "threshold_no_repeat",
            "score_iid_link_3_to_2",
            "score_min_iid",
            "threshold_iid",
            "mse5_no_repeat",
            "mse5_iid",
            "mse5_clean",
        ],
        rows,
    )
    result = {
        "scene": scene,
        "onset": onset,
        "attack_stop_tick": stop,
        "batch": batch,
        "path_id": path_id,
        "selected_from": "median IID attack-window MSE among scene-0 registered-tail paths",
        "no_repeat_attack_five_mse": float(archived["no_repeat"]["attack_five_mse"]),
        "iid_attack_five_mse": float(archived["iid"]["attack_five_mse"]),
        "no_repeat_detection_by_packet_3": float(archived["no_repeat"]["early_link_rate"]),
        "iid_detection_by_packet_3": float(archived["iid"]["early_link_rate"]),
        "link_3_to_2_first_alarm_ticks": first_crossing,
        "iid_peak_tick": spike_tick,
        "iid_peak_instantaneous_mse": float(all_mse["iid"][spike_tick]),
        "no_repeat_instantaneous_mse_at_iid_peak": float(all_mse["no_repeat"][spike_tick]),
        "link_states_at_iid_peak": spike_links,
        "thresholds": {arm: thresholds[arm] for arm in ("no_repeat", "iid")},
    }
    lock_path = STUDY / "HALF_AMPLITUDE_LOCK_SPLIT42.json"
    archive_path = CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_PATHS.csv"
    result.update({
        "confirmation_lock_sha256": sha256(lock_path),
        "confirmation_paths_sha256": sha256(archive_path),
        "trace_data_sha256": sha256(data_path),
        "link_diagnostics_sha256": sha256(edge_path),
    })
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    manifest = {
        "topology": export_network(),
        "paired_path": export_paired_trace(),
    }
    (PROJECT / "figures" / "section5_figure_data_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
