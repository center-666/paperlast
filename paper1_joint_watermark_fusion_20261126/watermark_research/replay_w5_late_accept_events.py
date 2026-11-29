"""Replay the W5 iid-only late-large-accept paths with exact archived streams."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp
import rotation_markov as markov

OUT = Path(__file__).resolve().parent
CHUNK = 32
ARMS = {"iid": "quarter_iid_exact", "no_repeat": "quarter_no_repeat_exact"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets(folder):
    selected = {}
    for mi, model in enumerate(exp.MODEL):
        selected[model] = {}
        for scene in range(6):
            with np.load(folder / f"{model}_attack_{scene}.npz") as archive:
                iid = archive["quarter_iid_exact_large_late_accept_count"]
                no_repeat = archive["quarter_no_repeat_exact_large_late_accept_count"]
                event_ids = np.flatnonzero((iid > 0) & (no_repeat == 0)).tolist()
                clean_ids = np.flatnonzero((iid == 0) & (no_repeat == 0))
                if not len(clean_ids):
                    raise ValueError(f"No event-free comparison path in {model} scene {scene}")
                selected[model][scene] = {"iid_only_event": event_ids,
                                          "event_free_control": [int(clean_ids[0])]}
    return selected


def replay(model_index, scene, batch, requested, threshold_map):
    label = exp.MODEL[model_index]
    source, model, physical_fn, common_g, ops = exp.old.backend(label)
    n = CHUNK
    source, model, physical, ops, uniforms, negative = markov.streams(
        n, 16, model_index, scene, batch, 2)
    raw = physical.y[:, :, model.links[:, 1]]
    onset = markov.ONSETS[scene % 2]
    stop = onset + 60
    keys = {
        "iid": markov.quarter_keys(uniforms, False)[0][:, :, model.links[:, 1]],
        "no_repeat": markov.quarter_keys(uniforms, True)[0][:, :, model.links[:, 1]],
    }
    fixture = source.rotated_raw_attack(model, markov.ANGLES[scene // 2])[0][50:110]
    rows = []
    summaries = []
    for arm, key in keys.items():
        delta = np.zeros_like(raw)
        delta[:, onset:stop] = (key[:, onset:stop] @ fixture[None, ..., None])[..., 0]
        score = exp.receiver.matched(raw + delta, key, ops)
        threshold = threshold_map[label][ARMS[arm]]
        gate = score > threshold
        world = common_g(model, physical, delta, sender_packets=physical.y,
                         gate_override=gate)
        node_error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
        attack_mse = node_error[:, onset:stop, model.receiver_ids].mean(axis=(1, 2))
        recovery_mse = node_error[:, stop:, model.receiver_ids].mean(axis=(1, 2))
        counts = np.zeros(n, dtype=np.int16)
        for local in range(n):
            for edge in range(6):
                alarm = gate[local, onset:stop, edge]
                hits = np.flatnonzero(alarm)
                if not hits.size:
                    continue
                first = onset + int(hits[0])
                later = np.arange(first + 1, stop)
                accepted = later[~gate[local, later, edge]]
                counts[local] += int(np.count_nonzero(
                    np.linalg.norm(delta[local, accepted, edge], axis=1) >= 100.))
        for path_id in requested:
            local = path_id - batch * CHUNK
            first_by_edge = []
            for edge in range(6):
                hits = np.flatnonzero(gate[local, onset:stop, edge])
                first_by_edge.append(onset + int(hits[0]) if hits.size else -1)
            summaries.append({"model": label, "scene": scene, "path_id": path_id,
                              "arm": arm, "onset": onset,
                              "attack_mse": float(attack_mse[local]),
                              "recovery_mse": float(recovery_mse[local]),
                              "late_large_accept_count": int(counts[local]),
                              "first_alarm_by_edge": first_by_edge})
            for tick in range(onset, stop):
                for edge, (receiver, sender) in enumerate(model.links):
                    rows.append({"model": label, "scene": scene, "path_id": path_id,
                                 "arm": arm, "tick": tick, "edge": edge,
                                 "receiver": int(receiver), "sender": int(sender),
                                 "alarm": int(gate[local, tick, edge]),
                                 "first_alarm_tick": first_by_edge[edge],
                                 "injected_norm": float(np.linalg.norm(delta[local, tick, edge])),
                                 "accepted": int(not gate[local, tick, edge]),
                                 "node26_post_block_error": float(node_error[local, tick, 26]),
                                 "five_node_tick_mse": float(node_error[local, tick, model.receiver_ids].mean())})
    return summaries, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run_path = args.archive / "RUN.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    thresholds = {model: {arm: float(value["threshold"])
                          for arm, value in records.items()}
                  for model, records in run["thresholds"].items()}
    chosen = targets(args.archive)
    summary_rows, event_rows = [], []
    for model_index, model in enumerate(exp.MODEL):
        for scene in range(6):
            selected = chosen[model][scene]
            path_ids = sorted(selected["iid_only_event"] + selected["event_free_control"])
            batches = sorted({path_id // CHUNK for path_id in path_ids})
            for batch in batches:
                requested = [p for p in path_ids if p // CHUNK == batch]
                summary, events = replay(model_index, scene, batch, requested, thresholds)
                summary_rows.extend(summary)
                event_rows.extend(events)
            with np.load(args.archive / f"{model}_attack_{scene}.npz") as archive:
                for path_id in path_ids:
                    for arm, tag in ARMS.items():
                        row = next(r for r in summary_rows if r["model"] == model and
                                   r["scene"] == scene and r["path_id"] == path_id and
                                   r["arm"] == arm)
                        stored_count = int(archive[f"{tag}_large_late_accept_count"][path_id])
                        stored_attack = float(archive[f"{tag}_attack_mse"][path_id])
                        if row["late_large_accept_count"] != stored_count:
                            raise AssertionError((model, scene, path_id, arm, "event count"))
                        if abs(row["attack_mse"] - stored_attack) > 3e-10:
                            raise AssertionError((model, scene, path_id, arm, "attack MSE"))
    for filename, rows in (("W5_LATE_EVENT_PATHS.csv", summary_rows),
                           ("W5_LATE_EVENT_TICKS.csv", event_rows)):
        with (OUT / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    receipt = {"status": "PASS_old_seed_targeted_event_replay",
               "interpretation": "Post-hoc exact W5 path replay, regression only; not a new confirmation.",
               "W5_RUN_sha256": sha(run_path),
               "runner_sha256": sha(Path(__file__)),
               "rotation_markov_sha256": sha(COMPARATOR / "rotation_markov.py"),
               "experiment_sha256": sha(COMPARATOR / "experiment.py"),
               "projection_c_sha256": sha(COMPARATOR / "projection.c"),
               "archive_sha256": {f"{model}_attack_{scene}.npz": sha(args.archive / f"{model}_attack_{scene}.npz")
                                  for model in exp.MODEL for scene in range(6)},
               "selected_paths": chosen,
               "arms": ARMS,
               "thresholds": thresholds,
               "path_rows": len(summary_rows), "tick_edge_rows": len(event_rows),
               "endpoint_regression": "All selected-path late-large-accept counts and attack MSE values exactly checked to 3e-10 against stored endpoint archives.",
               "outputs_sha256": {name: sha(OUT / name) for name in
                                  ("W5_LATE_EVENT_PATHS.csv", "W5_LATE_EVENT_TICKS.csv")}}
    (OUT / "W5_LATE_EVENT_REPLAY.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "paths": len(summary_rows),
                      "tick_edge_rows": len(event_rows), "selected": chosen}, indent=2))


if __name__ == "__main__":
    main()
