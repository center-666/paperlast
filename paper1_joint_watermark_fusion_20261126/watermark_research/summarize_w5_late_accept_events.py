"""Summarize replayed W5 event paths and join the registered tail definition."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W5 = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators\markov_confirm")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    replay = list(csv.DictReader((HERE / "W5_LATE_EVENT_PATHS.csv").open(encoding="utf-8")))
    ticks = list(csv.DictReader((HERE / "W5_LATE_EVENT_TICKS.csv").open(encoding="utf-8")))
    endpoint_rows = []
    for model in ("unstable", "stable"):
        for scene in range(6):
            with np.load(W5 / f"{model}_attack_{scene}.npz") as archive:
                iid = archive["quarter_iid_exact_large_late_accept_count"]
                nr = archive["quarter_no_repeat_exact_large_late_accept_count"]
                tail = ((archive["quarter_iid_exact_attack_mse"] > 1.) &
                        (archive["quarter_iid_exact_attack_mse"] >=
                         10 * archive["negative_exact_attack_mse"]))
                selected = sorted(set(np.flatnonzero((iid > 0) & (nr == 0)).tolist()) |
                                  {int(np.flatnonzero((iid == 0) & (nr == 0))[0])})
                for path_id in selected:
                    endpoint_rows.append({"model": model, "scene": scene,
                                          "path_id": path_id,
                                          "iid_late_large_count": int(iid[path_id]),
                                          "no_repeat_late_large_count": int(nr[path_id]),
                                          "iid_registered_tail": int(tail[path_id]),
                                          "iid_attack_mse": float(archive["quarter_iid_exact_attack_mse"][path_id]),
                                          "negative_attack_mse": float(archive["negative_exact_attack_mse"][path_id])})
    summary_by_path = {(r["model"], int(r["scene"]), int(r["path_id"]), r["arm"]): r for r in replay}
    tick_by_path = {}
    for row in ticks:
        key = (row["model"], int(row["scene"]), int(row["path_id"]), row["arm"])
        tick_by_path.setdefault(key, []).append(row)
    event_summary = []
    for ep in endpoint_rows:
        model, scene, path_id = ep["model"], ep["scene"], ep["path_id"]
        for arm in ("iid", "no_repeat"):
            path = summary_by_path[(model, scene, path_id, arm)]
            rows = tick_by_path[(model, scene, path_id, arm)]
            large_accepted = [r for r in rows if float(r["injected_norm"]) >= 100 and r["accepted"] == "1" and int(r["tick"]) > int(r["first_alarm_tick"])]
            first_alarm = min((int(x) for x in path["first_alarm_by_edge"].strip("[]").split(",") if int(x) >= 0), default=-1)
            event_summary.append({**ep, "arm": arm,
                                  "first_alarm_any_edge": first_alarm,
                                  "large_accepted_ticks": ",".join(sorted({r["tick"] for r in large_accepted}, key=int)),
                                  "large_accepted_edges": ",".join(sorted({r["edge"] for r in large_accepted}, key=int)),
                                  "replayed_late_large_count": path["late_large_accept_count"],
                                  "replayed_attack_mse": path["attack_mse"],
                                  "replayed_recovery_mse": path["recovery_mse"]})
    out = HERE / "W5_LATE_EVENT_CLASSIFICATION.csv"
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(event_summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(event_summary)
    report = {"status": "PASS_event_and_tail_classification_from_replayed_paths",
              "W5_RUN_sha256": digest(W5 / "RUN.json"),
              "summarizer_sha256": digest(Path(__file__)),
              "replay_receipt_sha256": digest(HERE / "W5_LATE_EVENT_REPLAY.json"),
              "path_rows_sha256": digest(HERE / "W5_LATE_EVENT_PATHS.csv"),
              "tick_rows_sha256": digest(HERE / "W5_LATE_EVENT_TICKS.csv"),
              "iid_only_late_large_accept_paths": sum(x["iid_late_large_count"] > 0 and x["no_repeat_late_large_count"] == 0 for x in endpoint_rows),
              "iid_registered_tail_paths_in_selected_set": sum(x["iid_registered_tail"] for x in endpoint_rows),
              "tail_late_event_intersection": sum(x["iid_registered_tail"] and x["iid_late_large_count"] > 0 for x in endpoint_rows),
              "selected_paths_each_arm": len(endpoint_rows),
              "pathwise_replay_endpoint_check": "Per-path attack MSE and late-large-accept count were checked against stored W5 endpoints by the replay runner.",
              "output_sha256": digest(out)}
    (HERE / "W5_LATE_EVENT_CLASSIFICATION.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
