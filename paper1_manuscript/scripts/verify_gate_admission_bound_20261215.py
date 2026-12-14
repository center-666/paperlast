"""Verify the matrix-separation admission bound on the frozen P1 model.

This is a deterministic matrix and waveform check. It does not draw noise,
generate keys, or run Monte Carlo trials.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "reviews" / "rotation_frontier_50"
OUTPUT = ROOT / "results" / "gate_admission_bound_20261215"
sys.path.insert(0, str(REVIEW / "src"))
from control_model import EXPECTED, load, operators  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    model = load()
    blocks, _ = operators(8)[(8, 0)]
    threshold_data = json.loads((REVIEW / "THRESHOLDS.json").read_text(encoding="utf-8"))
    thresholds = threshold_data["thresholds"]
    arm_pmax = {"B": 1.0, "T": 0.5, "Q0": 0.5, "A10": 0.45, "U": 1 / 3, "F": 0.45}
    arms = ("B", "T", "Q0", "A10", "U", "F")
    angles = (0, -45, 45)
    angle_index = {angle: index for index, angle in enumerate(angles)}

    book = model.rotation_book
    pairwise_gains = []
    for a in range(len(book)):
        for b in range(len(book)):
            if a != b:
                pairwise_gains.append(float(np.linalg.svd(book[a] - book[b], compute_uv=False)[-1]))
    pairwise_min = min(pairwise_gains)

    rows: list[dict[str, object]] = []
    edge_rows = []
    for edge, (receiver, sender) in enumerate(model.links):
        terminal_map = blocks[edge, -1]
        c_s = float(np.linalg.svd(terminal_map, compute_uv=False)[-1])
        lambda_min = c_s**2
        edge_rows.append(
            {
                "receiver": int(receiver),
                "sender": int(sender),
                "c_s": c_s,
                "lambda_min": lambda_min,
                "terminal_map_shape": list(terminal_map.shape),
            }
        )
        for arm in arms:
            tau = float(thresholds[arm])
            amplitude_threshold = float(np.sqrt(2 * tau) / c_s)
            for angle in angles:
                amplitudes = np.linalg.norm(model.attack_waveforms[angle_index[angle], :, edge], axis=-1)
                crossed = amplitudes > amplitude_threshold
                packets = np.flatnonzero(crossed) + 1
                first_packet = int(packets[0]) if len(packets) else None
                valid_count = int(np.count_nonzero(crossed))
                rows.append(
                    {
                        "arm": arm,
                        "p_tr": arm_pmax[arm],
                        "receiver": int(receiver),
                        "sender": int(sender),
                        "angle_deg": angle,
                        "tau": tau,
                        "c_s": c_s,
                        "lambda_min": lambda_min,
                        "amplitude_threshold": amplitude_threshold,
                        "first_attack_packet_above_threshold": first_packet,
                        "scored_attack_steps_above_threshold": valid_count,
                        "temporal_miss_bound": arm_pmax[arm] ** valid_count if valid_count else 1.0,
                        "temporal_alarm_lower_bound": 1 - arm_pmax[arm] ** valid_count if valid_count else 0.0,
                    }
                )

    expected_pairwise = np.sqrt(2.0)
    assert abs(pairwise_min - expected_pairwise) < 1e-12, (pairwise_min, expected_pairwise)

    # The existing independent platform audit records lambda_min for every
    # edge/time/waveform. Check that its edge-level value equals this terminal
    # matrix calculation wherever the record uses the first packet.
    with (REVIEW / "tables" / "edge_thresholds.csv").open(newline="", encoding="utf-8") as stream:
        archived_thresholds = list(csv.DictReader(stream))
    for edge in edge_rows:
        matches = [
            row for row in archived_thresholds
            if int(row["receiver"]) == edge["receiver"]
            and int(row["sender"]) == edge["sender"]
        ]
        assert matches, edge
        max_error = max(abs(float(row["lambda_min"]) - edge["lambda_min"]) for row in matches)
        assert max_error < 2e-12, (edge, max_error)
        edge["max_archive_lambda_error"] = max_error

    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / "terminal_thresholds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source_platform_sha256": EXPECTED,
        "source_thresholds_sha256": sha256(REVIEW / "THRESHOLDS.json"),
        "method": "deterministic terminal-template singular-value check",
        "monte_carlo_trials": 0,
        "window_packets": 8,
        "pairwise_axial_minimum_singular_value": pairwise_min,
        "expected_pairwise_minimum": expected_pairwise,
        "edge_terminal_maps": edge_rows,
        "policy_max_transition_probability": arm_pmax,
        "rows": len(rows),
        "scope": (
            "A temporal product bound counts distinct scored updates that each exceed their "
            "amplitude threshold. This file does not exponentiate over key switches inside "
            "one scoring window."
        ),
    }
    (OUTPUT / "verification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"output": str(OUTPUT), "rows": len(rows), "pairwise_min": pairwise_min}, indent=2))


if __name__ == "__main__":
    main()
