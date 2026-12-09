"""Certify a common quadratic Lyapunov bound for all implemented gate modes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = Path(r"D:\paperlast-w5-frozen-b5d2bb9")
GAIN_DIR = BACKEND / "paper1_common_g50_gain_acceptance_20261121"
RUNNER = GAIN_DIR / "run_common_g_50.py"
GAIN_TABLE = GAIN_DIR / "gain_table.json"
PHYSICAL_CONFIG = GAIN_DIR / "physical_configuration.json"
MONITORED_LINKS = ((0, 1), (2, 3), (15, 16), (17, 31), (14, 49), (17, 34))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output: Path) -> None:
    sys.path.insert(0, str(GAIN_DIR))
    specification = importlib.util.spec_from_file_location("w5_gain_runner", RUNNER)
    if specification is None or specification.loader is None:
        raise RuntimeError("Could not load the gain-table model adapter.")
    adapter = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(adapter)
    model = adapter.load_common_g("unstable")
    table = json.loads(GAIN_TABLE.read_bytes())
    model_table = table["models"]["unstable"]
    rows = model_table["rows"]
    mask_to_row = np.asarray(model_table["global_mask_to_local_row"], dtype=int)
    if mask_to_row.shape != (64, 50) or mask_to_row.min() < 0 or mask_to_row.max() >= len(rows):
        raise ValueError("The receiver gain table does not cover every monitored-link gate mask.")

    measurement_matrices = np.asarray(model.H)
    plant = np.asarray(model.A)
    error_matrices = []
    prediction_noise_matrices = []
    local_gain_norms = []
    neighbor_gain_norms = []
    retained_degrees = []
    for gate_mask in range(64):
        for receiver in range(50):
            row = rows[int(mask_to_row[gate_mask, receiver])]
            if int(row["receiver"]) != receiver:
                raise ValueError(f"Wrong gain row for receiver {receiver}, mask {gate_mask}.")
            dropped_senders = {
                sender for edge, (link_receiver, sender) in enumerate(MONITORED_LINKS)
                if link_receiver == receiver and gate_mask & (1 << edge)
            }
            retained = sorted(set(model.cfg["graph"]["neighbors"][receiver]) - dropped_senders)
            if retained != sorted(row["active_neighbors"]):
                raise ValueError(f"Retained-neighbor row mismatch for receiver {receiver}, mask {gate_mask}.")

            local_gain = np.asarray(row["K"])
            neighbor_gain = np.asarray(row["G"])
            active = np.asarray(retained, dtype=int)
            neighbor_sum = (
                measurement_matrices[active].sum(axis=0)
                if active.size
                else np.zeros((2, 2))
            )
            posterior_factor = (
                np.eye(2)
                - local_gain @ measurement_matrices[receiver]
                - neighbor_gain @ neighbor_sum
            )
            error_matrices.append(posterior_factor @ plant)
            prediction_noise_matrices.append(posterior_factor)
            local_gain_norms.append(np.linalg.norm(local_gain, ord=2))
            neighbor_gain_norms.append(np.linalg.norm(neighbor_gain, ord=2))
            retained_degrees.append(len(retained))

    error_matrices = np.asarray(error_matrices)
    prediction_noise_matrices = np.asarray(prediction_noise_matrices)
    induced_norms = np.linalg.svd(error_matrices, compute_uv=False)[:, 0]
    lyapunov_margins = np.linalg.eigvalsh(
        np.eye(2)[None] - error_matrices.transpose(0, 2, 1) @ error_matrices
    )[:, 0]
    spectral_radii = np.abs(np.linalg.eigvals(error_matrices)).max(axis=1)
    contraction = float(induced_norms.max())
    if contraction >= 1 or float(lyapunov_margins.min()) <= 0:
        raise ValueError("P=I is not a common quadratic Lyapunov certificate for every mode.")

    process_covariance = np.asarray(model.cfg["Q"])
    measurement_variance = float(np.asarray(model.cfg["R"]).reshape(-1)[0])
    max_prediction_coefficient = float(
        np.linalg.svd(prediction_noise_matrices, compute_uv=False)[:, 0].max()
    )
    max_local_gain = float(max(local_gain_norms))
    max_neighbor_gain = float(max(neighbor_gain_norms))
    max_degree = int(max(retained_degrees))
    # Minkowski gives a pointwise-switching-safe L2 bound. It needs no
    # independence between the current measurement and the selected mode.
    noise_input_bound = (
        max_prediction_coefficient * np.sqrt(np.trace(process_covariance))
        + max_local_gain * np.sqrt(2 * measurement_variance)
        + max_neighbor_gain * max_degree * np.sqrt(2 * measurement_variance)
    )
    result = {
        "status": "PASS",
        "certificate": "common quadratic Lyapunov function P=I_2",
        "receiver_count": 50,
        "implemented_gate_masks": 64,
        "checked_receiver_mask_matrices": int(len(error_matrices)),
        "unique_local_gain_rows": int(len(rows)),
        "max_spectral_radius": float(spectral_radii.max()),
        "max_induced_2_norm": contraction,
        "minimum_eigenvalue_I_minus_FtF": float(lyapunov_margins.min()),
        "maximum_prediction_noise_coefficient_norm": max_prediction_coefficient,
        "maximum_local_gain_norm": max_local_gain,
        "maximum_neighbor_gain_norm": max_neighbor_gain,
        "maximum_retained_neighbor_degree": max_degree,
        "uniform_one_step_noise_L2_upper_bound": float(noise_input_bound),
        "uniform_convolution_gain": float(1 / (1 - contraction)),
        "recursion": (
            "sqrt(E||e_t||^2) <= gamma sqrt(E||e_{t-1}||^2) "
            "+ sqrt(E||v_t||^2) + sqrt(E||u_t||^2), gamma=max_R ||F_i(R)||_2"
        ),
        "switching_condition": (
            "The pointwise bound covers current-data-dependent gate selection over the "
            "finite mask family. It makes no gate-noise independence assumption."
        ),
        "scope": (
            "All 64 current-time masks and all 50 receivers in the specified gain table. "
            "A finite bounded attack contributes a finite convolution term. Its homogeneous "
            "response decays after cessation. Ongoing process and measurement noise leave "
            "a nonzero error floor. This does not claim convergence to the attack-free "
            "estimate under a different, data-dependent mode sequence."
        ),
        "gain_table_status": table["status"],
        "gain_table_input_commit": table["input_baseline_commit"],
        "gain_table_sha256": sha256(GAIN_TABLE),
        "physical_configuration_sha256": sha256(PHYSICAL_CONFIG),
        "gain_runner_sha256": sha256(RUNNER),
        "manuscript_baseline_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "switching_stability_certificate.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "review_audit_20261210")
    main(parser.parse_args().output.resolve())
