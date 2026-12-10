"""Certify complementary local/neighbor measurements in the archived 4-D model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "paper1_joint_watermark_fusion_20261126" / "quality_models" / "U_unstable_R35x0.5.npz"
OUTPUT = ROOT / "review_audit_20261210" / "complementary_4d_fusion"


def posterior(prior, measurement_matrices, noise_covariances):
    precision = np.linalg.inv(prior)
    for matrix, covariance in zip(measurement_matrices, noise_covariances):
        precision += matrix.T @ np.linalg.inv(covariance) @ matrix
    return np.linalg.inv(precision)


def main():
    with np.load(MODEL) as data:
        a = data["A"]
        h = data["H"]
        r = data["R"]
    local_node = 0
    neighbor_node = 1
    prior = np.eye(4)
    local_covariance = posterior(prior, [h[local_node]], [r[local_node]])
    distributed_covariance = posterior(
        prior,
        [h[local_node], h[neighbor_node]],
        [r[local_node], r[neighbor_node]],
    )
    stacked_rank = int(np.linalg.matrix_rank(np.vstack([h[local_node], h[neighbor_node]])))
    result = {
        "model": "Archived U_unstable_R35x0.5 four-state model",
        "state_dimension": 4,
        "local_node": local_node,
        "neighbor_node": neighbor_node,
        "local_measurement_rank": int(np.linalg.matrix_rank(h[local_node])),
        "neighbor_measurement_rank": int(np.linalg.matrix_rank(h[neighbor_node])),
        "stacked_measurement_rank": stacked_rank,
        "local_only_posterior_trace": float(np.trace(local_covariance)),
        "normal_distributed_posterior_trace": float(np.trace(distributed_covariance)),
        "trace_reduction": float(np.trace(local_covariance) - np.trace(distributed_covariance)),
        "local_unobserved_dimension": int(4 - np.linalg.matrix_rank(h[local_node])),
        "stacked_unobserved_dimension": int(4 - stacked_rank),
        "dynamics_eigenvalues": [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in np.linalg.eigvals(a)
        ],
        "scope": "One-step information certificate with prior covariance I4. It is not a closed-loop Monte Carlo performance claim.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "complementary_4d_fusion.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
