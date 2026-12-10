"""Check two-packet axial whitened information as anisotropy grows."""

from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "review_audit_20261210" / "axial_whitened_limit"
J = np.array([[0.0, -1.0], [1.0, 0.0]])
AXIAL = (np.eye(2), J, -np.eye(2), -J)
T_VALUES = (1.0, 1.5, 3.0, 3 + 2 * np.sqrt(2), 10.0, 100.0, 1000.0)


def evaluate(t: float) -> dict:
    dynamics = np.diag([1.0, t])
    process_covariance = np.eye(2)
    measurement_covariance = 0.5 * np.eye(2)
    omega = (
        process_covariance
        + measurement_covariance
        + dynamics @ measurement_covariance @ dynamics.T
    )
    omega_inverse = np.linalg.inv(omega)

    transitions = []
    for left, right in product(range(4), repeat=2):
        if left == right:
            continue
        residual_map = AXIAL[right] @ dynamics - dynamics @ AXIAL[left]
        information = residual_map.T @ omega_inverse @ residual_map
        transitions.append(
            {
                "from": left,
                "to": right,
                "unwhitened_sigma_min": float(
                    np.linalg.svd(residual_map, compute_uv=False)[-1]
                ),
                "whitened_information_lambda_min": float(
                    np.linalg.eigvalsh(information).min()
                ),
            }
        )
    two_state = []
    for left, right in ((0, 2), (2, 0)):
        residual_map = AXIAL[right] @ dynamics - dynamics @ AXIAL[left]
        information = residual_map.T @ omega_inverse @ residual_map
        two_state.append(float(np.linalg.eigvalsh(information).min()))

    return {
        "t": float(t),
        "lambda_max_omega": float(np.linalg.eigvalsh(omega).max()),
        "two_state_alternating_min_information": min(two_state),
        "axial_four_state_min_unwhitened_sigma": min(
            row["unwhitened_sigma_min"] for row in transitions
        ),
        "axial_four_state_min_whitened_information": min(
            row["whitened_information_lambda_min"] for row in transitions
        ),
        "theorem2_scalar_bound": float(
            2.0 / np.linalg.eigvalsh(omega).max()
        ),
        "diagonal_exact_opposite_information": float(
            4.0 / (0.5 * t**2 + 1.5)
        ),
        "transition_details": transitions,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(t) for t in T_VALUES]
    (OUTPUT / "axial_whitened_limit.json").write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    with (OUTPUT / "axial_whitened_limit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "t",
                "lambda_max_omega",
                "two_state_alternating_min_information",
                "axial_four_state_min_unwhitened_sigma",
                "axial_four_state_min_whitened_information",
                "theorem2_scalar_bound",
                "diagonal_exact_opposite_information",
            ],
        )
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "transition_details"} for row in rows)
    print(json.dumps([{key: value for key, value in row.items() if key != "transition_details"} for row in rows], indent=2))


if __name__ == "__main__":
    main()
