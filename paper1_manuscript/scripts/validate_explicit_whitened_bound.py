"""Validate the explicit two-step covariance and information bounds."""

from __future__ import annotations

import csv
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT.parent / "paper1_joint_watermark_fusion_20261126"
OUT = ROOT / "review_audit_20261210" / "explicit_whitened_bound"
LENGTH = 8
J2 = np.array([[0.0, -1.0], [1.0, 0.0]])
ROT2 = np.stack([np.eye(2), J2, -np.eye(2), -J2])
WORDS = np.asarray(
    [
        word
        for word in product(range(4), repeat=LENGTH)
        if all(a != b for a, b in zip(word, word[1:]))
    ],
    dtype=np.int8,
)


def output_covariance(a: np.ndarray, h: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    measurement_dimension = h.shape[0]
    covariance = np.zeros((LENGTH * measurement_dimension,) * 2)
    powers = [np.linalg.matrix_power(a, index) for index in range(LENGTH)]
    for row in range(LENGTH):
        for column in range(LENGTH):
            block = np.zeros((measurement_dimension, measurement_dimension))
            for noise_time in range(min(row, column)):
                block += (
                    h
                    @ powers[row - 1 - noise_time]
                    @ q
                    @ powers[column - 1 - noise_time].T
                    @ h.T
                )
            if row == column:
                block += r
            row_slice = slice(row * measurement_dimension, (row + 1) * measurement_dimension)
            column_slice = slice(
                column * measurement_dimension, (column + 1) * measurement_dimension
            )
            covariance[row_slice, column_slice] = block
    return covariance


def make_whitener(a: np.ndarray, h: np.ndarray, q: np.ndarray, r: np.ndarray):
    observability = np.vstack(
        [h @ np.linalg.matrix_power(a, index) for index in range(LENGTH)]
    )
    parity_basis = null_space(observability.T).T
    covariance = output_covariance(a, h, q, r)
    parity_covariance = parity_basis @ covariance @ parity_basis.T
    cholesky = np.linalg.cholesky(parity_covariance)
    whitener = np.linalg.solve(cholesky, parity_basis)
    return whitener, covariance, observability


def transition_matrix(a: int, b: int, d: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    return rotations[b] @ d - d @ rotations[a]


def residual_selector(index: int, dimension: int, d: np.ndarray) -> np.ndarray:
    selector = np.zeros((dimension, LENGTH * dimension))
    selector[:, index * dimension : (index + 1) * dimension] = -d
    selector[:, (index + 1) * dimension : (index + 2) * dimension] = np.eye(
        dimension
    )
    return selector


def validate_system(name: str, a: np.ndarray, h: np.ndarray, q: np.ndarray, r: np.ndarray):
    dimension = h.shape[0]
    h_pinv = np.linalg.pinv(h)
    d = h @ a @ h_pinv
    closure_error = np.linalg.norm(h @ a - d @ h) / max(np.linalg.norm(h @ a), 1e-15)
    if closure_error > 1e-10:
        raise ValueError(f"{name} is not output-closed: {closure_error}")

    whitener, covariance, observability = make_whitener(a, h, q, r)
    rotations = np.stack([np.eye(dimension), block_complex_structure(dimension)])
    rotations = np.concatenate([rotations[:1], rotations[1:], -rotations[:1], -rotations[1:]])
    alpha = float(np.linalg.eigvalsh((d + d.T) / 2).min())
    omega = h @ q @ h.T + r + d @ r @ d.T
    omega_inverse = np.linalg.inv(omega)
    old_scalar_bound = 2 * alpha**2 / np.linalg.eigvalsh(omega).max()

    selectors = [residual_selector(index, dimension, d) for index in range(LENGTH - 1)]
    pseudoinverse = np.linalg.pinv(whitener)
    kappa_squared = max(np.linalg.norm(selector @ pseudoinverse, 2) ** 2 for selector in selectors)
    covariance_identity_error = max(
        np.linalg.norm(selector @ covariance @ selector.T - omega, 2)
        / np.linalg.norm(omega, 2)
        for selector in selectors
    )
    whitened_covariance_identity_error = max(
        np.linalg.norm(
            selector @ pseudoinverse @ pseudoinverse.T @ selector.T - omega,
            2,
        )
        / np.linalg.norm(omega, 2)
        for selector in selectors
    )

    transition_bounds = {}
    for left, right in product(range(4), repeat=2):
        if left == right:
            continue
        transition = transition_matrix(left, right, d, rotations)
        gram = transition.T @ omega_inverse @ transition
        transition_bounds[(left, right)] = float(np.linalg.eigvalsh(gram).min())
    matrix_bound = min(transition_bounds.values())

    powers = [np.linalg.matrix_power(d, index) for index in range(LENGTH)]
    actual_minimum = np.inf
    matrix_slack_minimum = np.inf
    worst_word = None
    worst_onset = None
    for word in WORDS:
        key_matrices = rotations[word]
        for onset in range(LENGTH - 1):
            template = np.zeros((LENGTH * dimension, dimension))
            for index in range(onset, LENGTH):
                row = slice(index * dimension, (index + 1) * dimension)
                template[row] = key_matrices[index] @ powers[index - onset]
            design = whitener @ template
            information = design.T @ design
            local_minimum = float(np.linalg.eigvalsh(information).min())
            left, right = int(word[onset]), int(word[onset + 1])
            transition = transition_matrix(left, right, d, rotations)
            local_bound = transition.T @ omega_inverse @ transition
            slack = float(np.linalg.eigvalsh(information - local_bound).min())
            if slack < matrix_slack_minimum:
                matrix_slack_minimum = slack
            if local_minimum < actual_minimum:
                actual_minimum = local_minimum
                worst_word = word.tolist()
                worst_onset = onset

    return {
        "system": name,
        "state_dimension": int(a.shape[0]),
        "output_dimension": int(dimension),
        "window_length": LENGTH,
        "legal_words": int(len(WORDS)),
        "output_closure_relative_error": float(closure_error),
        "alpha": alpha,
        "omega": omega.tolist(),
        "lambda_max_omega": float(np.linalg.eigvalsh(omega).max()),
        "old_scalar_bound": float(old_scalar_bound),
        "matrix_bound_min_transition": float(matrix_bound),
        "kappa_squared_from_whitener": float(kappa_squared),
        "kappa_squared_identity_error": float(
            abs(kappa_squared - np.linalg.eigvalsh(omega).max())
            / np.linalg.eigvalsh(omega).max()
        ),
        "covariance_identity_error": float(covariance_identity_error),
        "whitened_covariance_identity_error": float(whitened_covariance_identity_error),
        "minimum_actual_window_information": float(actual_minimum),
        "minimum_matrix_bound_slack_over_words_and_onsets": float(matrix_slack_minimum),
        "actual_to_matrix_bound_ratio": float(actual_minimum / matrix_bound),
        "worst_word": worst_word,
        "worst_onset": worst_onset,
    }


def block_complex_structure(dimension: int) -> np.ndarray:
    if dimension % 2:
        raise ValueError("The axial rotation structure requires even output dimension.")
    result = np.zeros((dimension, dimension))
    for index in range(0, dimension, 2):
        result[index : index + 2, index : index + 2] = J2
    return result


def load_systems():
    from run_unified_benchmark import setup

    _, network, *_ = setup()
    systems = []
    for edge_index, (receiver, sender) in enumerate(network.links):
        h = network.H[sender]
        systems.append(
            (
                f"50-node edge {edge_index} ({int(sender)}->{int(receiver)})",
                network.A,
                h,
                network.Q,
                network.R[sender],
            )
        )

    model_path = JOINT / "quality_models" / "U_unstable_R35x0.5.npz"
    with np.load(model_path) as model:
        sender = 35
        systems.append(
            (
                "Archived 4D output-closed model, sender 35",
                model["A"],
                model["H"][sender],
                model["Q"],
                model["R"][sender],
            )
        )

    for t in (1.5, 3.0, 3 + 2 * np.sqrt(2)):
        d = np.diag([1.0, t])
        systems.append(
            (
                f"Geometry diag(1,{t:.9f})",
                d,
                np.eye(2),
                np.eye(2),
                0.5 * np.eye(2),
            )
        )
    angle = np.deg2rad(22.5)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    skew = 0.05 * J2
    d = rotation @ np.diag([1.0, 1.5]) @ rotation.T + skew
    systems.append(
        (
            "Geometry rotated anisotropy plus skew",
            d,
            np.eye(2),
            np.eye(2),
            0.5 * np.eye(2),
        )
    )
    return systems


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [validate_system(*system) for system in load_systems()]
    for row in rows:
        row["matrix_bound_valid"] = row["minimum_matrix_bound_slack_over_words_and_onsets"] >= -1e-9
        row["kappa_identity_valid"] = row["kappa_squared_identity_error"] <= 1e-8
        row["covariance_identity_valid"] = row["covariance_identity_error"] <= 1e-7
    with (OUT / "explicit_whitened_bound.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "explicit_whitened_bound.json").write_text(
        json.dumps({"status": "PASS" if all(row["matrix_bound_valid"] and row["kappa_identity_valid"] and row["covariance_identity_valid"] for row in rows) else "FAIL", "window_length": LENGTH, "legal_no_repeat_words": len(WORDS), "rows": rows}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
