"""Numerically certify one finite window outside output closure."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "review_audit_20261210"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_covariance(
    a: np.ndarray, h: np.ndarray, q: np.ndarray, r: np.ndarray, length: int
) -> np.ndarray:
    measurement_dimension = h.shape[0]
    covariance = np.zeros(
        (length * measurement_dimension, length * measurement_dimension)
    )
    powers = [np.linalg.matrix_power(a, exponent) for exponent in range(length)]
    for row in range(length):
        for column in range(length):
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
            row_slice = slice(
                row * measurement_dimension, (row + 1) * measurement_dimension
            )
            column_slice = slice(
                column * measurement_dimension, (column + 1) * measurement_dimension
            )
            covariance[row_slice, column_slice] = block
    return covariance


def axial_keys() -> list[np.ndarray]:
    identity = np.eye(2)
    quarter_turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    return [identity, quarter_turn, -identity, -quarter_turn]


def legal_words(length: int):
    for first in range(4):
        for tail in itertools.product(range(4), repeat=length - 1):
            word = (first,) + tail
            if all(left != right for left, right in zip(word, word[1:])):
                yield word


def main(output: Path) -> None:
    a = np.diag([1.08, 1.02, 0.90])
    h = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    q = np.eye(3)
    r = 0.5 * np.eye(2)
    length = 8
    powers = [np.linalg.matrix_power(a, exponent) for exponent in range(length)]
    observability = np.vstack([h @ power for power in powers])
    parity_basis = null_space(observability.T).T
    covariance = make_covariance(a, h, q, r, length)
    parity_covariance = parity_basis @ covariance @ parity_basis.T
    eigenvalues, eigenvectors = np.linalg.eigh(parity_covariance)
    whitener = (
        (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T @ parity_basis
    )

    closed_d = h @ a @ np.linalg.pinv(h)
    closure_residual = h @ a - closed_d @ h
    keys = axial_keys()
    block_observability = observability
    unencoded_residual = np.linalg.norm(whitener @ block_observability, ord=2)
    minima = []
    worst_word = None
    worst_sigma = np.inf
    full_rank_count = 0
    for word in legal_words(length):
        encoded_attack = np.vstack(
            [keys[key] @ h @ powers[time] for time, key in enumerate(word)]
        )
        information_design = whitener @ encoded_attack
        singular_values = np.linalg.svd(information_design, compute_uv=False)
        sigma_min = float(singular_values[-1])
        minima.append(sigma_min)
        if sigma_min > 1e-10:
            full_rank_count += 1
        if sigma_min < worst_sigma:
            worst_sigma = sigma_min
            worst_word = word

    minima_array = np.asarray(minima)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS"
        if full_rank_count == len(minima)
        else "RANK_DEFICIENT_WORDS_FOUND",
        "scope": "Illustrative finite-window example only. No uniform guarantee over a system class is claimed.",
        "system": {
            "A": a.tolist(),
            "H": h.tolist(),
            "Q": q.tolist(),
            "R": r.tolist(),
            "window_length": length,
        },
        "dimensions": {
            "state": int(a.shape[0]),
            "measurement": int(h.shape[0]),
            "parity_dimension": int(parity_basis.shape[0]),
            "attack_parameter_dimension": int(a.shape[0]),
        },
        "output_closure": {
            "least_squares_D": closed_d.tolist(),
            "relative_residual": float(
                np.linalg.norm(closure_residual, ord="fro")
                / np.linalg.norm(h @ a, ord="fro")
            ),
        },
        "parity_whitening": {
            "rank_O": int(np.linalg.matrix_rank(observability)),
            "minimum_parity_covariance_eigenvalue": float(eigenvalues.min()),
            "whitening_identity_error_2norm": float(
                np.linalg.norm(
                    whitener @ covariance @ whitener.T - np.eye(parity_basis.shape[0]),
                    ord=2,
                )
            ),
            "W_O_2norm": float(unencoded_residual),
        },
        "encoding": "Axial four-state rotations with every adjacent repetition excluded.",
        "enumerated_words": int(len(minima_array)),
        "full_rank_words_at_tolerance_1e-10": int(full_rank_count),
        "minimum_sigma_min_whitened_design": float(minima_array.min()),
        "minimum_lambda_min_information": float(minima_array.min() ** 2),
        "sigma_min_quantiles": {
            "0.01": float(np.quantile(minima_array, 0.01)),
            "0.50": float(np.quantile(minima_array, 0.50)),
            "0.99": float(np.quantile(minima_array, 0.99)),
        },
        "worst_word": list(worst_word),
        "code_sha256": sha256(Path(__file__)),
    }
    (output / "nonclosed_finite_window_certificate.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output.resolve())
