"""Deterministic paired geometry scan using the exact matched Gaussian whitener."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "watermark_novelty_20261210"
J = np.array([[0.0, -1.0], [1.0, 0.0]])
AXIAL = np.stack([np.eye(2), J, -np.eye(2), -J])
TURN45 = (np.eye(2) + J) / np.sqrt(2)
WORDS = {
    length: np.array(
        [
            word
            for word in itertools.product(range(4), repeat=length)
            if all(a != b for a, b in itertools.pairwise(word))
        ]
    )
    for length in (2, 3, 8)
}


def rotation(angle):
    return np.cos(angle) * np.eye(2) + np.sin(angle) * J


def whitener(d, length, variance):
    parity = np.zeros((2 * (length - 1), 2 * length))
    for index in range(length - 1):
        parity[2 * index : 2 * index + 2, 2 * index : 2 * index + 2] = -d
        parity[2 * index : 2 * index + 2, 2 * index + 2 : 2 * index + 4] = np.eye(2)
    covariance = np.eye(2 * (length - 1)) + variance * parity @ parity.T
    return np.linalg.solve(np.linalg.cholesky(covariance), parity)


def information(d, keys, variance, length, window):
    powers = np.stack([np.linalg.matrix_power(d, k) for k in range(length)])
    maps = (keys[WORDS[length]] @ powers).reshape(-1, 2 * length, 2)
    x = whitener(d, window, variance)[:, -2 * length :] @ maps
    raw = np.linalg.svd(x, compute_uv=False)[:, -1] ** 2
    energy = np.einsum("lki,lkj->ij", powers, powers)
    eigenvalues, vectors = np.linalg.eigh(energy)
    inverse_root = (vectors / np.sqrt(eigenvalues)) @ vectors.T
    normalized = np.linalg.svd(x @ inverse_root, compute_uv=False)[:, -1] ** 2
    return float(raw.min()), float(normalized.min())


def scan():
    rows = []
    ratios = sorted(
        {
            1.0,
            1.02,
            1.05,
            1.1,
            1.2,
            1.3,
            1.5,
            2.0,
            3.0,
            4.0,
            5.0,
            3 + 2 * np.sqrt(2),
        }
    )
    for t, angle, skew, noise in itertools.product(
        ratios, (0.0, np.pi / 8, np.pi / 4), (0.0, 0.05), (0.25, 0.5, 1.0)
    ):
        basis = rotation(angle)
        d = basis @ np.diag([1.0, t]) @ basis.T + skew * J
        for name, keys in (("axial", AXIAL), ("rotated45", AXIAL @ TURN45)):
            transitions = np.array([keys[b] @ d - d @ keys[a] for a, b in WORDS[2]])
            row = {
                "t": t,
                "dynamics_angle_deg": np.rad2deg(angle),
                "skew": skew,
                "measurement_variance": noise,
                "encoder": name,
                "directed_pairs": 12,
                "norm_commutator": float(np.linalg.norm(J @ d - d @ J, 2)),
                "margin": float(
                    np.linalg.svd(transitions, compute_uv=False)[:, -1].min()
                ),
            }
            for length, window, label in (
                (2, 2, "pair"),
                (2, 8, "suffix2"),
                (3, 8, "suffix3"),
                (8, 8, "full8"),
            ):
                raw, normalized = information(d, keys, noise, length, window)
                row[label + "_info"] = raw
                row[label + "_energy_info"] = normalized
            rows.append(row)
    with (OUT / "geometry_information_scan.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    selected = [
        row
        for row in rows
        if row["dynamics_angle_deg"] == 0
        and row["skew"] == 0
        and row["measurement_variance"] == 0.5
        and row["t"] in (1.0, 1.1, 1.5, 3.0, 3 + 2 * np.sqrt(2))
    ]
    scalar_rows = [row for row in rows if row["t"] == 1 and row["skew"] == 0]
    for a, b in zip(scalar_rows[::2], scalar_rows[1::2]):
        for key in (
            "margin",
            "pair_info",
            "suffix2_info",
            "suffix3_info",
            "full8_info",
        ):
            np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-10)
    (OUT / "geometry_scan_protocol.json").write_text(
        json.dumps(
            {
                "script_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "model": "A=D, H=I2, Q=I2, R=r I2",
                "length": 8,
                "ratios": ratios,
                "dynamics_angles_deg": [0, 22.5, 45],
                "skew_coefficients": [0, 0.05],
                "measurement_variances": [0.25, 0.5, 1.0],
                "rows": len(rows),
                "words_by_length": {str(k): len(v) for k, v in WORDS.items()},
                "singular_tolerance": 1e-10,
                "scalar_isometry_check": "PASS",
                "selected": selected,
                "meaning": "Pair has no unaffected prefix. Suffixes use the eight-packet whitener and unaffected prefix. Energy information normalizes the same onset parameter by sum D^r transpose D^r.",
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    scan()
