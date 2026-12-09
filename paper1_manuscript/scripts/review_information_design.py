"""Recompute margin, information and power certificates in their stated coordinates."""

import csv
from itertools import product
import json
from pathlib import Path

from run_unified_benchmark import setup, ROT
from audit_nonclosed_window_example import make_covariance
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq
from scipy.stats import ncx2

OUT = Path(__file__).resolve().parents[1] / "review_audit_20261210"
P_MIN, P_MAX = 0.21388962278726625, 0.4605400092554434
TRIPLES = np.array(
    [w for w in product(range(4), repeat=3) if w[0] != w[1] and w[1] != w[2]]
)


def whitener(a, h, q, r):
    obs = np.vstack([h @ np.linalg.matrix_power(a, i) for i in range(8)])
    z = null_space(obs.T).T
    covariance = make_covariance(a, h, q, r, 8)
    return np.linalg.solve(np.linalg.cholesky(z @ covariance @ z.T), z)


def probability(p):
    steps = np.diff(TRIPLES, axis=1) % 4
    return np.prod(np.where(steps == 2, p, (1 - p) / 2), axis=1) / 4


def main():
    source, model, *_ = setup()
    a, q = model.A, model.Q
    senders = model.links[:, 1]
    objectives, margins, energy_rows = [], [], []
    for case, dynamics, noise_scale in (
        ("main", a, 1.0),
        ("higher measurement variance", a, 2.0),
        ("damped modes", 0.85 * a, 1.0),
    ):
        grams = []
        for j in senders:
            h = model.H[j]
            d = h @ dynamics @ np.linalg.inv(h)
            w = whitener(dynamics, h, q, noise_scale * model.R[j])
            suffix = np.stack([np.linalg.matrix_power(d, k) for k in range(3)])
            design = w[:, -6:] @ (ROT[TRIPLES] @ suffix).reshape(36, 6, 2)
            unit = np.linalg.inv(
                np.linalg.cholesky(suffix.reshape(6, 2).T @ suffix.reshape(6, 2)).T
            )
            design = design @ unit
            grams.append(design.swapaxes(1, 2) @ design)
        grams = np.array(grams)

        def expected(p, gram_matrices=grams):
            return np.einsum("w,jwab->jab", probability(p), gram_matrices)

        # Each Gram expectation is quadratic. Centered differences are exact up to roundoff.
        slope_min = min(
            np.linalg.eigvalsh(
                (expected(p + 0.001) - expected(p - 0.001)) / 0.002
            ).min()
            for p in (P_MIN, P_MAX)
        )
        for p in (P_MIN, 0.214, 1 / 3, 0.4, P_MAX):
            objectives.append(
                dict(
                    case=case,
                    p=p,
                    entropy=-p * np.log2(p) - (1 - p) * np.log2((1 - p) / 2),
                    weakest_information=float(np.linalg.eigvalsh(expected(p)).min()),
                    min_derivative_eigenvalue_endpoints=float(slope_min),
                )
            )
    rot45 = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    for t in (1.0, 3.0, 3 + 2 * np.sqrt(2)):
        d = np.diag([1.0, t])
        for name, keys, pairs in (
            ("axial", ROT, [(a, b) for a, b in product(range(4), repeat=2) if a != b]),
            (
                "rotated",
                ROT @ rot45,
                [(a, b) for a, b in product(range(4), repeat=2) if a != b],
            ),
            ("iid", ROT, list(product(range(4), repeat=2))),
            ("cycle", ROT, [(a, (a + 1) % 4) for a in range(4)]),
        ):
            margins.append(
                dict(
                    t=t,
                    encoder=name,
                    directed_pairs=len(pairs),
                    minimum_singular_value=min(
                        np.linalg.svd(keys[b] @ d - d @ keys[a], compute_uv=False)[-1]
                        for a, b in pairs
                    ),
                )
            )
    threshold = 22.10703946773063
    required = brentq(lambda lam: ncx2.sf(threshold, 2, lam) - 0.90, 0, 500)
    for angle in (0, -45, 45):
        signal = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
        energy_rows.append(
            dict(
                angle=angle,
                initial_network_energy=float(np.square(signal[0]).sum()),
                total_network_energy=float(np.square(signal).sum()),
            )
        )
    for name, rows in (
        ("review_weight_geometry", objectives),
        ("review_transition_margins", margins),
        ("direction_energy", energy_rows),
    ):
        with (OUT / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    amplitudes = dict(
        target_power=0.9,
        rank=2,
        threshold=threshold,
        noncentrality=required,
        analytic_sufficient_norm=np.sqrt(required / 0.643522767),
        enumerated_sufficient_norm=np.sqrt(required / 0.9905287358973105),
    )
    (OUT / "power_design.json").write_text(json.dumps(amplitudes, indent=2) + "\n")
    print(objectives[::5], energy_rows, amplitudes)


if __name__ == "__main__":
    main()
