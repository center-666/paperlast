"""Verify angle-grid values using unnormalized output-coordinate matrices."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "first3_receiver_theory_20261129" / "FROZEN_GEOMETRY.npz"
WORDS = list(itertools.product(range(4), repeat=3))
WORDS = [(a, b, c) for a, b, c in WORDS if a != b and b != c]
FIRST_OPPOSITE = np.asarray([((b - a) % 4 == 2) for a, b, c in WORDS])
SECOND_OPPOSITE = np.asarray([((c - b) % 4 == 2) for a, b, c in WORDS])


def generalized_min_2d(means, energy):
    trace_numerator = (means[:, 0, 0] * energy[1, 1]
                       + means[:, 1, 1] * energy[0, 0]
                       - 2 * means[:, 0, 1] * energy[0, 1])
    determinant_energy = np.linalg.det(energy)
    determinants = means[:, 0, 0] * means[:, 1, 1] - means[:, 0, 1] ** 2
    trace = trace_numerator / determinant_energy
    determinant = determinants / determinant_energy
    discriminant = np.maximum(trace ** 2 - 4 * determinant, 0)
    # The alternative form avoids subtraction when the eigenvalue is small.
    return 2 * determinant / (trace + np.sqrt(discriminant))


def main():
    grid = json.loads((HERE / "ANGLE_GRID.json").read_text(encoding="utf-8"))
    from scipy.optimize import brentq

    entropy = lambda p: -(p*np.log2(p)+(1-p)*np.log2((1-p)/2))
    target = grid["entropy_rate_floor_bits_per_step"]
    lower = brentq(lambda p: entropy(p)-target, 0.05, 1/3)
    upper = brentq(lambda p: entropy(p)-target, 1/3, 0.9)
    pvalues = np.linspace(lower, upper, 1601)
    first = np.where(FIRST_OPPOSITE[None, :], pvalues[:, None], (1-pvalues[:, None])/2)
    second = np.where(SECOND_OPPOSITE[None, :], pvalues[:, None], (1-pvalues[:, None])/2)
    probabilities = first * second / 4
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-13)
    max_value_error = 0.0
    max_solver_error = 0.0
    max_whitener_error = 0.0
    max_margin_error = 0.0
    word_count = 0
    with np.load(ARCHIVE) as archive:
        for row in grid["all_angles"]:
            phi = np.deg2rad(row["phi_degrees"])
            r = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            book = [np.eye(2), r, -np.eye(2), -r]
            infos = []
            margins = []
            for edge, (_, sender) in enumerate(archive["unstable_links"]):
                prefix = f"unstable_e{edge}_"
                d = archive[prefix+"D"]
                w = archive[prefix+"difference_W"]
                archived_w = archive[prefix+"W"]
                max_whitener_error = max(max_whitener_error,
                    float(np.max(np.abs(w.T@w - archived_w.T@archived_w))))
                d2 = d@d
                energy = np.eye(2)+d.T@d+d2.T@d2
                grams = []
                for a, b, c in WORDS:
                    active = np.vstack((book[a], book[b]@d, book[c]@d2))
                    x = w[:, 10:] @ active
                    grams.append(x.T@x)
                means = np.einsum("pw,wij->pij", probabilities, np.asarray(grams))
                vals = generalized_min_2d(means, energy)
                infos.append(vals)
                for index in (0, 800, 1600):
                    independently_solved = eigh(means[index], energy, eigvals_only=True)[0]
                    max_solver_error = max(max_solver_error,
                                           abs(float(vals[index]-independently_solved)))
                margins.append(min(np.linalg.svd(book[b]@d-d@book[a],compute_uv=False)[-1]
                                   for a in range(4) for b in range(4) if a != b))
                word_count += len(WORDS)
            infos = np.stack(infos, axis=1)
            worst = infos.min(axis=1)
            chosen = int(np.argmax(worst))
            max_value_error = max(max_value_error,
                abs(float(worst[chosen]-row["worst_sender_three_packet_information"])),
                float(np.max(np.abs(infos[chosen]-row["receiver_aware_info_each_sender"]))))
            max_margin_error = max(max_margin_error,
                                   abs(float(min(margins)-row["worst_two_packet_margin"])))
            if abs(float(pvalues[chosen]-row["best_common_opposite_probability"])) > 1e-11:
                raise AssertionError("Independent optimizer grid index differs")
    if max_value_error > 1e-11 or max_solver_error > 1e-11 or max_margin_error > 1e-11:
        raise AssertionError("Independent angle-geometry reconstruction failed")
    result = {
        "status": "PASS_independent_angle_geometry",
        "geometry_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "screen_script_sha256": hashlib.sha256((HERE/"screen_angle.py").read_bytes()).hexdigest(),
        "grid_sha256": hashlib.sha256((HERE/"ANGLE_GRID.json").read_bytes()).hexdigest(),
        "angles": len(grid["all_angles"]),
        "word_matrices_rebuilt": word_count,
        "policy_grid_points_per_angle": len(pvalues),
        "maximum_generalized_minimum_error": max_value_error,
        "maximum_direct_scipy_generalized_error": max_solver_error,
        "maximum_two_packet_margin_error": max_margin_error,
        "maximum_whitening_gram_error": max_whitener_error,
        "actual_implementation": "symmetric energy congruence E^(-1/2) G E^(-1/2)",
        "independent_implementation": "unnormalized generalized 2x2 determinant equation and scipy.linalg.eigh",
        "previous_bug_warning": "A draft used eigvalsh(solve(E,G)), but that draft failed before producing outputs and was removed. The executed screen uses symmetric congruence and passes this independent check.",
    }
    (HERE/"ANGLE_GEOMETRY_VERIFY.json").write_text(
        json.dumps(result, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
