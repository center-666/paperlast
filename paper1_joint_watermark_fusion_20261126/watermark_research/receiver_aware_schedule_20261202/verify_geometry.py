"""Independently rebuild W5 onset information and compare equal-entropy schedules."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import brentq
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "first3_receiver_theory_20261129"
ROTATIONS = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]],
                      [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]])
UNIFORM = (np.ones((4, 4)) - np.eye(4)) / 3
RELABELING = [0, 2, 1, 3]
ROWS, COLS = np.where(~np.eye(4, dtype=bool))
TANGENT = null_space(np.vstack([np.eye(4)[ROWS].T, np.eye(4)[COLS].T]))
PERTURBATIONS = np.zeros((TANGENT.shape[1], 4, 4))
PERTURBATIONS[:, ROWS, COLS] = TANGENT.T


def entropy(policy):
    return -np.sum(xlogy(policy, policy)) / (4 * np.log(2))


def common_policy(opposite_probability):
    quarter_turn = (1 - opposite_probability) / 2
    return np.array([np.roll([0, quarter_turn, opposite_probability, quarter_turn], a)
                     for a in range(4)])


def upper_bound(policy, totals, word_grams, energy, min_probability, entropy_target):
    """Use an active direction and a strongly concave scalar Lagrangian."""
    values, vectors = eigh(totals, energy)
    bottom = vectors[:, 0]
    grad = np.zeros(TANGENT.shape[1])
    hessian = np.zeros((grad.size, grad.size))
    for (a, b, c), gram in word_grams:
        wa, wb = PERTURBATIONS[:, a, b], PERTURBATIONS[:, b, c]
        scalar = (bottom @ gram @ bottom) / 4
        grad += scalar * (policy[b, c] * wa + policy[a, b] * wb)
        hessian += scalar * (np.outer(wa, wb) + np.outer(wb, wa))

    weights = policy[ROWS, COLS]
    grad_h = -(1 + np.log(weights)) @ TANGENT / (4 * np.log(2))
    multiplier = max(0, -float(grad @ grad_h) / float(grad_h @ grad_h))
    max_probability = 1 - 2 * min_probability
    curvature = multiplier / (4 * max_probability * np.log(2)) - eigh(
        hessian, eigvals_only=True
    )[-1]
    if curvature <= 0:
        raise ValueError("Scalar Lagrangian is not certified strongly concave")
    residual = grad + multiplier * grad_h
    bound = values[0] + multiplier * (entropy(policy) - entropy_target)
    bound += (residual @ residual) / (2 * curvature)
    return float(bound), float(curvature)


def main():
    record = json.loads((HERE / "POLICIES.json").read_text(encoding="utf-8"))
    with (HERE / "GEOMETRY.csv").open(encoding="utf-8", newline="") as stream:
        designs = {int(row["sender_zero_based"]): row for row in csv.DictReader(stream)}
    with (ARCHIVE / "ALL_64_TRIPLE_MATRICES.csv").open(encoding="utf-8", newline="") as stream:
        archived = {(int(row["sender_zero_based"]), tuple(json.loads(row["codes"]))): row
                    for row in csv.DictReader(stream) if row["model"] == "unstable"}
    entropy_target = np.log2(3) - record["entropy_loss_budget_bits"]
    opposite_probability = brentq(lambda p: entropy(common_policy(p)) - entropy_target,
                                  1 / 3, 1 - 2 * record["min_off_diagonal_probability"])
    common = common_policy(opposite_probability)
    rows = []
    with np.load(ARCHIVE / "FROZEN_GEOMETRY.npz") as geometry:
        for edge, (_, sender) in enumerate(geometry["unstable_links"]):
            local = geometry[f"unstable_e{edge}_D"]
            whitener = geometry[f"unstable_e{edge}_W"]
            local_sq = local @ local
            energy = np.eye(2) + local.T @ local + local_sq.T @ local_sq
            policy = np.asarray(record["sender_policies"][str(sender)])
            relabeled = policy[np.ix_(RELABELING, RELABELING)]
            np.testing.assert_allclose(entropy(policy), entropy(relabeled), atol=1e-12)
            # Move inside the entropy budget by a small, explicit amount for the
            # lower certificate. The development run used the recorded policy.
            feasible = (1 - 1e-8) * policy + 1e-8 * UNIFORM
            if entropy(feasible) < entropy_target:
                raise AssertionError("The lower-bound policy must satisfy the entropy budget")
            schedules = {"uniform": UNIFORM, "receiver_aware": policy,
                         "common": common, "relabeled": relabeled, "interior": feasible}
            totals = {name: np.zeros((2, 2)) for name in schedules}
            masses = dict.fromkeys(schedules, 0.0)
            directional_variation = []
            word_grams = []
            for a, b, c in itertools.product(range(4), repeat=3):
                if a == b or b == c:
                    continue
                active = np.vstack([ROTATIONS[a], ROTATIONS[b] @ local,
                                    ROTATIONS[c] @ local_sq])
                design = whitener[:, 10:] @ active
                gram = design.T @ design
                word_grams.append(((a, b, c), gram))
                values = eigh(gram, energy, eigvals_only=True)
                frozen = archived[sender, (a, b, c)]
                np.testing.assert_allclose(values[0], float(frozen["eta3_input_energy"]),
                                           rtol=1e-10, atol=1e-11)
                # Compare the two output coordinate axes at equal input energy.
                directional_variation.append((gram[0, 0] / energy[0, 0],
                                              gram[1, 1] / energy[1, 1]))
                for name, transition in schedules.items():
                    probability = transition[a, b] * transition[b, c] / 4
                    masses[name] += probability
                    totals[name] += probability * gram
            np.testing.assert_allclose(list(masses.values()), 1, atol=1e-12)
            weakest = {name: float(eigh(mean, energy, eigvals_only=True)[0])
                       for name, mean in totals.items()}
            design = designs[sender]
            np.testing.assert_allclose([weakest["uniform"], weakest["receiver_aware"]],
                                       [float(design["uniform_margin"]),
                                        float(design["optimized_margin"])],
                                       atol=1e-12, rtol=1e-11)
            axes = np.asarray(directional_variation)
            bound, curvature = upper_bound(
                feasible, totals["interior"], word_grams, energy,
                record["min_off_diagonal_probability"], entropy_target,
            )
            if not 0 <= bound - weakest["interior"] <= 1e-8:
                raise AssertionError("Global bound and feasible value differ")
            rows.append({
                "sender_zero_based": int(sender),
                **{name: weakest[name] for name in ("uniform", "receiver_aware", "common", "relabeled")},
                "common_opposite_probability": opposite_probability,
                "gain_percent_over_common": 100 * (weakest["receiver_aware"] / weakest["common"] - 1),
                "gain_percent_over_relabeled": 100 * (weakest["receiver_aware"] / weakest["relabeled"] - 1),
                "axis1_min": axes[:, 0].min(),
                "axis1_max": axes[:, 0].max(),
                "axis2_min": axes[:, 1].min(),
                "axis2_max": axes[:, 1].max(),
                "words_favoring_axis1": int(np.count_nonzero(axes[:, 0] > axes[:, 1])),
                "words_favoring_axis2": int(np.count_nonzero(axes[:, 1] > axes[:, 0])),
                "numerical_global_upper_bound": bound,
                "numerical_feasible_lower_bound": weakest["interior"],
                "upper_bound_gap": bound - weakest["interior"],
                "lagrangian_curvature_lower_bound": curvature,
            })
    with (HERE / "INDEPENDENT_GEOMETRY.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print("Verified 216 archived generalized eigenvalues and both mean margins on all six links.")


if __name__ == "__main__":
    main()

