"""Design stationary no-repeat keys from the frozen receiver's onset geometry."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import LinearConstraint, minimize
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / "first3_receiver_theory_20261129" / "FROZEN_GEOMETRY.npz"
ROTATIONS = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]],
                      [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]])
WORDS = np.array([(a, b, c) for a, b, c in itertools.product(range(4), repeat=3)
                  if a != b and b != c])
ROWS, COLS = np.where(~np.eye(4, dtype=bool))
EDGES = list(zip(ROWS, COLS))
FIRST = np.array([EDGES.index((a, b)) for a, b, _ in WORDS])
SECOND = np.array([EDGES.index((b, c)) for _, b, c in WORDS])
BALANCE = np.vstack([np.eye(4)[ROWS].T, np.eye(4)[COLS].T])
BASIS = null_space(BALANCE)
UNIFORM = np.full(12, 1 / 3)
MAX_ENTROPY = np.log2(3)
FLOOR = 0.05


def information(weights, grams):
    """Return the normalized mean information and its tangent derivative."""
    first, second = weights[FIRST], weights[SECOND]
    mean = np.einsum("w,wij->ij", first * second / 4, grams)
    derivative_weights = (BASIS[FIRST] * second[:, None]
                          + BASIS[SECOND] * first[:, None]) / 4
    derivative = np.einsum("wv,wij->vij", derivative_weights, grams)
    return mean, derivative


def entropy(weights):
    return -np.sum(xlogy(weights, weights)) / (4 * np.log(2))


def solve(grams, entropy_loss):
    entropy_min = MAX_ENTROPY - entropy_loss
    limit = LinearConstraint(BASIS, FLOOR - UNIFORM, 1.0 - UNIFORM)

    def probabilities(tangent):
        return UNIFORM + BASIS @ tangent

    def objective(tangent):
        mean, derivative = information(probabilities(tangent), grams)
        values, axes = np.linalg.eigh(mean)
        axis = axes[:, 0]
        gradient = np.einsum("i,vij,j->v", axis, derivative, axis)
        return -values[0], -gradient

    def entropy_slack(tangent):
        return entropy(probabilities(tangent)) - entropy_min

    def entropy_jacobian(tangent):
        weights = probabilities(tangent)
        return -(1 + np.log(np.maximum(weights, FLOOR))) @ BASIS / (4 * np.log(2))

    zero = np.zeros(BASIS.shape[1])
    best = zero
    rng = np.random.default_rng(7)
    starts = [zero]
    for direction in rng.standard_normal((12, BASIS.shape[1])):
        starts.append(0.08 * direction / np.linalg.norm(direction))
    solutions = []
    for start in starts:
        fit = minimize(objective, start, jac=True, method="SLSQP",
                       constraints=[limit, {"type": "ineq", "fun": entropy_slack,
                                            "jac": entropy_jacobian}],
                       options={"ftol": 1e-12, "maxiter": 200})
        if not fit.success:
            continue
        weights = probabilities(fit.x)
        if weights.min() < FLOOR - 1e-9 or entropy_slack(fit.x) < -1e-9:
            continue
        solutions.append(float(-fit.fun))
        if fit.fun < objective(best)[0]:
            best = fit.x
    if not solutions:
        raise RuntimeError("No feasible optimization starts converged")
    return probabilities(best), min(solutions), max(solutions), len(solutions)


def enumerate_grams(geometry, edge):
    prefix = f"unstable_e{edge}_"
    h, w = geometry[prefix + "H"], geometry[prefix + "W"]
    plant = geometry["unstable_A"]
    blocks = np.array([h @ np.linalg.matrix_power(plant, k) for k in range(3)])
    raw_map = blocks.reshape(6, -1)
    _, singular, right = np.linalg.svd(raw_map, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0] * max(raw_map.shape) * np.finfo(float).eps)
    to_unit_energy = right[:rank].T / singular[:rank]
    np.testing.assert_allclose((raw_map @ to_unit_energy).T @ (raw_map @ to_unit_energy),
                               np.eye(rank), atol=1e-12)
    designs = np.array([np.vstack((np.zeros((10, plant.shape[0])),
                                   (ROTATIONS[word] @ blocks).reshape(6, -1)))
                        for word in WORDS])
    whitened = w @ designs
    # Recover the independently archived output-coordinate form for a regression.
    local = geometry[prefix + "D"]
    output = np.array([np.vstack((np.zeros((10, 2)), ROTATIONS[a],
                                  ROTATIONS[b] @ local, ROTATIONS[c] @ local @ local))
                       for a, b, c in WORDS])
    np.testing.assert_allclose(whitened, w @ output @ h, atol=1e-11)
    unit = whitened @ to_unit_energy
    if any(np.linalg.matrix_rank(matrix) != rank for matrix in unit):
        raise ValueError("A W5 true-onset template lost rank")
    return unit.transpose(0, 2, 1) @ unit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entropy-loss", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.entropy_loss < MAX_ENTROPY:
        parser.error("--entropy-loss must be positive and less than log2(3)")
    policies = {}
    details = []
    with np.load(GEOMETRY) as geometry:
        links = geometry["unstable_links"]
        if len(set(links[:, 1])) != len(links):
            raise ValueError("This benchmark requires one monitored link per sender")
        for edge, (_, sender) in enumerate(links):
            grams = enumerate_grams(geometry, edge)
            uniform_mean, uniform_derivative = information(UNIFORM, grams)
            values, axes = np.linalg.eigh(uniform_mean)
            axis = axes[:, 0]
            gradient = np.einsum("i,vij,j->v", axis, uniform_derivative, axis)
            weights, lowest, highest, converged = solve(grams, args.entropy_loss)
            matrix = np.zeros((4, 4))
            matrix[ROWS, COLS] = weights
            np.testing.assert_allclose(matrix.sum(0), 1, atol=1e-12)
            np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-12)
            policies[str(sender)] = matrix.tolist()
            optimized = np.linalg.eigvalsh(information(weights, grams)[0])[0]
            word_mins = np.linalg.eigvalsh(grams)[:, 0]
            details.append({
                "sender_zero_based": int(sender),
                "words": len(WORDS),
                "uniform_margin": float(values[0]),
                "optimized_margin": float(optimized),
                "gain_percent": float(100 * (optimized / values[0] - 1)),
                "entropy_bits": float(entropy(weights)),
                "min_probability": float(weights.min()),
                "max_probability": float(weights.max()),
                "opposite_probability": float(np.mean(matrix[np.arange(4), (np.arange(4) + 2) % 4])),
                "lowest_word_margin": float(word_mins.min()),
                "highest_word_margin": float(word_mins.max()),
                "uniform_eigengap": float(values[1] - values[0]),
                "uniform_tangent_gradient_norm": float(np.linalg.norm(gradient)),
                "converged_starts": converged,
                "spread_of_objective_values": highest - lowest,
            })
    with (HERE / "GEOMETRY.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    record = {"geometry_sha256": hashlib.sha256(GEOMETRY.read_bytes()).hexdigest(),
              "entropy_loss_budget_bits": args.entropy_loss,
              "min_off_diagonal_probability": FLOOR,
              "sender_policies": policies}
    (HERE / "POLICIES.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()

