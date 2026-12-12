"""Small fixed-model comparison for partial observations with a shared row."""
from __future__ import annotations

import csv
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

A = np.diag([0.99, 1.02, 0.995, 0.98])
Q = 0.02 * np.eye(4)
R = 0.05 * np.eye(2)
H = np.array([
    [[1., 0., 0., 0.], [0., 1., 0., 0.]],
    [[0., 1., 0., 0.], [0., 0., 1., 0.]],
    [[0., 1., 0., 0.], [0., 0., 0., 1.]],
])
ROT = np.array([
    [[1., 0.], [0., 1.]],
    [[0., -1.], [1., 0.]],
    [[-1., 0.], [0., -1.]],
    [[0., 1.], [-1., 0.]],
])
METHODS = ("passive_history", "two_state_dual", "four_state_time", "four_state_dual")
N_CAL = 1024
N_VALID = 1024
N_ATTACK = 256
TICKS = 64
ONSET = 16
DURATION = 12
THETA = 0.5
WINDOW = 8
FAR_TARGET = 0.05
SEED_ROOT = 2026121201
SCENES = {
    "nonshared_e3": np.array([0., 0., 1., 0.]),
    "shared_e2": np.array([0., 1., 0., 0.]),
    "mixed_e2_e3": np.array([0., 1., 1., 0.]) / np.sqrt(2.),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text_lf(path: Path, value: str) -> None:
    path.write_bytes(value.replace("\r\n", "\n").encode("utf-8"))


def row_covariance(channels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Eight-sample measurement map and covariance, with unknown window state."""
    rows = []
    for tick in range(WINDOW):
        for node in channels:
            rows.append((tick, node))
    observation = np.vstack([H[node] @ np.linalg.matrix_power(A, tick)
                             for tick, node in rows])
    covariance = np.zeros((2 * len(rows), 2 * len(rows)))
    for left, (tl, nl) in enumerate(rows):
        sl = slice(2 * left, 2 * left + 2)
        for right, (tr, nr) in enumerate(rows):
            sr = slice(2 * right, 2 * right + 2)
            common = min(tl, tr)
            block = np.zeros((4, 4))
            for qtick in range(common):
                pl = np.linalg.matrix_power(A, tl - 1 - qtick)
                pr = np.linalg.matrix_power(A, tr - 1 - qtick)
                block += pl @ Q @ pr.T
            covariance[sl, sr] = H[nl] @ block @ H[nr].T
            if tl == tr and nl == nr:
                covariance[sl, sr] += R
    parity = null_space(observation.T).T
    projected_covariance = parity @ covariance @ parity.T
    white = solve_triangular(np.linalg.cholesky(projected_covariance), parity, lower=True)
    return white, observation


GEOMETRY = {
    "passive_history": row_covariance((0, 1, 2))[0],
    "temporal": row_covariance((1,))[0],
}
ROWS = {
    "passive_history": [(tick, node) for tick in range(WINDOW) for node in (0, 1, 2)],
    "temporal": [(tick, 1) for tick in range(WINDOW)],
}


def build_response(kind: str, tau: int, keys: np.ndarray) -> np.ndarray:
    response = np.zeros((2 * len(ROWS[kind]), 4))
    for index, (tick, node) in enumerate(ROWS[kind]):
        if node == 1 and tick >= tau:
            key = keys[tick] if kind == "temporal" else np.eye(2)
            response[2 * index:2 * index + 2] = key @ H[1] @ np.linalg.matrix_power(A, tick - tau)
    return response


def matched_score(kind: str, data: np.ndarray, keys: np.ndarray) -> tuple[float, int]:
    white = GEOMETRY[kind]
    z = white @ data.reshape(-1)
    best = 0.
    best_rank = 0
    for tau in range(WINDOW):
        design = white @ build_response(kind, tau, keys)
        left, singular, _ = np.linalg.svd(design, full_matrices=False)
        if not len(singular) or singular[0] == 0:
            continue
        rank = int(np.sum(singular > max(singular[0] * 1e-10, 1e-12)))
        if not rank:
            continue
        projection = left[:, :rank].T @ z
        score = float(projection @ projection)
        if score > best:
            best, best_rank = score, rank
    return best, best_rank


def spatial_score(remote: np.ndarray, local: np.ndarray) -> float:
    # Complete common row space is span(e2^T), represented by row 0 of H2 and row 1 of H1.
    residual = remote[0] - local[1]
    return float(residual * residual / (R[0, 0] + R[0, 0]))


def score_all_path(reports: np.ndarray, weighted_keys: np.ndarray,
                   two_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score all receiver arms while computing shared history statistics once."""
    scores = np.zeros((len(METHODS), TICKS))
    ranks = np.zeros(TICKS, dtype=np.int8)
    eye_keys = np.broadcast_to(np.eye(2), (WINDOW, 2, 2))
    for tick in range(WINDOW - 1, TICKS):
        start = tick - WINDOW + 1
        passive_data = reports[start:tick + 1, 0, 0:3].reshape(-1, 2)
        passive, _ = matched_score("passive_history", passive_data, eye_keys)
        space_two = spatial_score(reports[tick, 1, 1], reports[tick, 1, 0])
        space_four = spatial_score(reports[tick, 3, 1], reports[tick, 3, 0])
        remote_two = reports[start:tick + 1, 1, 1].reshape(-1, 2)
        temporal_two, _ = matched_score("temporal", remote_two, two_keys[start:tick + 1])
        remote_four = reports[start:tick + 1, 2, 1].reshape(-1, 2)
        temporal_four, rank = matched_score("temporal", remote_four, weighted_keys[start:tick + 1])
        scores[0, tick] = passive
        scores[1, tick] = max(temporal_two, space_two)
        scores[2, tick] = temporal_four
        scores[3, tick] = max(temporal_four, space_four)
        ranks[tick] = rank
    return scores, ranks


def make_physics(n: int, seed: int, direction: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, TICKS, 4))
    y = np.zeros((n, TICKS, 3, 2))
    x[:, 0] = rng.normal(size=(n, 4))
    process = rng.normal(size=(n, TICKS - 1, 4)) * np.sqrt(np.diag(Q))
    sensor = rng.normal(size=(n, TICKS, 3, 2)) * np.sqrt(np.diag(R))
    for tick in range(1, TICKS):
        x[:, tick] = x[:, tick - 1] @ A.T + process[:, tick - 1]
    for node in range(3):
        y[:, :, node] = x @ H[node].T + sensor[:, :, node]
    clean_y = y.copy()
    if direction is not None:
        for dt in range(DURATION):
            tick = ONSET + dt
            y[:, tick, 1] += THETA * (H[1] @ np.linalg.matrix_power(A, dt) @ direction)
    return x, y, clean_y


def make_keys(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weighted = np.zeros((n, TICKS, 2, 2))
    two = np.zeros_like(weighted)
    for trial in range(n):
        state = int(rng.integers(4))
        phase = int(rng.integers(2))
        for tick in range(TICKS):
            if tick:
                u = rng.random()
                action = 2 if u < 0.45 else (1 if u < 0.725 else 3)
                state = (state + action) % 4
            weighted[trial, tick] = ROT[state]
            two[trial, tick] = (1 if (tick + phase) % 2 == 0 else -1) * np.eye(2)
    return weighted, two


def estimate_node1(x: np.ndarray, y: np.ndarray, rejected: np.ndarray) -> np.ndarray:
    """Time-varying common-G Kalman update for local plus summed retained reports."""
    n = len(x)
    state = np.zeros((n, 4))
    covariance = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    errors = np.zeros((n, TICKS))
    errors[:, 0] = np.square(state - x[:, 0]).sum(-1)
    for tick in range(1, TICKS):
        prior = state @ A.T
        pminus = A @ covariance @ A.T + Q
        active = [2] if bool(rejected[0, tick]) else [1, 2]
        hsum = H[active].sum(axis=0)
        rsum = len(active) * R
        hbar = np.vstack((H[0], hsum))
        rbar = np.zeros((4, 4))
        rbar[:2, :2] = R
        rbar[2:, 2:] = rsum
        gain = np.linalg.solve(hbar @ pminus @ hbar.T + rbar, hbar @ pminus).transpose(0, 2, 1)
        innovation = np.concatenate((y[:, tick, 0] - prior @ H[0].T,
                                     y[:, tick, active].sum(axis=1) - prior @ hsum.T), axis=1)
        state = prior + (innovation[:, None, :] @ gain.transpose(0, 2, 1))[:, 0]
        covariance = pminus - gain @ hbar @ pminus
        covariance = (covariance + covariance.transpose(0, 2, 1)) / 2
        errors[:, tick] = np.square(state - x[:, tick]).sum(-1)
    return errors


def simulate(n: int, seed: int, role: str, direction: np.ndarray | None = None,
             thresholds: np.ndarray | None = None) -> dict[str, np.ndarray]:
    x, y, clean_y = make_physics(n, seed, direction)
    weighted_keys, two_keys = make_keys(n, seed + 10_000_019)
    scores = np.zeros((n, len(METHODS), TICKS))
    ranks = np.zeros((n, TICKS), dtype=np.int8)
    reports = np.broadcast_to(clean_y[:, :, None], (n, TICKS, len(METHODS), 3, 2)).copy()
    if direction is not None:
        for dt in range(DURATION):
            tick = ONSET + dt
            injection = THETA * (H[1] @ np.linalg.matrix_power(A, dt) @ direction)
            reports[:, tick, 0, 1] += injection
            reports[:, tick, 1, 1] += np.einsum("nij,j->ni", two_keys[:, tick], injection)
            reports[:, tick, 2, 1] += np.einsum("nij,j->ni", weighted_keys[:, tick], injection)
            reports[:, tick, 3, 1] += np.einsum("nij,j->ni", weighted_keys[:, tick], injection)
    for trial in range(n):
        scores[trial], ranks[trial] = score_all_path(reports[trial], weighted_keys[trial], two_keys[trial])
    result = {"scores": scores, "rank": ranks}
    if role == "attack":
        if thresholds is None:
            raise ValueError("Attack evaluation requires frozen healthy thresholds")
        errors = np.zeros((n, len(METHODS), TICKS))
        unprotected_error = np.zeros((n, TICKS))
        clean_error = np.zeros((n, TICKS))
        rejected = scores > thresholds[None, :, None]
        rejected[:, :, :WINDOW - 1] = False
        for trial in range(n):
            no_reject = np.zeros((1, TICKS), dtype=bool)
            unprotected_error[trial] = estimate_node1(x[trial:trial + 1], y[trial:trial + 1], no_reject)[0]
            clean_error[trial] = estimate_node1(x[trial:trial + 1], clean_y[trial:trial + 1], no_reject)[0]
            for arm in range(len(METHODS)):
                errors[trial, arm] = estimate_node1(
                    x[trial:trial + 1], reports[trial:trial + 1, :, arm],
                    rejected[trial:trial + 1, arm])[0]
        result.update(errors=errors, alarms=rejected, direction=np.broadcast_to(direction, (n, 4)),
                      unprotected_error=unprotected_error, clean_error=clean_error)
    return result


def exact_interval(events: int, trials: int) -> tuple[float, float]:
    return (float(beta.ppf(.025, events, trials - events + 1)) if events else 0.,
            float(beta.ppf(.975, events + 1, trials - events)) if events < trials else 1.)


def path_threshold(scores: np.ndarray) -> float:
    ordered = np.sort(scores)
    index = min(len(ordered) - 1, int(np.ceil((len(ordered) + 1) * (1 - FAR_TARGET))) - 1)
    return float(ordered[index])


def bootstrap_difference(left: np.ndarray, right: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    difference = left - right
    indices = rng.integers(0, len(difference), size=(5000, len(difference)))
    means = difference[indices].mean(axis=1)
    return [float(difference.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def ranks_and_blind_dimensions(matrix: np.ndarray, response: np.ndarray) -> tuple[int, int]:
    # Project response into the left null space of all clean measurements.
    parity = null_space(matrix.T).T
    projected = parity @ response
    singular = np.linalg.svd(projected, compute_uv=False)
    rank = int(np.sum(singular > max(singular[0] * 1e-9, 1e-12))) if len(singular) else 0
    return rank, response.shape[1] - rank


def model_audit() -> dict:
    # Restrict the attack state direction to span(e2,e3), the two directions
    # visible through H2. Spatial residuals retain the complete shared row x2.
    attack_basis = np.eye(4)[:, [1, 2]]
    shared_row = np.array([[0., 1., 0., 0.]])
    spatial_response = np.vstack([shared_row @ np.linalg.matrix_power(A, tick) @ attack_basis
                                  for tick in range(WINDOW)])
    spatial_rank, spatial_blind = ranks_and_blind_dimensions(
        np.zeros((len(spatial_response), 4)), spatial_response)

    # Direct records at node 1 are H1,H2,H3. The altered H2 stream alone is attacked.
    def finite_history(a: np.ndarray, horizon: int = 8) -> tuple[np.ndarray, np.ndarray]:
        clean, attacked = [], []
        for tick in range(horizon):
            clean.extend((H[0] @ np.linalg.matrix_power(a, tick),
                         H[1] @ np.linalg.matrix_power(a, tick),
                         H[2] @ np.linalg.matrix_power(a, tick)))
            attacked.extend((np.zeros((2, 2)), H[1] @ np.linalg.matrix_power(a, tick) @ attack_basis,
                             np.zeros((2, 2))))
        return np.vstack(clean), np.vstack(attacked)

    base_o, base_f = finite_history(A)
    history_rank, history_blind = ranks_and_blind_dimensions(base_o, base_f)
    variants = {}
    for name, coupling in (("A13_0.05", (0, 2)), ("A23_0.05", (1, 2))):
        a = A.copy()
        a[coupling] = .05
        obs, attack = finite_history(a)
        _, blind = ranks_and_blind_dimensions(obs, attack)
        spatial_f = np.vstack([shared_row @ np.linalg.matrix_power(a, tick) @ attack_basis
                               for tick in range(WINDOW)])
        _, space_blind = ranks_and_blind_dimensions(np.zeros((len(spatial_f), 4)), spatial_f)
        variants[name] = {"space_blind_dimension": space_blind, "history_blind_dimension": blind}

    # Correct common-G filtering with edge 2->1 rejected loses unstable x3 observability.
    kept_h = np.vstack((H[0], H[2].sum(axis=0)))
    all_h = np.vstack((H[0], (H[1] + H[2]).sum(axis=0)))
    retained_rank = int(np.linalg.matrix_rank(np.vstack([kept_h @ np.linalg.matrix_power(A, k) for k in range(8)])))
    all_rank = int(np.linalg.matrix_rank(np.vstack([all_h @ np.linalg.matrix_power(A, k) for k in range(8)])))
    gate_modes = []
    for receiver in range(3):
        neighbors = [node for node in range(3) if node != receiver]
        for mask in range(4):
            retained = [neighbors[bit] for bit in range(2) if mask & (1 << bit)]
            hmode = H[receiver] if not retained else np.vstack((H[receiver], H[retained].sum(axis=0)))
            observability = np.vstack([hmode @ np.linalg.matrix_power(A, tick) for tick in range(8)])
            rmode = R if not retained else np.block([[R, np.zeros((2, 2))],
                                                       [np.zeros((2, 2)), len(retained) * R]])
            covariance_mode = np.eye(4)
            for riccati_steps in range(200_000):
                prior_mode = A @ covariance_mode @ A.T + Q
                gain_mode = np.linalg.solve(hmode @ prior_mode @ hmode.T + rmode,
                                            hmode @ prior_mode).T
                updated_mode = prior_mode - gain_mode @ hmode @ prior_mode
                updated_mode = (updated_mode + updated_mode.T) / 2
                if np.max(np.abs(updated_mode - covariance_mode)) < 1e-14:
                    covariance_mode = updated_mode
                    break
                covariance_mode = updated_mode
            else:
                raise RuntimeError("Mode-specific Riccati recursion did not converge")
            error_mode = (np.eye(4) - gain_mode @ hmode) @ A
            gate_modes.append({"receiver": receiver + 1, "accepted_neighbors": [node + 1 for node in retained],
                               "observability_rank": int(np.linalg.matrix_rank(observability)),
                               "unobservable_modes": [index + 1 for index in range(4)
                                                      if np.linalg.norm(observability[:, index]) < 1e-12],
                               "unobservable_modes_stable": all(abs(A[index, index]) < 1
                                                                for index in range(4)
                                                                if np.linalg.norm(observability[:, index]) < 1e-12),
                               "riccati_iterations": riccati_steps + 1,
                               "error_transition_induced_2norm": float(np.linalg.norm(error_mode, 2)),
                               "error_transition_spectral_radius": float(max(abs(np.linalg.eigvals(error_mode))))})
    pminus = A @ np.eye(4) @ A.T + Q
    hsum_full = H[1] + H[2]
    hbar_full = np.vstack((H[0], hsum_full))
    rbar_full = np.zeros((4, 4))
    rbar_full[:2, :2] = R
    rbar_full[2:, 2:] = 2 * R
    gain_full = np.linalg.solve(hbar_full @ pminus @ hbar_full.T + rbar_full,
                                hbar_full @ pminus).T
    neighbor_gain_full = gain_full[:, 2:]
    attack_input_norm = {
        name: float(np.linalg.norm(neighbor_gain_full @ H[1] @ direction * THETA))
        for name, direction in SCENES.items()
    }
    return {
        "shared_row_local_equals_remote": True,
        "shared_row_dimension": 1,
        "eight_tick_space_attack_response_rank": spatial_rank,
        "eight_tick_space_blind_dimension": spatial_blind,
        "complete_attack_space_response_rank_base": spatial_rank,
        "complete_direct_history_blind_dimension_base": history_blind,
        "variants": variants,
        "node1_observability_rank_all_neighbors": all_rank,
        "node1_observability_rank_after_rejecting_2_to_1": retained_rank,
        "unobserved_mode_eigenvalue_after_rejection": 0.995,
        "twelve_receiver_neighbor_masks": gate_modes,
        "masks_with_unobservable_unstable_modes": sum(not row["unobservable_modes_stable"] for row in gate_modes),
        "maximum_steady_mode_error_transition_induced_2norm": max(row["error_transition_induced_2norm"] for row in gate_modes),
        "maximum_steady_mode_error_transition_spectral_radius": max(row["error_transition_spectral_radius"] for row in gate_modes),
        "full_neighbor_common_G_attack_input_norm_at_first_update": attack_input_norm,
        "supplied_12_mode_contraction_claim": "reproduced by recomputing the steady Riccati/common-G gain for all 12 receiver-specific retained-neighbor masks; all unobservable modes are stable",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    protocol = {
        "parent_commit": "49d5028b9ed71deb49f36e5d797207b4aa1ce9ee",
        "model": "3-node directed complete graph; A=diag(.99,1.02,.995,.98), Q=.02 I4, H1=(e1,e2), H2=(e2,e3), H3=(e2,e4), Ri=.05 I2",
        "trusted_information": "Each node's local observation is trusted; each sender transmits its own raw 2D measurement; no forwarding or estimate exchange. Receiver 1 has direct records from nodes 2 and 3. Detector scores the raw decoded record before gating.",
        "target_edge": "2->1",
        "attack": "alpha_21,k=theta H2 A^(k-onset) u for onset<=k<onset+duration, zero otherwise; theta=.5, onset=16, duration=12; u in {e3,e2,(e2+e3)/sqrt(2)}. Attack independent of key, alarm, state realization and noise.",
        "watermark": "Four-state rotations I,J,-I,-J with relative-turn probabilities 0,.275,.45,.275; two-state alternating +/-I with random initial phase. Decoder-domain injection equals M_k alpha_k.",
        "receiver": "Node 1 common-G update from trusted local measurement and the sum of all currently retained direct neighbor measurements. Time-varying Kalman/common-G gains are recomputed from P0=I4 for the actual retained set each step. Only target link 2->1 is gated.",
        "detectors": "8 physical-time samples, each tick; unknown initial state projected out; full process/sensor noise covariance retained; scan all 8 candidate attack starts in the window with a 4D unknown state-space amplitude. Passive uses all direct H1,H2,H3 histories. Dual score is max of matched temporal score and one-dimensional whitened common-row residual.",
        "sample_sizes": {"healthy_calibration_per_arm": N_CAL, "healthy_validation_per_arm": N_VALID, "attacks_per_direction": N_ATTACK},
        "far_target": FAR_TARGET,
        "attack_start": ONSET,
        "attack_stop_exclusive": ONSET + DURATION,
        "full_attack_window_detection": "Report scoring instants whose complete eight-sample detector window lies inside the active attack interval, distinct from onset and stop mixed windows.",
        "seed_root": SEED_ROOT,
        "limitations": "Development screen only. The 12 stationary retained-set modes were independently checked. Finite-horizon closed-loop trajectories use time-varying gains updated from the actual retained set. No confirmation data or parameter search.",
    }
    proto_path = HERE / "PROTOCOL.json"
    write_text_lf(proto_path, json.dumps(protocol, indent=2) + "\n")
    audit = model_audit()
    write_text_lf(RESULTS / "MODEL_AUDIT.json", json.dumps(audit, indent=2) + "\n")

    cal = simulate(N_CAL, SEED_ROOT + 1, "health")
    thresholds = np.array([path_threshold(cal["scores"][:, arm, :].max(axis=1)) for arm in range(len(METHODS))])
    validation = simulate(N_VALID, SEED_ROOT + 2, "health")
    health_rows = []
    for arm, name in enumerate(METHODS):
        fwer = validation["scores"][:, arm].max(axis=1) > thresholds[arm]
        events = int(fwer.sum())
        low, high = exact_interval(events, N_VALID)
        health_rows.append({"method": name, "calibration_paths": N_CAL, "validation_paths": N_VALID,
                            "threshold": thresholds[arm], "false_alarm_paths": events,
                            "far": events / N_VALID, "far_low95": low, "far_high95": high})
    write_csv(RESULTS / "HEALTH.csv", health_rows)

    attack_outputs = {}
    for index, (name, direction) in enumerate(SCENES.items()):
        attack_outputs[name] = simulate(N_ATTACK, SEED_ROOT + 100 + index, "attack", direction, thresholds)
    np.savez_compressed(RESULTS / "TRIALS.npz", **{
        f"{name}_{key}": value for name, data in attack_outputs.items()
        for key, value in data.items() if key in ("errors", "alarms", "scores", "rank", "unprotected_error", "clean_error")
    })

    metric_rows = []
    interval_rows = []
    recursion_rows = []
    for scene_index, (scene, data) in enumerate(attack_outputs.items()):
        errors = data["errors"]
        alarms = data["alarms"]
        windows = {
            "early_3": np.arange(ONSET, ONSET + 3),
            "full_attack_8_window": np.arange(ONSET + WINDOW - 1, ONSET + DURATION),
            "attack_12": np.arange(ONSET, ONSET + DURATION),
            "recovery_12": np.arange(ONSET + DURATION, ONSET + DURATION + 12),
        }
        for arm, method in enumerate(METHODS):
            for window, ticks in windows.items():
                path_mse = errors[:, arm, ticks].mean(axis=1)
                hit = alarms[:, arm, ticks].any(axis=1)
                metric_rows.append({"scene": scene, "method": method, "window": window,
                                    "paths": N_ATTACK, "mse_mean": float(path_mse.mean()),
                                    "mse_p95": float(np.quantile(path_mse, .95)),
                                    "mse_max": float(path_mse.max()),
                                    "path_detect_rate": float(hit.mean())})
            for reference in ("passive_history", "two_state_dual", "four_state_time"):
                ref = METHODS.index(reference)
                for window, ticks in windows.items():
                    left = errors[:, arm, ticks].mean(axis=1)
                    right = errors[:, ref, ticks].mean(axis=1)
                    mean, low, high = bootstrap_difference(left, right,
                                                           SEED_ROOT + 1000 + scene_index * 100 + arm * 10 + ref)
                    interval_rows.append({"scene": scene, "method": method, "reference": reference,
                                          "window": window, "difference": mean,
                                          "low95": low, "high95": high})
        for window, ticks in (("attack_12", np.arange(ONSET, ONSET + DURATION)),
                              ("recovery_12", np.arange(ONSET + DURATION, ONSET + DURATION + 12))):
            attacked = data["unprotected_error"][:, ticks].mean(axis=1)
            clean = data["clean_error"][:, ticks].mean(axis=1)
            mean, low, high = bootstrap_difference(attacked, clean, SEED_ROOT + 5000 + scene_index)
            recursion_rows.append({"scene": scene, "window": window, "paths": N_ATTACK,
                                   "attack_no_gate_mean_mse": float(attacked.mean()),
                                   "clean_no_gate_mean_mse": float(clean.mean()),
                                   "paired_attack_minus_clean": mean, "low95": low, "high95": high})
    write_csv(RESULTS / "ATTACK_METRICS.csv", metric_rows)
    write_csv(RESULTS / "PAIRED_MSE.csv", interval_rows)
    write_csv(RESULTS / "RECURSION_HARM.csv", recursion_rows)

    alarm_rows = []
    for scene, data in attack_outputs.items():
        for arm, method in enumerate(METHODS):
            for window, ticks in (("first_packet", np.arange(ONSET, ONSET + 1)),
                                  ("onset_first3", np.arange(ONSET, ONSET + 3)),
                                  ("onset_mixed_8window", np.arange(ONSET, ONSET + WINDOW - 1)),
                                  ("full_attack_8window", np.arange(ONSET + WINDOW - 1, ONSET + DURATION)),
                                  ("stop_mixed_8window", np.arange(ONSET + DURATION, ONSET + DURATION + WINDOW - 1))):
                rate = float(data["alarms"][:, arm, ticks].any(axis=1).mean())
                alarm_rows.append({"scene": scene, "method": method, "window": window,
                                   "paths": N_ATTACK, "path_alarm_rate": rate})
    write_csv(RESULTS / "DETECTION_WINDOWS.csv", alarm_rows)

    manifest = {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}
    manifest["PROTOCOL.json"] = sha(proto_path)
    manifest.update({f"results/{p.name}": sha(p) for p in sorted(RESULTS.iterdir()) if p.is_file()})
    write_text_lf(RESULTS / "SHA256.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"audit": audit, "thresholds": dict(zip(METHODS, thresholds.tolist())),
                      "health": health_rows, "outputs": sorted(p.name for p in RESULTS.iterdir())}, indent=2))


if __name__ == "__main__":
    main()
