"""Deterministic GLRT admission and estimator-error upper-bound audit."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.special import chndtr
from scipy.stats import ncx2

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reviews" / "rotation_frontier_50"
CONF = BASE / "compact" / "confirm"
OUT = ROOT / "results" / "gate_admission_bound_20261215"
sys.path.insert(0, str(BASE / "src"))
from control_model import EXPECTED, geometry, load, rebuild_waveforms, sha  # noqa: E402

MODEL = load()
RUN = json.loads((CONF / "RUN.json").read_bytes())
THRESHOLDS = json.loads((BASE / "THRESHOLDS.json").read_bytes())["thresholds"]
ARMS = ("Q0", "T", "A10", "U", "F")
SIGNS = ("plus", "minus")
ANGLES = (0, -45, 45)
ANGLE_INDEX = {v: i for i, v in enumerate(ANGLES)}


def write_csv(filename: str, rows: list[dict]) -> None:
    with (OUT / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def enumerate_words(nstates: int):
    steps = np.asarray(list(itertools.product(range(nstates), *([range(1, nstates)] * 7))))
    words = np.cumsum(steps, axis=1) % nstates
    if nstates == 3:
        angles = 2 * np.pi * words / 3
        co, si = np.cos(angles), np.sin(angles)
        rotations = np.stack((co, -si, si, co), axis=-1).reshape(*co.shape, 2, 2)
        return rotations, {"T": np.full(len(words), 1 / len(words))}
    opposite_count = np.sum(steps[:, 1:] == 2, axis=1)
    probabilities = {}
    for arm in ("Q0", "A10", "U", "F"):
        p = RUN["configuration"]["p"][arm]
        weights = p**opposite_count * ((1 - p) / 2) ** (7 - opposite_count) / 4
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-13, rtol=0)
        probabilities[arm] = weights
    return MODEL.rotation_book[words], probabilities


def candidate_admission_bounds(noncentralities: np.ndarray, threshold: float):
    """Bonferroni lower and single-candidate upper bound for one eight-packet word."""
    max_nc = noncentralities.max(axis=1)
    # If lambda >= 300, passing that candidate requires a 2-D unit Gaussian
    # vector to have norm >= sqrt(300)-sqrt(threshold), whose tail is < 1e-30.
    keep = max_nc < 300
    upper = np.full_like(max_nc, 1e-30)
    upper[keep] = chndtr(threshold, 2, max_nc[keep])
    lower = np.zeros_like(upper)
    # Two individual candidate alarms already make the Bonferroni lower bound zero.
    useful = ((noncentralities > threshold).sum(axis=1) < 2) & keep
    if useful.any():
        cdf = chndtr(threshold, 2, noncentralities.transpose(0, 2, 1)[useful])
        lower[useful] = np.maximum(0.0, 1.0 - np.sum(1.0 - cdf, axis=1))
    cushion = 1e-11
    return np.maximum(lower - cushion, 0.0), np.minimum(upper + cushion, 1.0)


def enumerate_admission():
    """Average per-link per-time acceptance bounds over legal stationary key words."""
    result = np.zeros((len(ARMS), 2, 6, 3, 60, 2), dtype=np.float64)
    checks = []
    blocks, output_maps = MODEL.legacy_operators[(8, 0)]
    for edge, sender in enumerate(MODEL.senders):
        whitener = blocks[edge].transpose(1, 0, 2).reshape(14, 16)
        reference, observability, covariance, _ = geometry(
            MODEL.A, MODEL.H[sender], MODEL.Q, MODEL.R[sender], 8
        )
        np.testing.assert_allclose(whitener.T @ whitener, reference.T @ reference, atol=1e-11)
        np.testing.assert_allclose(whitener @ covariance @ whitener.T, np.eye(14), atol=1e-11)
        np.testing.assert_allclose(whitener @ observability, 0, atol=1e-11)

        signal = MODEL.attack_waveforms[:, :, edge]
        signed = np.stack((signal, signal * (-1.0) ** np.arange(60)[None, :, None]))
        # Make the 7 clean prefix packets explicit for the first attacked score.
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(signed, ((0, 0), (0, 0), (7, 0), (0, 0))), 8, axis=2
        )
        windows = windows.swapaxes(-1, -2).reshape(-1, 16).T.copy()

        for nstates in (3, 4):
            keys, weights = enumerate_words(nstates)
            min_singular = np.inf
            for start in range(0, len(keys), 256):
                word = keys[start : start + 256]
                whitened_blocks = blocks[edge] @ word
                templates = np.cumsum((whitened_blocks @ output_maps[edge])[:, ::-1], axis=1)
                left, singular, _ = np.linalg.svd(templates, full_matrices=False)
                min_singular = min(min_singular, float(singular.min()))
                assert min_singular > 1e-7

                # Check that each candidate span equals the direct output-coordinate
                # suffix span. This avoids relying on a state-coordinate convention.
                d = MODEL.H[sender] @ MODEL.A @ np.linalg.inv(MODEL.H[sender])
                suffix = whitened_blocks[:, -1].copy()
                for ell in range(8):
                    if ell:
                        suffix = whitened_blocks[:, -1 - ell] + suffix @ d
                    basis = left[:, ell]
                    projection = basis @ (basis.transpose(0, 2, 1) @ suffix)
                    np.testing.assert_allclose(projection, suffix, atol=1e-10, rtol=0)

                mean_records = whitened_blocks.transpose(0, 2, 1, 3).reshape(-1, 14, 16) @ windows
                projections = left.transpose(0, 1, 3, 2).reshape(-1, 16, 14) @ mean_records
                noncentralities = (projections.reshape(len(word), 8, 2, -1) ** 2).sum(axis=2)
                for arm, word_probability in weights.items():
                    p_lower, p_upper = candidate_admission_bounds(noncentralities, THRESHOLDS[arm])
                    weighted = word_probability[start : start + len(word)] @ np.stack(
                        (p_lower, p_upper), axis=-1
                    ).reshape(len(word), -1)
                    result[ARMS.index(arm), :, edge] += weighted.reshape(2, 3, 60, 2)
            checks.append(
                {"sender": int(sender), "states": nstates, "words": len(keys),
                 "minimum_template_singular_value": min_singular}
            )
        print(f"admission words checked for sender {sender}", flush=True)
    assert np.all(result[..., 0] <= result[..., 1] + 1e-13)
    return result, checks


def estimator_error_upper(admission: np.ndarray):
    """Minkowski/Lyapunov upper bound, retaining arbitrary gate/noise dependence."""
    p_upper = admission[..., 1].transpose(0, 1, 3, 4, 2)  # arm, sign, angle, step, link
    amplitude = np.linalg.norm(MODEL.attack_waveforms, axis=-1)
    eye = np.eye(2)
    assert np.allclose(MODEL.Q, eye) and np.allclose(MODEL.R, 0.5 * eye)
    upper_by_receiver, constants = [], []
    for receiver in MODEL.receiver_ids:
        edges = np.flatnonzero(MODEL.links[:, 0] == receiver)
        always_retained = MODEL.adjacency[receiver].copy()
        always_retained[MODEL.senders[edges]] = 0
        masks = list(itertools.product((0, 1), repeat=len(edges)))
        induced_norms, gain_norms, noise_traces = [], [], []
        for accepted_bits in masks:
            rejected_bits = 1 - np.asarray(accepted_bits)
            global_row = int(rejected_bits @ (1 << edges))
            G, K, F = (table[global_row, receiver] for table in (
                MODEL.G_lookup, MODEL.K_lookup, MODEL.F_lookup
            ))
            retained = always_retained.copy()
            retained[MODEL.senders[edges]] = accepted_bits
            psi = eye - K @ MODEL.H[receiver] - G @ np.einsum(
                "j,jmn->mn", retained, MODEL.H
            )
            np.testing.assert_allclose(psi @ MODEL.A, F, atol=1e-12, rtol=0)
            induced_norms.append(float(np.linalg.norm(F, 2)))
            gain_norms.append(float(np.linalg.norm(G, 2)))
            # Q=I and R=0.5I. The current nominal-noise input is Gaussian for
            # a fixed gate mask. Pointwise max_m ||n_m||^2 <= sum_m ||n_m||^2,
            # which bounds a gate selected using the same current noise.
            noise_traces.append(float(
                (psi * psi).sum() + 0.5 * (K * K).sum()
                + 0.5 * (always_retained.sum() + sum(accepted_bits)) * (G * G).sum()
            ))
        rho = max(induced_norms)
        noise_rms = float(np.sqrt(sum(noise_traces)))

        if len(edges) == 1:
            edge = edges[0]
            attack_second_moment = (
                gain_norms[1] ** 2 * amplitude[..., edge] ** 2 * p_upper[..., edge]
            )
        elif len(edges) == 2:
            e1, e2 = edges
            p1, p2 = p_upper[..., e1], p_upper[..., e2]
            joint = np.minimum(p1, p2)  # Fréchet bound, no link independence used.
            a1, a2 = amplitude[..., e1], amplitude[..., e2]
            c10 = gain_norms[2] ** 2 * a1**2
            c01 = gain_norms[1] ** 2 * a2**2
            c11 = gain_norms[3] ** 2 * (a1 + a2) ** 2
            attack_second_moment = (
                c10 * p1 + c01 * p2 + np.maximum(0.0, c11 - c10 - c01) * joint
            )
        else:
            raise ValueError(f"unexpected number of attacked incoming links at {receiver}")

        # The initial state is N(0,I_2); both k_a=50 and k_a=65 are covered.
        error_rms = float(np.sqrt(2.0))
        pre_attack_bounds = []
        for update in range(1, 65):
            error_rms = rho * error_rms + noise_rms
            if update in (49, 64):
                pre_attack_bounds.append(error_rms)
        error_rms = max(pre_attack_bounds)
        bound = []
        for t in range(60):
            error_rms = rho * error_rms + noise_rms + np.sqrt(attack_second_moment[..., t])
            bound.append(error_rms**2)
        upper_by_receiver.append(np.stack(bound, axis=-1))
        constants.append(
            {"receiver": int(receiver), "rho": rho, "noise_rms_bound": noise_rms,
             "noise_gate_masks": len(masks), "noise_trace_sum": sum(noise_traces),
             "attack_links": len(edges), "gain_norms_by_gate_mask": gain_norms}
        )
    return np.stack(upper_by_receiver, axis=-1), constants


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    for name, digest in RUN["npz"].items():
        assert sha256(CONF / name) == digest, name
    np.testing.assert_allclose(rebuild_waveforms(MODEL), MODEL.attack_waveforms, atol=1e-8, rtol=0)

    from scipy.stats import ncx2
    nc_grid = np.r_[np.linspace(0, 300, 601), np.logspace(-6, 6, 100)]
    for arm in ARMS:
        np.testing.assert_allclose(
            chndtr(THRESHOLDS[arm], 2, nc_grid), ncx2.cdf(THRESHOLDS[arm], 2, nc_grid),
            atol=2e-12, rtol=0,
        )
    tail_radius = np.sqrt(300.0) - np.sqrt(max(THRESHOLDS[a] for a in ARMS))
    assert np.exp(-0.5 * tail_radius**2) < 1e-30

    admission, word_checks = enumerate_admission()
    mse_upper, estimator_checks = estimator_error_upper(admission)
    np.save(OUT / "admission_bounds.npy", admission)
    np.save(OUT / "mse_upper_bound.npy", mse_upper)
    write_csv("rank_checks.csv", word_checks)

    arms_archive = {"T": 4, "Q0": 5, "A10": 6, "U": 7, "F": 8}
    archive_summary = []
    for arm in ARMS:
        for sign_index, sign in enumerate(SIGNS):
            mse_samples, hit_samples = [], []
            for scene in range(6):
                with np.load(CONF / f"scene_{scene}.npz", allow_pickle=False) as data:
                    mse_samples.extend(data["mse"][:, arms_archive[arm], sign_index, 1].tolist())
                    hit_samples.extend(
                        (data["first"][:, arms_archive[arm], sign_index, :] <= 3)
                        .mean(axis=-1).tolist()
                    )
            archive_summary.append(
                {"arm": arm, "waveform": sign,
                 "archived_mean_attack_mse": float(np.mean(mse_samples)),
                 "archived_three_packet_detection": float(np.mean(hit_samples)),
                 "attack_mse_trials": len(mse_samples), "paired_trial_unit": "physical trajectory"}
            )

    energy = admission[..., 1] * np.square(MODEL.attack_waveforms).sum(axis=-1).transpose(2, 0, 1)[None, None, ...]
    cell_metrics = list(csv.DictReader((BASE / "tables" / "confirm_metrics.csv").open()))
    summary, receiver_rows, admission_rows, scenario_rows = [], [], [], []
    for arm_index, arm in enumerate(ARMS):
        for sign_index, sign in enumerate(SIGNS):
            actual = next(row for row in archive_summary if row["arm"] == arm and row["waveform"] == sign)
            mse_bound = float(mse_upper[arm_index, sign_index].mean())
            admitted_energy = float(energy[arm_index, sign_index].mean())
            summary.append(
                {"arm": arm, "waveform": sign,
                 "mean_admitted_channel_energy_upper": admitted_energy,
                 "mean_network_mse_upper": mse_bound,
                 "archived_mean_attack_mse": actual["archived_mean_attack_mse"],
                 "archived_three_packet_detection": actual["archived_three_packet_detection"],
                 "attack_mse_trials": actual["attack_mse_trials"]}
            )
            for direction_index, angle in enumerate(ANGLES):
                direction_upper = float(mse_upper[arm_index, sign_index, direction_index].mean())
                for receiver_index, receiver in enumerate(MODEL.receiver_ids):
                    receiver_rows.append(
                        {"arm": arm, "waveform": sign, "angle_deg": angle,
                         "receiver": int(receiver),
                         "mean_mse_upper": float(mse_upper[
                             arm_index, sign_index, direction_index, :, receiver_index
                         ].mean())}
                    )
                for cell in cell_metrics:
                    if (cell["arm"] == arm and cell["waveform"] == sign
                            and cell["cell"].isdigit() and int(cell["cell"]) // 2 == direction_index):
                        observed = float(cell["attack60"])
                        scenario_rows.append(
                            {"arm": arm, "waveform": sign, "cell": cell["cell"],
                             "angle_deg": angle, "onset": (50, 65)[int(cell["cell"]) % 2],
                             "physical_trials": int(cell["physical_trials"]),
                             "theoretical_network_mse_upper": direction_upper,
                             "archived_mean_attack_mse": observed,
                             "observed_below_theoretical_upper": observed <= direction_upper}
                        )
                        assert observed <= direction_upper + 1e-10, (
                            arm, sign, cell["cell"], observed, direction_upper
                        )
            for edge, (receiver, sender) in enumerate(MODEL.links):
                for direction_index, angle in enumerate(ANGLES):
                    for t in range(60):
                        admission_rows.append(
                            {"arm": arm, "waveform": sign, "receiver": int(receiver),
                             "sender": int(sender), "angle_deg": angle, "attack_packet": t + 1,
                             "accept_probability_lower": float(admission[
                                 arm_index, sign_index, edge, direction_index, t, 0
                             ]),
                             "accept_probability_upper": float(admission[
                                 arm_index, sign_index, edge, direction_index, t, 1
                             ])}
                        )

    write_csv("mse_summary.csv", summary)
    write_csv("mse_by_receiver_direction.csv", receiver_rows)
    write_csv("admission_probabilities.csv", admission_rows)
    write_csv("scenario_consistency.csv", scenario_rows)
    write_csv("archived_metrics.csv", archive_summary)
    manifest = {
        "platform_sha256": EXPECTED,
        "confirmation_run_sha256": sha256(CONF / "RUN.json"),
        "thresholds_sha256": sha256(BASE / "THRESHOLDS.json"),
        "waveforms": "frozen model-consistent and alternating-sign arrays",
        "attack_protocol": "stationary eight-packet Markov words; attack independent of the fresh key",
        "noise_protocol": "exact model covariance; overlapping-window and gate/noise dependence retained",
        "two_input_receiver": "Frechet upper bound for the joint accept event",
        "monte_carlo_trials_run_by_this_script": 0,
        "rank_checks": word_checks,
        "estimator_bounds": estimator_checks,
        "limitations": [
            "Only a conservative mean-square upper bound is certified.",
            "No estimation-error lower bound or universal policy ranking is claimed.",
            "Values use double-precision arithmetic and are not interval-arithmetic certificates.",
            "The numerical word average applies to the specified key-independent attack waveforms.",
        ],
        "outputs_sha256": {
            name: sha256(OUT / name)
            for name in ("admission_bounds.npy", "mse_upper_bound.npy", "mse_summary.csv",
                         "mse_by_receiver_direction.csv", "admission_probabilities.csv",
                         "archived_metrics.csv", "scenario_consistency.csv", "rank_checks.csv")
        },
        "script_sha256": sha256(Path(__file__),),
    }
    (OUT / "MSE_VERIFICATION.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    for row in summary:
        if row["waveform"] == "minus":
            print(row["arm"], row["mean_admitted_channel_energy_upper"],
                  row["mean_network_mse_upper"], row["archived_mean_attack_mse"], flush=True)


if __name__ == "__main__":
    main()
