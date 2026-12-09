"""Compare two prespecified weights and a Fibonacci/Kalman receiver on paired trials."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json

from run_unified_benchmark import BATCH, ROT, SCENES, base, setup, five_node_error
from analyze_review_benchmarks import stratified_paired_bootstrap
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[1] / "review_audit_20261210"
ARMS = ("p=0.214", "p=0.400", "Fibonacci with Kalman innovation")


@lru_cache(None)
def observer():
    _, model, *_ = setup()
    h = model.H[model.links[:, 1]]
    gains, precisions = [], []
    for sender, matrix in zip(model.links[:, 1], h):
        p = solve_discrete_are(model.A.T, matrix.T, model.Q, model.R[sender])
        s = matrix @ p @ matrix.T + model.R[sender]
        precisions.append(np.linalg.inv(s))
        gains.append(np.linalg.solve(s, matrix @ p).T)
    return h, np.asarray(gains), np.asarray(precisions)


def innovations(decoded, model):
    h, gain, precision = observer()
    state = np.zeros((BATCH, len(h), 2))
    score = np.zeros(decoded.shape[:-1])
    for k in range(1, decoded.shape[1]):
        prior = state @ model.A.T
        innovation = decoded[:, k] - np.einsum("eij,bej->bei", h, prior)
        score[:, k] = np.einsum("bei,eij,bej->be", innovation, precision, innovation)
        state = prior + np.einsum("eij,bej->bei", gain, innovation)
    return score


def batch_result(job):
    pop, scene, batch, thresholds = job
    source, model, generate, estimator, ops, scheduler, _ = setup()
    phys, u = base.input_batch(generate, model, pop, scene, batch)
    senders = model.links[:, 1]
    raw = phys.y[:, :, senders]
    angle, onset = SCENES[scene]
    if pop == 2:
        waveform = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
    rows = []
    for arm in range(3):
        if arm == 2:
            keys = scheduler(BATCH, 0, scene, pop, batch, senders, 6)[0]
        else:
            p = (0.214, 0.4)[arm]
            row = [0.0, (1 - p) / 2, p, (1 - p) / 2]
            policy = np.broadcast_to([np.roll(row, a) for a in range(4)], (6, 4, 4))
            keys = ROT[base.scheduling.sample_codes(u[:, :, senders], policy)]
        delta = np.zeros_like(raw)
        if pop == 2:
            delta[:, onset : onset + 60] = (
                keys[:, onset : onset + 60] @ waveform[..., None]
            )[..., 0]
        scores = (
            innovations(raw + delta, model)
            if arm == 2
            else base.frozen.exp.receiver.matched(raw + delta, keys, ops)
        )
        if pop != 2:
            rows.append(scores[:, 5:].max(axis=(1, 2))[:, None])
        else:
            gates = scores > thresholds[arm]
            gates[:, :5] = False
            trace = five_node_error(estimator, model, phys, delta, gates)
            early = np.maximum.accumulate(gates[:, onset : onset + 3], axis=1).mean(
                axis=2
            )
            rows.append(
                np.column_stack(
                    (
                        early,
                        trace[:, onset + 2],
                        trace[:, onset : onset + 60].mean(axis=1),
                        trace[:, onset + 60 :].mean(axis=1),
                    )
                )
            )
    return np.stack(rows, axis=1)


def main():
    with ProcessPoolExecutor(max_workers=6) as pool:
        populations = []
        thresholds = None
        for pop in range(3):
            scenes = range(6) if pop == 2 else [0]
            count = 1024 if pop == 2 else 8192
            jobs = [
                (pop, scene, b, thresholds)
                for scene in scenes
                for b in range(count // BATCH)
            ]
            data = np.concatenate(list(pool.map(batch_result, jobs, chunksize=2)))
            populations.append(data)
            if pop == 0:
                thresholds = [
                    base.frozen.cutoff(data[:, a, 0])["threshold"] for a in range(3)
                ]
    cal, health, attacked = populations
    base.frozen.atomic_npz(
        OUT / "detector_control_trials.npz",
        dict(cal=cal, health=health, attacked=attacked),
    )
    report = {}
    for arm, name in enumerate(ARMS):
        x = attacked[:, arm].reshape(6, 1024, 6)
        alarms = int(np.count_nonzero(health[:, arm, 0] > thresholds[arm]))
        ci = binomtest(alarms, 8192).proportion_ci()
        report[name] = dict(
            threshold=thresholds[arm],
            far=alarms / 8192,
            far_ci95=list(ci),
            early3=x[:, :, 2].mean(),
            early3_ci95=list(
                stratified_paired_bootstrap(list(x[:, :, 2]), replicates=2000, seed=915)
            ),
            three_packet_by_direction=x[:, :, 2]
            .reshape(3, 2, 1024)
            .mean(axis=(1, 2))
            .tolist(),
            k52=x[::2, :, 3].mean(),
            attack_mean=x[:, :, 4].mean(),
            max_observed=x[:, :, 4].max(),
            recovery=x[:, :, 5].mean(),
        )
    base.frozen.atomic_json(OUT / "detector_controls.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
