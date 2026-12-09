"""Three overlapping full-window decisions on a single synthetic output model."""

import csv
import itertools
from pathlib import Path

from run_unified_benchmark import ROT, base, setup
from analyze_review_benchmarks import stratified_paired_bootstrap
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1] / "review_audit_20261210"
N = 4096
ANGLES = np.arange(0, 180, 22.5)
# Prefix ends at sample 7. All three decisions use eight complete packets.
ONSET = 8
T = 11


def operators(d):
    # The seven first output differences span the complete parity space.
    parity = np.zeros((14, 16))
    for i in range(7):
        parity[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = -d
        parity[2 * i : 2 * i + 2, 2 * i + 2 : 2 * i + 4] = np.eye(2)
    chol = np.linalg.cholesky(np.eye(14) + 0.5 * parity @ parity.T)
    w = np.linalg.solve(chol, parity)
    powers = np.stack([np.linalg.matrix_power(d, k) for k in range(8)])
    ops = {
        (8, False): (
            np.ascontiguousarray(w.reshape(14, 8, 2).transpose(1, 0, 2)[None]),
            np.ascontiguousarray(powers[None]),
        )
    }
    return ops, w, powers


def records(d, seed):
    rng = np.random.default_rng(seed)
    states = np.zeros((N, T, 2))
    noise = rng.standard_normal(states.shape)
    for k in range(1, T):
        states[:, k] = states[:, k - 1] @ d.T + noise[:, k]
    y = states + np.sqrt(0.5) * rng.standard_normal(states.shape)
    start = rng.integers(4, size=(N, 1))
    draws = rng.random((N, T - 1))
    jumps = np.where(
        draws < 0.5 * (1 - base.P_WEIGHTED),
        1,
        np.where(draws > 0.5 * (1 + base.P_WEIGHTED), 3, 2),
    )
    axial = np.column_stack((start, (start + jumps.cumsum(axis=1)) % 4))
    iid = np.column_stack((start, (4 * draws).astype(int)))
    cycle = (start + np.arange(T)) % 4
    offset = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    return y[:, :, None, :], dict(
        axial=ROT[axial], rotated=(ROT @ offset)[axial], iid=ROT[iid], cycle=ROT[cycle]
    )


def scan(y, keys, ops):
    return base.frozen.exp.receiver.matched(y, keys[:, :, None], ops, first=ONSET)[
        :, ONSET:, 0
    ]


def info(w, powers, name):
    keys = (
        ROT if name != "rotated" else ROT @ (np.array([[1, -1], [1, 1]]) / np.sqrt(2))
    )
    smallest = np.inf
    for length in range(2, 9):
        words = np.array(
            [
                v
                for v in itertools.product(range(4), repeat=length)
                if name == "iid"
                or all(
                    (b != a if name != "cycle" else (b - a) % 4 == 1)
                    for a, b in zip(v, v[1:])
                )
            ]
        )
        maps = (keys[words] @ powers[:length]).reshape(len(words), 2 * length, 2)
        x = w[:, -2 * length :] @ maps
        smallest = min(smallest, np.linalg.svd(x, compute_uv=False)[:, -1].min() ** 2)
    return smallest


def main():
    setup()
    rows, paired = [], []
    for t in (1.0, 3.0, 3 + 2 * np.sqrt(2)):
        d = np.diag([1.0, t])
        ops, w, powers = operators(d)
        train, train_keys = records(d, 56101)
        val, val_keys = records(d, 56102)
        data, keys = records(d, 56103)
        outcomes = {}
        for name, key in keys.items():
            c = scan(train, train_keys[name], ops).max(axis=1)
            tau = np.sort(c)[int(np.ceil(0.95 * (len(c) + 1))) - 1]
            v = scan(val, val_keys[name], ops).max(axis=1) > tau
            minimum = info(w, powers, name)
            ci_far = binomtest(int(v.sum()), N).proportion_ci()
            for angle in ANGLES:
                rad = np.deg2rad(angle)
                signal = powers[:3] @ np.array([np.cos(rad), np.sin(rad)])
                decoded = data.copy()
                decoded[:, ONSET:, 0] += (key[:, ONSET:] @ signal[..., None])[..., 0]
                scores = scan(decoded, key, ops)
                hit = (scores > tau).any(axis=1)
                outcomes[name, angle] = hit.astype(float)
                ci = binomtest(int(hit.sum()), N).proportion_ci()
                rows.append(
                    dict(
                        t=t,
                        method=name,
                        angle=angle,
                        trials=N,
                        threshold=tau,
                        far=v.mean(),
                        far_low=ci_far.low,
                        far_high=ci_far.high,
                        info_min_2_to_8=minimum,
                        early3=hit.mean(),
                        lo95=ci.low,
                        hi95=ci.high,
                    )
                )
        for angle in ANGLES:
            diff = outcomes["rotated", angle] - outcomes["axial", angle]
            lo, hi = stratified_paired_bootstrap([diff], replicates=3000, seed=615)
            paired.append(
                dict(
                    t=t, angle=angle, rotated_minus_axial=diff.mean(), lo95=lo, hi95=hi
                )
            )
    for file, values in (
        ("synthetic_three_decisions.csv", rows),
        ("synthetic_paired.csv", paired),
    ):
        with (ROOT / file).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    main()
