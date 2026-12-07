"""Enumerate W5 endpoint margins and partition losses on the archived physical paths."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from replay_first_three import replay_first_three


BASE = "e4773da402d6730d6a8da2385cc03de7125c780c"
RESEARCH = "paper1_joint_watermark_fusion_20261126/watermark_research/"
CLOSURE = "prealarm_estimation_20261204/final_closure_20261205/"
SOURCES = {
    "FROZEN_GEOMETRY.npz": ("first3_receiver_theory_20261129/", "b18ad31d3b4acb14a41d745987fff8d7da4a654cdfabf69762a13d5c93d7b0cf"),
    "dropout_paths.csv": (CLOSURE, "66e45535dd0e6b0dde3d2c07c73556520063363e617f3963ecc649fb661aa0ca"),
    "geometry.csv": (CLOSURE, "7f79b71e409702f08f921a1d080d4e9ade0760caad4fdf1e4ebee653d09d7bac"),
    "FINAL_CLOSURE_RECEIPT.json": (CLOSURE, "339faa8a6b2720e13e4833fef2678d77dcd3a8e967048f8775c2f0eac0312ce4"),
    "ANGLE_POLICIES.json": ("receiver_aware_schedule_20261202/", "0dd0324baccdfdee6648ea59876005dad18c249eb4c0bb9eab6f96a05b08b620"),
}
BOOK = np.array([np.eye(2), [[0, -1], [1, 0]], -np.eye(2), [[0, 1], [-1, 0]]])
OFFSETS = (2, 1, 3)
ACTIONS = ("-I", "+J", "-J")
STATES = ("I", "J", "-I", "-J")
RATES = (0., .05, .10)


def read_inputs(repo, folder):
    data = {}
    for name, (parent, expected) in SOURCES.items():
        if folder:
            raw = (folder / name).read_bytes()
        else:
            raw = subprocess.check_output(["git", "-C", str(repo), "show", BASE + ":" + RESEARCH + parent + name])
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen input hash mismatch for {name}")
        data[name] = raw
    return data


def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def write_csv(file, records):
    with file.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def entropy(probabilities):
    x = probabilities[probabilities > 0]
    return float(-(x * np.log2(x)).sum())


def endpoint_tables(geometry, p, references):
    q = (1 - p) / 2
    pi = np.array([p, q, q])
    reverse = p / (1 - p)
    laws = {"W5": np.tile(pi, (3, 1)),
            "second_order": np.array([[0, .5, .5], [reverse, 1 - reverse, 0], [reverse, 0, 1 - reverse]])}
    words, summary, entropy_rates = [], [], {}
    for schedule, transition in laws.items():
        assert np.all(transition >= 0)
        np.testing.assert_allclose(transition.sum(1), 1.)
        np.testing.assert_allclose(pi @ transition, pi)
        entropy_rates[schedule] = sum(w * entropy(row) for w, row in zip(pi, transition))
        for model in ("unstable", "stable"):
            for edge, (receiver, sender) in enumerate(geometry[model + "_links"]):
                D = geometry[f"{model}_e{edge}_D"]
                for h in (1, 2):
                    power = np.linalg.matrix_power(D, h)
                    group = dict(model=model, edge=edge, sender0=int(sender), receiver0=int(receiver),
                                 schedule=schedule, h=h)
                    subset = []
                    for first in range(4):
                        for actions in itertools.product(range(3), repeat=h):
                            prob = pi[actions[0]] / 4
                            if h == 2:
                                prob *= transition[actions]
                            if prob == 0:
                                continue
                            state = [first]
                            for action in actions:
                                state.append((state[-1] + OFFSETS[action]) % 4)
                            N = BOOK[state[-1]] @ power - power @ BOOK[first]
                            sigma = float(np.linalg.svd(N, compute_uv=False)[-1])
                            info = float(np.linalg.eigvalsh(N.T @ N)[0])
                            np.testing.assert_allclose(info, sigma ** 2, atol=1e-13)
                            subset.append(dict(**group, states=" ".join(STATES[i] for i in state),
                                               actions=" ".join(ACTIONS[i] for i in actions), probability=float(prob),
                                               same_endpoints=int(first == state[-1]), sigma_min=sigma, lambda_min_raw=info))
                    words.extend(subset)
                    np.testing.assert_allclose(sum(r["probability"] for r in subset), 1.)
                    repeat = sum(r["probability"] * r["same_endpoints"] for r in subset)
                    np.testing.assert_allclose(repeat, p*p + 2*q*q if h == 2 and schedule == "W5" else 0.)
                    worst = min(subset, key=lambda r: r["sigma_min"])
                    if model == "unstable" and h == 1:
                        np.testing.assert_allclose(worst["sigma_min"], references[edge], atol=1e-12, rtol=0.)
                    summary.append(dict(**group, words=len(subset), repeat_probability=repeat,
                                        zero_margin_probability=sum(r["probability"] for r in subset if r["sigma_min"] < 1e-12),
                                        min_sigma=worst["sigma_min"], min_lambda_raw=worst["lambda_min_raw"],
                                        worst_word=worst["states"]))
    return words, summary, dict(action_order=ACTIONS, stationary=pi.tolist(),
                                transitions={k: v.tolist() for k, v in laws.items()},
                                entropy_bits_per_action=entropy_rates)


def packet_paths(geometry, raw, receipt, policy):
    archived = {(float(r["rate"]), int(r["scene"]), int(r["path"])): r for r in rows(raw)}
    assert len(archived) == 6144
    root = receipt["path_roots"]["confirmation"]
    loss_root = receipt["path_roots"]["packet_loss"]
    output = []
    for scene in range(6):
        onset = (50, 65)[scene % 2]
        angle = (0, -45, 45)[scene // 2]
        for batch in range(16):
            alarm = replay_first_three(geometry, scene, batch, onset, root, policy, receipt["frozen_rule"]["alarm"])
            zero_hit = alarm.any(axis=1)
            rng = np.random.default_rng(np.random.SeedSequence([*loss_root, scene, batch]))
            u = rng.random((32, onset + 12, 6))
            for rate in RATES:
                drop = u < rate
                valid = np.stack([~drop[:, t-7:t+1].any(axis=1) for t in range(onset, onset+3)], axis=1)
                opportunity = valid.any(axis=1)
                hit = (valid & alarm).any(axis=1)
                assert not (hit & ~opportunity).any()
                totals = drop.sum(axis=(1, 2))
                valid_count = valid.sum(axis=(1, 2))
                for i in range(32):
                    path = batch * 32 + i
                    n_hit = int(hit[i].sum())
                    n_zero = int(zero_hit[i].sum())
                    if rate:
                        ref = archived[rate, scene, path]
                        assert (int(ref["onset"]), float(ref["angle"]), int(ref["drop_count"]), int(ref["sync_errors"])) == (onset, angle, totals[i], 0)
                        np.testing.assert_allclose(float(ref["drop_rate"]), totals[i] / ((onset+12)*6), atol=1e-15)
                        np.testing.assert_allclose([float(ref["first3_edge"]), float(ref["zero_first3_edge"])],
                                                   [n_hit/6, n_zero/6], rtol=0., atol=1e-15)
                    blind = int((~opportunity[i]).sum())
                    missed = int((opportunity[i] & ~hit[i]).sum())
                    lost_blind = int((zero_hit[i] & ~opportunity[i]).sum())
                    lost_partial = int((zero_hit[i] & opportunity[i] & ~hit[i]).sum())
                    assert blind + missed + n_hit == 6 and lost_blind + lost_partial == n_zero - n_hit
                    # Bits in edge index order 0..5. Timesteps are physical onset + 0,1,2.
                    def bits(matrix):
                        return "/".join("".join(str(int(v)) for v in row) for row in matrix[i])
                    output.append(dict(rate=rate, scene=scene, angle=angle, onset=onset, path=path,
                                       drop_count=int(totals[i]), complete_windows=int(valid_count[i]),
                                       edges_no_opportunity=blind, edges_scored_miss=missed, edges_hit=n_hit,
                                       baseline_hits=n_zero, lost_no_opportunity=lost_blind, lost_despite_opportunity=lost_partial,
                                       path_no_opportunity=int(blind == 6), path_scored_miss=int(blind < 6 and n_hit == 0),
                                       path_hit=int(n_hit > 0), opportunity_bits=bits(valid), baseline_alarm_bits=bits(alarm)))
    return output


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    c = p + z*z/(2*n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    scale = 1 + z*z/n
    return max(0., (c-radius)/scale), min(1., (c+radius)/scale)


def dropout_summary(paths):
    metrics = {"complete_windows": 18, "edges_no_opportunity": 6, "edges_scored_miss": 6, "edges_hit": 6,
               "baseline_hits": 6, "lost_no_opportunity": 6, "lost_despite_opportunity": 6,
               "path_no_opportunity": 1, "path_scored_miss": 1, "path_hit": 1}
    summary = []
    for rate in RATES:
        pool = [r for r in paths if r["rate"] == rate]
        groups = [("all", pool)]
        for field in ("scene", "onset"):
            groups.extend((f"{field}={x}", [r for r in pool if r[field] == x]) for x in sorted({r[field] for r in pool}))
        for label, group in groups:
            scenes = np.array([r["scene"] for r in group])
            n = len(group)
            for name, per_path in metrics.items():
                count = sum(r[name] for r in group)
                estimate = count / (n*per_path)
                if per_path == 1:
                    low, high = wilson(count, n)
                    method = "Wilson (path)"
                else:
                    values = np.array([r[name]/per_path for r in group])
                    variance = sum(len(part) * part.var(ddof=1) for s in set(scenes) for part in [values[scenes == s]]) / n**2
                    radius = 1.959963984540054 * np.sqrt(variance)
                    low, high = max(0., estimate-radius), min(1., estimate+radius)
                    method = "stratified path-cluster normal"
                summary.append(dict(rate=rate, group=label, metric=name, paths=n, numerator=count,
                                    denominator=n*per_path, proportion=estimate, low95=low, high95=high, ci_method=method))
    return summary


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here, help="Git checkout containing the pinned commit")
    parser.add_argument("--inputs", type=Path, help="Offline directory containing the five pinned input blobs")
    parser.add_argument("--output", type=Path, default=here)
    args = parser.parse_args()
    data = read_inputs(args.repo, args.inputs)
    receipt = json.loads(data["FINAL_CLOSURE_RECEIPT.json"])
    policies = json.loads(data["ANGLE_POLICIES.json"])
    policy = policies["arms"]["schedule_phi90"]
    p = receipt["frozen_rule"]["opposite_probability"]
    assert p == policy["opposite_probability"]
    references = {int(r["edge"]): float(r["worst_sigma"]) for r in rows(data["geometry.csv"])
                  if r["model"] == "actual" and r["codebook"] == "axial"}
    with np.load(io.BytesIO(data["FROZEN_GEOMETRY.npz"]), allow_pickle=False) as geometry:
        words, endpoints, schedules = endpoint_tables(geometry, p, references)
        paths = packet_paths(geometry, data["dropout_paths.csv"], receipt, np.asarray(policy["transition_matrix"]))
    summary = dropout_summary(paths)
    args.output.mkdir(parents=True, exist_ok=True)
    files = {"endpoint_words.csv": words, "endpoint_summary.csv": endpoints,
             "dropout_opportunity_paths.csv": paths, "dropout_opportunity_summary.csv": summary}
    for name, records in files.items():
        write_csv(args.output / name, records)
    results = dict(source_commit=BASE, inputs={RESEARCH + parent + name: digest for name, (parent, digest) in SOURCES.items()},
                   schedules=schedules, W5_entropy_floor_bits=float(np.log2(3)-policies["entropy_loss_bits_per_step"]),
                   matched_dropout_csv_rows=6144, distinct_physical_paths=3072, geometry_rows=len(words),
                   all_paths=[row for row in summary if row["group"] == "all"],
                   output_sha256={name: hashlib.sha256((args.output/name).read_bytes()).hexdigest() for name in files})
    (args.output / "results.json").write_bytes((json.dumps(results, indent=2, allow_nan=False)+"\n").encode())
    print(f"Verified all 6144 pinned dropout rows; wrote {len(words)} geometry cases and {len(paths)} path-rate rows.")


if __name__ == "__main__":
    main()
