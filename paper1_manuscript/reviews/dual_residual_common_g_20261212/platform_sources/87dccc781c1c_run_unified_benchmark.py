"""Evaluate receiver policies on the original paired half-amplitude benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import ncx2
import run_external_half_amplitude as base

ROOT = base.PROJECT
ARCHIVE = ROOT / "results/external_half_amplitude_20261207"
OUTPUT = ROOT / "results/unified_half_amplitude_20261208"
METHODS = ("Passive", "Haar", "Diagonal", "Periodic", "Fibonacci", "IID", "Uniform", "Weighted")
FUSION = ("Unprotected", *METHODS)
ROT = base.frozen.exp.ROTATION
SIGNS = np.array([np.diag([1-2*(k % 2), 1-2*(k//2)]) for k in range(4)])
SCENES = base.SCENES
BATCH = base.BATCH


@lru_cache(None)
def setup():
    source, model, generate, estimator, ops = base.frozen.exp.old.backend("unstable")
    scheduler, _ = base.original_scheduler((ARCHIVE / "original_baldoni_runner_v10.py").read_bytes())
    policies = []
    for p in (1/3, base.P_WEIGHTED):
        offsets = np.array([0., (1-p)/2, p, (1-p)/2])
        table = np.stack([np.roll(offsets, k) for k in range(4)])
        policies.append(np.broadcast_to(table, (6, 4, 4)))
    return source, model, generate, estimator, ops, scheduler, policies


def key_matrices(uniforms, senders, scheduler, policies, population, scene, batch):
    u = uniforms[:, :, senders]
    codes = np.floor(4*u).astype(np.uint8)
    yield np.broadcast_to(ROT[0], (*u.shape, 2, 2))
    angle = 2*np.pi*u
    c, s = np.cos(angle), np.sin(angle)
    yield np.stack((c, -s, s, c), axis=-1).reshape(*u.shape, 2, 2)
    yield SIGNS[codes]
    periodic = ROT[np.arange(u.shape[1]) % 4]
    yield np.broadcast_to(periodic[None, :, None], (*u.shape, 2, 2))
    yield scheduler(BATCH, 0, scene, population, batch, senders, 6)[0]
    yield ROT[codes]
    for policy in policies:
        yield ROT[base.scheduling.sample_codes(u, policy)]


def five_node_error(estimator, model, physical, displacement, rejected):
    out = estimator(model, physical, displacement, sender_packets=physical.y, gate_override=rejected)
    err = out.post[:, :, model.receiver_ids] - physical.x[:, :, None]
    return np.square(err).sum(axis=-1).mean(axis=-1)


def evaluate(job):
    population, scene, batch, thresholds = job
    source, model, generate, estimator, ops, scheduler, policies = setup()
    paths, uniforms = base.input_batch(generate, model, population, scene, batch)
    senders = model.links[:, 1]
    raw = paths.y[:, :, senders]
    count, ticks, links, _ = raw.shape
    blank = np.zeros_like(raw)
    keep_all = np.zeros(raw.shape[:-1], dtype=bool)
    angle, onset = SCENES[scene]
    stop = onset + 60
    active = population == 2
    if active:
        waveform = .5 * source.rotated_raw_attack(model, angle)[0][50:110]
        displacement = blank.copy()
        displacement[:, onset:stop] = waveform
        clean = five_node_error(estimator, model, paths, blank, keep_all)
        unprotected = five_node_error(estimator, model, paths, displacement, keep_all)
        trace = np.empty((count, len(FUSION), ticks))
        trace[:, 0] = unprotected
        early = np.empty((count, len(METHODS), 3, links), dtype=bool)
        powers = np.empty((count, len(METHODS), links))
        blocks = ops[8, False][0][:, -3:]
    else:
        maxima = np.empty((count, len(METHODS)))
        if population == 1:
            nominal = np.empty((count, len(FUSION)))
            nominal[:, 0] = five_node_error(estimator, model, paths, blank, keep_all)[:, 20:].mean(axis=1)

    keys = key_matrices(uniforms, senders, scheduler, policies, population, scene, batch)
    for arm, matrices in enumerate(keys):
        if batch == 0:
            np.testing.assert_allclose(matrices.swapaxes(-1,-2) @ matrices - np.eye(2), 0, atol=1e-14)
        if active:
            displacement = blank.copy()
            displacement[:, onset:stop] = (matrices[:, onset:stop] @ waveform[..., None])[..., 0]
        else:
            displacement = blank
        score = base.frozen.exp.receiver.matched(raw + displacement, matrices, ops)
        if population == 0:
            maxima[:, arm] = score[:, 5:].max(axis=(1, 2))
            continue
        rejected = score > thresholds[arm]
        err = five_node_error(estimator, model, paths, displacement, rejected)
        if active:
            trace[:, arm+1] = err
            early[:, arm] = rejected[:, onset:onset+3]
            # The preceding five healthy packets fix the initial output. The
            # third-packet true-onset template has rank two for every O(2) key.
            mu = np.einsum('ejrm,bjem->ber', blocks, displacement[:, onset:onset+3])
            powers[:, arm] = ncx2.sf(thresholds[arm], 2, np.square(mu).sum(axis=-1))
        else:
            nominal[:, arm+1] = err[:, 20:].mean(axis=1)
            maxima[:, arm] = score[:, 5:].max(axis=(1, 2))
    if active:
        return {"hits":early, "mse":trace, "nominal_trace":clean, "template_power":powers}
    return {"maxima":maxima} if population == 0 else {"maxima":maxima, "nominal":nominal}


def collect(pool, folder, population, scene, thresholds):
    stage = ("calibration", "validation", f"scene_{scene}")[population]
    path = folder / f"{stage}.npz"
    if path.exists():
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    n = (base.HEALTH_PATHS, base.HEALTH_PATHS, base.SCENE_PATHS)[population]
    jobs = [(population, scene, batch, thresholds) for batch in range(n//BATCH)]
    rows = list(pool.map(evaluate, jobs, chunksize=2))
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    for value in data.values():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite results in {stage}")
    base.frozen.atomic_npz(path, data)
    print(f"{stage}: {n} paired paths", flush=True)
    return data


def main(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    prior = json.loads((ARCHIVE / "SUMMARY.json").read_bytes())
    for filename, digest in prior["outputs"].items():
        assert base.sha256(ARCHIVE / filename) == digest, filename
    protocol = json.loads((ARCHIVE / "PROTOCOL.json").read_bytes())
    for filename, digest in protocol["source_hashes"].items():
        assert base.sha256(filename) == digest, filename
    protocol.update(methods=list(METHODS), fusion_methods=list(FUSION),
                    parent_protocol_sha256=prior["protocol_sha256"], runner_sha256=base.sha256(__file__),
                    keys="Shared uniform quantiles for the Markov, IID, diagonal and Haar laws; fixed periodic phase I at tick zero",
                    nominal_interval=[20,149], recovery_interval="onset+60 through 149, equal path weights",
                    max_mse="maximum of five-receiver 60-tick path averages",
                    template_power="third affected packet, actual threshold, key-averaged true-onset rank-two power")
    lock = folder / "PROTOCOL.json"
    if lock.exists() and json.loads(lock.read_bytes()) != protocol:
        raise ValueError("Use another output directory for a different protocol")
    base.frozen.atomic_json(lock, protocol)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cal = collect(pool, folder, 0, 0, None)["maxima"]
        cuts = [base.frozen.cutoff(col)["threshold"] for col in cal.T]
        base.frozen.atomic_json(folder / "THRESHOLDS.json", dict(zip(METHODS,cuts)))
        valid = collect(pool, folder, 1, 0, cuts)
        for i in range(len(SCENES)):
            collect(pool, folder, 2, i, cuts)
    shared = [METHODS.index(name) for name in ("Fibonacci","Uniform","Weighted")]
    for k, data in (("calibration",cal),("holdout",valid["maxima"])):
        with np.load(ARCHIVE / f"{k}_maxima.npz") as old:
            np.testing.assert_allclose(data[:,shared], old["maxima"], rtol=1e-12, atol=1e-10)
    for scene, (_, onset) in enumerate(SCENES):
        with np.load(folder / f"scene_{scene}.npz") as new, np.load(ARCHIVE / f"scene_{scene}.npz") as old:
            np.testing.assert_allclose(new["mse"][:,np.array(shared)+1,onset:onset+60].mean(axis=-1), old["attack_mse"], atol=1e-11,rtol=1e-11)
            old_hits = old["early_scores"] > np.array(cuts)[None,shared,None,None]
            np.testing.assert_array_equal(new["hits"][:,shared], old_hits)
    evidence = {"protocol":base.sha256(lock), "three_arm_replay":"passed", "npz_sha256":{p.name:base.sha256(p) for p in sorted(folder.glob("*.npz"))}}
    base.frozen.atomic_json(folder / "RECEIPT.json", evidence)
    print("Unified simulation and three-arm cross-check passed.", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    main(args.output,args.workers)
