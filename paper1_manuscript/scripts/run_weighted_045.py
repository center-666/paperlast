"""Run the weighted arm at p=0.45 on the existing physical trial identifiers."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import ncx2

import run_unified_benchmark as main

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "weighted_045_main13"
P = 0.45


def evaluate(job):
    population, scene, batch, threshold = job
    source, model, generate, estimator, operators, _, _ = main.setup()
    physical, uniforms = main.base.input_batch(generate, model, population, scene, batch)
    senders = model.links[:, 1]
    offsets = np.array([0.0, (1 - P) / 2, P, (1 - P) / 2])
    transition = np.broadcast_to(
        np.stack([np.roll(offsets, state) for state in range(4)]), (6, 4, 4)
    )
    keys = main.ROT[main.base.scheduling.sample_codes(uniforms[:, :, senders], transition)]
    measurements = physical.y[:, :, senders]
    displacement = np.zeros_like(measurements)
    angle, onset = main.SCENES[scene]
    if population == 2:
        attack = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
        displacement[:, onset:onset + 60] = (
            keys[:, onset:onset + 60] @ attack[..., None]
        )[..., 0]
    scores = main.base.frozen.exp.receiver.matched(measurements + displacement, keys, operators)
    result = {"maxima": scores[:, 5:].max(axis=(1, 2))}
    if population == 0:
        return result
    rejected = scores > threshold
    rejected[:, :5] = False
    errors = main.five_node_error(estimator, model, physical, displacement, rejected)
    if population == 1:
        result["nominal"] = errors[:, 20:].mean(axis=1)
    else:
        result.update(
            hits=rejected[:, onset:onset + 3],
            mse=errors,
            early_scores=scores[:, onset:onset + 3],
        )
        mean = np.einsum(
            "ejrm,bjem->ber", operators[8, False][0][:, -3:],
            displacement[:, onset:onset + 3],
        )
        result["template_power"] = ncx2.sf(threshold, 2, np.square(mean).sum(axis=-1))
    return result


def collect(pool, population, scene, threshold):
    name = ("calibration", "validation", f"scene_{scene}")[population]
    count = 1024 if population == 2 else 8192
    jobs = [(population, scene, batch, threshold) for batch in range(count // main.BATCH)]
    batches = list(pool.map(evaluate, jobs, chunksize=2))
    data = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    for value in data.values():
        assert np.isfinite(value).all()
    np.savez_compressed(OUT / f"{name}.npz", **data)
    print(f"{name} {count}", flush=True)
    return data


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        opposite_probability=P, side_probability=(1-P)/2,
        probability_floor=0.05, probability_upper_bound=0.45,
        physical_namespace=main.base.NAMESPACE,
        calibration=8192, validation=8192, attacks=6144,
        scenes=main.SCENES, attack_amplitude=0.5, duration=60,
        scoring_horizon=[5, 149], window_length=8,
        detection_event="For each attacked link, at least one strict threshold exceedance during the first r attack packets. Average links within each physical trial, then trials and equally sized scenes. Pre-onset alarms do not remove trials or latch the gate.",
        mse="Squared state-vector norm averaged across receivers 0,2,14,15,17. Attack mean is the 60-packet temporal mean per trial; observed maximum is the largest such trial mean. k52 uses onset-50 scenes only.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with ProcessPoolExecutor(max_workers=6) as pool:
        calibration = collect(pool, 0, 0, None)
        threshold = float(main.base.frozen.cutoff(calibration["maxima"])["threshold"])
        protocol["threshold"] = threshold
        collect(pool, 1, 0, threshold)
        for scene in range(6):
            collect(pool, 2, scene, threshold)
    (OUT / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    run()
