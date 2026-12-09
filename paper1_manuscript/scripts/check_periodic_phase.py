"""Re-evaluate the periodic arm with an independent uniform phase per trial."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.stats import ncx2
from run_unified_benchmark import OUTPUT, BATCH, ROT, SCENES, base, setup, five_node_error

REVISION = OUTPUT.parent / "final_phase_trials_20261208"
PHASE_STREAM = 6


def phase_batch(job):
    population, scene, batch, cutoff = job
    source, model, generate, estimator, ops, _, _ = setup()
    physical, _ = base.input_batch(generate, model, population, scene, batch)
    raw = physical.y[:, :, model.links[:, 1]]
    rng = np.random.default_rng([*base.NAMESPACE, 0, scene, population, batch, PHASE_STREAM])
    phase = rng.integers(4, size=BATCH)
    keys = ROT[(phase[:, None] + np.arange(model.T)) % 4]
    keys = np.broadcast_to(keys[:, :, None], (*raw.shape, 2))
    delta = np.zeros_like(raw)
    angle, onset = SCENES[scene]
    stop = onset + 60
    if population == 2:
        wave = .5 * source.rotated_raw_attack(model, angle)[0][50:110]
        delta[:, onset:stop] = (keys[:, onset:stop] @ wave[..., None])[..., 0]
    score = base.frozen.exp.receiver.matched(raw + delta, keys, ops)
    result = {"phase": phase}
    if population != 2:
        result["maxima"] = score[:, 5:].max(axis=(1, 2))
    if population > 0:
        closed = score > cutoff
        trace = five_node_error(estimator, model, physical, delta, closed)
        if population == 1:
            result["nominal"] = trace[:, 20:].mean(axis=1)
        else:
            result["mse"] = trace
            result["hits"] = closed[:, onset:onset+3]
            mean = np.einsum("ejrm,bjem->ber", ops[8,False][0][:,-3:], delta[:,onset:onset+3])
            result["template_power"] = ncx2.sf(cutoff, 2, np.square(mean).sum(axis=-1))
    return result


def main(workers):
    REVISION.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((OUTPUT/"RECEIPT.json").read_bytes())
    assert base.sha256(OUTPUT/"PROTOCOL.json") == receipt["protocol"]
    protocol = json.loads((OUTPUT/"PROTOCOL.json").read_bytes())
    assert base.sha256(Path(__file__).with_name("run_unified_benchmark.py")) == protocol["runner_sha256"]
    for name, expected in protocol["source_hashes"].items():
        assert base.sha256(name) == expected, name
    cutoff = None
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pop, scene, stage, n in [(0,0,"calibration",8192),(1,0,"validation",8192),
                                     *((2,i,f"scene_{i}",1024) for i in range(len(SCENES)))]:
            jobs = [(pop, scene, b, cutoff) for b in range(n//BATCH)]
            batches = list(pool.map(phase_batch, jobs, chunksize=2))
            data = {key:np.concatenate([b[key] for b in batches]) for key in batches[0]}
            assert all(np.isfinite(a).all() for a in data.values())
            if pop == 0:
                cutoff = base.frozen.cutoff(data["maxima"])["threshold"]
            path = REVISION/f"periodic_{stage}.npz"
            base.frozen.atomic_npz(path, data)
            files[path.name] = base.sha256(path)
            print(stage, n, flush=True)
    base.frozen.atomic_json(REVISION/"PHASE_RECEIPT.json", {
        "parent_protocol_sha256":receipt["protocol"], "source_sha256":base.sha256(__file__),
        "phase_seed":"[20261207,904631,1,0,scene,population,batch,6]",
        "phase_rule":"one uniform draw in {0,1,2,3} per trial, common to all six senders; phase advances once per tick",
        "calibration_trials":8192, "validation_trials":8192, "attacked_trials":6144,
        "threshold":float(cutoff), "npz_sha256":files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    main(parser.parse_args().workers)
