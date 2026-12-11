"""Calibrate path maxima and run four receivers on paired physical trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from experiment_platform import (ARMS, BATCH, HERE, PROJECT, SCENES, original, score_batch,
                                 replay, json_save, sha)


def evaluate(job):
    stage, scene, batch, cuts = job
    x = score_batch(stage, scene, batch)
    scores = x["scores"]
    maxima = scores[:, :, 5:].max(axis=(2,3))
    if cuts is None:
        return dict(maxima=maxima)
    gates = scores > np.asarray(cuts)[None,:,None,None]
    gates[:, :, :5] = False
    attack = stage.endswith("_attack")
    loss, masks, states = [], [], []
    for arm, delta in enumerate(x["deltas"]):
        err, mask, post = replay(x["model"], x["physical"], delta, gates[:,arm],
                                 save_states=attack and arm<2)
        loss.append(err.mean(-1))
        masks.append(mask)
        if post is not None:
            states.append(post)
    result = dict(maxima=maxima, mse=np.stack(loss,axis=1), masks=np.stack(masks,axis=1).astype("uint8"))
    if attack:
        # Store both update outcomes relative to their own one-step prediction.
        state = np.stack(states,axis=1)
        update = state.copy()
        update[:,:,1:] -= state[:,:,:-1] @ x["model"].A.T
        result.update(state_difference=state[:,1]-state[:,0],
                      update_difference=update[:,1]-update[:,0],
                      weighted_space=x["space"], weighted_time=scores[:,0])
    return result


def collect(pool, folder, prefix, role, scene, n, cuts):
    rows = list(pool.map(evaluate, [(prefix+"_"+role,scene,b,cuts) for b in range(n//BATCH)]))
    values = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in values.values())
    path = folder/(f"scene_{scene}.npz" if role=="attack" else role+".npz")
    original.base.frozen.atomic_npz(path,values)
    print(prefix,role,scene,n,flush=True)
    return values


def main(stage):
    protocol=json.loads((HERE/(stage.upper()+"_PROTOCOL.json")).read_bytes())
    for name, expected in protocol.get("frozen_sources",{}).items():
        assert sha(HERE/name)==expected, name
    assert (HERE/"BASELINE_CHECK.json").exists()
    folder=HERE/stage
    folder.mkdir(exist_ok=True)
    json_save(folder/"execution.json",dict(
        protocol_sha256=sha(HERE/(stage.upper()+"_PROTOCOL.json")),
        sources={name:sha(HERE/name) for name in ("run.py","detectors.py","experiment_platform.py")}))
    with ProcessPoolExecutor(max_workers=4) as pool:
        maxima=collect(pool,folder,stage,"calibration",0,protocol["calibration"],None)["maxima"]
        cuts=[original.base.frozen.cutoff(column)["threshold"] for column in maxima.T]
        if stage=="development":
            locked=json.loads((PROJECT/"results/weighted_045_main13/PROTOCOL.json").read_bytes())["threshold"]
            np.testing.assert_allclose(cuts[0],locked,atol=1e-9,rtol=0)
            cuts[0]=locked
        json_save(folder/"thresholds.json", dict(zip(ARMS,cuts)))
        collect(pool,folder,stage,"health",0,protocol["health"],cuts)
        for scene in range(len(SCENES)):
            collect(pool,folder,stage,"attack",scene,protocol["attack_per_scene"],cuts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["development","confirmation"])
    main(parser.parse_args().stage)
