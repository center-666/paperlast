"""Check the disabled branch against archived gates, state replay and MSE before evaluation."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment_platform import HERE, PROJECT, original, inputs, setup, replay, json_save, sha
import json


def check(job):
    scene, batch = job
    model, physical, keys, _, raw = inputs("development_attack", scene, batch)
    delta = (keys @ raw[..., None])[..., 0]
    _, _, _, estimator, operators, *_ = setup()
    scores = original.base.frozen.exp.receiver.matched(physical.y[:, :, model.links[:, 1]]+delta, keys, operators)
    original_cut = json.loads((PROJECT/"results/weighted_045_main13/PROTOCOL.json").read_bytes())["threshold"]
    gates = scores > original_cut
    gates[:, :5] = False
    loss, mask, states = replay(model, physical, delta, gates, save_states=True)
    frozen = estimator(model, physical, delta, sender_packets=physical.y, gate_override=gates)
    np.testing.assert_array_equal(frozen.gates, gates)
    np.testing.assert_array_equal(mask, frozen.masks)
    with np.load(HERE/"inputs/development_reference.npz") as data:
        np.testing.assert_array_equal(data["gates"][scene,batch*32:(batch+1)*32],gates)
    start = original.SCENES[scene][1]
    with np.load(HERE/"inputs/development_reference.npz") as archive:
        selected = slice(batch*32, (batch+1)*32)
        np.testing.assert_array_equal(gates[:, start:start+3], archive["hits"][scene,selected])
        mse_error = float(abs(loss.mean(-1)-archive["mse"][scene,selected]).max())
        score_error = float(abs(scores[:, start:start+3]-archive["early_scores"][scene,selected]).max())
    state_error = float(abs(states-frozen.post[:, :, model.receiver_ids]).max())
    assert max(mse_error,state_error,score_error) < 1e-8
    return dict(scene=scene,batch=batch,state_error=state_error,mse_error=mse_error,
                early_score_error=score_error,gate_mismatches=0)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(check,[(s,b) for s in range(6) for b in range(4)]))
    fingerprints=json.loads((PROJECT/"results/main13/FILE_SHA256.json").read_bytes())
    fingerprint_gaps=[name for name,digest in fingerprints.items()
                      if not (PROJECT/name).exists() or sha(PROJECT/name)!=digest]
    result=dict(paths=768, frozen_fingerprints=len(fingerprints), checks=rows,
                max_state_error=max(r["state_error"] for r in rows),
                max_mse_error=max(r["mse_error"] for r in rows),
                max_early_score_error=max(r["early_score_error"] for r in rows),
                gate_mismatches=0,external_reference_fingerprint_gaps=fingerprint_gaps)
    json_save(HERE/"BASELINE_CHECK.json", result)
    print({k:v for k,v in result.items() if k!="checks"})
