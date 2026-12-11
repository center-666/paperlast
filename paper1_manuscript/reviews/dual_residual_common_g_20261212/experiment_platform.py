"""Pinned original physical paths, key schedules, hard gates and common-G replay."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from detectors import PassiveHistory, spatial_operator, dual_scores

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
sys.dont_write_bytecode = True
import run_unified_benchmark as original

ARMS = ("weighted_time", "weighted_dual", "passive_history", "two_state_dual")
SCENES = original.SCENES
BATCH = original.BATCH


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_save(path, value):
    original.base.frozen.atomic_json(Path(path), value)


@lru_cache(None)
def setup():
    source, model, generate, estimator, time_ops, *_ = original.setup()
    spatial = [spatial_operator(model.H[i], model.H[j], model.R[i], model.R[j])
               for i, j in model.links]
    return source, model, generate, estimator, time_ops, spatial, PassiveHistory(model)


def inputs(stage, scene, batch):
    source, model, generate, *_ = setup()
    if stage.startswith("development"):
        population = {"development_calibration": 0, "development_health": 1,
                      "development_attack": 2}[stage]
        physical, uniforms = original.base.input_batch(generate, model, population, scene, batch)
    else:
        protocol = json.loads((HERE / "CONFIRMATION_PROTOCOL.json").read_bytes())
        role = {"confirmation_calibration": 0, "confirmation_health": 1,
                "confirmation_attack": 2}[stage]
        root = [*protocol["namespace"], scene, role, batch]
        physical = generate(model, BATCH, np.random.SeedSequence([*root, 0]))
        uniforms = np.random.default_rng(np.random.SeedSequence([*root, 1])).random((BATCH, 150, 50))
    senders = model.links[:, 1]
    policy_row = np.array([0., .275, .45, .275])
    policy = np.broadcast_to(np.array([np.roll(policy_row, k) for k in range(4)]), (6, 4, 4))
    weighted_keys = original.ROT[original.base.scheduling.sample_codes(uniforms[:, :, senders], policy)]
    phase = (uniforms[:, 0, senders] >= .5).astype(int)
    signs = 1-2*((phase[:, None, :] + np.arange(model.T)[None, :, None]) % 2)
    two_keys = signs[..., None, None] * np.eye(2)
    encoded_attack = np.zeros((BATCH, model.T, 6, 2))
    if stage.endswith("_attack"):
        angle, onset = SCENES[scene]
        encoded_attack[:, onset:onset+60] = .5 * source.rotated_raw_attack(model, angle)[0][50:110]
    return model, physical, weighted_keys, two_keys, encoded_attack


def score_batch(stage, scene, batch):
    model, physical, weighted_keys, two_keys, encoded_attack = inputs(stage, scene, batch)
    _, _, _, _, time_ops, spatial, passive = setup()
    remote = physical.y[:, :, model.links[:, 1]]
    local = physical.y[:, :, model.links[:, 0]]
    weighted_delta = (weighted_keys @ encoded_attack[..., None])[..., 0]
    two_delta = (two_keys @ encoded_attack[..., None])[..., 0]
    temporal = original.base.frozen.exp.receiver.matched
    joint, space, time = dual_scores(remote+weighted_delta, local, weighted_keys,
                                    temporal, time_ops, spatial)
    two_joint, two_space, two_time = dual_scores(remote+two_delta, local, two_keys,
                                                temporal, time_ops, spatial)
    passive_score = passive.scores(remote+encoded_attack, local)
    return dict(
        model=model, physical=physical, weighted_keys=weighted_keys, two_keys=two_keys,
        deltas=(weighted_delta, weighted_delta, encoded_attack, two_delta),
        scores=np.stack((time, joint, passive_score, two_joint), axis=1),
        space=space, two_space=two_space, two_time=two_time,
    )


def replay(model, physical, delta, rejected, save_states=False):
    """Same frozen retained-set gain rows, simultaneous monitored edges and own posterior."""
    nodes = model.receiver_ids
    masks = np.sum(rejected*(1 << np.arange(6)), axis=-1).astype(int)
    aggregate = np.einsum("ij,btjm->btim", model.adjacency[nodes], physical.y)
    positions = {int(node): n for n, node in enumerate(nodes)}
    for edge, (i, j) in enumerate(model.links):
        drop = rejected[:, :, edge, None]
        aggregate[:, :, positions[int(i)]] += (~drop)*delta[:, :, edge] - drop*physical.y[:, :, j]
    state = np.zeros((len(delta), len(nodes), 2))
    errors = np.zeros((len(delta), model.T, len(nodes)))
    errors[:, 0] = np.square(physical.x[:, 0, None]).sum(-1)
    states = np.zeros((len(delta), model.T, len(nodes), 2)) if save_states else None
    for tick in range(1, model.T):
        index = masks[:, tick, None]
        state = ((model.F_lookup[index, nodes] @ state[..., None])[..., 0]
                 + (model.K_lookup[index, nodes] @ physical.y[:, tick, nodes, :, None])[..., 0]
                 + (model.G_lookup[index, nodes] @ aggregate[:, tick, ..., None])[..., 0])
        errors[:, tick] = np.square(state-physical.x[:, tick, None]).sum(-1)
        if save_states:
            states[:, tick] = state
    return errors, masks, states
