"""Replay four named confirmation diagnostics from the registered trial streams."""
import json

import numpy as np

from control_model import HERE
from experiment import MAIN, evaluate, parameters, write_json


def run():
    folder = HERE / 'compact/confirm'
    cuts = json.loads((HERE / 'THRESHOLDS.json').read_bytes())['thresholds']
    j = MAIN.index('U')
    result = []
    with np.load(folder / 'validation.npz') as archive:
        scores = archive['maxima'][:, j]
        for purpose, trial in [('healthy', 0), ('nearest_threshold', int(np.abs(scores - cuts['U']).argmin()))]:
            single = evaluate((2, 1, 0, trial, trial+1, ('U',), parameters(), 8, 'original', cuts))
            np.testing.assert_allclose(single['maxima'][0, 0], scores[trial], rtol=1e-10)
            np.testing.assert_allclose(single['healthy_mse'][0, 0], archive['healthy_mse'][trial,j], rtol=1e-9)
            result.append(dict(purpose=purpose, trial=trial, score=float(scores[trial]), threshold=cuts['U']))
    candidates = []
    for scene in range(6):
        with np.load(folder / f'scene_{scene}.npz') as archive:
            loss = archive['mse'][:,j,1,1]
            trial = int(loss.argmax())
            candidates.append((float(loss[trial]), scene, trial))
    _, scene, trial = max(candidates)
    with np.load(folder / 'scene_0.npz') as archive:
        multi = int(np.argmax(archive['multialarm'][:,j,1]))
    for purpose, cell, idx in [('maximum_attack_mse',scene,trial),('simultaneous_alarms',0,multi)]:
        single = evaluate((2, 2, cell, idx, idx+1, ('U',), parameters(), 8, 'original', cuts))
        with np.load(folder / f'scene_{cell}.npz') as archive:
            for key in ('early_max','mse','first','multialarm'):
                np.testing.assert_allclose(single[key][0,0],archive[key][idx,j],rtol=1e-9,atol=1e-11)
        result.append(dict(purpose=purpose,scene=cell,trial=idx,
                           attack_mse=float(single['mse'][0,0,1,1]),
                           concurrent=int(single['multialarm'][0,0,1])))
    write_json(HERE / 'tables/trial_checks.json',result)


if __name__ == '__main__':
    run()
