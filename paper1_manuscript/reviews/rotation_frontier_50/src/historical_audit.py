"""Read historical aggregate records and recompute the main13 comparisons."""
import csv
import json
import numpy as np
from control_model import HERE, PAPER
from experiment import write_json
from report import read_npz


def rate(results, filename, field, arm=None):
    rows=[]
    for i in range(6):
        data=read_npz(results/filename.format(i=i))[field]
        if arm is not None:
            data=data[:,arm]
        rows.append(data.any(1).mean())
    return float(np.mean(rows))


def run():
    root=PAPER/'results'
    zhou=PAPER/'review_audit_20261210/zhou_multiplicative_adaptation/scene_summary.csv'
    with zhou.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    row_values=np.array([float(row['zhou_packet_3_rate']) for row in rows])
    samples=np.array([int(row['trials']) for row in rows])
    zhou_rate=float(np.average(row_values,weights=samples))
    assert abs(zhou_rate-row_values.mean())<1e-14 and round(100*zhou_rate,2)==48.67
    all_phases=root/'final_phase_trials_20261208'
    phase=json.loads((all_phases/'PHASE_RECEIPT.json').read_bytes())
    p=rate(all_phases,'periodic_scene_{i}.npz','hits')
    assert round(100*p,2)==78.71
    b=rate(root/'two_state_main13','scene_{i}.npz','hits')
    f=rate(root/'weighted_045_main13','scene_{i}.npz','hits')
    u=rate(root/'unified_half_amplitude_20261208','scene_{i}.npz','hits',6)
    fib=rate(root/'unified_half_amplitude_20261208','scene_{i}.npz','hits',4)
    controls=json.loads((PAPER/'review_audit_20261210/detector_controls.json').read_bytes())
    innovation=controls['Fibonacci with Kalman innovation']['early3']
    weighted=json.loads((root/'weighted_045_main13/PROTOCOL.json').read_bytes())['threshold']
    val=read_npz(root/'weighted_045_main13/validation.npz')['maxima']
    assert round(100*fib,2)==69.81 and round(100*innovation,2)==56.53
    data=dict(Zhou=dict(weighted_cell_mean=zhou_rate,cell_rates=row_values.tolist(),samples=samples.tolist()),
                Fibonacci=dict(common_glrt=fib,innovation=innovation),periodic=dict(rate=p,rule=phase['phase_rule'],threshold=phase['threshold']),
                old_B=b,old_U=u,old_F=f,old_F_far=float((val>weighted).mean()))
    write_json(HERE/'tables/historical_audit.json',data)
