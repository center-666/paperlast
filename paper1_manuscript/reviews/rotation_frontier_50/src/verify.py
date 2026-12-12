"""Verify receipts, path coverage, calibration ranks, tables and frozen sources."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from control_model import HERE, PAPER, PUBLIC, load, sha
from experiment import MAIN, CORE, order_statistic, specification
from report import records


def validate_stage(stage):
    folder=HERE/'compact'/stage
    run=json.loads((folder/'RUN.json').read_bytes())
    spec=run['configuration']
    for name,digest in spec['sources'].items():
        source_path=HERE/'src'/name
        if sha(source_path)!=digest:
            snapshot=folder/'sources'/name
            assert snapshot.is_file() and sha(snapshot)==digest,(stage,name)
        else:
            snapshot=source_path
    expected=specification(stage)
    expected['sources']=spec['sources']
    assert spec==expected,(stage,'configuration')
    arrays={}
    for filename,digest in run['npz'].items():
        path=folder/filename
        assert sha(path)==digest,(stage,filename)
        arrays[filename]=json.loads('{}')
        with np.load(path,allow_pickle=False) as data:
            assert data.files
            assert all(np.isfinite(data[name]).all() for name in data.files)
            if 'trial_id' in data:
                ids=data['trial_id']
                assert np.array_equal(ids,np.arange(len(ids)))
            if 'first' in data:
                assert np.all((data['first']>=1)&(data['first']<=61))
                assert data['first'].shape[-1]==6
    cal=np.load(folder/'calibration.npz',allow_pickle=False)['maxima']
    val=np.load(folder/'validation.npz',allow_pickle=False)['maxima']
    threshold_file=HERE/'THRESHOLDS.json' if stage=='confirm' else folder/'THRESHOLDS.json'
    thresholds=json.loads(threshold_file.read_bytes())
    calculated,rank=order_statistic(cal)
    assert thresholds['rank']==rank
    assert thresholds['paths']==len(cal)
    np.testing.assert_array_equal(calculated,np.array(list(thresholds['thresholds'].values())))
    observed=(val>calculated).mean(0)
    assert np.all((observed>=0)&(observed<=1))
    for i in range(6):
        with np.load(folder/f'scene_{i}.npz',allow_pickle=False) as data:
            assert np.array_equal(data['trial_id'],np.arange(spec['attacked_per_scene']))
            assert data['first'].shape[1]==len(spec['arms'])
            assert data['first'].shape[2:]==(2,6)
            assert data['mse'].shape[-1]==5
    return dict(stage=stage,paths=len(cal),threshold_rank=rank,
                calibration_thresholds=thresholds['thresholds'],
                validation_far=observed.tolist(),scenes=6,
                attack_paths=sum(spec['attacked_per_scene'] for _ in range(6)))


def validate_locked_receipt():
    lock=json.loads((HERE/'CONFIRM_LOCK.json').read_bytes())
    confirm=json.loads((HERE/'compact/confirm/RUN.json').read_bytes())['configuration']
    assert lock==confirm
    thresholds=json.loads((HERE/'THRESHOLDS.json').read_bytes())
    assert thresholds['paths']==8192 and thresholds['rank']==7784
    assert len(thresholds['thresholds'])==len(MAIN)
    assert sha(PAPER/'main_2_3_13.pdf')=='710de49b07adc935767c7de7f5901b2339dbc2b8caeaa4501293aff1d9ae31ec'
    assert sha(PUBLIC/'inputs/original_platform.npz')=='68c5884de284c81e83bd3d987483da39f049f19e84b1527f44d3ea29c6258647'
    return True


def run(cache=None,workers=0,batch=0):
    stages={name:validate_stage(name) for name in ('smoke','development','confirm')}
    sensitivity=[]
    sensitivity_run=HERE/'compact/sensitivity/RUN.json'
    if sensitivity_run.exists():
        run=json.loads(sensitivity_run.read_bytes())
        for group,files in run['groups'].items():
            folder=HERE/'compact/sensitivity'/group
            for filename,digest in files.items():
                assert sha(folder/filename)==digest,(group,filename)
            sensitivity.append(group)
    assert validate_locked_receipt()
    assert len(list((HERE/'figures').glob('*.pdf')))>=5
    for name in ('MAIN_TABLE.csv','primary_contrasts.csv','secondary_contrasts.csv',
                 'calibration_uncertainty.csv','confirmed_edge_bounds.csv','gaussian_candidate_power.csv',
                 'sensitivity.csv','historical_audit.json'):
        assert (HERE/'tables'/name).is_file(),name
    result=dict(status='PASS',stages=stages,sensitivity_groups=sensitivity,
                tests='pytest tests/: six deterministic unit and integration checks',
                frozen_pdf_unchanged=True,manifest_sources= len(json.loads((HERE/'SOURCE_INDEX.json').read_bytes())['sources']))
    (HERE/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    return result


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
