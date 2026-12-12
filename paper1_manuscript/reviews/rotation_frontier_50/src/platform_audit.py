"""Compare public frozen records with independent whitening and replay."""
import csv
import json
from pathlib import Path
import numpy as np
from control_model import HERE, PAPER, PUBLIC, geometry, legacy_physical, load, rebuild_waveforms, replay
from geometry import disk_mass_exhaustive
from scanner import scan, window_score


def axial_keys(model, uniforms, p):
    codes = np.floor(4*uniforms).astype(np.uint8)
    steps = 1 + (uniforms >= (1-p)/2).astype(np.uint8) + (uniforms >= (1+p)/2).astype(np.uint8)
    codes[:,1:] = (codes[:,:1] + np.cumsum(steps[:,1:], axis=1)) % 4
    return model.rotation_book[codes]


def absmax(x):
    return float(np.abs(x).max())


def audit():
    model = load()
    checks = []
    for (width, startup), (blocks, maps) in model.legacy_operators.items():
        for edge, sender in enumerate(model.senders):
            w = blocks[edge].transpose(1,0,2).reshape(2*width-2,2*width)
            independent, O, cov, powers = geometry(model.A, model.H[sender], model.Q, model.R[sender], width, startup)
            d = model.H[sender] @ model.A @ np.linalg.inv(model.H[sender])
            band = np.zeros((2*width-2,2*width))
            for k in range(width-1):
                band[2*k:2*k+2,2*k:2*k+4] = np.column_stack((-d,np.eye(2)))
            white = np.linalg.solve(np.linalg.cholesky(band@cov@band.T), band)
            checks.append(dict(width=width,startup=startup,edge=edge,condition=float(np.linalg.cond(band@cov@band.T)),
                               annihilation=absmax(w@O),whitening=absmax(w@cov@w.T-np.eye(len(w))),
                               gram_reference=absmax(w.T@w-independent.T@independent),
                               gram_differences=absmax(w.T@w-white.T@white),maps=absmax(maps[edge]-powers)))
    for item in checks:
        for key in ('annihilation','whitening','gram_reference','gram_differences','maps'):
            assert item[key] < 1e-9, item
    assert model.adjacency.sum() == 596
    gain = json.loads((PUBLIC/'inputs/original_gain_rows.json').read_bytes())
    assert len(gain['rows']) == 57
    np.testing.assert_array_equal(np.asarray([r['K'] for r in gain['rows']])[gain['global_mask_to_local_row']],model.K_lookup)
    np.testing.assert_array_equal(np.asarray([r['G'] for r in gain['rows']])[gain['global_mask_to_local_row']],model.G_lookup)
    np.testing.assert_array_equal(model.links,[[0,1],[2,3],[15,16],[17,31],[14,49],[17,34]])
    wave_error=absmax(rebuild_waveforms(model)-model.attack_waveforms)
    assert wave_error<1e-8, wave_error
    archive = PAPER/'results/weighted_045_main13'
    threshold = json.loads((archive/'PROTOCOL.json').read_bytes())['threshold']
    assert threshold == json.loads((PAPER/'results/main13/SUMMARY.json').read_bytes())['threshold']
    error = 0.
    scalar_error = 0.
    all_ticks_mismatches = 0
    with np.load(PUBLIC/'inputs/development_reference.npz',allow_pickle=False) as reference:
        for scene,(_,onset) in enumerate(((a,t) for a in (0,-45,45) for t in (50,65))):
            with np.load(archive/f'scene_{scene}.npz',allow_pickle=False) as original:
                for batch in range(4):
                    x,y,u=legacy_physical(model,scene,batch)
                    keys=axial_keys(model,u,.45)
                    delta=np.zeros_like(y[:,:,model.senders])
                    delta[:,onset:onset+60]=(keys[:,onset:onset+60]@model.attack_waveforms[scene//2,...,None])[...,0]
                    packets=y[:,:,model.senders]+delta
                    scores=scan(packets,keys)
                    gate=scores>threshold
                    e=replay(model,x,y,delta,gate)
                    sl=slice(batch*32,(batch+1)*32)
                    error=max(error,absmax(e-original['mse'][sl]))
                    np.testing.assert_array_equal(gate[:,onset:onset+3],original['hits'][sl])
                    if 'gates' in reference:
                        all_ticks_mismatches+=int(np.count_nonzero(gate!=reference['gates'][scene,sl]))
                    for t in (5,6,7,8,onset,onset+2,onset+7,onset+60,149):
                        w,s=min(t+1,8),int(t<8)
                        lo=t-w+1
                        direct=window_score(packets[:1,lo:t+1],keys[:1,lo:t+1],*model.legacy_operators[w,s],s)
                        scalar_error=max(scalar_error,absmax((direct-scores[:1,t])/(1+np.abs(scores[:1,t]))))
                    if batch==0:
                        np.testing.assert_allclose(e,replay(model,x,y,delta,gate,literal=True),rtol=1e-8,atol=1e-9)
    assert error<1e-9 and scalar_error<1e-9 and all_ticks_mismatches==0,(error,scalar_error,all_ticks_mismatches)
    return dict(physical_paths_replayed=768,maximum_mse_error=error,maximum_normalized_score_error=scalar_error,
                all_ticks_mismatches=all_ticks_mismatches,waveform_rebuild_error=wave_error,
                reference_fields=list(reference.files),threshold=threshold,white_checks=checks)


def thresholds():
    model=load()
    cut=json.loads((PAPER/'results/weighted_045_main13/PROTOCOL.json').read_bytes())['threshold']
    rows=[]
    comparisons=[]
    probabilities=np.array([[0,.275,.45,.275],[.275,0,.275,.45],[.45,.275,0,.275],[.275,.45,.275,0]])
    improved=0
    for edge,(i,j) in enumerate(model.links):
        J=model.legacy_operators[8,0][0][edge,-1]
        eig,vec=np.linalg.eigh(J.T@J)
        root=(vec*np.sqrt(eig))@vec.T
        T=np.sqrt(cut/eig[0])
        for index,angle in enumerate((0,-45,45)):
            cscalar=[]
            cdirection=[]
            for r,a in enumerate(model.attack_waveforms[index,:,edge]):
                amplitude=np.linalg.norm(a)
                c=1. if amplitude<=T else (.725 if amplitude<=np.sqrt(2)*T else .45)
                points=(root@model.rotation_book@a).reshape(4,2)
                exact=max(disk_mass_exhaustive(points,p,np.sqrt(cut)) for p in probabilities)
                assert exact<=c+1e-12
                improved+=int(exact<c-1e-12)
                cscalar.append(c)
                cdirection.append(exact)
                for onset in (50,65):
                    rows.append(dict(receiver=i,sender=j,angle=angle,onset=onset,packet=r+1,tick=onset+r,
                                     lambda_min=eig[0],T=T,sqrt2T=np.sqrt(2)*T,amplitude=amplitude,
                                     radius=T/amplitude,C=c,direction_C=exact,
                                     cumulative_lower=1-np.prod(cscalar),direction_lower=1-np.prod(cdirection)))
            first=next((k+1 for k,c in enumerate(cscalar) if c<1),None)
            first_half=next((k+1 for k,c in enumerate(cscalar) if c<.5),None)
            comparisons.append(dict(receiver=i,sender=j,angle=angle,first_nontrivial=first,first_below_half=first_half,
                                    first3_lower=1-np.prod(cscalar[:3]),direction_first3_lower=1-np.prod(cdirection[:3])))
    for name,data in (('edge_thresholds',rows),('early_bound',comparisons)):
        with (HERE/f'tables/{name}.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    return dict(direction_improvements=improved,combinations=len(comparisons)*60,threshold=cut,
                initial_amplitude=np.linalg.norm(model.attack_waveforms[:,0],axis=-1).tolist(),
                energy_3=np.square(model.attack_waveforms[:,:3]).sum((1,2,3)).tolist(),
                energy_60=np.square(model.attack_waveforms).sum((1,2,3)).tolist())


def run():
    result=dict(frozen_replay=audit(),bound=thresholds())
    (HERE/'tables/platform_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


if __name__=='__main__':
    result=run()
    print({k:v for k,v in result['frozen_replay'].items() if k!='white_checks'})
    print(result['bound'])
