"""Paired offline receiver evaluation with reproducible physical trial indices."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from control_model import HERE, PAPER, load, replay, sha
from geometry import rotation
from scanner import kernel, scan
from platform_audit import axial_keys

SCENES = [(a, t) for a in (0,-45,45) for t in (50,65)]
MAIN = ('N','B','I2','C4','T','Q0','A10','U','F','R','D')
CORE = ('B','T','U','F','D')
EXTRAS = ('I4','I3','S6','S8','P_history', *(f'{arm}_{mode}' for arm in CORE for mode in ('energy','both')))
METRICS = ('early3','attack60','recovery','recovery_first20','onset_k52')
BOOTSTRAP = 202612136295


def write_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    tmp.replace(path)


def parameters():
    design = json.loads((HERE/'tables/design_objective_summary.json').read_bytes())['relative_designs']
    return dict(Q0=0., A10=.1, U=1/3, F=.45, R=design['Phi_minus']['p'], D=design['Psi_minus']['p'])


def physical(model, phase, role, scene, trials):
    seed = [20261213,6295,phase,role,scene]
    n = len(trials)
    noise = np.empty((n,model.T,2))
    measurement = np.empty((n,model.T,50,2))
    uniforms = np.empty((n,model.T,50))
    cycle = np.empty(n,dtype=int)
    for index,trial in enumerate(trials):
        trial_seed = [*seed,int(trial)]
        noise[index] = np.random.default_rng(np.random.SeedSequence(trial_seed+[0])).standard_normal((model.T,2))
        measurement[index] = np.random.default_rng(np.random.SeedSequence(trial_seed+[1])).standard_normal((model.T,50,2))
        uniforms[index] = np.random.default_rng(np.random.SeedSequence(trial_seed+[2])).random((model.T,50))
        cycle[index] = np.random.default_rng(np.random.SeedSequence(trial_seed+[3])).integers(4)
    x = np.empty_like(noise)
    x[:,0] = noise[:,0]
    for t in range(1,model.T):
        x[:,t] = x[:,t-1] @ model.A.T + noise[:,t]
    y = np.einsum('jmn,btn->btjm',model.H,x) + np.sqrt(.5)*measurement
    return x,y,uniforms[:,:,model.senders],cycle


def keys(model, name, u, phase, p):
    paths,ticks,edges = u.shape
    if name in p:
        return axial_keys(model,u,p[name])
    if name in ('N','P_history'):
        return np.broadcast_to(np.eye(2),(paths,ticks,edges,2,2))
    if name == 'B':
        codes = 2*((u[:,:1]>=.5) + np.arange(ticks)[None,:,None]) % 4
        return model.rotation_book[codes]
    if name == 'I2':
        return model.rotation_book[2*(u>=.5)]
    if name == 'C4':
        codes = (phase[:,None,None] + np.arange(ticks)[None,:,None]) % 4
        return np.broadcast_to(model.rotation_book[codes],(paths,ticks,edges,2,2))
    if name == 'I4':
        return model.rotation_book[np.floor(4*u).astype(int)]
    count = {'T':3,'I3':3,'S6':6,'S8':8}[name]
    codebook = np.stack([rotation(a) for a in 2*np.pi*np.arange(count)/count])
    if name == 'I3':
        return codebook[np.floor(3*u).astype(int)]
    if name == 'T':
        initial = np.floor(3*u[:,:1]).astype(int)
        steps = 1+(u[:,1:]>=.5)
        return codebook[np.concatenate((initial,(initial+steps.cumsum(1))%3),axis=1)]
    # Sparse bipartite graph connects opposite half-planes at >=90 degrees.
    # Axis angles use their exact symbolic sine sign.
    angle=2*np.pi*np.arange(count)/count
    sine=np.sin(angle)
    sine[np.abs(sine)<1e-14]=0
    diff=angle[None,:]-angle[:,None]
    supports=[np.flatnonzero((sine*sine[i]<=0)&(np.abs(np.sin(diff[i]/2))>=np.sqrt(.5)-1e-14))
              for i in range(count)]
    maximum=max(map(len,supports))
    choices=np.stack([np.pad(row,(0,maximum-len(row)),mode='edge') for row in supports])
    lengths=np.array(list(map(len,supports)))
    codes=np.empty(u.shape,dtype=int)
    codes[:,0]=np.floor(count*u[:,0]).astype(int)
    for t in range(1,ticks):
        prev=codes[:,t-1]
        codes[:,t]=choices[prev,np.floor(lengths[prev]*u[:,t]).astype(int)]
    return codebook[codes]


@lru_cache(None)
def history_detector():
    import importlib.util
    path=PAPER/'reviews/dual_residual_common_g_20261212/detectors.py'
    spec=importlib.util.spec_from_file_location('public_history_benchmark',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PassiveHistory(load())


def evaluate(job):
    phase,role,scene,start,end,arms,p,width,variant,thresholds = job
    m=load()
    trials=np.arange(start,end)
    x,y,u,cyclic=physical(m,phase,role,scene,trials)
    raw=y[:,:,m.senders]
    onset=SCENES[scene][1]
    stop=onset+60
    shape=raw.shape[:-1]
    n=len(trials)
    a=len(arms)
    result={'trial_id':trials}
    if role != 2:
        result['maxima']=np.empty((n,a))
        if role==1:
            result['healthy_mse']=np.empty((n,a))
    else:
        result.update(first=np.empty((n,a,2,6),dtype=np.uint8),early_max=np.empty((n,a,2,6)),
                      mse=np.empty((n,a,2,len(METRICS))),score_phases=np.empty((n,a,2,3)),
                      multialarm=np.empty((n,a,2),dtype=np.uint8),
                      unprotected=np.empty((n,2,len(METRICS))))
    waveform=m.attack_waveforms[scene//2].copy()
    if variant=='early_equal':
        waveform*=np.linalg.norm(m.attack_waveforms[0,:3])/np.linalg.norm(waveform[:3])
    elif variant=='half':
        waveform*=.5
    elif variant=='double':
        waveform*=2
    modes={}
    for index,arm in enumerate(arms):
        scheme,*alt=arm.split('_') if arm!='P_history' else (arm,)
        mode=alt[0] if alt else 'matched'
        if scheme not in modes:
            modes[scheme]=keys(m,scheme,u,cyclic,p)
        rotations=modes[scheme]
        for sign in range(2 if role==2 else 1):
            delta=np.zeros_like(raw)
            if role==2:
                values=waveform if sign==0 else waveform*np.where(np.arange(60)%2,-1,1)[:,None,None]
                delta[:,onset:stop]=(rotations[:,onset:stop]@values[...,None])[...,0]
            packets=raw+delta
            if scheme=='P_history':
                score=history_detector().scores(packets,y[:,:,m.links[:,0]])
            else:
                score=scan(packets,rotations,width,mode)
            if role!=2:
                result['maxima'][:,index]=score[:,5:].max((1,2))
            if role==0:
                continue
            alarm=score > thresholds[arm]
            errors=replay(m,x,y,delta,alarm)
            if role==1:
                result['healthy_mse'][:,index]=errors[:,20:].mean(1)
                continue
            alarm_attack=alarm[:,onset:stop]
            first=np.where(alarm_attack.any(1),1+alarm_attack.argmax(1),61)
            result['first'][:,index,sign]=first
            result['early_max'][:,index,sign]=score[:,onset:onset+3].max(1)
            result['mse'][:,index,sign]=error_metrics(errors,onset,stop)
            result['score_phases'][:,index,sign]=np.stack((score[:,onset].mean(-1),
                score[:,onset+7:stop].mean((1,2)),score[:,stop].mean(-1)),axis=-1)
            result['multialarm'][:,index,sign]=alarm_attack[:,:3].sum(-1).max(-1)
            if index==0:
                # Unencoded ungated receiver is the nominal damage reference.
                unencoded=np.zeros_like(raw)
                unencoded[:,onset:stop]=values
                error=replay(m,x,y,unencoded,np.zeros(shape,dtype=bool))
                result['unprotected'][:,sign]=error_metrics(error,onset,stop)
    for name,value in result.items():
        assert len(value)==n and np.isfinite(value).all(),name
    return result


def error_metrics(values,onset,stop):
    return np.stack((values[:,onset:onset+3].mean(1),values[:,onset:stop].mean(1),
                     values[:,stop:].mean(1),values[:,stop:stop+20].mean(1),values[:,52]),axis=-1)


def order_statistic(maxima,alpha=.05):
    rank=int(np.ceil((len(maxima)+1)*(1-alpha)))
    return np.sort(maxima,axis=0)[rank-1],rank


def immutable(path,data):
    if path.exists():
        assert json.loads(path.read_bytes())==data,f'Protocol changed: {path.name}'
    else:
        write_json(path,data)


def fetch(path, tag):
    try:
        info=json.loads(path.with_suffix('.json').read_bytes())
        if info['identity']!=tag or info['sha256']!=sha(path):
            return None
        with np.load(path,allow_pickle=False) as data:
            return {name:data[name] for name in data.files}
    except (FileNotFoundError,ValueError,KeyError):
        return None


def store_batch(path,result,tag,seconds):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez(f,**result)
    temp.replace(path)
    write_json(path.with_suffix('.json'),dict(identity=tag,sha256=sha(path),seconds=seconds))


def collect(pool,cache,configuration,role,scene,n,thresholds,batch,output):
    phase,arms,p,width,variant,identity=configuration
    tag=hashlib.sha256(json.dumps([identity,role,scene,thresholds],sort_keys=True).encode()).hexdigest()
    prefix=('calibration','validation',f'scene_{scene}')[role]
    folder=cache/prefix
    folder.mkdir(parents=True,exist_ok=True)
    jobs={}
    data={}
    started=time.perf_counter()
    for start in range(0,n,batch):
        end=min(start+batch,n)
        path=folder/f'{start:05d}_{end:05d}.npz'
        prior=fetch(path,tag)
        if prior is None:
            job=(phase,role,scene,start,end,arms,p,width,variant,thresholds)
            jobs[pool.submit(evaluate,job)]=(start,time.perf_counter(),path)
        else:
            data[start]=prior
    for index,future in enumerate(as_completed(jobs),1):
        start,clock,path=jobs[future]
        try:
            result=future.result()
        except Exception as exc:
            write_json(folder/'FAILED.json',dict(start=start,error=repr(exc)))
            raise
        data[start]=result
        store_batch(path,result,tag,time.perf_counter()-clock)
        if index%32==0 or index==len(jobs):
            print(f'{cache.name}/{prefix}: {len(data)} batches, {time.perf_counter()-started:.1f}s',flush=True)
    result={key:np.concatenate([data[i][key] for i in sorted(data)]) for key in data[0]}
    np.testing.assert_array_equal(result['trial_id'],np.arange(n))
    output.mkdir(parents=True,exist_ok=True)
    path=output/(prefix+'.npz')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**result)
    tmp.replace(path)
    return result


def specification(stage):
    registry={'development':(1,4096,512,MAIN+EXTRAS), 'confirm':(2,8192,1024,MAIN),
              'smoke':(3,64,32,MAIN+EXTRAS)}
    phase,health,attacked,arms=registry[stage]
    p=parameters()
    fingerprint=dict(stage=stage,phase=phase,arms=list(arms),p=p,width=8,health=health,attacked_per_scene=attacked,
                     sources={path.name:sha(path) for path in sorted((HERE/'src').glob('*.py'))
                              if path.name in ('control_model.py','scanner.py','experiment.py','platform_audit.py','geometry.py')},
                     protocol_sha256=sha(HERE/'PROTOCOL.json'),platform_sha256=sha(PAPER/'reviews/dual_residual_common_g_20261212/inputs/original_platform.npz'),
                     design_sha256=sha(HERE/'tables/design_objective_summary.json'),python_rng='NumPy PCG64 and SeedSequence',numpy=np.__version__)
    return fingerprint


def run(stage,cache,workers,batch):
    fingerprint=specification(stage)
    phase,health,attacked,arms,p=(fingerprint[k] for k in ('phase','health','attacked_per_scene','arms','p'))
    lock=HERE/'CONFIRM_LOCK.json' if stage=='confirm' else cache/stage/'LOCK.json'
    immutable(lock,fingerprint)
    cache=cache/stage
    output=HERE/'compact'/stage if stage!='smoke' else cache/'compact'
    config=phase,arms,p,8,'original',fingerprint
    kernel()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cal=collect(pool,cache,config,0,0,health,None,batch,output)['maxima']
        cuts,rank=order_statistic(cal)
        thresholds=dict(zip(arms,cuts.tolist()))
        receipt=dict(thresholds=thresholds,rank=rank,paths=health,calibration_sha256=sha(output/'calibration.npz'))
        cut_file=HERE/'THRESHOLDS.json' if stage=='confirm' else output/'THRESHOLDS.json'
        # Content of the calibrated threshold vector is immutable across restarts.
        if cut_file.exists():
            old=json.loads(cut_file.read_bytes())
            assert old['thresholds']==thresholds and old['rank']==rank
        else:
            write_json(cut_file,receipt)
        collect(pool,cache,config,1,0,health,thresholds,batch,output)
        for scene in range(6):
            collect(pool,cache,config,2,scene,attacked,thresholds,batch,output)
    write_json(output/'RUN.json',dict(configuration=fingerprint,metrics=list(METRICS),
               npz={path.name:sha(path) for path in sorted(output.glob('*.npz'))}))
