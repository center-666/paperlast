"""Predefined amplitude, window and position-only model controls."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from control_model import HERE, geometry, load, operators
from scanner import scan, window_score
from experiment import CORE, collect, immutable, order_statistic, parameters, write_json


def cv_job(job):
    from experiment import keys
    role,scene,start,end,params,cuts=job
    m=load()
    count=end-start
    width=8
    ticks=64
    onset=16
    length=12
    A=np.eye(4)
    A[:2,2:]=np.eye(2)
    H=np.eye(4)[:2]
    Q=.02*np.eye(4)
    R=.05*np.eye(2)
    white,_,_,ha=geometry(A,H,Q,R,width)
    blocks=white.reshape(len(white),width,2).transpose(1,0,2)[None]
    raw=np.empty((count,ticks,1,2))
    u=np.empty((count,ticks,1))
    for index,trial in enumerate(range(start,end)):
        seed=[20261213,6295,7,role,scene,trial]
        rng=np.random.default_rng(np.random.SeedSequence(seed+[0]))
        x=rng.normal(size=4)
        for t in range(ticks):
            raw[index,t,0]=H@x + np.sqrt(.05)*rng.normal(size=2)
            x=A@x+np.sqrt(.02)*rng.normal(size=4)
        u[index]=np.random.default_rng(np.random.SeedSequence(seed+[1])).random((ticks,1))
    if role==2:
        initial=np.array([[1,0,0,0],[1,0,0,.4],[0,0,.2,.2]])[scene]
        waveform=np.stack([H@np.linalg.matrix_power(A,t)@initial for t in range(length)])
        waveform*=1/np.sqrt(np.square(waveform).sum(-1).mean())
        result=np.empty((count,len(CORE),2,2))
    else:
        result=np.empty((count,len(CORE)))
    for i,arm in enumerate(CORE):
        rotations=keys(m,arm,u,np.zeros(count,dtype=int),params)
        for sign in range(2 if role==2 else 1):
            packets=raw.copy()
            if role==2:
                shift=waveform*((-1)**(sign*np.arange(length)))[:,None]
                packets[:,onset:onset+length]+=(rotations[:,onset:onset+length]@shift[:,None,:,None])[...,0]
            if role==2:
                times=range(onset,onset+length)
            else:
                times=range(width-1,ticks)
            score=np.stack([window_score(packets[:,t-width+1:t+1],rotations[:,t-width+1:t+1],blocks,ha[None])[:,0]
                            for t in times],axis=1)
            if role==2:
                result[:,i,sign,0]=score[:,:3].max(1)>cuts[i]
                result[:,i,sign,1]=score.max(1)>cuts[i]
            else:
                result[:,i]=score.max(1)
    return result


def run(cache, workers, batch):
    p=parameters()
    root=HERE/'compact/sensitivity'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for width,variant in ((8,'original'),(8,'early_equal'),(8,'half'),(8,'double'),
                              (3,'original'),(4,'original'),(6,'original'),(12,'original')):
            name=f'L{width}_{variant}'
            target=root/name
            output_cache=cache/'sensitivity'/name
            identity=dict(phase=4,width=width,variant=variant,arms=list(CORE),p=p,health=4096,attack=256)
            immutable(output_cache/'LOCK.json',identity)
            config=(4,CORE,p,width,variant,identity)
            health_target=root/f'L{width}_original'
            if variant=='original':
                cal=collect(pool,output_cache,config,0,0,4096,None,batch,target)['maxima']
                values,rank=order_statistic(cal)
                cuts=dict(zip(CORE,values.tolist()))
                write_json(target/'THRESHOLDS.json',dict(thresholds=cuts,rank=rank,paths=4096))
                collect(pool,output_cache,config,1,0,4096,cuts,batch,target)
            else:
                cuts=json.loads((health_target/'THRESHOLDS.json').read_bytes())['thresholds']
            for scene in range(6):
                collect(pool,output_cache,config,2,scene,256,cuts,batch,target)
        target=root/'CV'
        target.mkdir(parents=True,exist_ok=True)
        reports=target/'position_only.npz'
        if not reports.exists():
            def collect_cv(role,scene,count,cuts):
                return np.concatenate(list(pool.map(cv_job,[(role,scene,start,min(start+batch,count),p,cuts)
                                                             for start in range(0,count,batch)])))
            cal=collect_cv(0,0,4096,None)
            cuts,rank=order_statistic(cal)
            val=collect_cv(1,0,4096,cuts)
            attacks=np.stack([collect_cv(2,scene,256,cuts) for scene in range(3)])
            temporary=reports.with_suffix('.tmp')
            with temporary.open('wb') as f:
                np.savez_compressed(f,calibration=cal,validation=val,threshold=cuts,attacked=attacks,rank=rank)
            temporary.replace(reports)
            print('CV: 4096 calibration, 4096 validation and 256 per each of three positions/velocities',flush=True)
    manifest={}
    import hashlib
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            manifest[folder.name]={str(file.relative_to(folder)):hashlib.sha256(file.read_bytes()).hexdigest()
                                   for file in sorted(folder.rglob('*')) if file.is_file()}
    write_json(root/'RUN.json',dict(stage='predeclared sensitivity',groups=manifest))
