"""Small independent check of 24 archived paths. Full sliding parity residual, QR and innovation update."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.linalg import null_space
import json
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'input'
OUT=ROOT/'tables'
def load(name):
    with np.load(SRC/(name+'.npz'),allow_pickle=False) as a:return {k:a[k] for k in a.files}
plant=load('original_platform')
A,Q,H,R=(plant[k] for k in ('A','Q','H','R'))
edges=plant['links']
sensors=edges[:,1]
nodes=plant['receiver_ids']
adj=plant['adjacency'].copy()
assert not adj.diagonal().any()
def parity(length):
    startup=length<9
    length=min(8,length)
    # Window starting at slot 0 uses its known prior and discards the artificial first reading.
    maps=[];obs=[]
    for j in sensors:
        O=np.stack([H[j]@np.linalg.matrix_power(A,t) for t in range(length)])
        G=np.zeros((length,2,length-1,2))
        for t in range(1,length):G[t,:,:t,:]=O[:t][::-1].transpose(1,0,2)
        G=G.reshape(length*2,-1)
        Sigma=G@np.kron(np.eye(length-1),Q)@G.T+np.kron(np.eye(length),R[j])
        O2=O.reshape(-1,2)
        Z=null_space(O2.T).T
        if startup:
            Sigma+=O2@O2.T
            Sigma[:2]=0
            Sigma[:,:2]=0
        W=np.linalg.solve(np.linalg.cholesky(Z@Sigma@Z.T),Z)
        maps.append(W.reshape(len(W),length,2)[:,int(startup):])
        obs.append(O[int(startup):])
    return np.stack(maps),np.stack(obs)
def scores(Y,keys):
    # Y and keys have axes trial, time, link, component.
    S=np.zeros(Y.shape[:3])
    for k in range(5,150):
        W,O=bank[min(k,8)]
        ids=slice(k+1-O.shape[1],k+1)
        z=np.einsum('erld,bled->ber',W,Y[:,ids])
        V=keys[:,ids].transpose(0,2,1,3,4)@O
        block=np.einsum('erld,beldc->belrc',W,V)
        X=block[:,:,::-1].cumsum(2)
        basis,r=np.linalg.qr(X,mode='reduced')
        assert np.min(np.abs(np.diagonal(r,axis1=-2,axis2=-1)))>1.e-8
        proj=np.einsum('belrc,ber->belc',basis,z)
        S[:,k]=np.square(proj).sum(-1).max(-1)
    return S
def check_modes():
    masks=np.broadcast_to(adj,(64,50,50)).copy()
    for e,(i,j) in enumerate(edges):masks[:,i,j]=((np.arange(64)>>e)&1)==0
    T=np.einsum('mij,jab->miab',masks,H)
    F=(np.eye(2)-plant['K_lookup']@H-plant['G_lookup']@T)@A
    err=abs(F-plant['F_lookup']).max()
    assert err<1e-12
    return float(err),float(np.linalg.svd(F,compute_uv=False)[...,0].max())
def innovations(x,y,Y,reject):
    active=np.arange(len(x))
    hat=np.zeros((len(x),len(nodes),2))
    err=np.zeros(x.shape[:2])
    gains=[plant[n][:,nodes] for n in ['K_lookup','G_lookup']]
    lookup={tuple(e):q for q,e in enumerate(edges)}
    used=[np.flatnonzero(adj[i]) for i in nodes]
    for k in range(1,150):
        mask=reject[:,k]@(1<<np.arange(6))
        pred=hat@A.T
        local=y[:,k,nodes]-np.einsum('nij,bnj->bni',H[nodes],pred)
        summed=np.zeros_like(pred)
        for n,i in enumerate(nodes):
            for j in used[n]:
                edge=lookup.get((i,j))
                sample=y[:,k,j] if edge is None else Y[:,k,edge]
                residual=sample-pred[:,n]@H[j].T
                if edge is not None:residual[reject[:,k,edge]]=0
                summed[:,n]+=residual
        hat=pred+np.einsum('bnij,bnj->bni',gains[0][mask],local)+np.einsum('bnij,bnj->bni',gains[1][mask],summed)
        err[:,k]=np.square(hat-x[:,k,None]).sum(-1).mean(-1)
    return err
def generate(s,idset,prefix):
    def sample(i,ch,shape):
        g=np.random.default_rng(np.random.SeedSequence(prefix+[2,s,int(i),ch]))
        return g.random(shape) if ch==2 else g.standard_normal(shape)
    x=np.stack([sample(i,0,(150,2)) for i in idset])
    for k in range(1,150):x[:,k]+=x[:,k-1]@A.T
    y=np.einsum('jab,ntb->ntja',H,x)+np.sqrt(.5)*np.stack([sample(i,1,(150,50,2)) for i in idset])
    u=np.stack([sample(i,2,(150,50)) for i in idset])[:,:,sensors]
    return x,y,u
def main():
    global bank
    bank={k:parity(k+1) for k in range(5,9)}
    d=load('detailed_observations'); stats=load('history_pairs')['stats']
    meta=json.loads((SRC/'paired_design.json').read_bytes())
    cuts=np.sort(d['calibration'],axis=0)[31130]
    mode,rho=check_modes()
    n=0; worst=np.zeros(4);extra=0
    for s,ids in enumerate(d['ids']):
        x,y,u=generate(s,ids,meta['stream_prefix'])
        start=meta['scenes'][s][1];event=slice(start,start+60)
        for arm,p in [(2,.45),(3,1/3)]:
            steps=np.where(u<(1-p)/2,1,np.where(u<(1+p)/2,2,3))
            steps[:,0]=np.floor(4*u[:,0]).astype(int)
            key=plant['rotation_book'][steps.cumsum(1)%4]
            held=np.zeros(u.shape,bool)
            for k in range(8,150):held[:,k]=(steps[:,k-6:k+1]==2).all(1)
            for w in range(2):
                Y=y[:,:,sensors].copy()
                wave=plant['attack_waveforms'][s//2]*((-1.)**(w*np.arange(60)))[:,None,None]
                Y[:,event]+=np.einsum('bteij,tej->btei',key[:,event],wave)
                score=scores(Y,key)
                alarm=score>cuts[arm]
                first=np.where(alarm[:,event].any(1),1+alarm[:,event].argmax(1),61)
                np.testing.assert_array_equal(first,d['first'][s,ids,arm,w])
                count=(held[:,event]&~alarm[:,event]).sum((1,2))
                np.testing.assert_array_equal(count,stats[s,ids,arm,w,4])
                extra+=int(count.sum())
                e=abs(score[:,start:start+3].max(1)-d['early'][s,:,arm-2,w]).max()
                a=innovations(x,y,Y,alarm|held)[:,event]
                b=innovations(x,y,Y,alarm)[:,event]
                diffs=[e,abs(a.mean(1)-stats[s,ids,arm,w,0]).max(),
                       abs(b.mean(1)-stats[s,ids,arm,w,2]).max(),abs(a-d['trace'][s,:,arm-2,w]).max()]
                worst=np.maximum(worst,diffs);n+=len(ids)
    assert max(worst[:3])<1.e-6 and worst[3]<1.e-4
    result=dict(physical_paths=int(d['ids'].size),schedule_wave_pairs=n,first_alarm_comparisons=6*n,
                extra=int(extra),max_early_score_diff=worst[0],max_history_diff=worst[1],max_alarm_diff=worst[2],
                max_step_diff_float32=worst[3],modes=3200,mode_difference=mode,rho=rho)
    print(result)
    (OUT/'replay.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
