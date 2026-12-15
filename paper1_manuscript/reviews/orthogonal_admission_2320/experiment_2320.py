"""Additional paired control experiment. All signal families are fixed exogenous test inputs."""
from admission import *
import replay
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from numpy.lib.stride_tricks import sliding_window_view
from numpy.random import default_rng,SeedSequence
START={k:replay.parity(k+1) for k in range(5,9)}
replay.bank=START
N=len(nodes)
G=plant['G_lookup'][:,nodes]; K=plant['K_lookup'][:,nodes]; F=plant['F_lookup'][:,nodes]
route=(nodes[:,None]==edges[None,:,0]).astype(float)
adj=plant['adjacency'][nodes].astype(float)
for e,(i,j) in enumerate(edges):adj[nodes==i,j]=0
powers=(1<<np.arange(6))
def prepare(x,y):
    fixed=np.einsum('ij,btjm->btim',adj,y)
    return fixed,y[:,:,nodes],x
def filter_errors(physical,Y,block):
    # Evaluate every history rule on the same incoming reports.
    masks=np.einsum('btea,e->bta',block.astype(np.int16),powers)
    fixed,local,x=physical
    B,T,C=masks.shape
    state=np.zeros((B,C,N,2));err=np.zeros((B,T,C))
    # Precompute local+neighbor sets for exactly the masks visited at a time.
    for k in range(1,T):
        m=masks[:,k]; chosen=m[:,:,None]
        f=F[m];g=G[m];gain=K[m]
        aggregate=fixed[:,k,None]+np.einsum('ie,bea,bej->baij',route,~block[:,k],Y[:,k])
        state=(f@state[...,None]+gain@local[:,k,None,:,:,None]+g@aggregate[...,None])[...,0]
        err[:,k]=np.square(state-x[:,k,None,None]).sum(-1).mean(-1)
    return err
def keyset(u,p):
    step=np.where(u<(1-p)/2,1,np.where(u<(1+p)/2,2,3))
    step[:,0]=np.floor(4*u[:,0]).astype(int)
    code=step.cumsum(1)%4
    index=code[:,1:-7]*3**7+sliding_window_view(step[:,2:]-1,7,axis=1)@(3**np.arange(6,-1,-1))
    return plant['rotation_book'][code],index
def fixed_scores(Y,key,index,qbank):
    S=np.zeros(Y.shape[:3])
    for k in range(5,8):
        W,O=START[k]
        z=np.einsum('erld,bled->ber',W,Y[:,1:k+1])
        V=key[:,1:k+1].transpose(0,2,1,3,4)@O
        X=np.einsum('erld,beldc->belrc',W,V)[:,:,::-1].cumsum(2)
        Q=np.linalg.qr(X,mode='reduced')[0]
        S[:,k]=np.square(np.einsum('belrc,ber->belc',Q,z)).sum(-1).max(-1)
    for e in range(6):
        W=plant['time_blocks_8_0'][e]
        Z=np.einsum('trm,bktm->bkr',W,sliding_window_view(Y[:,1:,e],8,axis=1).swapaxes(-1,-2))
        Q=qbank[e,index[:,:,e]]
        S[:,8:,e]=np.square(np.einsum('bklrc,bkr->bklc',Q,Z)).sum(-1).max(-1)
    return S
def test_wave(scene,kind):
    base=plant['attack_waveforms'][scene//2]
    scale=(-1.)**np.arange(60)
    wave=(base,base*scale[:,None,None],base*(1.+scale[:,None,None]))[kind]
    wave=wave*(np.linalg.norm(base)/np.linalg.norm(wave))
    assert np.isclose(np.linalg.norm(base),np.linalg.norm(wave))
    return wave
def batch(arg):
    scene,begin,count=arg
    clean=scene<0
    prefix=plan['prefix']+[int(clean)]
    x,y,u=replay.generate(max(scene,0),range(begin,begin+count),prefix)
    physical=prepare(x,y);Y0=y[:,:,edges[:,1]]
    start=20 if clean else plan['scenes'][scene][1]
    stop=150 if clean else start+60;ev=slice(start,stop)
    result=np.zeros((count,len(arms),1 if clean else 3,len(rules),4))
    for j,name in enumerate(arms):
        key,idx=keyset(u,plan['schedules'][name])
        permit=np.ones((*idx.shape[:1],150,6,len(rules)),bool)
        permit[:,8:]=decisions[name][np.arange(6),idx]
        flips=(key[:,1:]==-key[:,:-1]).all((-2,-1))
        assert np.array_equal(~permit[:,8:,:,2],sliding_window_view(flips[:,1:],7,axis=1).all(-1))
        for w in range(1 if clean else 3):
            Y=Y0.copy()
            if not clean:Y[:,ev]+=np.einsum('bteij,tej->btei',key[:,ev],test_wave(scene,w))
            scores=fixed_scores(Y,key,idx,bank)
            alarm=scores>cuts[name]
            block=alarm[:,:,:,None]|~permit
            err=filter_errors(physical,Y,block)
            if begin==0 and (scene in (-1,0,5)) and name=='F':
                np.testing.assert_allclose(scores[:1],replay.scores(Y[:1],key[:1]),rtol=2.e-7,atol=3e-7)
                for r in [0,2,5]:
                    check=replay.innovations(x[:1],y[:1],Y[:1],block[:1,:,:,r])
                    np.testing.assert_allclose(check[:,ev],err[:1,ev,r],atol=2e-7,rtol=2e-7)
            sq=np.square(Y[:,ev]-Y0[:,ev]).sum(-1)
            result[:,j,w,:,0]=err[:,ev].mean(1)
            result[:,j,w,:,1]=((~permit[:,ev])&~alarm[:,ev,:,None]).sum((1,2))
            result[:,j,w,:,2]=(sq[...,None]*~block[:,ev]).mean((1,2))
            result[:,j,w,:,3]=(alarm[:,5:].any((1,2)) if clean else alarm[:,start:start+3].any(1).mean(1))[:,None]
    return result
def summary(healthy,events):
    rows=[]
    for j,a in enumerate(arms):
        for i,n in enumerate(rules):
            v=healthy[:,j,0,i];base=healthy[:,j,0,0,0].mean()
            row=dict(schedule=a,gate=n,healthy=v[:,0].mean(),cost_pct=100*(v[:,0].mean()/base-1),far=v[:,3].mean(),extra_clean=int(v[:,1].sum()))
            for k,l in enumerate(plan['waves']):
                z=events[:,:,:,k].reshape(-1,len(arms),len(rules),4)[:,j,i]
                row[l]=z[:,0].mean(); row[l+'_99']=np.quantile(z[:,0],.99)
                row[l+'_extra']=int(z[:,1].sum());row[l+'_energy']=z[:,2].mean();row[l+'_d3']=z[:,3].mean()
            rows.append(row)
    write('new_paths.csv',rows)
    d=events[:,:,0,1,5,0]-events[:,:,0,1,2,0]
    rng=default_rng(SeedSequence(plan['prefix']+[21]))
    a=np.vstack([np.take_along_axis(d[None],rng.integers(0,d.shape[1],size=(100,*d.shape)),axis=2).mean((1,2)) for _ in range(40)]).flatten()
    out=dict(contrast=plan['primary'],mean=d.mean(),interval=np.quantile(a,[.025,.975]).tolist(),by_scene=d.mean(1).tolist(),
             improved=int((d<-1e-10).sum()),worse=int((d>1e-10).sum()),N=d.size,nhealthy=len(healthy),source=plan['prefix'])
    (OUT/'new_primary.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(out,flush=True)
    for row in rows[:8]:print(row['gate'],*[round(row[k],6) for k in ('cost_pct','matched','alternating','mixture')])
def main():
    global bank,decisions
    start=perf_counter();bank,decisions=op()
    with ThreadPoolExecutor(max_workers=4) as pool:
        def group(s,n):
            z=np.concatenate(list(pool.map(batch,[(s,k,min(32,n-k)) for k in range(0,n,32)])))
            print('Group',s,len(z),'elapsed',round(perf_counter()-start,1),flush=True)
            return z
        healthy=group(-1,plan['N_healthy'])
        events=np.stack([group(i,plan['per_cell']) for i in range(6)])
    assert np.isfinite(healthy).all() and np.isfinite(events).all()
    np.savez_compressed(OUT/'new_paths.npz',healthy=healthy,events=events)
    summary(healthy,events)
if __name__=='__main__':main()
