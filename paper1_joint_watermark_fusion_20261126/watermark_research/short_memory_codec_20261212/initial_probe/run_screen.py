"""Development screening of causal short-memory codecs against frozen W5."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import csv
import json
import hashlib
import numpy as np
import frozen as w5
import w5_reference as original
from scanner import scan

HERE=Path(__file__).resolve().parent
ROOT=(20261211,62473,918)
N=32
T=150
STARTS=(50,51,54,57)
ANGLES=(0,-45,45)
DURATION=12
RECOVERY=12
RATES=(0.,.05)
ARMS=("w5","alternating","block4","block8")
H=w5.model.H[w5.senders]
COV=H@w5.Q@H.transpose(0,2,1)+w5.R+w5.D@w5.R@w5.D.transpose(0,2,1)
INV=np.linalg.inv(COV)


def save(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def seed(kind,scene,batch,domain):
    return np.random.SeedSequence([*ROOT,kind,scene,batch,domain])


def make_batch(kind,scene,batch,healthy=False):
    start=STARTS[scene%4]
    angle=scene//4
    phy=w5.physical_paths(w5.model,N,seed(kind,scene,batch,0))
    uniforms=np.random.default_rng(seed(kind,scene,batch,1)).random((N,T,50))
    codes=w5.sample_codes(uniforms[:,:,w5.senders],w5.policy)
    keys=w5.book[codes]
    attack=np.zeros((N,T,6,2))
    if not healthy:
        a=np.broadcast_to(w5.initial[angle],(N,6,2)).copy()
        for k in range(start,start+DURATION):
            attack[:,k]=a
            a=w5.mv(w5.D,a)
    u=np.random.default_rng(seed(kind,scene,batch,2)).random((N,T,6))
    return phy,codes,keys,attack,u,start


def decode(phy,attack,arm,drop):
    y=phy.y[:,:,w5.senders]
    received=~drop
    packets=np.zeros_like(y)
    usable=np.zeros(received.shape,bool)
    q=np.zeros_like(y)
    if arm=="alternating":
        signs=np.where(np.arange(T)%2==0,1.,-1.)[None,:,None,None]
        q=signs*y
        z=y+signs*attack
        packets[:,1:]=(z[:,1:]+w5.mv(w5.D,z[:,:-1]))/2
        usable[:,1:]=received[:,1:]&received[:,:-1]
        usable[:,1]&=False
    else:
        width=int(arm[-1])
        for k in range(1,T):
            q[:,k]=y[:,k]
            if k%width:
                q[:,k]+=w5.mv(w5.D,q[:,k-1])
                packets[:,k]=q[:,k]+attack[:,k]-w5.mv(w5.D,q[:,k-1]+attack[:,k-1])
                if k>1:
                    usable[:,k]=received[:,k]&received[:,k-1]
    return packets,usable,q


def score(packets,usable):
    diff=packets[:,1:]-w5.mv(w5.D,packets[:,:-1])
    value=np.einsum("btei,eij,btej->bte",diff,INV,diff)
    output=np.zeros(usable.shape)
    output[:,1:]=np.where(usable[:,1:]&usable[:,:-1],value,0.)
    return output


def baseline(phy,codes,keys,attack,drop,start,healthy):
    packets=phy.y[:,:,w5.senders]+w5.mv(keys,attack)
    raw=w5.matched(packets,keys,w5.ops)
    (scores,valid),_=scan(packets,keys,raw,drop,0. if not drop.any() else .05)
    cut=22.420484007803218
    direction=original.direction_data(dict(raw=raw,c=codes,keys=keys,packets=packets),cut)
    protect=scores>=.4*cut
    alarm=scores>cut
    trigger=np.zeros_like(alarm)
    trigger[:,1:]=alarm[:,:-1]&protect[:,1:]&~drop[:,1:]&valid[:,:-1]
    x=dict(phy=phy,end=T,start=start,health=healthy,c=codes,keys=keys,
           packets=packets,disp=w5.mv(keys,attack),raw=raw,protect=protect|drop,trigger=trigger,**direction)
    loss,stats=w5.run(x,"OnlineGuard",4.,w5.setup(x))
    kept=(~(protect|drop)).sum(axis=2)
    return loss,kept,scores,stats


def estimate(phy,packets,usable,scores,threshold,start):
    protect=(scores>threshold)|~usable
    mask=w5.masks(protect)
    total=np.einsum("ij,btjd->btid",w5.model.adjacency[w5.nodes],phy.y)
    for e,n in enumerate(w5.node_index):
        total[:,:,n]+=(~protect[:,:,e,None])*packets[:,:,e]-phy.y[:,:,w5.senders[e]]
    mi=mask[:,:,None]
    force=w5.mv(w5.model.K_lookup[mi,w5.nodes],phy.y[:,:,w5.nodes])+w5.mv(w5.model.G_lookup[mi,w5.nodes],total)
    state=np.zeros((N,len(w5.nodes),2))
    loss=np.zeros((N,T,len(w5.nodes)))
    for k in range(1,T):
        state=w5.mv(w5.model.F_lookup[mask[:,k,None],w5.nodes],state)+force[:,k]
        loss[:,k]=np.square(state-phy.x[:,k,None]).sum(-1)
    return loss[:,start:],(~protect).sum(axis=2)


def calibrate():
    values={(a,d):[] for a in ARMS if a!="w5" for d in RATES}
    # 1024 independent healthy paths, maximum across time and six edges.
    for batch in range(32):
        phy,codes,keys,attack,u,start=make_batch(1,0,batch,True)
        for rate in RATES:
            drop=u<rate
            for arm in ("alternating","block4","block8"):
                packets,usable,q=decode(phy,attack,arm,drop)
                values[arm,rate].extend(score(packets,usable).max(axis=(1,2)))
    results=[]
    for (arm,rate),arr in values.items():
        values_sorted=np.sort(arr)
        rank=int(np.ceil((len(arr)+1)*.95))
        results.append(dict(arm=arm,rate=rate,n=len(arr),rank=rank,threshold=values_sorted[rank-1]))
    save("thresholds.csv",results)


def verify():
    rng=np.random.default_rng(9)
    phy,codes,keys,attack,u,start=make_batch(7,1,0,False)
    drop=np.zeros((N,T,6),bool)
    for arm in ("block4","block8"):
        packets,usable,q=decode(phy,attack,arm,drop)
        clean=w5.physical_paths(w5.model,N,seed(7,1,0,0))
        zero,avail,_=decode(clean,np.zeros_like(attack),arm,drop)
        truth=phy.y[:,:,w5.senders]
        np.testing.assert_allclose(zero[avail],truth[avail],rtol=1e-9,atol=1e-9)
        expected=attack.copy()
        expected[:,1:]-=w5.mv(w5.D,attack[:,:-1])
        np.testing.assert_allclose((packets-truth)[usable],expected[usable],rtol=1e-8,atol=1e-8)
        sl=slice(start+1,start+DURATION)
        np.testing.assert_allclose((packets-truth)[:,sl][usable[:,sl]],0.,atol=1e-9)
        drop[:,start+2,0]=True
        _,usable2,_=decode(phy,attack,arm,drop)
        assert not usable2[:,start+2,0].any() and not usable2[:,start+3,0].any()
        drop.fill(False)
    packets,usable,q=decode(phy,attack,"alternating",drop)
    clean=(phy.y[:,1:,w5.senders]+w5.mv(w5.D,phy.y[:,:-1,w5.senders]))/2
    np.testing.assert_allclose(packets[:,start+1:start+DURATION][usable[:,start+1:start+DURATION]],clean[:,start:start+DURATION-1][usable[:,start+1:start+DURATION]],atol=1e-9)
    print("Verified noise recovery, attack boundaries, loss recovery, and two-state identity.")


def run():
    with (HERE/"thresholds.csv").open() as f:
        thresholds={(r["arm"],float(r["rate"])):float(r["threshold"]) for r in csv.DictReader(f)}
    paths=[]
    for healthy in (False,True):
        scenes=range(12) if not healthy else range(1)
        for scene in scenes:
            for batch in range(8 if not healthy else 16):
                phy,codes,keys,attack,u,start=make_batch(3 if not healthy else 4,scene,batch,healthy)
                for rate in RATES:
                    drop=u<rate
                    loss,kept,scores,stats=baseline(phy,codes,keys,attack,drop,start,healthy)
                    outputs=[("w5",loss,kept,np.zeros((N,T,6,2)),scores)]
                    for arm in ("alternating","block4","block8"):
                        packets,usable,q=decode(phy,attack,arm,drop)
                        values=score(packets,usable)
                        errs,used=estimate(phy,packets,usable,values,thresholds[arm,rate],start)
                        outputs.append((arm,errs,used,q,values))
                    for arm,errs,used,q,values in outputs:
                        for i in range(N):
                            err=errs[i]
                            att=err[:DURATION].mean(axis=1)
                            rec=err[DURATION:DURATION+RECOVERY].mean(axis=1)
                            paths.append(dict(healthy=int(healthy),scene=scene,angle=ANGLES[scene//4] if not healthy else 0,
                                onset=start,path=batch*N+i,rate=rate,arm=arm,
                                attack_mse=att.mean(),attack_peak=att.max(),recovery_mse=rec.mean(),
                                recovery_peak=rec.max(),boundary_stop=rec[0],healthy_mse=err[:24].mean(),
                                update_fraction=used[i,start:start+24].mean()/6,
                                encoded_max=np.max(np.abs(q[i,start:start+24])),
                                score_max=np.max(values[i,start:start+24])))
            print("healthy",healthy,"scene",scene,flush=True)
    save("paths.csv",paths)


if __name__=="__main__":
    verify()
    calibrate()
    run()
