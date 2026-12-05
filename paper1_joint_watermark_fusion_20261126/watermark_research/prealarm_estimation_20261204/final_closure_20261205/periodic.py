"""Periodic known-cycle evasion diagnostic on paired W5 physical paths."""
import csv
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_confirmation_20261205"))
import confirm
import projection as proj
import numpy as np
rec=proj.rec
AXIAL=rec.book.copy()

def latent_from_random(x):
    inv=AXIAL[x["c"]].swapaxes(-1,-2)
    return np.einsum("bteij,btej->btei",inv,x["disp"])

def rebuild(x,c,disp):
    x=x.copy();x["c"]=c;x["disp"]=disp
    x["packets"]=x["phy"].y[:,:x["end"],rec.senders]+disp
    x["score"]=rec.study.exp.receiver.matched(x["packets"],AXIAL[c],rec.ops)
    alarm=x["score"]>rec.CUTS[2];protect=x["score"]>=.4*rec.CUTS[2]
    trigger=np.zeros_like(alarm);trigger[:,1:]=alarm[:,:-1]&protect[:,1:]
    x.update(score=x["score"],protect=protect,trigger=trigger,
             valid=np.zeros_like(trigger),m=np.zeros_like(trigger,dtype=np.int8),
             bhat=np.zeros_like(disp),cov=np.zeros((*disp.shape[:3],2,2)),
             rho=np.zeros(disp.shape[:3]))
    from native_onset import lengths
    ids,k,e=np.nonzero(trigger&(np.arange(x["end"])[None,:,None]>=9))
    if len(ids):
        ti=k[:,None]-8+np.arange(8)
        cwin=x["c"][ids[:,None],ti,e[:,None]]
        window=x["packets"][ids[:,None],ti,e[:,None]]
        selected=lengths(x["packets"],AXIAL[x["c"]],rec.ops)[ids,k-1,e]
        for m in np.unique(selected):
            mask=selected==m
            val,forecast,cov,rank,_=rec.forecast(e[mask],cwin[mask],x["c"][ids[mask],k[mask],e[mask]],
                                                 window[mask],int(m))
            ii,kk,ee=ids[mask],k[mask],e[mask]
            x["m"][ii,kk,ee]=m;x["bhat"][ii,kk,ee]=forecast;x["cov"][ii,kk,ee]=cov
            x["valid"][ii,kk,ee]=rank==2
            x["rho"][ii,kk,ee]=np.trace(cov,axis1=-2,axis2=-1)/rec.rtrace[ee]
    return x

def make_case(prep,scene,batch,mode,schedule,attacker):
    original=prep(scene,batch,2,mode)
    if schedule=="markov":
        return original
    codes=np.broadcast_to(np.arange(original["end"],dtype=np.int8)[None,:,None]%4,
                          original["c"].shape).copy()
    latent=latent_from_random(original)
    delta=np.zeros_like(original["disp"])
    delta[:,original["start"]:original["end"]]=latent[:,original["start"]:original["end"]]
    if attacker=="blind":
        delta=AXIAL[codes]@delta[...,None]
        delta=delta[...,0]
    elif attacker!="adaptive":
        raise ValueError(attacker)
    return rebuild(original,codes,delta)

def main():
    prep=confirm.adapted_prepare(True);rows=[]
    for mode in ("exact","j10","stop"):
        cases=[(s,b) for s in range(6) for b in range(16)]
        for scene,batch in cases:
            cases_to_run=[("markov_blind",make_case(prep,scene,batch,mode,"markov","blind")),
                          ("periodic_blind",make_case(prep,scene,batch,mode,"periodic","blind"))]
            if mode in ("exact","j10","stop"):
                cases_to_run.append(("periodic_known_adaptive",
                    make_case(prep,scene,batch,mode,"periodic","adaptive")))
            for name,x in cases_to_run:
                base=proj.setup(x)
                b0,_=proj.run(x,"B0",np.inf,base)
                on,_=proj.run(x,"OnlineGuard",4.,base)
                start=x["start"]
                early=np.any(x["score"][:,start:start+3]>rec.CUTS[2],axis=1).mean(1)
                for i in range(32):
                    rows.append(dict(mode=mode,scene=scene,path=batch*32+i,
                        angle=rec.SCENES[scene][0],onset=rec.SCENES[scene][1],method=name,
                        early3_edge=float(early[i]),B0_mse12=float(b0[i].mean()),
                        Online_mse12=float(on[i].mean()),node0=float(on[i,:,0].mean()),
                        B0_step7=float(b0[i,6].mean()),Online_step7=float(on[i,6].mean())))
            print("periodic",mode,scene,batch,flush=True)
    with (Path(__file__).parent/"periodic_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
    # Health false alarms under the locked W5 threshold for random and periodic schedules.
    health=[]
    for b in range(128):
        original=prep(0,b,2,"healthy")
        random_scores=original["score"][:,5:].max((1,2))>rec.CUTS[2]
        cycle=np.broadcast_to(np.arange(original["end"])[None,:,None]%4,original["c"].shape).copy()
        periodic=rebuild(original,cycle,np.zeros_like(original["disp"]))
        cycle_scores=periodic["score"][:,5:].max((1,2))>rec.CUTS[2]
        for i in range(32):
            health.append(dict(path=b*32+i,markov_FWER=int(random_scores[i]),
                               periodic_FWER=int(cycle_scores[i])))
        print("periodic health",b,flush=True)
    with (Path(__file__).parent/"periodic_health.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=health[0].keys(),lineterminator="\n");w.writeheader();w.writerows(health)
if __name__=="__main__":main()
