"""Locked-path protection/noise/amplitude sensitivity; no selected parameter changes."""
import csv
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_confirmation_20261205"))
import confirm
import projection as proj
import numpy as np
rec=proj.rec

def build_prepare(gamma=.4,amp=1.,noise=1.):
    changes=[
        ("protect=scores>=.4*CUTS[arm]",f"protect=scores>={gamma!r}*CUTS[arm]"),
        ("v=np.broadcast_to(initial[list(dev.ANGLES).index(angle)],(32,6,2)).copy()",
         "v=np.broadcast_to(initial[list(dev.ANGLES).index(angle)],(32,6,2)).copy()*amp"),
    ]
    if noise!=1.:
        old="c=keys(draw,arm)[:,:end]; raw=phy.y[:,:end,senders].copy()"
        new=("clean=np.einsum('jmn,btn->btjm',model.H,phy.x); "
             "phy.y=clean+np.sqrt(noise)*(phy.y-clean); "
             "c=keys(draw,arm)[:,:end]; raw=phy.y[:,:end,senders].copy()")
        # The frozen reader's health fixture assertion is not valid after rescaling R.
        changes.append((old,new))
        changes.append(("np.testing.assert_allclose(scores[:,5:].max((1,2)),expected_health[b*32:(b+1)*32],atol=1e-9,rtol=1e-12)",
                        "assert np.isfinite(scores).all()"))
    else:
        changes.append(("np.testing.assert_allclose(scores[:,5:].max((1,2)),expected_health[b*32:(b+1)*32],atol=1e-9,rtol=1e-12)",
                        "assert np.isfinite(scores).all()"))
    proxy=dict(vars(rec.dev));proxy["draw_batch"]=confirm.physical_draw
    rec_prepare=confirm.adapt(rec.prepare,changes,dev=SimpleNamespace(**proxy),seed=confirm.seed,amp=amp,noise=noise,gamma=gamma)
    rc=SimpleNamespace(**{**vars(rec),"prepare":rec_prepare})
    return confirm.adapt(proj.prepare,[],rec=rc,seed=confirm.seed)

def runs_at_gamma(x,gamma):
    y=x.copy()
    y["protect"]=y["score"]>=gamma*rec.CUTS[2]
    alarm=y["score"]>rec.CUTS[2]
    trig=np.zeros_like(alarm);trig[:,1:]=alarm[:,:-1]&y["protect"][:,1:]
    y["trigger"]=trig
    base=proj.setup(y)
    b0,_=proj.run(y,"B0",np.inf,base)
    online,_=proj.run(y,"OnlineGuard",4.,base)
    return b0,online

def run_general(prepare,mode,scene,batch,rule):
    x=prepare(scene,batch,2,mode)
    base=proj.setup(x)
    if rule=="B0": out,_=proj.run(x,"B0",np.inf,base)
    else: out,_=proj.run(x,"OnlineGuard",4.,base)
    return x,out

def main():
    rows=[]
    # Protection threshold pathwise sweep uses one gamma=.30 superset preparation.
    prep=build_prepare(.30)
    for mode in ("exact","healthy"):
        cases=[(0,b) for b in range(128)] if mode=="healthy" else [(s,b) for s in range(6) for b in range(16)]
        for scene,batch in cases:
            x=prep(scene,batch,2,mode)
            for gamma in (.30,.40,.50,.60,.70):
                b0,on=runs_at_gamma(x,gamma)
                if mode=="exact":
                    b0m=b0[:,:4].mean((1,2));onm=on[:,:4].mean((1,2));n=len(b0)
                    start=x["start"]
                else:
                    b0m=b0[:,:,0].mean(1);onm=on[:,:,0].mean(1);n=len(b0);start=20
                    a0=x.copy()
                    a0["protect"]=a0["score"]>rec.CUTS[2]
                    a0["trigger"]=np.zeros_like(a0["protect"])
                    ab=proj.setup(a0)
                    a0loss,_=proj.run(a0,"B0",np.inf,ab)
                    a0m=a0loss[:,:,0].mean(1)
                for i in range(n):
                    rows.append(dict(family="protection",mode=mode,scene=scene,path=batch*32+i,
                        parameter=gamma,metric="first4" if mode=="exact" else "node0_health",
                        B0=b0m[i],OnlineGuard=onm[i],A0=(a0m[i] if mode=="healthy" else ""),
                        early3=""))
            print("threshold",mode,scene,batch,flush=True)
    # Amplitude and measurement-noise scaling, 12 attack updates at the same physical IDs.
    for family,values in [("amplitude",(.5,1.,2.)),("measurement_noise",(.7,1.,1.5))]:
        for value in values:
            prep=build_prepare(.4,amp=value if family=="amplitude" else 1.,
                               noise=value if family=="measurement_noise" else 1.)
            for scene,batch in [(s,b) for s in range(6) for b in range(16)]:
                x=prep(scene,batch,2,"exact")
                b0,on=runs_at_gamma(x,.4)
                for i in range(32):
                    rows.append(dict(family=family,mode="exact",scene=scene,path=batch*32+i,
                        parameter=value,metric="full12",B0=b0[i].mean(),OnlineGuard=on[i].mean(),A0="",
                        early3=float(np.any(x["score"][i,x["start"]:x["start"]+3]>rec.CUTS[2]))))
                print(family,value,scene,batch,flush=True)
    with (Path(__file__).parent/"sensitivity_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    print("saved",len(rows))
if __name__=="__main__":main()
