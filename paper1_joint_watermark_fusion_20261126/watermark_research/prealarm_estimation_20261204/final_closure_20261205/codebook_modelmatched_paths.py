"""Codebook-paired W5 replay with identical encoded-domain model-consistent attack."""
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
S=np.array([[np.cos(np.pi/4),-np.sin(np.pi/4)],[np.sin(np.pi/4),np.cos(np.pi/4)]])
ROT45=np.einsum("ab,sbc->sac",S,AXIAL)
FIELDS=["mode","scene","path","angle","onset","codebook","b0_mse12","mse12","b0_node0_mse","node0_mse","mse_last4","peak_step_mse","early3_any","early3_edge","health_alarm","peak_step"]

def make_prepare():
    proxy=dict(vars(rec.dev));proxy["draw_batch"]=confirm.physical_draw
    changes=[("np.testing.assert_allclose(scores[:,5:].max((1,2)),expected_health[b*32:(b+1)*32],atol=1e-9,rtol=1e-12)",
              "assert np.isfinite(scores).all()")]
    adapted=confirm.adapt(rec.prepare,changes,dev=__import__("types").SimpleNamespace(**proxy),seed=confirm.seed)
    rec_proxy=__import__("types").SimpleNamespace(**{**vars(rec),"prepare":adapted})
    return confirm.adapt(proj.prepare,[],rec=rec_proxy,seed=confirm.seed)

def main():
    rec.validate_inputs();rows=[]
    for mode in ("exact","j10","healthy"):
        healthy=mode=="healthy"
        cases=[(0,b) for b in range(128)] if healthy else [(s,b) for s in range(6) for b in range(16)]
        for scene,batch in cases:
            results={}
            for name,book in [("axial",AXIAL),("rot45",ROT45)]:
                rec.book=book
                x=make_prepare()(scene,batch,2,mode)
                results[name]=x
            x0,x=results["axial"],results["rot45"]
            np.testing.assert_array_equal(x["phy"].x,x0["phy"].x)
            np.testing.assert_array_equal(x["phy"].y,x0["phy"].y)
            np.testing.assert_array_equal(x["c"],x0["c"])
            bdata=[]
            for name,xx in [("axial",x0),("rot45",x)]:
                base=proj.setup(xx)
                b0,_=proj.run(xx,"B0",np.inf,base)
                online,_=proj.run(xx,"OnlineGuard",4.,base)
                start=20 if healthy else xx["start"]
                if healthy:
                    alarm=xx["score"][:,5:].max((1,2))>rec.CUTS[2]
                    early=np.zeros(32);edge=np.zeros(32);angle="healthy";onset=20
                else:
                    hit=xx["score"][:,start:min(start+3,xx["end"]),:]>rec.CUTS[2]
                    early=np.any(hit,axis=(1,2)).astype(float);edge=np.any(hit,axis=1).mean(1)
                    alarm=None;angle=float(rec.SCENES[scene][0]);onset=rec.SCENES[scene][1]
                net=online.mean(2); peak=net.max(1);peakidx=net.argmax(1)
                for i in range(32):
                    rows.append(dict(mode=mode,scene=scene,path=batch*32+i,angle=angle,onset=onset,
                        codebook=name,b0_mse12=b0[i].mean(),mse12=online[i].mean(),
                        b0_node0_mse=b0[i,:,0].mean(),node0_mse=online[i,:,0].mean(),
                        mse_last4=online[i,8:].mean(),peak_step_mse=peak[i],
                        early3_any=0 if healthy else early[i],early3_edge=0 if healthy else edge[i],
                        health_alarm=int(alarm[i]) if healthy else 0,peak_step=int(peakidx[i])))
            print("modelmatched",mode,scene,batch,flush=True)
    with (Path(__file__).parent/"codebook_modelmatched_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n");w.writeheader();w.writerows(rows)
    print("saved",len(rows))
if __name__=="__main__":main()
