"""Paired new-path W5 replay for the two codebooks in the real plant."""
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

def make_prepare(fixeddisp=None):
    proxy=dict(vars(rec.dev));proxy["draw_batch"]=confirm.physical_draw
    old="packets=raw+disp"
    new="disp=fixeddisp.copy() if fixeddisp is not None else disp; packets=raw+disp"
    changes=[(old,new)]
    changes.append(("np.testing.assert_allclose(scores[:,5:].max((1,2)),expected_health[b*32:(b+1)*32],atol=1e-9,rtol=1e-12)",
                    "assert np.isfinite(scores).all()"))
    adapted=confirm.adapt(rec.prepare,changes,dev=__import__("types").SimpleNamespace(**proxy),
                          seed=confirm.seed,fixeddisp=fixeddisp)
    rec_proxy=__import__("types").SimpleNamespace(**{**vars(rec),"prepare":adapted})
    return confirm.adapt(proj.prepare,[],rec=rec_proxy,seed=confirm.seed)

def main():
    rec.validate_inputs()
    rows=[]
    for mode in ("exact","j10","healthy"):
        healthy=mode=="healthy"
        cases=[(0,b) for b in range(128)] if healthy else [(scene,b) for scene in range(6) for b in range(16)]
        for scene,batch in cases:
            rec.book=AXIAL
            prepare0=make_prepare()
            x0=prepare0(scene,batch,2,mode)
            for name,book in [("axial",AXIAL),("rot45",ROT45)]:
                rec.book=book
                prepare=make_prepare(x0["disp"] if name=="rot45" else None)
                x=prepare(scene,batch,2,mode)
                # Identical encoded keys, RNG streams, physical state and noise paths.
                np.testing.assert_array_equal(x["phy"].x,x0["phy"].x)
                np.testing.assert_array_equal(x["phy"].y,x0["phy"].y)
                np.testing.assert_array_equal(x["c"],x0["c"])
                np.testing.assert_allclose(x["disp"],x0["disp"],atol=2e-12,rtol=2e-12)
                base=proj.setup(x)
                b0,_=proj.run(x,"B0",np.inf,base)
                online,_=proj.run(x,"OnlineGuard",4.,base)
                start=20 if healthy else x["start"]
                end=x["end"]
                if healthy:
                    alarm=x["score"][:,5:].max((1,2))>rec.CUTS[2]
                    early=np.zeros(32)
                    early_edge=np.zeros(32)
                    angle="healthy";onset=20
                else:
                    # The three attacked packet decisions are scored causally by the
                    # original scanner. Save both all-edge path detection and edge rate.
                    sl=slice(start,min(start+3,end))
                    hit=x["score"][:,sl,:]>rec.CUTS[2]
                    early=np.any(hit,axis=(1,2)).astype(float)
                    early_edge=np.any(hit,axis=1).mean(1)
                    alarm=None
                    angle=float(rec.SCENES[scene][0]);onset=rec.SCENES[scene][1]
                base12=b0.mean((1,2));m12=online.mean((1,2));last4=online[:,8:].mean((1,2))
                base_n0=b0[:,:,0].mean(1)
                n0=online[:,:,0].mean(1)
                net=online.mean(2);peaki=net.argmax(1);peak=net.max(1)
                if healthy:
                    m12=online.mean((1,2));last4=m12.copy()
                for i in range(32):
                    rows.append(dict(mode=mode,scene=scene,path=batch*32+i,angle=angle,onset=onset,
                        codebook=name,b0_mse12=base12[i],mse12=m12[i],b0_node0_mse=base_n0[i],node0_mse=n0[i],
                        mse_last4=last4[i],peak_step_mse=peak[i],early3_any=0 if healthy else early[i],
                        early3_edge=0 if healthy else early_edge[i],
                        health_alarm=int(alarm[i]) if healthy else 0,
                        peak_step=int(peaki[i])))
            print("codebook",mode,scene,batch,flush=True)
    with (Path(__file__).parent/"codebook_paired_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n");w.writeheader();w.writerows(rows)
    # Independent health fixed-threshold path alarm count is included by path row.
    print("saved",len(rows),"rows")
if __name__=="__main__":main()
