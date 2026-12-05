"""Packet-drop replay with sequence-indexed keys and only complete 8-report scores."""
import csv
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_confirmation_20261205"))
import confirm
import projection as proj
import numpy as np
rec=proj.rec
ROOT=(20261205,1787941587,80297355,867)

def main():
    prep=confirm.adapted_prepare(True)
    rows=[]
    for scene,batch in [(s,b) for s in range(6) for b in range(16)]:
        x=prep(scene,batch,2,"exact")
        receiver_codes=x["c"].copy()
        rng=np.random.default_rng(np.random.SeedSequence([*ROOT,5,scene,batch]))
        u=rng.random((32,x["end"],6))
        for rate in (.05,.10):
            drop=u<rate
            score=x["score"].copy()
            for k in range(x["end"]):
                if k<7:
                    score[:,k]=0.
                else:
                    incomplete=drop[:,k-7:k+1].any(axis=1)
                    score[:,k]=np.where(incomplete,0.,score[:,k])
            alarm=score>rec.CUTS[2]
            zero_alarm=x["score"]>rec.CUTS[2]
            protect=score>=.4*rec.CUTS[2]
            trigger=np.zeros_like(alarm);trigger[:,1:]=alarm[:,:-1]&protect[:,1:]
            y=x.copy()
            y["score"]=score;y["trigger"]=trigger & ~drop
            y["protect"]=protect|drop
            # Explicit receive-slot lookup: a lost packet consumes its sequence
            # number, and later packets retain the sender's original M_k label.
            arrived=np.argwhere(~drop)
            assert np.array_equal(receiver_codes[~drop],x["c"][~drop])
            base=proj.setup(y)
            b0,_=proj.run(y,"B0",np.inf,base)
            on,stats=proj.run(y,"OnlineGuard",4.,base)
            start=y["start"]
            path_alarm=np.any(alarm[:,start:start+12,:],axis=(1,2))
            for i in range(32):
                rows.append(dict(rate=rate,scene=scene,path=batch*32+i,angle=rec.SCENES[scene][0],
                    onset=rec.SCENES[scene][1],drop_count=int(drop[i].sum()),
                    drop_rate=float(drop[i].mean()),sync_errors=int(
                        np.count_nonzero(receiver_codes[i][~drop[i]]!=x["c"][i][~drop[i]])),
                    first3_edge=float(np.any(alarm[i,start:start+3],axis=0).mean()),
                    first4_edge=float(np.any(alarm[i,start:start+4],axis=0).mean()),
                    zero_first3_edge=float(np.any(zero_alarm[i,start:start+3],axis=0).mean()),
                    zero_first4_edge=float(np.any(zero_alarm[i,start:start+4],axis=0).mean()),
                    full12_path_alarm=int(path_alarm[i]),B0_mse12=float(b0[i].mean()),
                    online_mse12=float(on[i].mean()),online_node0=float(on[i,:,0].mean()),
                    online_scalars=int(stats[i,0])))
            print("drop",rate,scene,batch,flush=True)
    with (Path(__file__).parent/"dropout_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    print("saved",len(rows))
if __name__=="__main__":main()
