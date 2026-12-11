"""Exact original 60-tick attack through the unchanged 150-tick model."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
import csv
import numpy as np
import codec
import screen as ex
from common import HERE,P,write_csv
import frozen as w5

def main(calibrated150=False):
    ex.T=150
    codec.T=150
    fixture=np.load(HERE/"inputs"/"original60.npy")
    assert fixture.shape==(150,6,2)
    np.testing.assert_allclose(fixture[51:110],w5.mv(w5.D,fixture[50:109]),atol=1e-9)
    prefix="full150_" if calibrated150 else ""
    if calibrated150:
        ex.calibrate(prefix)
        rails=np.load(HERE/(prefix+"rails.npy"))
    else:
        base_rails=np.load(HERE/"rails.npy")
        # Extend the short-screen rails without reading later evaluation packets.
        rails=np.r_[base_rails,[base_rails[-1]*np.linalg.norm(w5.model.A,2)**(k-89) for k in range(90,150)]]
    with (HERE/(prefix+"guard_thresholds.csv")).open() as f:
        cuts={(r["arm"],r["format"],float(r["rate"])):float(r["threshold"]) for r in csv.DictReader(f)}
    rows=[]
    for healthy in (False,True):
        batches = P["healthy_paths"]//32 if healthy and calibrated150 else 4
        for b in range(batches):
            physical=w5.physical_paths(w5.model,32,ex.seed("exact" if not healthy else "healthy",80,b,0))
            u=np.random.default_rng(ex.seed("exact" if not healthy else "healthy",80,b,1)).random((32,150,50))
            codes=w5.sample_codes(u[:,:,w5.senders],w5.policy)
            keys=w5.book[codes]
            drops=np.random.default_rng(ex.seed("exact" if not healthy else "healthy",80,b,2)).random((32,150,6))
            attack=np.zeros((32,150,6,2)) if healthy else np.broadcast_to(fixture,(32,*fixture.shape))
            y=physical.y[:,:,w5.senders]
            x=dict(phy=physical,codes=codes,keys=keys)
            for rate in P["rates"]:
                arrived=drops>=rate
                arrived[:,0]=False
                for fmt in P["formats"]:
                    for arm in P["arms"]:
                        out,usable,q,clip=codec.receive(y,attack,arrived,arm,keys,fmt,rails)
                        if arm.startswith("w5"):
                            loss,retain,alarm,updates=ex.w5_evaluate(x,out,usable,rate,arm)
                        else:
                            scores=codec.local_scores(out,usable,physical.y,arm)
                            alarm=scores>cuts[arm,fmt,rate]
                            retain=usable&~alarm
                            loss=ex.replay(physical,out,retain)
                            updates=np.zeros(32,int)
                        for i in range(32):
                            attack_loss=loss[i,50:110].mean(1)
                            recovery=loss[i,110:122].mean(1)
                            rows.append(dict(healthy=int(healthy),path=32*b+i,arm=arm,format=fmt,rate=rate,
                               attack_mse=float(attack_loss.mean()),attack_peak=float(attack_loss.max()),
                               stop_mse=float(recovery[0]),recovery_mse=float(recovery.mean()),recovery_peak=float(recovery.max()),
                               healthy_mse=float(loss[i,20:].mean()) if healthy else "",
                               update_fraction=float(retain[i,50:122].mean()),
                               attack_update_fraction=float(retain[i,50:110].mean()),clip_fraction=float(clip[i]),
                               energy_ratio=float(np.square(q[i,50:122]).sum()/np.square(y[i,50:122]).sum()),
                               encoded_abs_max=float(abs(q[i]).max()),max_state_norm=float(np.linalg.norm(physical.x[i],axis=-1).max()),
                               alarm_path=int(alarm[i,1:].any()),onset_mse=float(attack_loss[0])))
            print("legacy",healthy,b,flush=True)
    write_csv(HERE/(prefix+"original60_paths.csv"),rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrated150",action="store_true",
                        help="Fit the common rails and codec thresholds over the full 150-tick horizon.")
    main(parser.parse_args().calibrated150)
