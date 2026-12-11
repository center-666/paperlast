"""Development-only matched-attack mechanism screen with honest resource accounting."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import csv
import numpy as np
from scipy.stats import beta
import frozen as w5
from common import HERE, P, write_csv
from codec import T, receive, local_scores
from scanner import scan
from w5_reference import direction_data

N = P["batch_size"]
ARMS = P["arms"]
FORMATS = P["formats"]
RATES = P["rates"]


def seed(role, scene, batch, stream):
    return np.random.SeedSequence([*P["seed_root"],P["seed_roles"][role],scene,batch,stream])


def draw(role,scene,batch):
    physical = w5.physical_paths(w5.model,N,seed(role,scene,batch,0))
    u = np.random.default_rng(seed(role,scene,batch,1)).random((N,150,50))
    codes = w5.sample_codes(u[:,:T,w5.senders],w5.policy)
    attack = np.zeros((N,T,6,2))
    num_starts = len(P["attack_starts"])
    start = P["attack_starts"][scene % num_starts]
    angle = scene // num_starts
    if role in ("exact","jitter10"):
        a = np.broadcast_to(w5.initial[angle],(N,6,2)).copy()
        rng = np.random.default_rng(seed(role,scene,batch,3))
        for k in range(start,start+P["attack_duration"]):
            attack[:,k] = a
            a = w5.mv(w5.D,a)
            if role == "jitter10":
                a += .1 * np.linalg.norm(a,axis=-1,keepdims=True)/np.sqrt(2) * rng.standard_normal(a.shape)
    drops = np.random.default_rng(seed(role,scene,batch,2)).random((N,T,6))
    return dict(phy=physical,codes=codes,keys=w5.book[codes],attack=attack,drops=drops,start=start)


def make_rails(prefix=""):
    max_norm = np.zeros(T)
    for b in range(32):
        x = draw("rails",0,b)
        y = x["phy"].y[:,:T,w5.senders]
        max_norm = np.maximum(max_norm,np.linalg.norm(y,axis=-1).max(axis=(0,2)))
    rails = 1.1 * max_norm
    rails[0] = rails[1]
    np.save(HERE/(prefix+"rails.npy"),rails)
    return rails


def calibrate(prefix=""):
    rails = make_rails(prefix)
    rows = []
    maxima = {(arm,fmt,rate):[] for arm in ARMS if not arm.startswith("w5")
              for fmt in FORMATS for rate in RATES}
    for b in range(P["calibration_paths"]//N):
        x = draw("calibration",0,b)
        y = x["phy"].y[:,:T,w5.senders]
        for fmt in FORMATS:
            for arm in ARMS:
                if arm.startswith("w5"):
                    continue
                for rate in RATES:
                    arrived = x["drops"]>=rate
                    arrived[:,0] = False
                    out,valid,_,_ = receive(y,x["attack"],arrived,arm,x["keys"],fmt,rails)
                    sc = local_scores(out,valid,x["phy"].y[:,:T],arm)
                    maxima[arm,fmt,rate].extend(sc.max(axis=(1,2)).tolist())
    n = P["calibration_paths"]
    rank = next(r for r in range(1,n+1)
                if beta.ppf(P["calibration_confidence"],n+1-r,r) <= P["alpha"])
    for (arm,fmt,rate),values in maxima.items():
        rows.append(dict(arm=arm,format=fmt,rate=rate,paths=n,rank=rank,
                         threshold=float(np.sort(values)[rank-1]),
                         fwer_upper=float(beta.ppf(P["calibration_confidence"],n+1-rank,rank))))
    write_csv(HERE/(prefix+"guard_thresholds.csv"),rows)
    write_csv(HERE/(prefix+"guard_calibration.csv"),
              [dict(arm=arm,format=fmt,rate=rate,path=i,maximum=v)
               for (arm,fmt,rate),values in maxima.items() for i,v in enumerate(values)])


def replay(phy,packet,retain):
    """Frozen five-node slice, exactly matching the all-node unweighted common-G update."""
    n = len(packet)
    mask = w5.masks(~retain)
    totals = np.einsum("ij,btjd->btid",w5.model.adjacency[w5.nodes],phy.y[:,:T])
    for e,j in enumerate(w5.node_index):
        totals[:,:,j] += retain[:,:,e,None] * packet[:,:,e] - phy.y[:,:T,w5.senders[e]]
    ix = mask[:,:,None]
    force = w5.mv(w5.model.K_lookup[ix,w5.nodes],phy.y[:,:T,w5.nodes]) + w5.mv(w5.model.G_lookup[ix,w5.nodes],totals)
    post = np.zeros((n,len(w5.nodes),2))
    errors = np.zeros((n,T,len(w5.nodes)))
    for k in range(1,T):
        post = w5.mv(w5.model.F_lookup[mask[:,k,None],w5.nodes],post) + force[:,k]
        errors[:,k] = np.square(post-phy.x[:,k,None]).sum(-1)
    return errors


def w5_evaluate(x,out,usable,rate,arm):
    raw = w5.matched(out,x["keys"],w5.ops)
    # Scores see unpruned reports. Non-complete windows never use lost payloads.
    loss_mask = ~usable
    loss_mask[:,0] = False  # slot zero was never transmitted; frozen startup handles it.
    pair = scan(out,x["keys"],raw,loss_mask,rate)
    score,scorable = pair[arm=="w5_single_gap"]
    with (HERE/"inputs/w5_thresholds.csv").open() as f:
        cuts = {(float(r["rate"]),r["arm"]):float(r["threshold"]) for r in csv.DictReader(f)}
    cut = cuts[rate,"single_gap" if arm=="w5_single_gap" else "full"]
    # Invalid slots are zero only as storage. Forecast eligibility enforces a full history.
    candidate_scores = np.where(pair[0][1],raw,0.)
    directions = direction_data(dict(raw=candidate_scores,c=x["codes"],keys=x["keys"],packets=out),cut)
    protect = score >= .4*cut
    alarm = score > cut
    trigger = np.zeros_like(usable)
    trigger[:,1:] = alarm[:,:-1]&protect[:,1:]&usable[:,1:]&pair[0][1][:,:-1]
    state = dict(phy=x["phy"],packets=out,disp=out-x["phy"].y[:,:T,w5.senders],
                 end=T,start=1,health=True,protect=protect|~usable,trigger=trigger,**directions)
    losses,stats = w5.run(state,"OnlineGuard",4.,w5.setup(state))
    loss = np.zeros((N,T,5))
    loss[:,1:] = losses
    retained = usable&~protect
    return loss,retained,alarm,stats[:,0]


def metrics(x,arm,fmt,rate,role,loss,retain,alarm,q,clip,valid,updates,batch):
    start = P["health_start"] if role=="healthy" else x["start"]
    end = start + 12
    attack_loss = loss[:,start:end].mean(2)
    after = loss[:,end:end+12].mean(2)
    raw_y = x["phy"].y[:,:T,w5.senders]
    sl = slice(start,T) if role=="healthy" else slice(start,end+12)
    energy = np.square(q[:,sl]).sum((1,2,3)) / np.square(raw_y[:,sl]).sum((1,2,3))
    range_ratio = np.abs(q[:,sl]).max((1,2,3)) / np.abs(raw_y[:,sl]).max((1,2,3))
    return [dict(role=role,scene=0,
                 path=batch*N+i,arm=arm,format=fmt,rate=rate,onset=start,
                 attack_mse=float(attack_loss[i].mean()),attack_peak=float(attack_loss[i].max()),
                 stop_mse=float(after[i,0]),recovery_mse=float(after[i].mean()),recovery_peak=float(after[i].max()),
                 mse24=float(loss[i,start:end+12].mean()),healthy_mse=float(loss[i,20:T].mean()) if role=="healthy" else "",
                 update_fraction=float(retain[i,sl].mean()),available_fraction=float(valid[i,sl].mean()),
                 attack_full_update=float(retain[i,start:end].mean()),persistent_full_update=float(retain[i,start+1:end].mean()),
                 onset_update=float(retain[i,start].mean()),stop_update=float(retain[i,end].mean()),
                 onset_mse=float(attack_loss[i,0]),
                 alarm_path=int(alarm[i,1:T].any()),scalar_updates=int(updates[i]),
                 transmit_energy_ratio=float(energy[i]),transmit_range_ratio=float(range_ratio[i]),
                 encoded_abs_max=float(np.abs(q[i,sl]).max()),clip_fraction=float(clip[i]))
            for i in range(N)]


def run(role):
    rails = np.load(HERE/"rails.npy")
    with (HERE/"guard_thresholds.csv").open() as f:
        cuts = {(r["arm"],r["format"],float(r["rate"])):float(r["threshold"]) for r in csv.DictReader(f)}
    rows = []
    scene_count = 1 if role=="healthy" else len(P["attack_angles"])*len(P["attack_starts"])
    count = P["healthy_paths"] if role=="healthy" else P["attack_paths_per_scene"]
    for scene in range(scene_count):
        for b in range(count//N):
            x = draw(role,scene,b)
            y = x["phy"].y[:,:T,w5.senders]
            for fmt in FORMATS:
                for arm in ARMS:
                    for rate in RATES:
                        arrived = x["drops"]>=rate
                        arrived[:,0] = False
                        out,valid,q,clip = receive(y,x["attack"],arrived,arm,x["keys"],fmt,rails)
                        if arm.startswith("w5"):
                            loss,kept,alarm,updates = w5_evaluate(x,out,valid,rate,arm)
                        else:
                            sc = local_scores(out,valid,x["phy"].y[:,:T],arm)
                            alarm = sc > cuts[arm,fmt,rate]
                            kept = valid&~alarm
                            loss = replay(x["phy"],out,kept)
                            updates = np.zeros(N,int)
                        records = metrics(x,arm,fmt,rate,role,loss,kept,alarm,q,clip,valid,updates,b)
                        for record in records:
                            record["scene"] = scene
                            record["angle"] = 0 if role=="healthy" else P["attack_angles"][scene//len(P["attack_starts"])]
                        rows.extend(records)
        print(role,"scene",scene,flush=True)
    write_csv(HERE/(role+"_paths.csv"),rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["calibrate","healthy","exact","jitter10"])
    args = ap.parse_args()
    if args.stage=="calibrate":
        calibrate()
    else:
        run(args.stage)
