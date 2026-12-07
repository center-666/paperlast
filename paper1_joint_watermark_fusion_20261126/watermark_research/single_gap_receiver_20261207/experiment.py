"""Run predeclared healthy calibration and paired W5 receiver evaluations."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import csv
import hashlib
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from types import FunctionType
import numpy as np
from scipy.stats import beta as beta_dist
import frozen as w5
from coverage import HERE, write_csv
from scanner import scan, packed_score, geometry

P = json.loads((HERE/"protocol.json").read_bytes())
RATES = P["dropout_rates"]
ARMS = ("full","single_gap")
N = P["batch_size"]


def seed(role,scene,batch,domain):
    return np.random.SeedSequence([*P["seed_root"],P["roles"][role],scene,batch,domain])


def draw(role,scene,batch):
    health = role in ("calibration","healthy_evaluation")
    start = 20 if health else P["onsets"][scene%2]
    end = 150 if health else start+12
    phy = w5.physical_paths(w5.model,N,seed(role,scene,batch,0))
    rng = np.random.default_rng(seed(role,scene,batch,1))
    c = w5.sample_codes(rng.random((N,150,50))[:,:end,w5.senders],w5.policy)
    keys = w5.book[c]
    disp = np.zeros((N,end,6,2))
    if not health:
        v = w5.initial[scene//2]
        for k in range(start,end):
            disp[:,k] = w5.mv(keys[:,k],v)
            v = w5.mv(w5.D,v)
    packets = phy.y[:,:end,w5.senders] + disp
    raw = w5.matched(packets,keys,w5.ops)
    u = np.random.default_rng(seed(role,scene,batch,2)).random((N,end,6))
    return dict(phy=phy,c=c,keys=keys,disp=disp,packets=packets,raw=raw,u=u,start=start,end=end,health=health)


@lru_cache(None)
def length_scanner():
    # Identical floating-point comparisons and tie handling to the shipped kernel.
    source = (w5.HERE/"projection.c").read_text(encoding="utf-8-sig")
    for old,new in (("double best=0, size_bound=0;","double best=0, size_bound=0; int length=0;"),
                    ("if(score>best) best=score;","if(score>best) {best=score; length=width-j;}"),
                    ("*edges+e]=best;","*edges+e]=length;")):
        assert source.count(old)==1
        source=source.replace(old,new)
    folder = Path(tempfile.gettempdir()) / ("w5_length_"+hashlib.sha256(source.encode()).hexdigest()[:12])
    folder.mkdir(exist_ok=True)
    file = folder/"projection.c"
    if not file.exists():
        file.write_text(source,encoding="utf8")
    assert file.read_text(encoding="utf8")==source
    loader = w5.kernel.__wrapped__
    kernel = lru_cache(None)(FunctionType(loader.__code__,{**loader.__globals__,"HERE":folder}))
    fn = w5.matched
    return FunctionType(fn.__code__,{**fn.__globals__,"kernel":kernel},argdefs=fn.__defaults__)


def direction_data(x, minimum):
    # Precompute only complete previous-data fits that could trigger in either arm.
    # Selection at this point disregards current score: a gap can newly protect it.
    valid = np.zeros_like(x["raw"],bool)
    m = np.zeros_like(x["raw"],np.int8)
    bhat = np.zeros_like(x["packets"])
    cov = np.zeros((*bhat.shape,2))
    p,t,e = np.nonzero(x["raw"][:,8:-1] > minimum)
    t += 9
    if len(p):
        lengths = length_scanner()(x["packets"],x["keys"],w5.ops).astype(np.int8)
        winner = lengths[p,t-1,e]
        for length in np.unique(winner):
            if length<2:
                continue
            sel = winner==length
            a,k,j = p[sel],t[sel],e[sel]
            ix = k[:,None]-8+np.arange(8)
            res,b,c,r,_ = w5.forecast(j,x["c"][a[:,None],ix,j[:,None]],x["c"][a,k,j],
                                       x["packets"][a[:,None],ix,j[:,None]],int(length))
            np.testing.assert_allclose(res,x["raw"][a,k-1,j],atol=2e-8,rtol=5e-8)
            m[a,k,j],valid[a,k,j],bhat[a,k,j],cov[a,k,j] = length,r==2,b,c
    return dict(m=m,valid=valid,bhat=bhat,cov=cov,rho=np.trace(cov,axis1=-2,axis2=-1)/np.trace(w5.R,axis1=-2,axis2=-1))


def evaluate(x,direction,score,usable,complete,drop,cut):
    alarm = score > cut
    protect = score >= cut * P["protection_fraction"]
    trigger = np.zeros_like(alarm)
    trigger[:,1:] = alarm[:,:-1] & protect[:,1:] & ~drop[:,1:]
    # An alarm on seven reports does not make the previous full-data direction available.
    history = np.zeros_like(alarm)
    history[:,1:] = complete[:,:-1]
    y = {**x,**direction,"trigger":trigger & history,"protect":protect | drop}
    loss,stats = w5.run(y,"OnlineGuard",P["rho_max"],w5.setup(y))
    start=x["start"]
    sl=slice(start,start+3)
    alarm_steps=alarm[:,sl]
    first=alarm_steps.any(1)
    period=slice(1,None) if x["health"] else slice(start,None)
    avg=lambda a: a.mean(axis=(1,2))
    cumulative=np.stack([alarm_steps[:,:j+1].any(axis=1).mean(1) for j in range(3)],axis=1)
    return dict(opportunity=usable[:,sl].any(1).mean(1),usable_slots=avg(usable[:,sl]),edge_pod=first.mean(1),
                **{f"edge_pod_t{j}":alarm_steps[:,j].mean(1) for j in range(3)},
                **{f"cum_edge_pod_t{j+1}":cumulative[:,j] for j in range(3)},
                hit_bits=(first*(1<<np.arange(6))).sum(1),path_pod=first.any(1).astype(int),
                mse4=avg(loss[:,:4]),mse12=avg(loss[:,:12]),node0=loss[:,:,0].mean(1),
                path_alarm=alarm[:,period].any(axis=(1,2)).astype(int),
                protection_count=protect[:,period].sum(axis=(1,2)),arrivals=(~drop[:,period]).sum(axis=(1,2)),
                health_withheld_received=(protect[:,period]&~drop[:,period]).sum(axis=(1,2))/np.maximum((~drop[:,period]).sum(axis=(1,2)),1),
                triggers=trigger[:,period].sum(axis=(1,2)),eligible=stats[:,6].astype(int),updated=stats[:,0].astype(int))


def hash_check():
    receipt=json.loads((HERE/"provenance.json").read_bytes())
    for name,digest in receipt["inputs"].items():
        assert hashlib.sha256((HERE/"inputs"/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()==receipt["protocol_sha256"]


def parity():
    x=draw("parity",0,0)
    errors=[]
    rebuilt=0
    arms=scan(x["packets"],x["keys"],x["raw"],x["u"]<0,0)
    for score,_ in arms:
        np.testing.assert_array_equal(score,x["raw"])
    # Payloads of lost packets and of the never-transmitted slot zero must be irrelevant.
    drop=x["u"] < .1
    drop[:,3,:]=True
    drop[:,7,:]=False
    observed=x["packets"].copy()
    observed[drop]=np.nan
    observed[:,0]=np.nan
    poisoned=w5.matched(observed,x["keys"],w5.ops)
    original=scan(x["packets"],x["keys"],x["raw"],drop,.1)
    received=scan(observed,x["keys"],poisoned,drop,.1)
    for (scores,eligible),(check,check_eligible) in zip(original,received):
        np.testing.assert_array_equal(scores,check)
        np.testing.assert_array_equal(eligible,check_eligible)
        assert not eligible[drop].any() and not eligible[:,7].any()
    for edge in range(6):
        for k in range(8,x["end"]):
            report=x["packets"][:,k-7:k+1,edge]
            keys=x["keys"][:,k-7:k+1,edge]
            scores=packed_score(report,keys,edge,0)
            rebuilt += len(scores)
            errors.extend(abs(scores-x["raw"][:,k,edge]))
    assert max(errors)<2e-8
    # Independent SVD oracle for all physical candidate onsets, including a missing onset.
    max_gap=0.
    for e in range(6):
        for lag in range(1,8):
            times,blocks,ha=geometry(e,lag)
            k=x["start"]+2
            ix=k-7+times
            keys=x["keys"][:,ix,e]
            packets=x["packets"][:,ix,e]
            record=np.einsum("jri,bji->br",blocks,packets)
            best=np.zeros(N)
            for onset in range(8):
                sel=times>=onset
                X=(blocks[sel]@(keys[:,sel]@w5.POW[e,times[sel]-onset])).sum(1)
                u,s,_=np.linalg.svd(X,full_matrices=False)
                best=np.maximum(best,((np.einsum("bri,br->bi",u,record)**2)*(s>s[:,:1]*1e-10)).sum(1))
            max_gap=max(max_gap,float(np.max(abs(best-packed_score(packets,keys,e,lag)))))
    assert max_gap<2e-8
    (HERE/"parity.json").write_text(json.dumps(dict(shared_complete_max_error=0.,all_complete_array_elements=x["raw"].size,
                 reconstructed_complete_windows=rebuilt,independently_rebuilt_complete_error=max(errors),
                 gap_svd_oracle_error=max_gap,missing_payload_invariance=True),indent=2))


def calibrate():
    maxima=[]
    for b in range(P["calibration_paths"]//N):
        x=draw("calibration",0,b)
        for rate in RATES:
            arms=scan(x["packets"],x["keys"],x["raw"],x["u"]<rate,rate)
            for arm,(score,_) in zip(ARMS,arms):
                maxima.extend(dict(rate=rate,arm=arm,path=b*N+i,score=v) for i,v in enumerate(score.max(axis=(1,2))))
    write_csv(HERE/"healthy_calibration_maxima.csv",maxima)
    cuts=[]
    for rate in RATES:
        for arm in ARMS:
            values=sorted(r["score"] for r in maxima if r["rate"]==rate and r["arm"]==arm)
            n=len(values)
            ranks=[r for r in range(1,n+1)
                   if beta_dist.ppf(P["threshold_fwer_confidence"],n+1-r,r)
                   <= P["alarm_fwer_target"]]
            rank=min(ranks)
            upper=beta_dist.ppf(P["threshold_fwer_confidence"],n+1-rank,rank)
            cuts.append(dict(rate=rate,arm=arm,n=n,rank=rank,threshold=values[rank-1],
                             calibration_tail=(n+1-rank)/(n+1),one_sided_fwer_upper=upper,
                             confidence=P["threshold_fwer_confidence"]))
    write_csv(HERE/"thresholds.csv",cuts)


def evaluation(role):
    with (HERE/"thresholds.csv").open() as f:
        thresholds={(float(r["rate"]),r["arm"]):float(r["threshold"]) for r in csv.DictReader(f)}
    health=role=="healthy_evaluation"
    size={"healthy_evaluation":P["healthy_evaluation_paths"],"attack_development":P["development_paths_per_scene"],
          "attack_confirmation":P["confirmation_paths_per_scene"]}[role]
    out=[]
    for scene in range(1 if health else 6):
        for b in range(size//N):
            x=draw(role,scene,b)
            direct=direction_data(x,min(*thresholds.values(),P["frozen_threshold"]))
            for rate in RATES:
                drop=x["u"]<rate
                arms=scan(x["packets"],x["keys"],x["raw"],drop,rate)
                for mode in ("calibrated","frozen"):
                    for arm,(score,usable) in zip(ARMS,arms):
                        cut=thresholds[rate,arm] if mode=="calibrated" else P["frozen_threshold"]
                        fields=evaluate(x,direct,score,usable,arms[0][1],drop,cut)
                        out.extend(dict(scene=scene,path=b*N+i,rate=rate,mode=mode,arm=arm,
                                        **{name:a[i] for name,a in fields.items()}) for i in range(N))
        print(role,"scene",scene,flush=True)
    write_csv(HERE/(role+".csv"),out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["parity","calibration","healthy_evaluation","attack_development","attack_confirmation"])
    stage=ap.parse_args().stage
    hash_check()
    if stage=="parity": parity()
    elif stage=="calibration": calibrate()
    else: evaluation(stage)
