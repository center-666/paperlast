"""Offline W5 receiver study. Commands: train, then evaluate. Inputs are development-only."""
from pathlib import Path
import os, sys, csv, json, argparse, hashlib
sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import screen as soft
from w5 import model, nodes, receivers, senders, generate, dev, book, keys, study, ops, estimate, digest, validate_inputs

ROOT = OUT.parent
LOCK = OUT/"selection.json"
GRID = (.30,.40,.50,.60,.70)
HARD = {f"hard_{int(round(v*100))}":v for v in GRID}
WEIGHTED = ["A0",*HARD,"zero_one","linear","A1"]
NAMES = ["IID","uniform","weighted"]
SHAPE = (6,128)
RULE = {k:np.array(v) for k,v in json.loads((ROOT/"weights.json").read_bytes()).items()}
BASEFILE = ROOT.parent/"development_records.npz"
with np.load(BASEFILE) as _a:
    CUTS = _a["thresholds"]
SCENES = soft.SCENES

def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def batches(part):
    with (ROOT/"split.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["partition"]==part]
    assert len({(r["scene"],r["path"]) for r in rows})==768
    pairs=sorted({(int(r["scene"]),int(r["batch"])) for r in rows})
    assert len(pairs)==24 and all(sum(i==s for i,b in pairs)==4 for s in range(6))
    return pairs

def fixture():
    with np.load(soft.GEOM) as f:
        out=[]
        for angle,_ in SCENES:
            v=.5*f["unstable_fixture_first3"][list(dev.ANGLES).index(angle)]
            last=np.stack([f[f"unstable_e{e}_D"]@v[-1,e] for e in range(6)])
            out.append(np.concatenate([v,last[None]]))
    return out

def branch_parts(phy,delta,score,cut):
    end=delta.shape[1]
    packets=phy.y[:,:end,senders]+delta
    neighbor=np.einsum("ij,btjd->btid",model.adjacency[nodes],phy.y[:,:end])
    for e,i in enumerate(receivers):
        neighbor[:,:,np.searchsorted(nodes,i)]+=delta[:,:,e]
    local=phy.y[:,:end,nodes]
    def branch(reject):
        m=soft.masks(reject); total=neighbor.copy()
        for e,i in enumerate(receivers):
            total[:,:,np.searchsorted(nodes,i)]-=reject[:,:,e,None]*packets[:,:,e]
        K=model.K_lookup[m[:,:,None],nodes]; G=model.G_lookup[m[:,:,None],nodes]
        return m,soft.mv(K,local)+soft.mv(G,total)
    alarm=score>cut
    chosen=np.stack([e[np.argmax(np.where(alarm[:,:,e],-np.inf,score[:,:,e]),axis=-1)] for e in soft.EDGES],axis=-1)
    z=np.take_along_axis(score,chosen,axis=-1)/cut
    active=(z>=.5)&(z<=1)
    alt=alarm.copy()
    np.put_along_axis(alt,chosen,np.take_along_axis(alt,chosen,axis=-1)|active,axis=-1)
    return branch,branch(alarm),branch(alt),z,chosen,active

def run_receivers(phy,delta,score,cut,start,rules):
    branch,base,alt,z,chosen,active=branch_parts(phy,delta,score,cut)
    output={}
    for key in rules:
        interp=key in ("A1","linear")
        if key in HARD: m,force=branch(score>=cut*HARD[key])
        elif key=="zero_one": m,force=alt
        else: m,force=base
        post=np.zeros((32,5,2)); err=np.zeros((32,5))
        for k in range(1,score.shape[1]):
            current=soft.mv(model.F_lookup[m[:,k,None],nodes],post)+force[:,k]
            if interp and active[:,k].any():
                ix,ni=np.nonzero(active[:,k])
                drop=soft.mv(model.F_lookup[alt[0][:,k,None],nodes],post)+alt[1][:,k]
                d=(current-drop)[ix,ni]
                if key=="linear":
                    beta=np.clip(2*(1-z[ix,k,ni]),0,1)
                else:
                    edge=chosen[ix,k,ni]
                    cat=soft.category(z[ix,k,ni]*soft.CUT,edge,(d*d).sum(-1),RULE["medians"])
                    beta=RULE["A1"][cat]
                current[ix,ni]=drop[ix,ni]+beta[:,None]*d
            if k>=start:
                err+=np.square(current-phy.x[:,k,None]).sum(-1)
            post=current
        output[key]=err/(score.shape[1]-start)
    return output

def healthy(ids,arms,rules,ar):
    res={}; alarms={}
    for arm in arms:
        rows=[]; flags=[]
        for b in ids:
            phy,u=dev.draw_batch(generate,model,"holdout",0,b,32)
            sc=study.exp.receiver.matched(phy.y[:,:,senders],book[keys(u,arm)],ops)
            mx=sc[:,5:].max((1,2))
            np.testing.assert_allclose(mx,ar["health_validation"][32*b:32*(b+1),arm],rtol=1e-12,atol=1e-9)
            flags.extend(mx>CUTS[arm])
            result=run_receivers(phy,np.zeros((32,150,6,2)),sc,CUTS[arm],20,rules)
            # All receivers outside the five touched nodes have identical posteriors.
            world=estimate(model,phy,gate_override=sc>CUTS[arm])
            err=np.square(world.post[:,20:]-phy.x[:,20:,None]).sum(-1).mean(1)
            outsider=np.setdiff1d(np.arange(50),nodes)
            values=[]
            for key in rules:
                cost=result[key]
                if key=="A0":np.testing.assert_allclose(cost,err[:,nodes],atol=1e-9)
                values.append(np.column_stack((cost[:,0],(err[:,outsider].sum(1)+cost.sum(1))/50)))
            rows.append(np.stack(values,axis=1))
        res[arm]=np.concatenate(rows);alarms[arm]=np.array(flags)
    return res,alarms

def affected(part,arm,mult,rules,ar,fx):
    losses=[]; zones=[]; vals=[]; cuts=CUTS[arm]
    for s,b in batches(part):
        onset=SCENES[s][1];end=onset+4
        phy,u=dev.draw_batch(generate,model,"attack",s,b,32)
        c=keys(u,arm)[:,:end]; km=book[c]
        delta=np.zeros((32,end,6,2))
        delta[:,onset:]=soft.mv(km[:,onset:],mult*fx[s][None])
        score=study.exp.receiver.matched(phy.y[:,:end,senders]+delta,km,ops)
        sl=slice(32*b,32*b+32)
        np.testing.assert_array_equal(phy.x[:,onset:end],ar["truth"][s,sl])
        if mult==1:
            np.testing.assert_allclose(score[:,onset:],ar["score"][s,sl,arm],rtol=1e-12,atol=1e-9)
        loss=run_receivers(phy,delta,score,cuts,onset,rules)
        losses.append(np.stack([loss[r].mean(-1) for r in rules],axis=-1))
        if mult==1 and "A0" in rules:
            expected=np.square(ar["post"][s,sl,arm]-ar["truth"][s,sl,:,None]).sum(-1).mean((-1,-2))
            np.testing.assert_allclose(loss["A0"].mean(-1),expected,atol=1e-10,rtol=0)
        vals.append(score[:,onset:]/cuts)
    return np.concatenate(losses).reshape(6,128,len(rules)),np.concatenate(vals).reshape(6,128,4,6)

def boot(v,quant=False):
    # columns are paired policies, axes are scene, physical path, policy.
    rng=np.random.default_rng(2026120451)
    S,N,K=v.shape; accum=[]
    for _ in range(100):
        index=rng.integers(N,size=(200,S,N))
        sample=v[np.arange(S)[None,:,None],index].reshape(200,-1,K)
        accum.append(np.quantile(sample,.99,axis=1) if quant else sample.mean(1))
    return np.concatenate(accum)

def interval(samples):
    return np.quantile(samples,[.025,.975]).tolist()

def training(ar,fx):
    loss,_=affected("train",2,1,WEIGHTED,ar,fx)
    h,alarm=healthy(range(8,16),[2],WEIGHTED,ar); h=h[2][:,:,0]
    bs=boot(loss);hs=boot(h[None]);means=loss.mean((0,1))
    rows=[]
    for i,key in enumerate(WEIGHTED):
        rel=100*(hs[:,i]/hs[:,0]-1);lo,hi=interval(rel)
        rows.append(dict(rule=key,train_J=means[i],critical_relative_pct=100*(h[:,i].mean()/h[:,0].mean()-1),
                         health_ci_low=lo,health_ci_high=hi,eligible=hi<=2))
    allowed=[i for i,r in enumerate(rows) if r["eligible"]]
    best=min(allowed,key=lambda i:means[i])
    contenders=[i for i in allowed if interval(bs[:,i]-bs[:,best])[0]<=0]
    rank=lambda i: (0 if WEIGHTED[i]=="A0" else 1 if WEIGHTED[i] in HARD else {"zero_one":2,"linear":3,"A1":4}[WEIGHTED[i]],means[i])
    selected=WEIGHTED[min(contenders,key=rank)]
    best_hard=min((i for i in allowed if WEIGHTED[i] in HARD),key=lambda i:means[i])
    choice=dict(rule=selected,best_feasible_hard=WEIGHTED[best_hard],smallest_training_J=WEIGHTED[best],
                contenders=[WEIGHTED[i] for i in contenders],grid=GRID,train_batches=batches("train"),
                hash_protocol=digest(OUT/"protocol.md"),hash_split=digest(ROOT/"split.csv"),
                hash_weights=digest(ROOT/"weights.json"),thresholds=CUTS.tolist(),
                hash_development=digest(BASEFILE))
    write_csv("training_candidates.csv",rows)
    np.savez_compressed(OUT/"training_metrics.npz",J=loss,critical=h)
    if LOCK.exists() and json.loads(LOCK.read_bytes())!=json.loads(json.dumps(choice)):
        raise ValueError("Existing selection differs from this training replay.")
    LOCK.write_text(json.dumps(choice,indent=2)+"\n",encoding="utf8")
    print(json.dumps(choice,indent=2))

def evaluate(ar,fx):
    lock=json.loads(LOCK.read_bytes()); chosen=lock["rule"]
    for key,path in [("hash_protocol",OUT/"protocol.md"),("hash_split",ROOT/"split.csv"),("hash_weights",ROOT/"weights.json"),("hash_development",BASEFILE)]:
        assert lock[key]==digest(path)
    results={};healthy_rules=WEIGHTED if chosen in WEIGHTED else ["A0",chosen]
    for arm in range(3):
        rules=healthy_rules if arm==2 else list(dict.fromkeys(["A0",chosen]))
        h,alarms=healthy(range(8),[arm],rules,ar)
        results[f"h{arm}"]=h[arm];results[f"alarm{arm}"]=alarms[arm];results[f"r{arm}"]=np.array(rules)
        for mult in ([.5,1.,2.] if arm==2 else [1.]):
            study_rules=rules if mult==1 else list(dict.fromkeys(["A0",chosen]))
            loss,z=affected("evaluate",arm,mult,study_rules,ar,fx)
            tag=f"{arm}_{mult:g}"
            results["j"+tag]=loss;results["z"+tag]=z;results["r"+tag]=np.array(study_rules)
    results["batches"]=batches("evaluate"); results["cutoffs"]=CUTS
    np.savez_compressed(OUT/"evaluation_paths.npz",**results)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","evaluate"]);args=parser.parse_args()
    validate_inputs()
    assert digest(BASEFILE)==json.loads((ROOT/"replay_checks.json").read_bytes())["hash_input"]
    with np.load(BASEFILE) as f: ar={k:f[k] for k in ["truth","score","post","health_validation","calibration"]}
    np.testing.assert_array_equal([study.cutoff(v)["threshold"] for v in ar["calibration"].T],CUTS)
    (training if args.stage=="train" else evaluate)(ar,fixture())

