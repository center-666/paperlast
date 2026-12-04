"""Route A, fixed development split and receiver-side interpolation."""
from pathlib import Path
import os
import sys
import json
import csv
sys.dont_write_bytecode=True
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from w5 import (dev, model, study, ops, generate, nodes, receivers, senders, keys, book,
                validate_inputs, digest, summary)

CUT=summary["thresholds"]["schedule_phi90"]["threshold"]
EDGES=[np.flatnonzero(receivers==node) for node in nodes]
GEOM=dev.HERE.parent/"first3_receiver_theory_20261129"/"FROZEN_GEOMETRY.npz"
SCENES=dev.SCENES
SPLIT=np.array([r[:4] for r in np.random.default_rng(2026120417).random((6,8)).argsort(axis=1)])
# argsort IID continuous uniforms is a uniform random permutation.
ARMS=("A0","A1","A2","placebo")
NODES=np.arange(len(nodes))

def save_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def mv(a,x):
    return (a@x[...,None])[...,0]

def masks(reject):
    return (reject*(1<<np.arange(6))).sum(axis=-1)

def lookup(mask):
    return (model.K_lookup[mask[:,None],nodes],model.G_lookup[mask[:,None],nodes],
            model.F_lookup[mask[:,None],nodes])

def category(score,edge,size,medians):
    band=np.clip(np.floor((score/CUT-.5)*6).astype(int),0,2)
    return (edge*3+band)*2+(size>medians[edge])

def weights(rule,policy,score,edge,size,history,placebo):
    c=category(score,edge,size,rule["medians"])
    if policy in ("A1","pooled"):
        return rule[policy][c]
    if policy=="score_only_matched":
        tag=(score[:,None]>rule["fine_score_cuts"][c]).sum(axis=1)
        return rule[policy][3*c+tag]
    tag=history if policy=="A2" else placebo
    return rule[policy][3*c+tag]

def prepare(physical,codes,decoded_delta,end,placebo):
    """Inputs to the receiver are decoded measurements, realized keys and the plant model."""
    packets=physical.y[:,:end,senders]+decoded_delta
    score=study.exp.receiver.matched(packets,book[codes[:,:end]],ops)
    reject=score>CUT
    choose=np.stack([e[np.argmax(np.where(reject[:,:,e],-np.inf,score[:,:,e]),axis=2)]
                     for e in EDGES],axis=-1)
    chosen_score=np.take_along_axis(score,choose,axis=-1)
    eligible=(chosen_score>=CUT/2)&(chosen_score<=CUT)
    # The scanner starts at step five. Earlier zero scores pass the original gates.
    alternate=reject.copy()
    np.put_along_axis(alternate,choose,
                      np.take_along_axis(reject,choose,axis=-1)|eligible,axis=2)
    history=np.zeros_like(codes[:,:end],dtype=np.int8)
    opposite=np.diff(codes[:,:end].astype(int),axis=1)%4==2
    history[:,2:]=opposite[:,:-1].astype(np.int8)+opposite[:,1:].astype(np.int8)
    tags=np.take_along_axis(history,choose,axis=-1)
    placebo=np.take_along_axis(placebo,choose,axis=-1)
    # For each node the unweighted neighbor sum includes the decoded monitored channels.
    neighbor_sum=np.einsum("ij,btjm->btim", model.adjacency[nodes],physical.y[:,:end])
    for e,receiver in enumerate(receivers):
        neighbor_sum[:,:,np.searchsorted(nodes,receiver)]+=decoded_delta[:,:,e]
    local=physical.y[:,:end,nodes]
    def branch(gates):
        neighbor=neighbor_sum.copy()
        for e,receiver in enumerate(receivers):
            neighbor[:,:,np.searchsorted(nodes,receiver)]-=gates[:,:,e,None]*packets[:,:,e]
        ix=masks(gates)
        K=model.K_lookup[ix[:,:,None],nodes]; G=model.G_lookup[ix[:,:,None],nodes]
        # post = F post_previous + K local + G neighbor_sum
        forcing=mv(K,local)+mv(G,neighbor)
        return ix,forcing
    keep,keep_term=branch(reject); drop,drop_term=branch(alternate)
    return dict(keep=keep,drop=drop,keep_term=keep_term,drop_term=drop_term,
                edge=choose,score=chosen_score,eligible=eligible,tags=tags,placebo=placebo,
                all_score=score,reject=reject)

def replay(prep,truth,start,policy,rule=None,diagnose=False):
    b,end=truth.shape[:2]
    post=np.zeros((b,5,2))
    hist=np.empty((b,end,5,2)); hist[:,0]=post
    rows=[]; count=0; beta_total=0.; nsoft=0
    for k in range(1,end):
        keep=mv(model.F_lookup[prep["keep"][:,k,None],nodes],post)+prep["keep_term"][:,k]
        active=prep["eligible"][:,k]
        if active.any() and (policy!="A0" or (diagnose and k>=start)):
            drop=mv(model.F_lookup[prep["drop"][:,k,None],nodes],post)+prep["drop_term"][:,k]
            path,ni=np.nonzero(active)
            diff=(keep-drop)[path,ni]
            size=np.square(diff).sum(-1)
            sc=prep["score"][path,k,ni]
            edge=prep["edge"][path,k,ni]
            tag=prep["tags"][path,k,ni]; pseudo=prep["placebo"][path,k,ni]
            if diagnose and k>=start:
                err0=drop[path,ni]-truth[path,k]
                inner=(err0*diff).sum(-1)
                endpoint=np.square(keep[path,ni]-truth[path,k]).sum(-1)-np.square(err0).sum(-1)
                np.testing.assert_allclose(endpoint,2*inner+size,atol=3e-10)
                rows.append(np.column_stack([path,edge,sc,size,tag,pseudo,inner,np.full(len(path),k-start)]))
            if policy!="A0":
                beta=weights(rule,policy,sc,edge,size,tag,pseudo)
                keep[path,ni]=drop[path,ni]+beta[:,None]*diff
                if k>=start:
                    beta_total+=float(beta.sum()); count+=len(beta); nsoft+=int((beta<1-1e-12).sum())
        post=keep;hist[:,k]=post
    return hist,rows,[count,nsoft,beta_total]

def fit(events):
    # Columns: local path, edge, score, |d|², history, placebo, e_drop·d, step, world, scene, path ID.
    edge=events[:,1].astype(int); size=events[:,3]; inner=events[:,6]
    med=np.array([np.median(size[edge==e]) for e in range(6)])
    c=category(events[:,2],edge,size,med)
    def solve(c,n,prior,fallback_scale):
        counts=np.bincount(c,minlength=n)
        den=np.bincount(c,weights=size,minlength=n); num=np.bincount(c,weights=-inner,minlength=n)
        scale=np.divide(den,counts,out=np.copy(fallback_scale),where=counts>0)
        regular=20*scale
        beta=np.divide(num+regular*prior,den+regular,out=prior.copy(),where=(den+regular)>0)
        return np.clip(beta,0,1),scale
    a,scale=solve(c,36,np.ones(36),np.ones(36)*size.mean())
    result=dict(medians=med,A1=a)
    for label,col in [("A2",4),("placebo",5)]:
        result[label],_=solve(3*c+events[:,col].astype(int),108,a.repeat(3),scale.repeat(3))
    return result

def make_batch(s,b,healthy,fixture):
    purpose="holdout" if healthy else "attack"
    physical,u=dev.draw_batch(generate,model,purpose,0 if healthy else s,b,32)
    codes=keys(u,2)
    onset=SCENES[s][1] if not healthy else 20
    end=onset+4 if not healthy else 150
    delta=np.zeros((32,end,6,2))
    pseudo=np.random.default_rng(np.random.SeedSequence([715920,int(healthy),s,b])).binomial(
        2,dev.COMMON_OPPOSITE,size=(32,end,6))
    clean=prepare(physical,codes,delta,end,pseudo)
    if healthy:
        return physical.x[:,:end],clean,None,codes
    delta[:,onset:end]=mv(book[codes[:,onset:end]],fixture[s][None])
    return physical.x[:,:end],clean,prepare(physical,codes,delta,end,pseudo),codes

def events_for(rows,s,b,world):
    if not rows:return np.empty((0,11))
    v=np.concatenate(rows)
    return np.column_stack([v,np.full(len(v),world),np.full(len(v),s),32*b+v[:,0]])

def main():
    validate_inputs()
    ar_path=OUT.parent/"development_records.npz"
    assert digest(ar_path)==json.loads((OUT.parent/"replay_check.json").read_bytes())["records_sha256"]
    with np.load(GEOM) as gm:
        fixture=[]
        for angle,_ in SCENES:
            first=gm["unstable_fixture_first3"][list(dev.ANGLES).index(angle)]*.5
            fourth=[gm[f"unstable_e{e}_D"]@first[-1,e] for e in range(6)]
            fixture.append(np.concatenate([first,np.asarray(fourth)[None]]))
    with np.load(ar_path) as f:
        original={name:f[name] for name in ["post","post_clean","truth","code","score","clean_score","thresholds","health_validation","open_edge","first"]}
    assert CUT==original["thresholds"][2]
    split=[dict(scene=s,path=p,batch=p//32,partition="train" if p//32 in SPLIT[s] else "evaluate")
           for s in range(6) for p in range(256)]
    save_csv("split.csv",split)
    events={}; max_post=0.; max_score=0.
    for partition in ("train","evaluate"):
        chunks=[]
        if partition=="evaluate":
            rules=fit(events["train"])
            (OUT/"weights.json").write_text(json.dumps({k:v.tolist() for k,v in rules.items()},indent=2)+"\n")
            out=[]; trajectories=[]; score_flags=[]; high_miss=[]
        for s,(_,onset) in enumerate(SCENES):
            for b in range(8):
                if (b in SPLIT[s]) != (partition=="train"): continue
                sl=slice(32*b,32*(b+1))
                truth,clean,inj,codes=make_batch(s,b,False,fixture)
                np.testing.assert_array_equal(codes[:,onset:onset+4],original["code"][s,sl,2])
                np.testing.assert_array_equal(truth[:,onset:],original["truth"][s,sl])
                branches=(clean,inj)
                baselines=[]
                for j,prep in enumerate(branches):
                    compare_score=original[("clean_score","score")[j]][s,sl,2]
                    max_score=max(max_score,float(abs(prep["all_score"][:,onset:]-compare_score).max()))
                    hist,rr,_=replay(prep,truth,onset,"A0",diagnose=True)
                    base=hist[:,onset:]
                    compare_post=original[("post_clean","post")[j]][s,sl,2]
                    max_post=max(max_post,float(abs(base-compare_post).max()))
                    baselines.append(base)
                    chunks.append(events_for(rr,s,b,j))
                if partition=="train":continue
                track=[]
                for ai,label in enumerate(ARMS):
                    if ai:
                        hc,_,_=replay(clean,truth,onset,label,rules)
                        hi,_,actions=replay(inj,truth,onset,label,rules)
                        pc,pi=hc[:,onset:],hi[:,onset:]
                    else:
                        pc,pi=baselines; actions=[0,0,0]
                    track.append([pi,pc])
                    accepted=~inj["reject"][:,onset:]
                    opportunities=inj["eligible"][:,onset:].sum()
                    out.append(dict(scene=s,batch=b,policy=label,opportunities=int(opportunities),accepted=int(accepted.sum()),
                                    changed=int(actions[1]),sum_beta=float(actions[2]) if ai else int(opportunities)))
                trajectories.append((s,b,np.stack(track,axis=0)))
                early=inj["reject"][:,onset:onset+3].any(1)
                score_flags.append(early)
                # Gray-zone lead diagnostic remains an offline descriptor, independent of rules.
                high_miss.append([original["open_edge"][s,sl,2].sum(axis=1),early,
                                  inj["all_score"][:,onset:onset+2].max(1)])
        events[partition]=np.concatenate(chunks)
        print(partition,len(events[partition]),"decision observations",flush=True)
    pairs=np.array([(s,b) for s,b,_ in trajectories])
    tr=np.stack([v for _,_,v in trajectories])
    truth=np.stack([original["truth"][s,32*b:32*(b+1)] for s,b in pairs])
    # (batch,policy,world,path,time,node,xy)
    np.savez_compressed(OUT/"screen_paths.npz",fit_events=events["train"],eval_events=events["evaluate"],
        batch_ids=pairs,post=tr,truth=truth,early_by_edge=np.stack(score_flags),
        potential=np.stack([v[0] for v in high_miss]),early_max2=np.stack([v[2] for v in high_miss]))
    save_csv("fusion_actions.csv",out)
    rows=[];full_mse=[]
    for b in range(8):
        truth,clean,_,_=make_batch(0,b,True,fixture)
        rawmax=clean["all_score"][:,5:].max((1,2))
        np.testing.assert_array_equal(rawmax,original["health_validation"][32*b:32*(b+1),2])
        p=[]
        for arm in ARMS:
            y,_,_=replay(clean,truth,20,arm,rules)
            p.append(np.square(y[:,20:]-truth[:,20:,None,:]).sum(-1).mean(1))
        full_mse.append(np.stack(p,axis=1))
        rows.extend(dict(path=32*b+i,whole_path_alarm=int(m>CUT)) for i,m in enumerate(rawmax))
    save_csv("healthy_alarms.csv",rows)
    np.save(OUT/"healthy_node_mse.npy",np.concatenate(full_mse))
    assert max_post<1e-10 and max_score<1e-10
    print("A0 maximum posterior and score replay differences",max_post,max_score,flush=True)
    (OUT/"replay_checks.json").write_text(json.dumps(dict(max_post=max_post,max_score=max_score,threshold=CUT,
        hash_input=digest(ar_path),hash_protocol=digest(OUT/"protocol.md"),hash_rule=digest(OUT/"weights.json"),
        critical_node=int(nodes[0]),health_paths=256,fit_paths=768,evaluation_paths=768,
        previous_health_hits=int((original["health_validation"][:,2]>CUT).sum())),indent=2)+"\n")

if __name__=="__main__":
    main()

