"""Paired, four-update W5 development attribution. Reads the existing episode archive."""
from pathlib import Path
import csv
import json
import itertools
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from w5 import dev, model, generate, nodes, receivers, senders, keys, book, validate_inputs, digest
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENES=dev.SCENES
POLICIES=("uniform","weighted")
MASKS=("all_open","U_mask","W_mask","joint_keep")
FIELDS=("single_packet","same_sender_different_steps","different_senders_same_step","different_senders_different_steps")
COLLISION=np.equal.outer(receivers,receivers)&~np.eye(6,dtype=bool)
I,J=np.where(np.triu(COLLISION,1))
H=dev.HERE.parent/"first3_receiver_theory_20261129"/"FROZEN_GEOMETRY.npz"

def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def net_energy(b):
    return np.square(b).sum(axis=-1).mean(axis=-1)

def masks(g):
    return (g*(1<<np.arange(6))).sum(axis=-1)

def propagate(full,gate):
    """Propagate one vector per entry time and edge. Contributions share the same gains."""
    n=len(full)
    past=np.zeros((n,4,6,2))
    terms=np.zeros((n,4,4))
    pair2=pair_instant=None
    for t in range(4):
        row=masks(gate[:,t])
        F=model.F_lookup[row[:,None],receivers]
        G=model.G_lookup[row[:,None],receivers]
        past=(F[:,None]@past[...,None])[...,0]
        past[:,t]=(G@full[:,t,...,None])[...,0]*(~gate[:,t,:,None])
        terms[:,t,0]=np.square(past).sum((1,2,3))/5
        summed=past.sum(1)
        terms[:,t,1]=np.square(summed).sum((1,2))/5-terms[:,t,0]
        terms[:,t,2]=2*(past[:,:,I]*past[:,:,J]).sum((1,2,3))/5
        terms[:,t,3]=2*(summed[:,I]*summed[:,J]).sum((1,2))/5-terms[:,t,2]
        direct=np.stack([summed[:,receivers==node].sum(1) for node in nodes],axis=1)
        np.testing.assert_allclose(terms[:,t].sum(-1),net_energy(direct),atol=2e-13)
        if t==1:
            pair2=2*(past[:,0]*past[:,1]).sum(-1)
            pair_instant=past[:,:2].copy()
    return terms,pair2,pair_instant

def stats(values,cut):
    x=np.sort(values,axis=-2)
    k=int(np.ceil(x.shape[-2]*.05))
    ps=np.quantile(x,[.95,.99],axis=-2)
    return np.stack([x.mean(-2),ps[0],ps[1],x[...,-k:,:].mean(-2),(x>cut).mean(-2)],axis=-2)

def resample(values,cut,cluster,rep=20000):
    """Physical paths paired across algorithms. Never resample links/nodes independently."""
    x=values.reshape(6,256//cluster,cluster,-1)
    rng=np.random.default_rng(2026120408)
    sims=[]
    for start in range(0,rep,125):
        idx=rng.integers(x.shape[1],size=(min(125,rep-start),6,x.shape[1]))
        y=x[np.arange(6)[None,:,None],idx].reshape(len(idx),1536,2)
        simul=stats(y,cut)
        sims.append(simul[...,1]-simul[...,0])
    return np.quantile(np.concatenate(sims),[.025,.975],axis=0).T

def mean_interval(diff):
    x=np.asarray(diff).reshape(6,8,32,-1).mean(2)
    rng=np.random.default_rng(2026120411)
    samples=[]
    for _ in range(100):
        idx=rng.integers(8,size=(200,6,8))
        samples.append(x[np.arange(6)[None,:,None],idx].mean((1,2)))
    return np.quantile(np.concatenate(samples),[.025,.975],axis=0).T

def update(phy,k,previous,events,gates):
    # Same innovation form as frozen aggregate implementation. Only five receiving nodes update here.
    predict=previous@model.A.T
    mask=masks(gates)
    K=model.K_lookup[mask[:,None],nodes]; G=model.G_lookup[mask[:,None],nodes]
    local=phy.y[:,k,nodes]-(model.H[nodes]@predict[...,None])[...,0]
    aggregate=np.einsum("ij,bjd->bid",model.adjacency[nodes],phy.y[:,k])
    aggregate-=(model.neighbor_Hsum[nodes]@predict[...,None])[...,0]
    for e,(receiver,sender) in enumerate(model.links):
        n=int(np.searchsorted(nodes,receiver))
        innovation=phy.y[:,k,sender]-(model.H[sender]@predict[:,n,:,None])[...,0]
        aggregate[:,n]+=np.where(gates[:,e,None],-innovation,events[:,e])
    return predict+(K@local[...,None])[...,0]+(G@aggregate[...,None])[...,0]

def main():
    validate_inputs()
    path=OUT.parent/"development_records.npz"
    assert digest(path)==json.loads((OUT.parent/"replay_check.json").read_bytes())["records_sha256"]
    with np.load(path) as ar:
        code=ar["code"][:,:,1:]; post=ar["post"][:,:,1:]; ref=ar["post_clean"][:,:,1:]; truth=ar["truth"]
        thresholds=ar["thresholds"][1:]; score=ar["score"][:,:,1:]; gate=score>thresholds[None,None,:,None,None]
        clean=ar["clean_score"][:,:,1:]>thresholds[None,None,:,None,None]
    observed=net_energy(post-ref); D=observed.sum(-1); mse=net_energy(post-truth[:,:,None,:,None,:])
    n=1536
    flat=D.reshape(n,2)
    cut=.20  # fixed common rounded development threshold, in D4 units
    empirical=stats(flat,cut); metric=("mean","P95","P99","top_5pct_mean","above_0p20")
    q99=empirical[2]
    tail=D>=q99
    union=tail.any(-1)
    intervals=resample(D,cut,1)
    batch_intervals=resample(D,cut,32)
    write("tail_metrics.csv",[dict(metric=k,U=u,W=w,difference=w-u,ci_low=lo,ci_high=hi,batch_ci_low=bl,batch_ci_high=bh)
        for k,(u,w),(lo,hi),(bl,bh) in zip(metric,empirical,intervals,batch_intervals)])
    terms=np.zeros((6,256,4,2,4,4)); cross2=np.zeros((6,256,4,2,6))
    second_post=np.empty((6,256,2,2,6,4,2))
    prefix_alarm=np.zeros((6,256,2,6),bool)
    # Controlled four-world tests below directly rerun posterior updates for healthy, first,
    # second and joint input. All six sources are isolated before comparing vectors.
    raw_replay_error=joint_residual=actual_error=temporal_error=0.
    # Realized 2x2 key-by-gate factorial. Each gate donor supplies its attacked and clean history.
    worlds=np.zeros((6,256,2,2,4))
    conditional=np.zeros_like(worlds)  # both clean and perturbed use attacked donor mask
    gate_only_energy=np.zeros_like(observed)
    toggle=np.zeros((6,256,2,4,6,2)) # force opposite current action: fixed horizon D4 and actual SSE delta
    with np.load(H) as geom:
        fixture=geom["unstable_fixture_first3"]
        for s,(angle,onset) in enumerate(SCENES):
            idx=list(dev.ANGLES).index(angle)
            first3=fixture[idx]*.5
            fourth=np.stack([geom[f"unstable_e{e}_D"]@first3[-1,e] for e in range(6)])
            disturbance=np.concatenate([first3,fourth[None]])
            for b in range(8):
                sl=slice(b*32,(b+1)*32)
                phy,u=dev.draw_batch(generate,model,"attack",s,b,32)
                np.testing.assert_array_equal(phy.x[:,onset:onset+4],truth[s,sl])
                inputs=[]; prehistory=[]
                for arm in range(2):
                    c=keys(u,arm+1)
                    np.testing.assert_array_equal(c[:,onset:onset+4],code[s,sl,arm])
                    inputs.append((book[c[:,onset:onset+4]]@disturbance[...,None])[...,0])
                    # Prefix is unaffected. Use actual healthy prefix decisions for each donor.
                    from w5 import ops,study
                    sc=study.exp.receiver.matched(phy.y[:,:onset,senders],book[c[:,:onset]],ops)
                    prefix_alarm[s,sl,arm]=sc[:,-1]>thresholds[arm]
                    prev=np.zeros((32,5,2)); zero=np.zeros((32,6,2))
                    for k in range(1,onset):
                        prev=update(phy,k,prev,zero,sc[:,k]>thresholds[arm])
                    prehistory.append(prev)
                for mi,branch in enumerate([np.zeros_like(gate[s,sl,0]),gate[s,sl,0],gate[s,sl,1],
                                            gate[s,sl,0]|gate[s,sl,1]]):
                    for arm in range(2):
                        de=inputs[arm]; z,pair,vectors=propagate(de,branch)
                        terms[s,sl,mi,arm]=z;cross2[s,sl,mi,arm]=pair
                        if mi==0 or mi==3:
                            # Shared no-injection initial estimate: U clean prefix for both.
                            start=prehistory[0]; zero=np.zeros_like(de[:,0])
                            healthy1=update(phy,onset,start,zero,branch[:,0])
                            healthy2=update(phy,onset+1,healthy1,zero,branch[:,1])
                            for e,node in enumerate(receivers):
                                v1=zero.copy();v2=zero.copy()
                                v1[:,e]=de[:,0,e];v2[:,e]=de[:,1,e]
                                first1=update(phy,onset,start,v1,branch[:,0])
                                only1=update(phy,onset+1,first1,zero,branch[:,1])-healthy2
                                only2=update(phy,onset+1,healthy1,v2,branch[:,1])-healthy2
                                both=update(phy,onset+1,first1,v2,branch[:,1])-healthy2
                                j=np.searchsorted(nodes,node)
                                second_post[s,sl,int(mi==3),arm,e]=np.stack(
                                    [healthy2[:,j],healthy2[:,j]+only1[:,j],healthy2[:,j]+only2[:,j],
                                     healthy2[:,j]+both[:,j]],axis=1)
                                joint_residual=max(joint_residual,float(abs(both-only1-only2).max()))
                                raw_replay_error=max(raw_replay_error,float(abs(only1[:,j]-vectors[:,0,e]).max()),
                                                       float(abs(only2[:,j]-vectors[:,1,e]).max()))
                            # All four one-step inputs independently replayed and summed, including
                            # the receiving node with two monitored inbound links.
                            base=start.copy(); single=[start.copy() for _ in range(4)]; all4=start.copy()
                            for t in range(4):
                                base=update(phy,onset+t,base,zero,branch[:,t])
                                all4=update(phy,onset+t,all4,de[:,t],branch[:,t])
                                single=[update(phy,onset+t,v,de[:,t] if t==i else zero,branch[:,t])
                                        for i,v in enumerate(single)]
                                temporal_error=max(temporal_error,float(abs(sum(v-base for v in single)-(all4-base)).max()))
                                np.testing.assert_allclose(net_energy(all4-base),z[:,t].sum(-1),atol=2e-10)
                for donor in range(2):
                    g=gate[s,sl,donor]
                    for arm in range(2):
                        de=inputs[arm]; actual=prehistory[donor].copy(); blank=actual.copy()
                        for t in range(4):
                            actual=update(phy,onset+t,actual,de[:,t],g[:,t])
                            blank=update(phy,onset+t,blank,np.zeros_like(de[:,t]),g[:,t])
                            worlds[s,sl,arm,donor,t]=net_energy(actual-ref[s,sl,donor,t])
                            conditional[s,sl,arm,donor,t]=net_energy(actual-blank)
                            if arm==donor:
                                gate_only_energy[s,sl,donor,t]=net_energy(blank-ref[s,sl,donor,t])
                                actual_error=max(actual_error,float(abs(actual-post[s,sl,arm,t]).max()))
                                np.testing.assert_allclose(conditional[s,sl,arm,donor,t],terms[s,sl,donor+1,arm,t].sum(-1),atol=1e-10)
                    # Intervene on one action at one time; all later scores and gate decisions
                    # and external physical measurements are held as observed.
                    for t in range(4):
                        for e in range(6):
                            cur=(prehistory[donor] if t==0 else post[s,sl,donor,t-1]).copy()
                            for j in range(t,4):
                                mask=g[:,j].copy()
                                if j==t:mask[:,e]=~mask[:,e]
                                cur=update(phy,onset+j,cur,inputs[donor][:,j],mask)
                                toggle[s,sl,donor,t,e,0]+=net_energy(cur-ref[s,sl,donor,j])-observed[s,sl,donor,j]
                                toggle[s,sl,donor,t,e,1]+=net_energy(cur-truth[s,sl,j,None,:])-mse[s,sl,donor,j]
            print(f"Replayed {s+1}/6",flush=True)
    errors=dict(first_or_second_vs_linear=raw_replay_error,four_world_superposition=joint_residual,
                all_four_single_step_inputs=temporal_error, actual_vs_upstream_post=actual_error)
    assert max(errors.values())<1e-10,errors
    np.testing.assert_allclose(worlds[:,:,0,0],observed[:,:,0],atol=1e-10)
    np.testing.assert_allclose(worlds[:,:,1,1],observed[:,:,1],atol=1e-10)
    total=terms.sum(axis=-1)
    direct_rows=[]
    for mi,label in enumerate(MASKS):
        valid=(~gate[:,:,:,0]&~gate[:,:,:,1]).all(2) if mi==3 else None
        if mi in [1,2]: valid=~(gate[:,:,mi-1,0]|gate[:,:,mi-1,1])
        if mi==0:valid=np.ones_like(gate[:,:,0,0])
        for col,name in enumerate(FIELDS+("total",)):
            v=(terms[:,:,mi,:,:,col] if col<4 else total[:,:,mi])
            e=v.sum(-1); lo,hi=mean_interval(e[:,:,1]-e[:,:,0])[0]
            direct_rows.append(dict(mask=label,term=name,U=e[:,:,0].mean(),W=e[:,:,1].mean(),
                      difference=(e[:,:,1]-e[:,:,0]).mean(),ci_low=lo,ci_high=hi,
                      **{f"step{t+1}_diff":(v[:,:,1,t]-v[:,:,0,t]).mean() for t in range(4)}))
    write("direct_decomposition.csv",direct_rows)
    key=.5*((worlds[:,:,1,0]-worlds[:,:,0,0])+(worlds[:,:,1,1]-worlds[:,:,0,1]))
    branch=.5*((worlds[:,:,0,1]-worlds[:,:,0,0])+(worlds[:,:,1,1]-worlds[:,:,1,0]))
    np.testing.assert_allclose(key+branch,observed[:,:,1]-observed[:,:,0],atol=3e-10)
    dq=D[:,:,1]-D[:,:,0]
    # All 30 union paths. First persistent crossing in *cumulative* excess;
    # also return max-increase step. No attribution by mere co-occurrence.
    flip=gate[:,:,0]!=gate[:,:,1]
    gain_diff=key.sum(-1); gate_diff=branch.sum(-1)
    e_steps=observed[:,:,1]-observed[:,:,0]
    gap=e_steps.cumsum(-1)
    rec=np.zeros_like(gate)
    rec[:,:,:,1:]=gate[:,:,:,:-1]&~gate[:,:,:,1:]
    rec_first=prefix_alarm&~gate[:,:,:,0]
    rows=[]; actions=[]
    for s,p in np.argwhere(union):
        worsening=dq[s,p]>0
        sign=1 if worsening else -1
        same_side=sign*gap[s,p]>1e-12
        persistent=next((t for t in range(4) if np.all(same_side[t:])),3)
        peak=np.argmax(e_steps[s,p]*sign)
        entry=dict(scene=s,path=p,angle=SCENES[s][0],onset=SCENES[s][1],in_U=tail[s,p,0],in_W=tail[s,p,1],
             D_U=D[s,p,0],D_W=D[s,p,1],delta=dq[s,p],signed_key=gain_diff[s,p],signed_branch=gate_diff[s,p],
             open_delta=total[s,p,0,1].sum()-total[s,p,0,0].sum(),
             persistent_sign_step=persistent+1,peak_step=peak+1,W_readmitted=int(rec[s,p,1].sum()),
             W_readmission_harmful=int(((toggle[s,p,1,:,:,0]<-1e-12)&rec[s,p,1]).sum()),
             peak_gate_disagreements=int(flip[s,p,peak].sum()))
        rows.append(entry)
        for t,e,a in itertools.product(range(4),range(6),range(2)):
            ni=np.searchsorted(nodes,receivers[e])
            actions.append(dict(scene=s,path=p,step=t+1,edge=e,receiver=receivers[e],policy=POLICIES[a],
                  received=int(not gate[s,p,a,t,e]),healthy_kept=int(not clean[s,p,a,t,e]),
                  readmitted=int(rec[s,p,a,t,e]),score=score[s,p,a,t,e],
                  node_displacement=np.square(post[s,p,a,t,ni]-ref[s,p,a,t,ni]).sum(),
                  node_actual_sq_error=np.square(post[s,p,a,t,ni]-truth[s,p,t]).sum(),
                  step_D=observed[s,p,a,t],cum_W_minus_U=gap[s,p,t],key_effect=key[s,p,t],branch_effect=branch[s,p,t],
                  toggle_D4_change=toggle[s,p,a,t,e,0],toggle_fourstep_MSE_change=toggle[s,p,a,t,e,1]/4))
    write("tail_paths.csv",rows); write("tail_packet_actions.csv",actions)
    np.savez_compressed(OUT/"four_update_decomposition.npz",actual=observed,actual_mse=mse,terms=terms,
        pair2=cross2,second_post=second_post,worlds=worlds,conditional=conditional,toggle=toggle,
        gate=gate,readmit=rec,readmit_from_healthy_prefix=rec_first,gate_only_energy=gate_only_energy,union=union)
    groups={}
    for name,sel in [("all",np.ones_like(union)),("union",union),("worse_tail",union&(dq>0)),("better_tail",union&(dq<0)),
                     ("all_improved",dq < -1e-10),("all_worsened",dq>1e-10),("unchanged",abs(dq)<=1e-10)]:
        if not sel.any():continue
        groups[name]=dict(n=int(sel.sum()),key=gain_diff[sel].mean(),gate=gate_diff[sel].mean(),
            delta=dq[sel].mean(),W_readmit_paths=int(rec[:,:,1].any((-2,-1))[sel].sum()),
            open_worse=int(((total[:,:,0,1]-total[:,:,0,0]).sum(-1)[sel]>1e-10).sum()),
            w_rejection_opportunity=int(((toggle[:,:,1,:,:,0]<-1e-10)&gate[:,:,1]).any((-1,-2))[sel].sum()))
    pair_summary={}
    for m,label in enumerate(MASKS):
        active=np.ones_like(gate[:,:,0,0]) if m==0 else (~(gate[:,:,m-1,0]|gate[:,:,m-1,1]) if m<=2 else (~(gate[:,:,:,0]|gate[:,:,:,1])).all(2))
        q=cross2[:,:,m]
        u=q[:,:,0][active]; w=q[:,:,1][active]
        pair_summary[label]=dict(episodes=len(u),U=u.mean(),W=w.mean(),delta=(w-u).mean(),
                   negative_U=(u<-1e-12).mean(),negative_W=(w<-1e-12).mean())
    ci=mean_interval(np.stack([gain_diff,gate_diff],axis=-1))
    results=dict(replay_errors=errors,tail_size=tail.sum((0,1)).tolist(),shared_tail=int(tail.all(-1).sum()),
        by_scene=union.sum(1).tolist(),groups=groups,pair2=pair_summary,factor_ci=ci.tolist(),
        prefix_readmissions_all_W=int(rec_first[:,:,1].any(-1).sum()),
        prefix_readmissions_worse_tail_W=int(rec_first[:,:,1].any(-1)[union&(dq>0)].sum()),
        input_hash=digest(path),geometry_hash=digest(H))
    (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    make_figure(D,union,dq,gain_diff,gate_diff)
    print(json.dumps(results,indent=2))

def make_figure(D,union,diff,key,gate):
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.9),layout="constrained")
    vals=np.sort(D.reshape(-1,2),axis=0); rates=100*np.arange(1536,0,-1)/1536
    for i,(name,col) in enumerate(zip(POLICIES,["#606d80","#116899"])):
        axs[0].step(vals[:,i],rates,where="pre",color=col,label=name)
    axs[0].set(xlabel="Four-update displacement energy",ylabel="Paths at or above threshold (%)",
               yscale="log",xlim=(.16,.30),ylim=(.05,40))
    axs[0].axhline(1,ls=":",c="#888888");axs[0].legend()
    axs[1].scatter(key[union],gate[union],c=np.where(diff[union]>0,"#bb5c1c","#116899"),s=21)
    scale=max(abs(key[union]).max(),abs(gate[union]).max())*1.06
    axs[1].plot([-scale,scale],[scale,-scale],ls=":",c="#777777")
    axs[1].axvline(0,c="#999999",lw=.6);axs[1].axhline(0,c="#999999",lw=.6)
    axs[1].set(xlabel="Rotation contribution (weighted minus uniform)",
               ylabel="Gate and reference contribution",title="Union of the two upper 1% tails",xlim=(-scale,scale),ylim=(-scale,scale))
    for ax in axs:ax.grid(alpha=.16)
    fig.savefig(OUT/"upper_tail_attribution.pdf");plt.close(fig)

if __name__=="__main__":
    main()

