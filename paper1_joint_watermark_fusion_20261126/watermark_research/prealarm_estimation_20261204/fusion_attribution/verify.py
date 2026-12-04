"""Read back the stored counterfactual worlds, including case and tail counts."""
from pathlib import Path
import csv
import json
import numpy as np

base=Path(__file__).resolve().parent

def load_rows(name):
    with (base/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    z=np.load(base/"four_update_decomposition.npz")
    ref=np.load(base.parent/"development_records.npz")
    damage=((ref["post"][:,:,1:]-ref["post_clean"][:,:,1:])**2).sum(-1).mean(-1)
    np.testing.assert_allclose(z["actual"],damage)
    D=damage.sum(-1)
    delta=D[:,:,1]-D[:,:,0]
    q=np.quantile(D,.99,axis=(0,1))
    union=(D>=q).any(-1); worse=union&(delta>0)
    assert union.sum()==30 and worse.sum()==15
    np.testing.assert_array_equal(union,z["union"])
    worlds=z["worlds"]; np.testing.assert_allclose(worlds[:,:,1,1]-worlds[:,:,0,0],damage[:,:,1]-damage[:,:,0],atol=3e-10)
    terms=z["terms"].sum(-1)
    for a in range(2):
        for donor in range(2):
            np.testing.assert_allclose(terms[:,:,donor+1,a],z["conditional"][:,:,a,donor],atol=2e-10)
    valid=~(z["gate"][:,:,:,0]|z["gate"][:,:,:,1]).any(axis=2)
    cases={}
    for i,keep,m in [(0,np.ones_like(valid),0),(1,valid,3)]:
        y=z["second_post"][:,:,i]
        u=y[:,:,:,:,1]-y[:,:,:,:,0]; v=y[:,:,:,:,2]-y[:,:,:,:,0]
        np.testing.assert_allclose(y[:,:,:,:,3]-y[:,:,:,:,0],u+v,atol=1e-10)
        cross=2*(u*v).sum(-1)
        np.testing.assert_allclose(cross,z["pair2"][:,:,m],atol=1e-10)
        diff=(cross[:,:,1]-cross[:,:,0])*keep
        counts=keep.sum(-1); numerator=diff.sum(-1)
        stats=np.stack([numerator,counts],axis=-1).reshape(6,8,32,2).mean(2)
        rng=np.random.default_rng(2026120418); draws=[]
        for _ in range(100):
            ids=rng.integers(8,size=(200,6,8))
            totals=stats[np.arange(6)[None,:,None],ids].sum((1,2))
            draws.extend(totals[:,0]/totals[:,1])
        cases[str(m)]=dict(n=int(keep.sum()),delta=numerator.sum()/counts.sum(),
            ci=np.quantile(draws,[.025,.975]).tolist())
    rr=load_rows("tail_metrics.csv")
    for arm,label in enumerate(("U","W")):
        values=D[:,:,arm].ravel()
        assert abs(float(rr[2][label])-np.quantile(values,.99))<1e-12
        assert abs(float(rr[3][label])-np.sort(values)[-77:].mean())<1e-12
    paths=load_rows("tail_paths.csv")
    assert len(paths)==30 and len(load_rows("tail_packet_actions.csv"))==1440
    gate=z["gate"]; toggle=z["toggle"]; readmit=z["readmit"]
    peak_explanation=[]
    for s,p in np.argwhere(worse):
        step=np.argmax(damage[s,p,1]-damage[s,p,0])
        mask=gate[s,p,1,step]!=gate[s,p,0,step]
        options=np.where(mask,-toggle[s,p,1,step,:,0],-np.inf)
        e=int(np.argmax(options))
        actionable=bool(options[e]>1e-10)
        peak_explanation.append(dict(scene=int(s),path=int(p),step=int(step+1),helpful=actionable,
                                     W_kept=bool(not gate[s,p,1,step,e]) if actionable else None,
                                     W_readmit=bool(readmit[s,p,1,step,e]) if actionable else None,
                                     best_single_flip_benefit=float(options[e]) if actionable else None))
    y=z["second_post"][:,:,1]
    u=y[:,:,:,:,1]-y[:,:,:,:,0]
    v=y[:,:,:,:,2]-y[:,:,:,:,0]
    cross=2*(u*v).sum(-1)
    together=((u+v)**2).sum(-1)
    diff=together[:,:,1]-together[:,:,0]
    pair_examples=[]
    for name,sel in [("stronger_cancellation_and_smaller_displacement",valid&(cross[:,:,1]<cross[:,:,0])&(cross[:,:,1]<0)&(diff<-1e-10)),
                     ("stronger_cancellation_but_larger_displacement",valid&(cross[:,:,1]<cross[:,:,0])&(cross[:,:,1]<0)&(diff>1e-10))]:
        ids=np.argwhere(sel)
        if not len(ids):continue
        s,p,e=ids[np.argmin(abs(diff[sel]-np.median(diff[sel])))]
        for a in (0,1):
            pair_examples.append(dict(case=name,scene=s,path=p,edge=e,policy=["U","W"][a],
                eligible=len(ids),first_only_sq=u[s,p,a,e]@u[s,p,a,e],second_only_sq=v[s,p,a,e]@v[s,p,a,e],
                cross=cross[s,p,a,e],both_sq=together[s,p,a,e]))
    with (base/"two_packet_examples.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pair_examples[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(pair_examples)
    # Carry the very same first two impulses forward with packets 3 and 4 free of
    # disturbance. This tests rebound independently of the later two input impulses.
    from diagnose import model, receivers, masks
    follow=[]
    for i,(label,g,sel) in enumerate([
            ("all_open",np.zeros_like(gate[:,:,0]),np.ones_like(valid)),
            ("joint_keep",gate.any(axis=2),valid)]):
        y=z["second_post"][:,:,i]
        u=y[:,:,:,:,1]-y[:,:,:,:,0]
        v=y[:,:,:,:,2]-y[:,:,:,:,0]
        for t in (1,2,3):
            if t>1:
                mat=model.F_lookup[masks(g[:,:,t])[:,:,None],receivers][:,:,None]
                u=(mat@u[...,None])[...,0];v=(mat@v[...,None])[...,0]
            cross=2*(u*v).sum(axis=-1)
            joint=((u+v)**2).sum(axis=-1)
            follow.append(dict(mask=label,step=t+1,accepted_pairs=int(sel.sum()),
                joint_difference=(joint[:,:,1]-joint[:,:,0])[sel].mean(),
                cross_difference=(cross[:,:,1]-cross[:,:,0])[sel].mean()))
    with (base/"first_pair_followthrough.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(follow[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(follow)
    result=dict(cross_term_delta=cases, worse_tail_peak_counterfactuals=peak_explanation,
                healthy_mean_cost_verified=len(load_rows("healthy_neighbor_cost.csv")),
                max_controlled_reconstruction_error=float(abs(z["second_post"][:,:,:,:,:,3]
                    -z["second_post"][:,:,:,:,:,1]-z["second_post"][:,:,:,:,:,2]+z["second_post"][:,:,:,:,:,0]).max()))
    (base/"readback.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("Verified raw path summaries, four controlled replays, factorial energies, tail sizes and 1440 edge actions.")
    print("Matched window pair estimates:",cases)
    print("Peak excess reduced by blocking an ordinary accepted measurement:",
          sum(r["helpful"] and r["W_kept"] and not r["W_readmit"] for r in peak_explanation))
if __name__=="__main__":
    main()

