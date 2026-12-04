"""Diagnostic ablation after the screen: integrate out the A2 history at deployment."""
import csv
import json
import numpy as np
from screen import OUT,GEOM,SCENES,CUT,dev,make_batch,replay,category,weights,save_csv,ARMS,nodes
from readout import sampled_means

def contrast(base,alternative):
    x=np.stack([base,alternative],axis=-1)
    b=np.concatenate(list(sampled_means(x,1)))
    delta=100*(b[:,1]/b[:,0]-1)
    return [100*(alternative.mean()/base.mean()-1),*np.quantile(delta,[.025,.975])]

def main():
    rule={k:np.array(v) for k,v in json.loads((OUT/"weights.json").read_bytes()).items()}
    p=dev.COMMON_OPPOSITE
    rule["pooled"]=rule["A2"].reshape(36,3)@np.array([(1-p)**2,2*p*(1-p),p*p])
    # Secondary capacity-matched A1. Same first layer, cell count, prior and
    # second-layer sample budget as A2, with only the ordinary score for subdivision.
    with np.load(OUT/"screen_paths.npz") as a:
        fit=a["fit_events"]
    cell=category(fit[:,2],fit[:,1].astype(int),fit[:,3],rule["medians"])
    probs=np.cumsum([(1-p)**2,2*p*(1-p)])
    rule["fine_score_cuts"]=np.array([np.quantile(fit[cell==i,2],probs) for i in range(36)])
    sub=3*cell+(fit[:,2,None]>rule["fine_score_cuts"][cell]).sum(1)
    num=np.bincount(sub,weights=-fit[:,6],minlength=108)
    den=np.bincount(sub,weights=fit[:,3],minlength=108)
    count=np.bincount(sub,minlength=108)
    base_scale=np.array([fit[cell==i,3].mean() for i in range(36)])
    penalty=20*np.divide(den,count,out=base_scale.repeat(3),where=count>0)
    rule["score_only_matched"]=np.clip((num+penalty*rule["A1"].repeat(3))/(den+penalty),0,1)
    with np.load(OUT/"paired_path_metrics.npz") as a:
        mse=a["MSE"]; batches=a["batches"]
    fixture=[]
    with np.load(GEOM) as gm:
        for angle,_ in SCENES:
            v=.5*gm["unstable_fixture_first3"][list(dev.ANGLES).index(angle)]
            fixture.append(np.concatenate([v,np.array([gm[f"unstable_e{e}_D"]@v[-1,e] for e in range(6)])[None]]))
    zero_rule=dict(rule,pooled=np.zeros(36))
    pooled=[]; hard_gray=[]; fine_score=[]; fine_d4=[]
    for s,b in batches:
        truth,clean,inj,_=make_batch(s,b,False,fixture)
        start=SCENES[s][1]
        post,_,_=replay(inj,truth,start,"pooled",rule)
        pooled.append(((post[:,start:]-truth[:,start:,None,:])**2).sum(-1).mean((1,2)))
        post,_,_=replay(inj,truth,start,"pooled",zero_rule)
        hard_gray.append(((post[:,start:]-truth[:,start:,None,:])**2).sum(-1).mean((1,2)))
        post,_,_=replay(inj,truth,start,"score_only_matched",rule)
        fine_score.append(((post[:,start:]-truth[:,start:,None,:])**2).sum(-1).mean((1,2)))
        matched_clean,_,_=replay(clean,truth,start,"score_only_matched",rule)
        fine_d4.append(np.square(post[:,start:]-matched_clean[:,start:]).sum(-1).mean(-1).sum(-1))
    pooled=np.stack(pooled).reshape(6,128)
    result=dict(pooled_MSE=pooled.mean(),A2_vs_pooled_relative_ci=contrast(pooled,mse[:,:,2]),
                A2_vs_fake_relative_ci=contrast(mse[:,:,3],mse[:,:,2]),pooled_vs_A1_relative_ci=contrast(mse[:,:,1],pooled))
    hard_gray=np.stack(hard_gray).reshape(6,128)
    healthy_zero=[]; healthy_fine=[]
    for b in range(8):
        truth,clean,_,_=make_batch(0,b,True,fixture)
        y,_,_=replay(clean,truth,20,"pooled",zero_rule)
        healthy_zero.extend(np.square(y[:,20:,0]-truth[:,20:]).sum(-1).mean(1))
        y,_,_=replay(clean,truth,20,"score_only_matched",rule)
        healthy_fine.extend(np.square(y[:,20:,0]-truth[:,20:]).sum(-1).mean(1))
    result.update(gray_drop_MSE=hard_gray.mean(),gray_drop_critical_healthy_MSE=np.mean(healthy_zero),
                  A1_vs_gray_drop_relative_ci=contrast(hard_gray,mse[:,:,1]),
                  A2_vs_gray_drop_relative_ci=contrast(hard_gray,mse[:,:,2]))
    fine_score=np.stack(fine_score).reshape(6,128)
    fine_d4=np.stack(fine_d4).reshape(6,128)
    result.update(score_only_108_cell_MSE=fine_score.mean(),score_only_108_four_step_displacement=fine_d4.mean(),
                  score_only_108_true_MSE_P99=np.quantile(fine_score,.99),score_only_108_node0_MSE=np.mean(healthy_fine),
                  A2_vs_score_only_108_relative_ci=contrast(fine_score,mse[:,:,2]))
    np.savez_compressed(OUT/"sensitivity_path_mse.npz",pooled=pooled,gray_drop=hard_gray,
                        fine_score=fine_score,fine_score_D4=fine_d4,fine_score_healthy_node0=healthy_fine,
                        gray_drop_healthy_node0=healthy_zero)
    with np.load(OUT/"screen_paths.npz") as a:
        test=a["eval_events"]; fit=a["fit_events"]
    # Check split at the scene/path level, preserve both matched worlds.
    train_ids=set(tuple(r) for r in fit[:,[9,10]].astype(int))
    test_ids=set(tuple(r) for r in test[:,[9,10]].astype(int))
    assert train_ids.isdisjoint(test_ids)
    with (OUT/"split.csv").open(encoding="utf-8-sig") as f: split=list(csv.DictReader(f))
    assert len({(r["scene"],r["path"]) for r in split})==1536
    assert len([r for r in split if r["partition"]=="train"])==768
    for arr,part in [(train_ids,"train"),(test_ids,"evaluate")]:
        assert arr<=set((int(r["scene"]),int(r["path"])) for r in split if r["partition"]==part)
    pointwise=[]
    by_world=[]
    for a in ("A1","A2","placebo"):
        edge=test[:,1].astype(int); hist=test[:,4].astype(int); size=test[:,3]; inner=test[:,6]
        beta=weights(rule,a,test[:,2],edge,size,hist,test[:,5].astype(int))
        loss=2*beta*inner+beta**2*size
        for j,name in enumerate(("healthy","disturbed")):
            sel=test[:,8]==j
            by_world.append(dict(policy=a,world=name,eligible=sel.sum(),mean_beta=beta[sel].mean(),
                                 excess_vs_drop=loss[sel].mean(),excess_vs_keep=(loss-2*inner-size)[sel].mean()))
        # Estimate mean per gray event, resampling whole physical paths including those with none.
        membership=sorted((int(r["scene"]),int(r["path"])) for r in split if r["partition"]=="evaluate")
        pos={k:i for i,k in enumerate(membership)}
        ix=np.array([pos[(int(s),int(p))] for s,p in test[:,[9,10]]])
        val=np.stack([np.bincount(ix,weights=v,minlength=768) for v in [np.ones_like(loss),loss,loss-2*inner-size]],axis=1).reshape(6,128,3)
        draws=np.concatenate(list(sampled_means(val,1)))
        for k,base in [(1,"drop"),(2,"keep")]:
            ci=np.quantile(draws[:,k]/draws[:,0],[.025,.975])
            pointwise.append(dict(policy=a,baseline=base,delta=val[:,:,k].sum()/val[:,:,0].sum(),low=ci[0],high=ci[1]))
    save_csv("endpoint_checks.csv",pointwise)
    save_csv("single_step_by_world.csv",by_world)
    # Physical paths where A1 changes true MSE in opposite directions, median magnitude within each group.
    examples=[]
    for tag,sel in [("improves",mse[:,:,1]<mse[:,:,0]-1e-8),("worsens",mse[:,:,1]>mse[:,:,0]+1e-8)]:
        ids=np.argwhere(sel); ds=mse[:,:,1]-mse[:,:,0]
        s,pidx=ids[np.argmin(abs(ds[sel]-np.median(ds[sel])))]
        batch=int(batches[s*4+pidx//32,1]); path=32*batch+pidx%32
        examples.append(dict(group=tag,eligible=int(sel.sum()),angle=SCENES[s][0],onset=SCENES[s][1],
                             path=int(path),A0=mse[s,pidx,0],A1=mse[s,pidx,1],A2=mse[s,pidx,2]))
    save_csv("paired_examples.csv",examples)
    (OUT/"history_ablation.json").write_text(json.dumps(result,indent=2)+"\n")
    # Keep the predeclared primary comparison and the scientific attribution distinct.
    primary=json.loads((OUT/"decision.json").read_bytes())
    decision=dict(primary_numeric_gates=primary,
                  trained_lookup_has_development_benefit=primary["A1"],
                  history_specific_benefit_supported=bool(primary["A2_increment"] and
                      result["A2_vs_fake_relative_ci"][2]<0 and result["A2_vs_pooled_relative_ci"][2]<0),
                  next_candidate="ordinary score-based receiver only; independent evidence pending")
    (OUT/"interpretation.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()

