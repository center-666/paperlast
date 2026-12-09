"""Extract the maximum IID attack-window MSE trial from the unified benchmark."""
import json
import numpy as np
from run_unified_benchmark import BATCH,FUSION,METHODS,OUTPUT,SCENES,base,setup,five_node_error,key_matrices
from check_periodic_phase import REVISION


def main():
    summary=json.loads((OUTPUT/"RECEIPT.json").read_bytes())
    thresholds=json.loads((OUTPUT/"THRESHOLDS.json").read_bytes())
    winner=None
    for scene,(_,onset) in enumerate(SCENES):
        name=OUTPUT/f"scene_{scene}.npz"
        assert base.sha256(name)==summary["npz_sha256"][name.name]
        with np.load(name) as data:
            means=data["mse"][:,FUSION.index("IID"),onset:onset+60].mean(axis=1)
        trial=int(means.argmax())
        if winner is None or means[trial]>winner[0]:
            winner=(float(means[trial]),scene,trial)
    attack_mean,scene,trial=winner
    batch,within=divmod(trial,BATCH)
    angle,onset=SCENES[scene]
    stop=onset+60
    source,model,generate,estimator,operators,scheduler,policies=setup()
    physical,uniforms=base.input_batch(generate,model,2,scene,batch)
    senders=model.links[:,1]
    raw=physical.y[:,:,senders]
    waveform=.5*source.rotated_raw_attack(model,angle)[0][50:110]
    scores_by_method,keys_by_method,errors={}, {}, {}
    with np.load(OUTPUT/f"scene_{scene}.npz") as data:
        archived_errors=data["mse"][trial]
        archived_hits=data["hits"][trial]
        clean=data["nominal_trace"][trial]
        for method,keys in zip(METHODS,key_matrices(uniforms,senders,scheduler,policies,2,scene,batch)):
            if method not in ("IID","Weighted"):
                continue
            delta=np.zeros_like(raw)
            delta[:,onset:stop]=(keys[:,onset:stop]@waveform[...,None])[...,0]
            scores=base.frozen.exp.receiver.matched(raw+delta,keys,operators)
            rejected=scores>thresholds[method]
            error=five_node_error(estimator,model,physical,delta,rejected)[within]
            np.testing.assert_allclose(error,archived_errors[FUSION.index(method)],rtol=1e-11,atol=1e-12)
            np.testing.assert_array_equal(rejected[within,onset:onset+3],archived_hits[METHODS.index(method)])
            # Classify each exact orthogonal key by its nearest axial state.
            distance=np.square(keys[within,:,:,None,:,:]-base.frozen.exp.ROTATION[None,None,:,:]).sum(axis=(-1,-2))
            keys_by_method[method]=distance.argmin(axis=-1)
            scores_by_method[method]=scores[within]
            errors[method]=error
    tick=onset+int(archived_errors[FUSION.index("IID"),onset:stop].argmax())
    link_scores=scores_by_method["IID"][tick]
    accepted=np.flatnonzero(link_scores<=thresholds["IID"])
    candidates=[]
    for edge in accepted:
        code=int(keys_by_method["IID"][tick,edge])
        first=tick
        while first>0 and keys_by_method["IID"][first-1,edge]==code:
            first-=1
        duration=tick-first+1
        if first<tick:
            candidates.append((duration,float(link_scores[edge]),int(edge),first,code))
    if not candidates:
        raise ValueError("Maximum-IID trial has no repeated-key accepted attack packet at its MSE peak.")
    duration,score,edge,first,code=max(candidates)
    receiver,sender=map(int,model.links[edge])
    assert duration >= 8 and code == 0
    assert int(link_scores.argmin())==edge
    metrics=dict(scene=scene,trial=trial,batch=batch,within_batch=within,angle=angle,onset=onset,stop=stop,
                 iid_attack_window_mean=attack_mean,weighted_attack_window_mean=float(
                     archived_errors[FUSION.index("Weighted"),onset:stop].mean()),
                 tick=tick,sender=sender,receiver=receiver,iid_code=code,key_constant_start=first,
                 key_run_length=duration,iid_score=score,iid_threshold=float(thresholds["IID"]),
                 weighted_link_score=float(scores_by_method["Weighted"][tick,edge]),
                 weighted_threshold=float(thresholds["Weighted"]),
                 iid_peak_mse=float(errors["IID"][tick]),weighted_at_iid_peak=float(errors["Weighted"][tick]),
                 iid_accepted_links=int((scores_by_method["IID"][tick]<=thresholds["IID"]).sum()),
                 weighted_accepted_links=int((scores_by_method["Weighted"][tick]<=thresholds["Weighted"]).sum()))
    trajectory=[]
    for k in range(model.T):
        trajectory.append(dict(tick=k,iid_min_score=float(scores_by_method["IID"][k].min()),
                               weighted_min_score=float(scores_by_method["Weighted"][k].min()),
                               iid_link_score=float(scores_by_method["IID"][k,edge]),
                               weighted_link_score=float(scores_by_method["Weighted"][k,edge]),
                               iid_mse=float(errors["IID"][k]),weighted_mse=float(errors["Weighted"][k]),
                               clean_mse=float(clean[k])))
    link_rows=[]
    for method in ("IID","Weighted"):
        for k in range(model.T):
            for e,(i,j) in enumerate(model.links):
                link_rows.append(dict(tick=k,method=method,sender=int(j),receiver=int(i),
                    key=int(keys_by_method[method][k,e]),score=float(scores_by_method[method][k,e]),
                    valid=int(k>=5),admitted=int(scores_by_method[method][k,e]<=thresholds[method])))
    REVISION.mkdir(exist_ok=True)
    base.write_csv(REVISION/"FIG6_TRAJECTORY.csv",trajectory)
    base.write_csv(REVISION/"FIG6_LINKS.csv",link_rows)
    base.frozen.atomic_json(REVISION/"FIG6_SELECTION.json",metrics)
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
