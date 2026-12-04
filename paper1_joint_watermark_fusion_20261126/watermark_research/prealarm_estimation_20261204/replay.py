"""Paired defensive replay of the original development paths. No confirmation data."""
import json
import numpy as np
from w5 import (HERE, dev, study, model, source, generate, estimate, ops, nodes,
                receivers, senders, node_index, keys, book, names, validate_inputs,
                archive, summary, squared, digest)


def health():
    # The original two arms already went through this calibration. Compute the
    # missing IID column on exactly those same healthy physical/key draws.
    with np.load(archive) as data:
        cal = data["calibration_maxima"][:, :2]
        val = data["holdout_maxima"][:, :2]
    combined = []
    for name, recorded in [("calibration",cal),("holdout",val)]:
        iid = []
        for b in range(len(recorded)//dev.BATCH):
            phy,u = dev.draw_batch(generate,model,name,0,b,dev.BATCH)
            raw = phy.y[:,:,senders]
            scores = study.exp.receiver.matched(raw,book[keys(u,0)],ops)
            iid.append(scores[:,5:].max((1,2)))
        combined.append(np.column_stack((np.concatenate(iid),recorded)))
    cuts = np.array([study.cutoff(col)["threshold"] for col in combined[0].T])
    np.testing.assert_array_equal(cuts[1:],[summary["thresholds"][a]["threshold"] for a in dev.ARMS[:2]])
    return cuts, combined


def main():
    validate_inputs()
    with np.load(archive) as original:
        old_scores=original["early_scores_by_link"][:,:,:2]
        old_mse=original["affected_five_node_mse"][:,:,:2]
    cuts, (cal,val)=health()
    data = {}
    base = (6,256,3)
    for attr in ("score","clean_score","code","direct","potential","attributed","open_edge"):
        dtype = np.uint8 if attr=="code" else float
        data[attr]=np.empty((*base,4,6),dtype=dtype)
    for attr in ("post","post_clean"):
        data[attr]=np.empty((*base,4,5,2))
    data["truth"]=np.empty((6,256,4,2))
    data["first"]=np.empty((*base,6),dtype=np.uint8)
    data["pre_first_edge"]=np.empty((*base,6))
    data["pre_first_receiver"]=np.empty((*base,6))
    replay_error=0.
    mse_error=0.
    mismatch_nonreceiver=0.
    before_error=0.
    frozen_damage_error=0.
    for scene,(angle,onset) in enumerate(dev.SCENES):
        fixture=.5*source.rotated_raw_attack(model,angle)[0][50:110]
        stop=onset+60
        for batch in range(8):
            span=slice(batch*32,(batch+1)*32)
            phy,u=dev.draw_batch(generate,model,"attack",scene,batch,32)
            raw=phy.y[:,:,senders]
            data["truth"][scene,span]=phy.x[:,onset:onset+4]
            for arm in range(3):
                ix=scene,span,arm
                c=keys(u,arm)
                rotations=book[c]
                delta=np.zeros_like(raw)
                delta[:,onset:stop]=(rotations[:,onset:stop] @ fixture[None,...,None])[...,0]
                score=study.exp.receiver.matched(raw+delta,rotations,ops)
                clean_score=study.exp.receiver.matched(raw,rotations,ops)
                gate=score>cuts[arm]
                clean_gate=clean_score>cuts[arm]
                hit=gate[:,onset:stop]
                data["first"][ix]=np.where(hit.any(1),1+hit.argmax(1),61)
                part=slice(onset,onset+4)
                for name,a in [("score",score),("clean_score",clean_score),("code",c)]:
                    data[name][ix]=a[:,part]
                affected=estimate(model,phy,delta,gate_override=gate)
                healthy=estimate(model,phy,gate_override=clean_gate)
                data["post"][ix]=affected.post[:,part][:,:,nodes]
                data["post_clean"][ix]=healthy.post[:,part][:,:,nodes]
                before_error=max(before_error,float(np.abs(affected.post[:,:onset]-healthy.post[:,:onset]).max()))
                other=np.setdiff1d(np.arange(50),nodes)
                mismatch_nonreceiver=max(mismatch_nonreceiver,float(np.abs(affected.post[:,part][:,:,other]-healthy.post[:,part][:,:,other]).max()))
                # Decompose displacement holding the attacked gains/masks fixed.
                # 'attributed' is single-edge forcing propagated with these masks.
                disp=np.zeros((32,6,2))
                all_open=np.zeros_like(disp)
                for t in range(4):
                    k=onset+t
                    masks=affected.masks[:,k]
                    gain=model.G_lookup[masks[:,None],receivers]
                    direct=(gain @ delta[:,k,...,None])[...,0]
                    disp=(model.F_lookup[masks[:,None],receivers] @ disp[...,None])[...,0] + direct*(~gate[:,k,:,None])
                    open_now=(model.G_lookup[0,receivers] @ delta[:,k,...,None])[...,0]
                    all_open=(model.F_lookup[0,receivers] @ all_open[...,None])[...,0]+open_now
                    data["direct"][ix][:,t]=squared(direct)*(~gate[:,k])
                    # Reinsert this packet only, holding the other five gate decisions fixed.
                    retained_mask=masks[:,None] & ~(1 << np.arange(6))
                    keep_gain=model.G_lookup[retained_mask,receivers]
                    data["potential"][ix][:,t]=squared((keep_gain @ delta[:,k,...,None])[...,0])
                    data["attributed"][ix][:,t]=squared(disp)
                    data["open_edge"][ix][:,t]=squared(all_open)
                    if batch==0:
                        if t==0:
                            matched=estimate(model,phy,gate_override=gate).post
                        observed=(affected.post[:,k]-matched[:,k])[:,nodes]
                        reconstructed=np.stack([disp[:,receivers==i].sum(1) for i in nodes],axis=1)
                        frozen_damage_error=max(frozen_damage_error,float(np.abs(observed-reconstructed).max()))
                total_pre=np.zeros((32,6))
                node_pre=np.zeros_like(total_pre)
                # Before an edge's first alarm its own four-step component is exact
                # conditional on the actual receiver gain row, including sibling gates.
                first=data["first"][ix]
                for t in range(int(np.max(np.minimum(first-1,60)))):
                    k=onset+t
                    masks=affected.masks[:,k]
                    if t==0:
                        edge_pre=np.zeros((32,6,2))
                    keep=t+1<first
                    g=model.G_lookup[masks[:,None],receivers]
                    edge_pre=(model.F_lookup[masks[:,None],receivers] @ edge_pre[...,None])[...,0] + (g @ delta[:,k,...,None])[...,0]
                    total_pre+=keep*squared(edge_pre)
                    node_pre+=keep*squared(affected.post[:,k,receivers]-healthy.post[:,k,receivers])
                data["pre_first_edge"][ix]=total_pre
                data["pre_first_receiver"][ix]=node_pre
                if arm:
                    replay_error=max(replay_error,float(np.abs(score[:,onset:onset+3]-old_scores[scene,span,arm-1]).max()))
                    mse=squared(affected.post-phy.x[:,:,None])
                    both=np.stack([mse[:,onset:stop][:,:,nodes].mean((1,2)),mse[:,stop:][:,:,nodes].mean((1,2))],axis=-1)
                    mse_error=max(mse_error,float(np.abs(both-old_mse[scene,span,arm-1]).max()))
        print(f"Completed scene {scene+1}/6",flush=True)
    assert replay_error<1e-10 and mse_error<1e-10 and before_error==0 and mismatch_nonreceiver==0 and frozen_damage_error<1e-10
    assert all(np.isfinite(x).all() for x in data.values())
    np.savez_compressed(HERE/"development_records.npz",**data,thresholds=cuts,calibration=cal,health_validation=val)
    check=dict(scores_max_error=replay_error, full_window_mse_max_error=mse_error,
               common_gate_recursion_max_error=frozen_damage_error, before_onset_max_error=before_error,
               outside_five_receivers_max_error=mismatch_nonreceiver, schedules=names,
               healthy_false_alarms=(val>cuts).sum(0).tolist(), thresholds=cuts.tolist(),
               development_input_sha256=digest(archive), records_sha256=digest(HERE/"development_records.npz"))
    (HERE/"replay_check.json").write_text(json.dumps(check,indent=2)+"\n",encoding="utf8")
    print(json.dumps(check,indent=2))
if __name__=="__main__":
    main()

