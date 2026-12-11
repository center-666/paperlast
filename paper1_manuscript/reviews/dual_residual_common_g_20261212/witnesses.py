"""Select and replay both positive and negative confirmation examples by frozen rules."""
import csv
import json
import numpy as np
from experiment_platform import ARMS, BATCH, HERE, SCENES, score_batch, setup, replay, json_save
from summarize import unpack, write_csv


def main():
    folder=HERE/"confirmation"
    rows=list(csv.DictReader((folder/"trials.csv").open(encoding="utf8")))
    selected=[]
    for metric in ("early_mse","attack_mse","recovery_mse"):
        by_arm={arm:{(int(r["scene"]),int(r["path"])):float(r[metric])
                     for r in rows if r["arm"]==arm} for arm in ARMS[:2]}
        differences={key:value-by_arm[ARMS[0]][key] for key,value in by_arm[ARMS[1]].items()}
        for selection,choose in (("largest_harm",max),("largest_benefit",min)):
            scene,path=choose(differences,key=differences.get)
            selected.append(dict(metric=metric,selection=selection,scene=scene,path=path,
                                 difference=differences[scene,path]))
    json_save(folder/"witness_selection.json", selected)
    thresholds=json.loads((folder/"thresholds.json").read_bytes())
    cuts=np.array([thresholds[a] for a in ARMS])
    trace_rows=[]
    parity=[]
    seen={}
    witness_dir=folder/"witnesses"
    witness_dir.mkdir(exist_ok=True)
    for selection in selected:
        scene,path=selection["scene"],selection["path"]
        batch=path//BATCH
        if (scene,batch) not in seen:
            seen[scene,batch]=score_batch("confirmation_attack",scene,batch)
        x=seen[scene,batch]
        index=path%BATCH
        gates=x["scores"]>cuts[None,:,None,None]
        gates[:,:,:5]=False
        all_states,all_losses=[],[]
        for arm in range(4):
            loss,mask,states=replay(x["model"],x["physical"],x["deltas"][arm],gates[:,arm],True)
            estimator=setup()[3]
            # The unmodified original entry propagates all 50 nodes.
            from types import SimpleNamespace
            physical=SimpleNamespace(x=x["physical"].x[index:index+1],
                                     y=x["physical"].y[index:index+1])
            full=estimator(x["model"],physical,x["deltas"][arm][index:index+1],
                           sender_packets=physical.y,gate_override=gates[index:index+1,arm])
            discrepancy=float(abs(states[index:index+1]-full.post[:,:,x["model"].receiver_ids]).max())
            assert discrepancy<2e-8
            parity.append(dict(scene=scene,path=path,arm=ARMS[arm],state_max_error=discrepancy))
            all_states.append(states[index])
            all_losses.append(loss[index].mean(-1))
        name=selection["metric"]+"_"+selection["selection"]
        np.savez_compressed(witness_dir/(name+".npz"),
                            states=np.array(all_states),mse=np.array(all_losses),
                            gates=gates[index],scores=x["scores"][index],
                            physical_state=x["physical"].x[index],
                            local_measurements=x["physical"].y[index,:,x["model"].links[:,0]].transpose(1,0,2),
                            weighted_keys=x["weighted_keys"][index],
                            raw_measurements=x["physical"].y[index,:,x["model"].links[:,1]].transpose(1,0,2),
                            weighted_decoded=x["physical"].y[index][:,x["model"].links[:,1]]+x["deltas"][0][index])
        for tick in range(150):
            record=dict(example=name,scene=scene,path=path,tick=tick,onset=SCENES[scene][1],
                        stop=SCENES[scene][1]+60)
            for arm in range(4):
                record[ARMS[arm]+"_mse"]=all_losses[arm][tick]
                record[ARMS[arm]+"_rejected"]=int(gates[index,arm,tick].sum())
            trace_rows.append(record)
    write_csv(folder/"witness_traces.csv",trace_rows)
    json_save(folder/"all50_witness_verification.json",parity)
    print("Six signed witnesses and original all-50 update comparisons saved.")


if __name__=="__main__":
    main()
