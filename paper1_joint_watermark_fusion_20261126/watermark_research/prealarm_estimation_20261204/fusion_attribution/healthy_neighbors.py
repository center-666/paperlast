"""Single healthy measurement omission under the existing weighted W5 receiver."""
from diagnose import (OUT, dev, model, generate, nodes, receivers, senders, keys, book, update, write, validate_inputs)
from w5 import study, ops
import json
import numpy as np


def main():
    validate_inputs()
    with np.load(OUT.parent/"development_records.npz") as archive:
        cutoff=archive["thresholds"][2]
        maxima=archive["health_validation"][:,2]
    cost=np.zeros((4096,2,6,3))
    for b in range(128):
        phy,uniforms=dev.draw_batch(generate,model,"holdout",0,b,32)
        key=book[keys(uniforms,2)]
        scores=study.exp.receiver.matched(phy.y[:,:,senders],key,ops)
        np.testing.assert_array_equal(maxima[32*b:32*b+32],scores[:,5:].max((1,2)))
        gates=scores>cutoff
        prev=np.zeros((32,5,2));zero=np.zeros((32,6,2))
        for t in range(1,66):
            cur=update(phy,t,prev,zero,gates[:,t])
            if t in (50,65):
                for e,n in enumerate(np.searchsorted(nodes,receivers)):
                    g=gates[:,t].copy(); g[:,e]=True
                    dropped=update(phy,t,prev,zero,g)[:,n]
                    healthy=np.square(cur[:,n]-phy.x[:,t]).sum(-1)
                    alt=np.square(dropped-phy.x[:,t]).sum(-1)
                    cost[32*b:32*b+32,int(t==65),e]=np.column_stack((healthy,alt,~gates[:,t,e]))
            prev=cur
    row=[]
    draws=np.random.default_rng(2026120412).integers(128,size=(20000,128))
    for e in range(6):
        a=cost[:,:,e,:2].mean(1)
        paired=a[:,1]-a[:,0]
        ci=np.quantile(paired.reshape(128,32).mean(1)[draws].mean(1),[.025,.975])
        left,right=a.mean(0)
        row.append(dict(receiver=int(receivers[e]),sender=int(senders[e]),healthy_paths=4096,
            measurement_times="50 and 65",eligible_rate=cost[:,:,e,2].mean(),base_MSE=left,
            omit_once_MSE=right,difference=right-left,ci_low=ci[0],ci_high=ci[1],relative=right/left-1))
    write("healthy_neighbor_cost.csv",row)
    print(json.dumps(row,indent=2))

if __name__=="__main__":
    main()

