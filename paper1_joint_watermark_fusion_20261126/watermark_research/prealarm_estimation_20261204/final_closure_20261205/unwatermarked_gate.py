"""No-watermark local innovation gate, calibrated on 256 untouched healthy paths."""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_confirmation_20261205"))
import confirm
import projection as proj
import numpy as np
rec=proj.rec
nodes=rec.nodes
edge_node=proj.node_index
edges=np.arange(6)
NIS_GRID=(3.0,4.0,5.991,7.378,9.210,13.816,20.,30.,np.inf)

def no_gate_residuals(phy):
    B,T=phy.x.shape[:2]
    post=np.zeros((B,5,2))
    collected=[[] for _ in edges]
    loss=np.zeros((B,T,5))
    for k in range(1,T):
        pred=post@rec.model.A.T
        for e,n in enumerate(edge_node):
            j=rec.senders[e]
            r=phy.y[:,k,j]-rec.mv(rec.model.H[j],pred[:,n])
            if 20<=k<150:collected[e].append(r.copy())
        local=phy.y[:,k,nodes]
        neigh=np.einsum("ij,bjd->bid",rec.model.adjacency[nodes],phy.y[:,k])
        mask=np.zeros(B,dtype=int)
        post=rec.mv(rec.model.F_lookup[mask[:,None],nodes],post)+rec.mv(rec.model.K_lookup[mask[:,None],nodes],local)+rec.mv(rec.model.G_lookup[mask[:,None],nodes],neigh)
        loss[:,k]=np.square(post-phy.x[:,k,None]).sum(-1)
    cov=[]
    for e in edges:
        r=np.concatenate(collected[e])
        cov.append(np.cov(r,rowvar=False,bias=True))
    return np.asarray(cov),loss

def robust_run(phy,delta,cov,threshold):
    B,T=phy.x.shape[:2]
    post=np.zeros((B,5,2)); loss=np.zeros((B,12,5))
    gate_counts=np.zeros(B,dtype=int)
    for k in range(1,T):
        pred=post@rec.model.A.T
        local=phy.y[:,k,nodes]
        packets=phy.y[:,k,rec.senders]+delta[:,k]
        gates=np.zeros((B,6),bool)
        for e,n in enumerate(edge_node):
            r=packets[:,e]-rec.mv(rec.model.H[rec.senders[e]],pred[:,n])
            nis=np.einsum("bi,ij,bj->b",r,np.linalg.inv(cov[e]),r)
            gates[:,e]=nis>threshold
        if 50<=k<62:gate_counts+=gates.sum(1)
        masks=(gates*(1<<edges)).sum(1).astype(int)
        total=np.einsum("ij,bjd->bid",rec.model.adjacency[nodes],phy.y[:,k])
        for e,n in enumerate(edge_node):
            total[:,n]+=delta[:,k,e]-gates[:,e,None]*packets[:,e]
        post=(rec.mv(rec.model.F_lookup[masks[:,None],nodes],post)
              +rec.mv(rec.model.K_lookup[masks[:,None],nodes],local)
              +rec.mv(rec.model.G_lookup[masks[:,None],nodes],total))
        if 50<=k<62:loss[:,k-50]=np.square(post-phy.x[:,k,None]).sum(-1)
    return loss,gate_counts

def attack_output(x):
    inv=rec.book[x["c"]].swapaxes(-1,-2)
    latent=np.einsum("bteij,btej->btei",inv,x["disp"])
    out=np.zeros((x["disp"].shape[0],150,6,2))
    out[:,x["start"]:x["end"]]=latent[:,x["start"]:x["end"]]
    return out

def relative(a,b):
    return 100*(a/b-1)

def main():
    # Training thresholds from 256 development healthy paths, never attack paths.
    train=[]
    for b in range(8,16):
        phy,_=rec.dev.draw_batch(rec.generate,rec.model,"holdout",0,b,32)
        cov,base=no_gate_residuals(phy)
        train.append((phy,cov,base))
    cov=np.mean([c for _,c,_ in train],axis=0)
    baseline=np.concatenate([x[2][:,20:,0].mean(1) for x in train])
    threshold_rows=[]
    # Evaluate held-out health candidates using a full horizon paired recursion.
    def health_loss(phy,delta,t):
        B,T=phy.x.shape[:2];post=np.zeros((B,5,2));out=np.zeros((B,130,5))
        for k in range(1,T):
            pred=post@rec.model.A.T;local=phy.y[:,k,nodes]
            packets=phy.y[:,k,rec.senders]+delta[:,k];gates=np.zeros((B,6),bool)
            for e,n in enumerate(edge_node):
                rr=packets[:,e]-rec.mv(rec.model.H[rec.senders[e]],pred[:,n])
                nis=np.einsum("bi,ij,bj->b",rr,np.linalg.inv(cov[e]),rr);gates[:,e]=nis>t
            masks=(gates*(1<<edges)).sum(1).astype(int)
            total=np.einsum("ij,bjd->bid",rec.model.adjacency[nodes],phy.y[:,k])
            for e,n in enumerate(edge_node):total[:,n]+=delta[:,k,e]-gates[:,e,None]*packets[:,e]
            post=rec.mv(rec.model.F_lookup[masks[:,None],nodes],post)+rec.mv(rec.model.K_lookup[masks[:,None],nodes],local)+rec.mv(rec.model.G_lookup[masks[:,None],nodes],total)
            if 20<=k<150:out[:,k-20]=np.square(post-phy.x[:,k,None]).sum(-1)
        return out
    train_loss={}
    for t in NIS_GRID:
        train_loss[t]=[]
        for phy,_,_ in train:
            train_loss[t].append(health_loss(phy,np.zeros((len(phy.x),150,6,2)),t))
    base_critical=np.concatenate([x[2][:,20:,0].mean(1) for x in train])
    valid=[]
    for t in NIS_GRID:
        c=np.concatenate(train_loss[t])[:,:,0].mean(1)
        pct=relative(c.mean(),base_critical.mean())
        valid.append(t)
        threshold_rows.append(dict(threshold=t,train_node0_mse=float(c.mean()),
            baseline_node0_mse=float(base_critical.mean()),health_cost_pct=float(pct),
            passes_2pct=bool(pct<=2)))
    acceptable=[r for r in threshold_rows if isinstance(r,dict) and r["passes_2pct"]]
    if not acceptable: raise RuntimeError("No conventional innovation threshold meets the 2% healthy node-0 budget.")
    chosen=min(r["threshold"] for r in acceptable)
    outdir=Path(__file__).parent
    with (outdir/"unwatermarked_threshold_train.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=acceptable[0].keys(),lineterminator="\n");w.writeheader()
        w.writerows(r for r in threshold_rows if isinstance(r,dict))
    # Test the locked threshold against paired W5 and no-watermark attacks.
    prep=confirm.adapted_prepare(True);rows=[]
    for mode in ("exact","j10","stop","healthy"):
        cases=[(0,b) for b in range(128)] if mode=="healthy" else [(s,b) for s in range(6) for b in range(16)]
        for scene,batch in cases:
            x=prep(scene,batch,2,mode);delta=attack_output(x)
            attack_phy=SimpleNamespace(x=x["phy"].x,y=x["phy"].y)
            loss=health_loss(attack_phy,delta,chosen)
            w5b0,_=proj.run(x,"B0",np.inf,proj.setup(x))
            w5on,_=proj.run(x,"OnlineGuard",4.,proj.setup(x))
            st=x["start"]
            if mode=="healthy":
                unfiltered=health_loss(attack_phy,delta,np.inf)
                rb=loss[:,0:0]
            else:
                # health_loss returns only 20..149, so use a direct 12-step robust path.
                    rb,counts=robust_run(attack_phy,delta,cov,chosen)
            for i in range(len(x["phy"].x)):
                if mode=="healthy":
                    rows.append(dict(mode=mode,scene=scene,path=batch*32+i,threshold=chosen,
                       metric="healthy_node0",unwatermarked_node0=float(loss[i,:,0].mean()),
                       B0_node0=float(w5b0[i,:,0].mean()),Online_node0=float(w5on[i,:,0].mean()),
                       unwatermarked_full=float(loss[i].mean()),
                       unwatermarked_nogate_node0=float(unfiltered[i,:,0].mean()),
                       unwatermarked_nogate_full=float(unfiltered[i].mean())))
                else:
                    rows.append(dict(mode=mode,scene=scene,path=batch*32+i,threshold=chosen,
                       metric="attack12",unwatermarked_full=float(rb[i].mean()),
                       B0_full=float(w5b0[i].mean()),Online_full=float(w5on[i].mean()),
                       unwatermarked_peak=float(rb[i].mean(1).max()),
                       B0_peak=float(w5b0[i].mean(1).max()),Online_peak=float(w5on[i].mean(1).max()),
                       unwatermarked_node0=float(rb[i,:,0].mean()),
                       B0_node0=float(w5b0[i,:,0].mean()),Online_node0=float(w5on[i,:,0].mean()),
                       gated_link_updates=int(counts[i]),unwatermarked_nogate_node0="",
                       unwatermarked_nogate_full=""))
            print("robust",mode,scene,batch,flush=True)
    with (outdir/"unwatermarked_paths.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
    print("selected threshold",chosen)
if __name__=="__main__":main()
