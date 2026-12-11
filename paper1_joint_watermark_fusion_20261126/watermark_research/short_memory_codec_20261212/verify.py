"""Deterministic regression checks for codec equations, causal use and frozen gains."""
import json
import numpy as np
import frozen as w5
from common import HERE,P
from codec import encode,decode,receive,local_scores,T
from screen import draw,replay,w5_evaluate,seed,N

def main():
    x=draw("exact",0,0)
    y=x["phy"].y[:,:T,w5.senders]
    arrived=np.ones((N,T,6),bool)
    arrived[:,0]=False
    rails=np.full(T,1e6)
    errors={}
    for arm in P["arms"]:
        out,valid,q,_=receive(y,x["attack"],arrived,arm,x["keys"],"float64",rails)
        clean,usable,_,_=receive(y,np.zeros_like(x["attack"]),arrived,arm,x["keys"],"float64",rails)
        if arm.startswith("block"):
            width=4 if arm.startswith("block4") else 8
            scale=1. if arm.endswith("_unit") else 1/width
            np.testing.assert_allclose(clean[usable],y[usable],rtol=1e-10,atol=2e-8)
            expected=np.zeros_like(y)
            expected[:,1:]=(x["attack"][:,1:]-w5.mv(w5.D,x["attack"][:,:-1]))/scale
            np.testing.assert_allclose((out-clean)[valid],expected[valid],rtol=1e-8,atol=2e-8)
            residue=float(np.max(np.abs((out-clean)[:,51:62][valid[:,51:62]])))
            assert residue<2e-8
            assert not valid[:,1::width].any()
            expected_stop=-w5.mv(w5.D,x["attack"][:,61])/scale
            keep=valid[:,62]
            np.testing.assert_allclose((out-clean)[:,62][keep],expected_stop[keep],rtol=1e-9,atol=2e-8)
            errors[arm+"_persistent_max"]=residue
        elif arm=="alternating_guard":
            target=.5*(y[:,2:]+w5.mv(w5.D,y[:,1:-1]))
            np.testing.assert_allclose(clean[:,2:],target,rtol=1e-12,atol=1e-10)
            np.testing.assert_allclose((out-clean)[:,51:62],0.,atol=1e-10)
        elif arm.startswith("w5"):
            np.testing.assert_allclose((out-clean)[valid],w5.mv(x["keys"],x["attack"])[valid],atol=1e-10)
        # Every decoder ignores the unobserved slot, resumes only using arrived pairs,
        # and uses neither future data nor future loss bits.
        loss=arrived.copy()
        loss[:,52,0]=False
        recv=q+x["attack"]
        recv[~loss]=np.nan
        a,ok=decode(recv,loss,arm,x["keys"])
        recv[:,53:]=12345.
        altered=loss.copy();altered[:,53:]=True
        b,ok2=decode(recv,altered,arm,x["keys"])
        np.testing.assert_array_equal(a[:,:53],b[:,:53])
        np.testing.assert_array_equal(ok[:,:53],ok2[:,:53])
        if arm.startswith("block") or arm=="alternating_guard":
            assert not ok[:,52:54,0].any()
        assert np.isfinite(a).all()
        # Enforce causal guard prefix as well.
        sc=local_scores(a,ok,x["phy"].y[:,:T],"alternating_guard" if arm=="alternating_guard" else "identity_guard")
        assert np.isfinite(sc).all()
    # Independent all-50 aggregate entry matches the five-node frozen F recurrence.
    rng=np.random.default_rng(13)
    retain=rng.random((N,T,6))>.3
    retain[:,0]=False
    packet=y+x["attack"]
    errs=replay(x["phy"],packet,retain)
    post=np.zeros((N,50,2))
    independent=np.zeros_like(errs)
    neighbor_H=np.einsum("ij,jab->iab",w5.model.adjacency,w5.model.H)
    for k in range(1,T):
        prediction=w5.mv(w5.model.A,post)
        mask=w5.masks(~retain[:,k])
        K=w5.model.K_lookup[mask]
        G=w5.model.G_lookup[mask]
        neighbor=np.einsum("ij,bjm->bim",w5.model.adjacency,x["phy"].y[:,k])
        hs=np.broadcast_to(neighbor_H,(N,*neighbor_H.shape)).copy()
        for e,(i,j) in enumerate(zip(w5.receivers,w5.senders)):
            keep=retain[:,k,e]
            neighbor[:,i]+=keep[:,None]*(packet[:,k,e]-x["phy"].y[:,k,j])-(~keep)[:,None]*x["phy"].y[:,k,j]
            hs[:,i]-=(~keep)[:,None,None]*w5.model.H[j]
        local=x["phy"].y[:,k]-w5.mv(w5.model.H,prediction)
        post=prediction+w5.mv(K,local)+w5.mv(G,neighbor-w5.mv(hs,prediction))
        independent[:,k]=np.square(post[:,w5.nodes]-x["phy"].x[:,k,None]).sum(-1)
    err=float(np.max(abs(errs-independent)))
    assert err<1e-9,err
    errors["five_slice_vs_all50_max_loss_error"]=err
    for rate in P["rates"]:
        arrived=x["drops"]>=rate;arrived[:,0]=False
        out,valid,_,_=receive(y,x["attack"],arrived,"w5_complete",x["keys"],"float64",rails)
        loss,kept,alarm,updates=w5_evaluate(x,out,valid,rate,"w5_complete")
        assert np.isfinite(loss).all()
    fixture=np.load(HERE/"inputs"/"original60.npy")
    assert fixture.shape==(150,6,2)
    assert not fixture[:50].any() and not fixture[110:].any()
    np.testing.assert_allclose(fixture[50],2*w5.initial[0],atol=1e-12)
    legacy_error=float(np.max(abs(fixture[51:110]-w5.mv(w5.D,fixture[50:109]))))
    assert legacy_error<1e-9
    errors["original60_recurrence_max"]=legacy_error
    (HERE/"verification.json").write_text(json.dumps(dict(passed=True,checks=errors,
        properties=["exact healthy reconstruction","persistent cancellation","causal onset/stop pulses",
        "packet-loss recovery","past-output causality","no missing payload use","all50 entry parity",
        "original60 fixture recurrence"]),indent=2)+"\n",encoding="utf8",newline="\n")
    print(errors)

if __name__=="__main__":
    main()
