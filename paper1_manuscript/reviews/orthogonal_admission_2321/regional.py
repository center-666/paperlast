"""Partial observation control. Frozen three-node measurements, one tested link, common neighbor gain."""
from paths import OUT,settings,save,dump,plant,word_order
import numpy as np
from scipy.linalg import solve_discrete_are, null_space
from numpy.lib.stride_tricks import sliding_window_view
s=settings()['regional']
A=np.diag(s['A']);Q=s['Q']*np.eye(4);R=s['R']*np.eye(2)
H=np.eye(4)[s['components']]
length=s['window']; T=s['time']; start=s['onset'];stop=start+s['duration']
D=H[1]@A@H[1].T
assert np.allclose(D@H[1],H[1]@A)
def mode(i,N):
    M=np.vstack([H[i],H[list(N)].sum(0)]) if N else H[i]
    Cov=np.diag([s['R']]*2+([s['R']*len(N)]*2 if N else []))
    P=solve_discrete_are(A.T,M.T,Q,Cov)
    K=np.linalg.solve(M@P@M.T+Cov,M@P).T
    F=(np.eye(4)-K@M)@A
    O=np.vstack([M@np.linalg.matrix_power(A,u) for u in range(4)])
    return F,K,int(np.linalg.matrix_rank(O))
def modes():
    rows=[]
    for i in range(3):
        others=[n for n in range(3) if i!=n]
        for m in range(4):
            N=[j for u,j in enumerate(others) if m>>u&1]
            F,K,r=mode(i,N)
            rows.append(dict(receiver=i+1,senders=','.join(str(j+1) for j in N),regional_rank=r,
                        norm=np.linalg.norm(F,2),spectral_radius=max(abs(np.linalg.eigvals(F)))))
    save('regional_modes.csv',rows)
    assert abs(max(x['norm'] for x in rows)-.9965027672748875)<1e-10
    return [mode(0,N)[:2] for N in [[2],[1,2]]]
def build():
    digits,ids=word_order();M=plant['rotation_book'][ids]
    # Adjacent differences annihilate all two-dimensional autonomous output trajectories.
    L=length
    diff=np.kron(np.eye(L-1,L,k=1),np.eye(2))-np.kron(np.eye(L-1,L),D)
    cov=np.kron(np.eye(L-1),H[1]@Q@H[1].T)+diff@np.kron(np.eye(L),R)@diff.T
    W=np.linalg.solve(np.linalg.cholesky(cov),diff)
    O=np.vstack([H[1]@np.linalg.matrix_power(A,k) for k in range(L)])
    Z=null_space(O.T).T
    G=np.zeros((2*L,4*(L-1)))
    for k in range(1,L):
        for j in range(k):G[2*k:2*k+2,4*j:4*j+4]=H[1]@np.linalg.matrix_power(A,k-1-j)
    cov0=G@np.kron(np.eye(L-1),Q)@G.T+np.kron(np.eye(L),R)
    W0=np.linalg.solve(np.linalg.cholesky(Z@cov0@Z.T),Z)
    assert np.max(abs(W.T@W-W0.T@W0))<2e-11
    powers=np.stack([np.linalg.matrix_power(D,t) for t in range(1-L,1)])
    terms=(W.reshape(14,L,2).transpose(1,0,2)@(M@powers))[:,::-1]
    X=terms.cumsum(1);Y=(terms*((-1.)**np.arange(L))[None,:,None,None]).cumsum(1)
    bank=np.linalg.qr(X,mode='reduced')[0]
    stacked=bank.transpose(0,2,1,3).reshape(len(M),14,16).swapaxes(-1,-2)
    mask=np.any(digits[:,1:]!=1,axis=1)
    def lower(F):
        vals=np.linalg.svd(stacked[:,None]@F,compute_uv=False)[...,-1]/np.sqrt(L)
        return [float(vals[mask].min()),int(np.sum(vals.min(1)<1.e-9))]
    stats=dict(kappa_match=lower(X),kappa_alt=lower(Y),gram_difference=float(abs(W.T@W-W0.T@W0).max()))
    assert stats['kappa_alt'][1]==2 and stats['kappa_match'][1]==0
    assert min(stats['kappa_alt'][0],stats['kappa_match'][0])>0
    return W,W0,bank,stats
def simulate(role,lo,count,wave):
    rng=np.random.default_rng(np.random.SeedSequence(s['seed']+[role,lo]))
    x=rng.normal(size=(count,T,4));x[:,1:]*=np.sqrt(s['Q'])
    for k in range(1,T):x[:,k]+=x[:,k-1]@A.T
    y=np.einsum('bij,ntj->ntbi',H,x)+np.sqrt(s['R'])*rng.normal(size=(count,T,3,2))
    u=rng.random((count,T));step=np.where(u<(1-s['p'])/2,1,np.where(u<(1+s['p'])/2,2,3))
    step[:,0]=np.floor(4*u[:,0]).astype(int)
    keys=step.cumsum(1)%4
    idx=keys[:,1:1+T-length]*3**7+sliding_window_view(step[:,2:]-1,7,axis=1)@(3**np.arange(6,-1,-1))
    attack=np.zeros((count,T,2))
    if wave:
        a=np.stack([H[1]@np.linalg.matrix_power(A,d)@np.eye(4)[2] for d in range(stop-start)])
        a*=s['amplitude']*wave**np.arange(stop-start)[:,None]
        attack[:,start:stop]=(plant['rotation_book'][keys[:,start:stop]]@a[...,None])[...,0]
    Y=y[:,:,1]+attack
    score=np.zeros((count,T))
    window=sliding_window_view(Y[:,1:],length,axis=1).transpose(0,1,3,2).reshape(count,-1,2*length)
    z=window@W.T
    for k in range(length,T):
        proj=np.einsum('blrc,br->blc',bank[idx[:,k-length]],z[:,k-length])
        score[:,k]=np.square(proj).sum(-1).max(-1)
    if lo==0:
        for k in range(length,T):
            ks=plant['rotation_book'][keys[0,k-length+1:k+1]]
            obs=W0@Y[0,k-length+1:k+1].ravel()
            best=0.
            for l in range(length):
                B=np.stack([ks[t]@np.linalg.matrix_power(D,t-l) for t in range(l,length)]).reshape(-1,2)
                proj=W0[:,2*l:]@B
                fit=proj@np.linalg.lstsq(proj,obs,rcond=None)[0]
                best=max(best,fit@fit)
            assert abs(best-score[0,k])<1e-8
    if role==0:return score[:,length:].max(1)
    alarm=score>threshold;veto=np.zeros_like(alarm)
    veto[:,length:]=np.all(sliding_window_view(step[:,2:],7,axis=1)==2,axis=-1)
    retain=np.stack([np.ones_like(alarm),np.zeros_like(alarm),~alarm,~(alarm|veto)],-1)
    state=np.zeros((count,4,4));err=np.zeros((count,T,4,4))
    for k in range(1,T):
        # The local and always retained observations are common to all policies.
        F0,K0=gains[0];F1,K1=gains[1]
        without=state@F0.T+(np.column_stack((y[:,k,0],y[:,k,2]))@K0.T)[:,None,:]
        with_both=state@F1.T+(np.column_stack((y[:,k,0],Y[:,k]+y[:,k,2]))@K1.T)[:,None,:]
        state=np.where(retain[:,k,:,None],with_both,without)
        err[:,k]=(state-x[:,k,None,:])**2
    result=err[:,start:stop].mean(1)
    aux=np.stack([alarm[:,length:].any(1),alarm[:,start:start+3].any(1),alarm[:,start:stop].any(1),
              (veto[:,start:stop]&~alarm[:,start:stop]).sum(1),veto[:,start:stop].sum(1)],1)
    return result,aux
def cohort(role,n,sign):
    xs=[simulate(role,k,min(128,n-k),sign) for k in range(0,n,128)]
    if role==0:return np.concatenate(xs)
    return np.concatenate([r[0] for r in xs]),np.concatenate([r[1] for r in xs])
def main():
    global W,W0,bank,threshold,gains
    W,W0,bank,stats=build();gains=modes()
    cal=cohort(0,s['calibration'],0)
    rank=int(np.ceil((len(cal)+1)*(1-s['nominal_FAR'])))
    threshold=float(np.sort(cal)[rank-1])
    stats.update(calibration_count=len(cal),rank=rank,threshold=threshold)
    n=s['validation'];assert s['attack']==n
    results=[];arrays={'calibration':cal}
    for name,role,sign in [('clean',1,0),('matched',2,1),('alternating',2,-1)]:
        x,b=cohort(role,n,sign)
        arrays[name]=x;arrays[name+'_detection']=b
        z=x.sum(-1);diff=z[:,3]-z[:,2]
        rng=np.random.default_rng(np.random.SeedSequence(s['seed']+[91]))
        res=np.concatenate([diff[rng.integers(n,size=(100,n))].mean(1) for _ in range(s['bootstrap']//100)])
        row=dict(wave=name,paths=n,far=float(b[:,0].mean()) if role==1 else None,hit3=float(b[:,1].mean()) if role==2 else None,
                hit12=float(b[:,2].mean()) if role==2 else None,extra=int(b[:,3].sum()),triggers=int(b[:,4].sum()))
        for j,r in enumerate(s['rules']):
            row[r]=float(z[:,j].mean());row[r+'_component3']=float(x[:,j,2].mean())
        row.update(paired=float(diff.mean()),lo=np.quantile(res,.025),hi=np.quantile(res,.975))
        results.append(row);print(row)
    np.testing.assert_allclose(arrays['matched'][:,1,:],arrays['alternating'][:,1,:],atol=1.e-12)
    print(stats)
    save('regional.csv',results);dump('regional.json',stats)
    np.savez_compressed(OUT/'regional_paths.npz',**arrays)
if __name__=='__main__':main()
