"""Independent check with innovation updates, including a nominal fixed-mode covariance calculation."""
import json
from regional import *
from paths import dump
def main():
    ref=np.load(OUT/'regional_paths.npz')
    tau=json.loads((OUT/'regional.json').read_bytes())['threshold']
    bank=H[1]
    P=np.eye(4)
    gains=[]
    for include in (0,1):
        C=np.vstack([H[0],H[2]+include*H[1]])
        N=np.kron(np.diag([1,1+include]),R)
        P=np.eye(4)
        for _ in range(5000):
            prior=A@P@A.T+Q
            gain=prior@C.T@np.linalg.inv(C@prior@C.T+N)
            upd=(np.eye(4)-gain@C)@prior
            if abs(upd-P).max()<1.e-14:break
            P=upd
        gains.append(gain)
        np.testing.assert_allclose(gain,mode(0,[1,2] if include else [2])[1],atol=1e-11)
    _,W,_,st=build()
    worst=0.; clean_cov=[]
    for name,role,sign in [('clean',1,0),('matched',2,1),('alternating',2,-1)]:
        for lo in (0,128,1536,3968):
            rng=np.random.default_rng(np.random.SeedSequence(s['seed']+[role,lo]))
            x=rng.normal(size=(128,T,4));x[:,1:]*=np.sqrt(s['Q'])
            for k in range(1,T):x[:,k]+=x[:,k-1]@A.T
            y=x[:,:,np.array(s['components'])]+np.sqrt(s['R'])*rng.normal(size=(128,T,3,2))
            u=rng.random((128,T));code=np.zeros_like(u,int);code[:,0]=(u[:,0]*4).astype(int)
            for k in range(1,T):code[:,k]=(code[:,k-1]+1+(u[:,k]>=.275)+(u[:,k]>=.725))%4
            keys=plant['rotation_book'][code]
            if sign:
                for q in range(stop-start):
                    y[:,start+q,1]+=keys[:,start+q,:,1]*(s['amplitude']*(.995*sign)**q)
            est=np.zeros((128,4,4));sq=np.zeros_like(est)
            for k in range(1,stop):
                admit=np.ones((128,4),bool);admit[:,1]=False
                if k>=length:
                    r=y[:,k-7:k+1,1].reshape(128,16)@W.T
                    signal=keys[:,k-7:k+1]@np.array([np.linalg.matrix_power(D,i) for i in range(8)])
                    v=(W.reshape(14,8,2).transpose(1,0,2)@signal)[:,::-1].cumsum(1)
                    u0=np.linalg.svd(v,full_matrices=False)[0]
                    score=np.sum(np.einsum('blrd,br->bld',u0,r)**2,axis=-1).max(1)
                    admit[:,2]=score<=tau
                    admit[:,3]=admit[:,2] & (np.diff(code[:,k-7:k+1],axis=-1)%4!=2).any(1)
                pred=est@A.T
                innovation=y[:,k,None]-np.einsum('srj,baj->basr',H,pred)
                for inc,L in enumerate(gains):
                    total=np.concatenate([innovation[:,:,0],innovation[:,:,2]+inc*innovation[:,:,1]],axis=-1)
                    est[admit==inc]=(pred+total@L.T)[admit==inc]
                if k>=start:sq+=(est-x[:,k,None])**2/(stop-start)
            worst=max(worst,float(abs(sq-ref[name][lo:lo+128]).max()))
    assert worst<1.e-10,worst
    for inc,gain in enumerate(gains):
        C=np.vstack([H[0],H[2]+inc*H[1]])
        N=np.kron(np.diag([1,1+inc]),R)
        Psi=np.eye(4)-gain@C
        P=np.eye(4);seq=[]
        for k in range(1,stop):
            P=Psi@(A@P@A.T+Q)@Psi.T+gain@N@gain.T
            if k>=start:seq.append(P)
        clean_cov.append({'retain':inc,'mse':np.trace(np.mean(seq,axis=0)),'third':np.mean(seq,axis=0)[2,2]})
    out=dict(cases=3*4*128,largest_error=worst,nominal_fixed=clean_cov)
    print(out);dump('regional_check.json',out)
if __name__=='__main__':main()
