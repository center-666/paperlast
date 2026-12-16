"""Check the covariance, nominal whitening and fixed-set MSE identity of Section 2."""
from pathlib import Path
import json
def check():
    import numpy as np
    from scipy.linalg import null_space, solve_discrete_are
    params=Path(__file__).resolve().parent.parent/'orthogonal_admission_2321'/'design.json'
    p=json.loads(params.read_text(encoding='utf-8-sig'))['regional']
    A=np.diag(p['A'])
    H1,H2,H3=np.eye(4)[p['components']]
    Q=p['Q']*np.eye(4)
    R=p['R']*np.eye(2)
    worst=0.
    # Compare the lifted covariance with direct state covariance propagation.
    for L in (2,3,8):
        O=np.vstack([H2@np.linalg.matrix_power(A,r) for r in range(L)])
        B=np.zeros((2*L,4*(L-1)))
        cov=[np.zeros_like(A)]
        for r in range(1,L):
            cov.append(A@cov[-1]@A.T+Q)
            for s in range(r):
                B[2*r:2*r+2,4*s:4*s+4]=H2@np.linalg.matrix_power(A,r-1-s)
        V=B@np.kron(np.eye(L-1),Q)@B.T+np.kron(np.eye(L),R)
        truth=np.empty_like(V)
        for i in range(L):
            for j in range(L):
                block=np.linalg.matrix_power(A,abs(i-j))@cov[min(i,j)]
                if j>i:block=block.T
                truth[2*i:2*i+2,2*j:2*j+2]=H2@block@H2.T+(R if i==j else 0.)
        Z=null_space(O.T).T
        assert Z.shape==(2*L-2,2*L)
        eig,U=np.linalg.eigh(Z@V@Z.T)
        assert min(eig)>0
        W=(U/np.sqrt(eig))@U.T@Z
        worst=max(worst,np.max(abs(V-truth)),np.max(abs(W@O)),np.max(abs(W@truth@W.T-np.eye(len(W)))))
    # The update with the two neighbors retained is linear. Symmetric quadrature
    # exactly integrates the first and second moments of the nominal linear error.
    H=np.vstack([H1,H2+H3])
    N=np.diag([p['R']]*2+[2*p['R']]*2)
    P=solve_discrete_are(A.T,H.T,Q,N)
    gain=np.linalg.solve(H@P@H.T+N,H@P).T
    F=(np.eye(4)-gain@H)@A
    baseline=np.vstack([2*np.eye(4),-2*np.eye(4)])
    other=baseline.copy()
    diff=np.zeros(4)
    for step in range(5):
        shift=np.array([.15,-.10]) if step<2 else np.zeros(2)
        baseline=baseline@A.T
        baseline-=baseline@H.T@gain.T
        other=other@A.T
        other+=(np.r_[0.,0.,shift]-other@H.T)@gain.T
        diff=F@diff+gain[:,2:]@shift
        gap=np.mean(np.sum(other**2-baseline**2,axis=1))
        worst=max(worst,np.max(abs(other-baseline-diff)),abs(gap-diff@diff))
    assert worst<1e-12
    print('Section 2 covariance, whitening and fixed-set moment checks, max discrepancy %.3g.'%worst)
if __name__=='__main__':
    check()
