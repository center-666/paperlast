"""Independent rectangular and non-closed examples, and checks for all eight suffix lengths."""
from orientation import *
def whiten(A,H,Q,R):
    Y=np.stack([H@np.linalg.matrix_power(A,j) for j in range(8)])
    n=len(A);X=np.zeros((16,7*n))
    for k in range(1,8):
        for j in range(k):X[2*k:2*k+2,n*j:n*j+n]=Y[k-1-j]
    cov=X@np.kron(np.eye(7),Q)@X.T+np.kron(np.eye(8),R)
    Z=null_space(Y.reshape(16,n).T).T
    W=np.linalg.solve(np.linalg.cholesky(Z@cov@Z.T),Z)
    assert np.max(abs(W@cov@W.T-np.eye(len(Z))))<1.e-12
    return Y,W
def main():
    m=load()
    seq=np.asarray([a for a in product(range(4),repeat=8) if all(k!=j for k,j in zip(a,a[1:]))])
    assert len(seq)==8748
    keys=m['rotation_book'][seq]
    D0=m['A']; A=np.kron(np.eye(2),D0)
    H=np.column_stack((np.zeros((2,2)),np.diag([1.38612238,1.09935784])))
    R=.25*np.eye(2);Q=np.eye(4)
    D=H@A@np.linalg.pinv(H)
    np.testing.assert_allclose(D@H,H@A,atol=1e-13)
    om=H@Q@H.T+R+D@R@D.T
    _,W=whiten(A,H,Q,R)
    pairs=np.array(list(permutations(range(4),2)))
    M=m["rotation_book"]
    diff=M[pairs[:,1]]@D-D@M[pairs[:,0]]
    mmin=float(sv(sym_inv(om)@diff).min()**2)
    margins=[];window=[]
    for h in range(2,9):
        power=np.stack([np.linalg.matrix_power(D,k) for k in range(h)])
        X=W[:,-2*h:]@(keys[:,-h:]@power).reshape(-1,2*h,2)
        diff=keys[:,-h+1]@D-D@keys[:,-h]
        check=X.swapaxes(-1,-2)@X-diff.swapaxes(-1,-2)@np.linalg.solve(om,diff)
        margins.append(np.linalg.eigvalsh(check).min())
        window.append(sv(X).min()**2)
    assert min(margins)>-1.e-10
    a=np.diag([1.08,1.02,.9])
    H3=np.array([[1.,0.,1.],[0.,1.,1.]])
    Y,W3=whiten(a,H3,np.eye(3),.5*np.eye(2))
    X=W3@(keys@Y).reshape(-1,16,3)
    spectrum=sv(X)
    rel=np.linalg.norm(H3@a-H3@a@np.linalg.pinv(H3)@H3)/np.linalg.norm(H3@a)
    H0=np.diag([1.18727006,1.47535715,0.,0.])[:2]
    H1=np.diag([0.,0.,1.36599697,1.29932924])[2:]
    both=np.vstack([H0,H1])
    prior=A@A.T+np.eye(4)
    def trace(Y,V=np.eye(4)):return np.trace(np.linalg.solve(np.linalg.inv(V)+2*Y.T@Y,np.eye(4)))
    ans=dict(matrix_floor_4d=mmin,window_min_4d=min(window),slack_min=min(margins),
              rank_4d=int(np.linalg.matrix_rank(H)),local_rank=[int(np.linalg.matrix_rank(v)) for v in [H0,H1]],
              stack_rank=int(np.linalg.matrix_rank(both)),trace_local=trace(H0),trace_both=trace(both),after_predict_local=trace(H0,prior),after_predict_both=trace(both,prior),
              rank3_all=int((spectrum>1e-10).sum()),info_3d=spectrum.min()**2,closure_residual=rel)
    print(ans);dump("dimensions.json",ans)
    # Direct phase averaging for arbitrary lengths 1...8 on the six physical links.
    drift=0.;frozen=0.;samples=0
    for e in range(6):
        _,_,D,W,om,err=plant(m,e)
        for h in range(1,9):
            pows=np.stack([np.linalg.matrix_power(D,j) for j in range(h)])
            N=sym_inv(pows.reshape(-1,2).T@pows.reshape(-1,2))
            step=np.arange(3**(h-1))
            offsets=np.array([[0]+list(v) for v in product([1,2,3],repeat=h-1)]).cumsum(1)%4
            def expected(deg):
                val=0.
                for k in range(4):
                    r=rot(deg+(offsets+k)*90.)
                    y=W[:,-2*h:]@(r@pows).reshape(-1,2*h,2)@N
                    val+=y.swapaxes(-1,-2)@y*.25
                return val
            ref=expected(0)
            for ang in [7.25,15,22.5,31.75,45]:
                drift=max(drift,abs(expected(ang)-ref).max());samples+=len(offsets)
    print("Wordwise phase averages",samples,drift)
    assert drift<2.e-13
    dump('phase_lengths.json',dict(cases=samples,max_error=drift,rotations=[7.25,15,22.5,31.75,45],lengths=[1,2,3,4,5,6,7,8]))
if __name__=="__main__":main()
