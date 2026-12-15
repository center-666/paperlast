"""Independent matrix and sample checks for the supplementary controls."""
from admission import *
from scipy.linalg import null_space,solve_discrete_are
def main():
    checks={}
    for filename,m in json.loads((I/'model_controls.json').read_bytes()).items():
        assert sha256((I/filename).read_bytes()).hexdigest()==m['sha256']
    # Time update for a unit sample period and two position measurements.
    Ac=np.eye(4);Ac[:2,2:]=np.eye(2);Hc=np.eye(4)[:2]
    diffs=[]
    for row in read(I/'position_rank.csv'):
        L=int(row['width'])
        O=np.stack([Hc@np.linalg.matrix_power(Ac,k) for k in range(L)])
        W=np.zeros((2*L,4*(L-1)))
        for k in range(1,L):
            W[2*k:2*k+2,:4*k]=O[:k][::-1].transpose(1,0,2).reshape(2,-1)
        O=O.reshape(-1,4);Z=null_space(O.T).T
        S=Z@(.02*W@W.T+.05*np.eye(2*L))@Z.T
        val=np.linalg.eigvalsh(Z[:,-2:].T@np.linalg.solve(S,Z[:,-2:]))[0] if len(Z) else 0.
        diffs.append(abs(val-float(row['lambda_min'])))
        assert np.linalg.matrix_rank(O)==int(row['rank_O']) and np.linalg.matrix_rank(O[:-2])==int(row['rank_previous'])
    assert max(diffs)<1e-11
    checks['position_error']=max(diffs)
    # Independent steady-state error matrices for all twelve retained subsets.
    As=np.diag([.99,1.02,.995,.98]);measure=np.eye(4)[[[0,1],[1,2],[1,3]]]
    norms=[]
    for i in range(3):
        assert np.linalg.matrix_rank(np.vstack([measure[i]@np.linalg.matrix_power(As,k) for k in range(4)]))==2
        for mask in range(4):
            selected=[j for n,j in enumerate(x for x in range(3) if x!=i) if mask&(1<<n)]
            M=np.vstack([measure[i],measure[selected].sum(0)]) if selected else measure[i]
            noise=np.diag([.05,.05]+([.05*len(selected)]*2 if selected else []))
            P=solve_discrete_are(As.T,M.T,.02*np.eye(4),noise)
            L=np.linalg.solve(M@P@M.T+noise,M@P).T
            norms.append(np.linalg.norm((np.eye(4)-L@M)@As,ord=2))
    assert abs(max(norms)-.996502767275)<1.e-9
    checks['regional_mode_max']=max(norms)
    # Verify the mix of two families using all two-step pairs, then check numerical joint gains.
    lookup=np.load(OUT/'admission_lookup.npz'); words=lookup['words']
    periodic=(words[:,2:]==words[:,:-2]).all(1)
    bad=periodic&(words%2==0).all(1)
    assert bad.sum()==2 and ((lookup['joint']<1e-9)==bad[None,:]).all()
    # Isotropic output dynamics. The two components can match a nominal trajectory only
    # when the keys repeat within each of the two parity classes.
    tag=plant['rotation_book'][words]
    same=tag[:,1::2]-tag[:,1:2]
    other=tag[:,0::2]-tag[:,0:1]
    joint_isotropic=(np.linalg.svd(np.concatenate((same,other),axis=1).reshape(len(tag),-1,2),compute_uv=False)[:,-1]<1.e-10)
    np.testing.assert_array_equal(joint_isotropic,periodic)
    assert int(periodic.sum())==12 and np.sum(periodic&lookup['F'][0,:,2])==8
    checks['isotropic_joint_fail']=int(periodic.sum())
    checks['missed_by_turn']=int(np.sum(periodic&lookup['F'][0,:,2]))
    cert=[]
    for k,(_,j) in enumerate(edges):
        D=H[j]@A@np.linalg.inv(H[j]);D2=D@D
        J=plant['rotation_book'][1]
        eig=np.linalg.eigvalsh((D2+D2.T)/2)[0]
        gap=np.linalg.svd(J@D2-D2@J,compute_uv=False)[-1]
        assert eig>0 and gap>1e-7
        cert.append([int(j),float(eig),float(gap)])
    checks['two_step']=cert
    # Compute the terminal stacked projection constant from a full output null space,
    # a complete QR basis for each individual suffix and ordinary least squares.
    from orientation import plant as rebuild
    eps=0
    for e in range(6):
        _,_,D,W,_,_=rebuild(plant,e)
        tags=plant['rotation_book'][words]
        for begin in range(0,len(words),500):
            t=tags[begin:begin+500];z=words[begin:begin+len(t)]
            x=np.stack([np.linalg.matrix_power(D,l-7) for l in range(8)])
            X=[];Y=[];P=[]
            for h in range(8):
                block=(t[:,h:]@x[h:]).reshape(len(t),-1,2)
                block2=block*((-1.)**np.repeat(np.arange(7-h,-1,-1),2))[None,:,None]
                X.append(W[:,2*h:]@block);Y.append(W[:,2*h:]@block2)
                P.append(np.linalg.svd(X[-1],full_matrices=False)[0])
            left=np.concatenate(P,axis=-1).swapaxes(-1,-2)[:,None]
            V=left@np.stack(X,axis=1);U=left@np.stack(Y,axis=1)
            single=np.minimum(np.linalg.svd(V,compute_uv=False)[...,-1],np.linalg.svd(U,compute_uv=False)[...,-1]).min(1)/np.sqrt(8)
            for a in arms:
                for n,E in enumerate(plan['energy']):
                    keep=E*single**2>=cuts[a]+1
                    assert (keep==lookup[a][e,begin:begin+len(t),3+n]).all()
            ev=(V+U)/2;od=(V-U)/2
            mixed=np.linalg.svd(ev-od@np.linalg.pinv(od)@ev,compute_uv=False)[...,-1].min(1)/np.sqrt(8)
            eps=max(eps,abs(mixed-lookup['joint'][e,begin:begin+len(t)]).max(),abs(single-lookup['kappa'][e,begin:begin+len(t)]).max())
    assert eps<1e-10
    checks['joint_and_separate_error']=eps
    with np.load(OUT/'new_paths.npz') as a:
        x=a['events'];n=a['healthy']
        assert x.shape==(6,512,3,3,8,4) and n.shape==(4096,3,1,8,4)
        for data in (x,n):
            assert not np.ptp(data[...,3],axis=-1).any()
            np.testing.assert_array_equal(data[...,1,:],data[...,-1,:])
        target=x[:,:,0,1,5,0]-x[:,:,0,1,2,0]
        published=json.loads((OUT/'new_primary.json').read_bytes())
        np.testing.assert_allclose(target.mean(1),published['by_scene'],atol=2e-12)
        checks['primary_relative_reduction']=1-x[:,:,0,1,5,0].mean()/x[:,:,0,1,2,0].mean()
        checks['primary_difference']=float(target.mean())
    with np.load(OUT/'variance_paths.npz') as z:
        for i,row in enumerate(read(OUT/'variance.csv')):
            assert float(row['threshold'])==np.sort(z['calibration'][:,i])[973]
            assert np.isclose(float(row['gap']),np.sqrt(z['events'][:,:,i,1].mean())-np.sqrt(z['events'][:,:,i,0].mean()))
    print(checks)
    (OUT/'additional_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
