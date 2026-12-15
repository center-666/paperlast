"""Deterministic same-law phase comparison. Only frozen plant and threshold inputs."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
from itertools import product,permutations
from hashlib import sha256
import numpy as np
from scipy.linalg import null_space
import csv, json,sys,math
ROOT=Path(__file__).resolve().parent
IN=ROOT/"input"
OUT=ROOT/"tables"
OUT.mkdir(exist_ok=True)
ALPHA=1.02
P={"U":1/3,"F":.45}
ANGLES=np.linspace(0.,45.,181)
def save(name,records):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        a=csv.DictWriter(f,list(records[0]),lineterminator="\n")
        a.writeheader();a.writerows(records)
def dump(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
def rot(deg):
    x=np.deg2rad(deg);c=np.cos(x);s=np.sin(x)
    return np.stack([np.stack([c,-s],axis=-1),np.stack([s,c],axis=-1)],axis=-2)
def sym_inv(S):
    e,v=np.linalg.eigh(S)
    assert e.min()>0
    return (v/np.sqrt(e))@v.T
def sv(M):
    return np.linalg.svd(M,compute_uv=False)[...,-1]
def load():
    rc=json.loads((IN/"source_receipt.json").read_text(encoding="utf8"))
    for k,h in rc['files'].items():
        v=IN/Path(k).name
        if v.exists():assert sha256(v.read_bytes()).hexdigest()==h
    with np.load(IN/'original_platform.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}
def plant(data,e):
    i,j=data['links'][e];H=data['H'][j];A=data['A'];R=data['R'][j];Q=data['Q']
    D=np.linalg.solve(H.T,(H@A).T).T
    O=np.vstack([H@np.linalg.matrix_power(A,k) for k in range(8)])
    L=np.zeros((16,14))
    for t in range(1,8):
        for u in range(t):L[t*2:t*2+2,u*2:u*2+2]=O[2*(t-u-1):2*(t-u)]
    V=L@np.kron(np.eye(7),Q)@L.T+np.kron(np.eye(8),R)
    Z=null_space(O.T).T
    W=np.linalg.solve(np.linalg.cholesky(Z@V@Z.T),Z)
    frozen=data['time_blocks_8_0'][e].transpose(1,0,2).reshape(14,16)
    K=np.kron(np.eye(7,8,1),np.eye(2))-np.kron(np.eye(7,8),D)
    Omega=H@Q@H.T+R+D@R@D.T
    diff=K.T@np.linalg.solve(K@V@K.T,K)
    errors=dict(null_error=float(abs(W@O).max()),white_error=float(abs(W@V@W.T-np.eye(14)).max()),
        vs_archive=float(abs(W.T@W-frozen.T@frozen).max()),vs_difference=float(abs(W.T@W-diff).max()))
    assert max(errors.values())<1e-12 and np.linalg.det(D)>0
    return int(i),int(j),D,W,Omega,errors
def formula(sig,angle):
    x,y=sig;r=(x+y)/2;t=(x-y)/2;h=np.deg2rad(angle);c=1/np.sqrt(2)
    b1=np.sin(np.pi/4+h);b2=np.sin(np.pi/4-h)
    high=2*abs(r*c-t*b1);low=2*abs(r*c-t*b2)
    opp=2*(r-t*np.cos(h))
    assert np.all(high<=low+1e-11)
    return np.minimum(high,opp)
def run():
    data=load()
    pairs=np.array(list(permutations(range(4),2)))
    tri=np.array([s for s in product(range(4),repeat=3) if s[0]!=s[1] and s[1]!=s[2]])
    assert pairs.shape==(12,2) and tri.shape==(36,3)
    book=rot(ANGLES[:,None]+np.arange(4)*90)
    np.testing.assert_allclose(book[0],data["rotation_book"],atol=1.e-15)
    flags=(np.diff(tri,axis=1)%4==2)
    laws=np.stack([np.where(flags,p,(1-p)*.5).prod(1)/4 for p in P.values()])
    assert np.allclose(laws.sum(1),1)
    check=[];detail=[];links=[];dist=[];stress=[];source=[]
    allM=[];allG=[];allW=[];all3=[];allWord=[];allD=[]
    for e in range(6):
        i,j,D,W,Om,err=plant(data,e)
        sig=np.linalg.svd(D,compute_uv=False)
        a0,a1=sig
        x,y=pairs.T
        B=book[:,y]@D-D@book[:,x]
        raw=sv(B)
        whit=sv(sym_inv(Om)@B)**2
        G=raw.min(1)
        closed=np.sqrt(2)*a1-(a0-a1)*(np.sin(np.deg2rad(45+ANGLES))-1/np.sqrt(2))
        gap=abs(G-closed).max()
        assert gap<1e-13 and (np.diff(G)<0).all()
        powers=np.stack([np.eye(2),D,D@D])
        E=powers.reshape(6,2).T@powers.reshape(6,2)
        X=W[:,-6:]@(book[:,tri]@powers).reshape(len(ANGLES),36,6,2)@sym_inv(E)
        I=X.swapaxes(-1,-2)@X
        M=np.einsum('bt,atij->abij',laws,I)
        mn=np.linalg.eigvalsh(M)[...,0]
        per=np.linalg.eigvalsh(I)[...,0]
        assert np.max(abs(M-M[0]))<1e-13
        # The same pairs and the same base dynamics, with projected finite-window evidence.
        # Mean-of-minimum and minimum-of-mean have different quantifiers.
        expect=per@laws.T
        idx0=tri[:,0]==0
        badweights=laws[1]*idx0*4
        biased=np.einsum('t,atij->aij',badweights,I)
        changes=abs(biased-biased[0]).max()
        assert changes>1e-6
        # Cross-check per relative word without energy normalization or archived whitener.
        direct=data['time_blocks_8_0'][e].transpose(1,0,2).reshape(14,16)
        cols=direct[:,-6:]@(book[:,tri]@powers).reshape(len(ANGLES),36,6,2)
        T=np.linalg.cholesky(E)
        ref=cols@np.linalg.solve(T.T,np.eye(2))
        rr=np.einsum('bt,atri,atrj->abij',laws,ref,ref)
        eigdelta=np.max(abs(np.linalg.eigvalsh(rr)-np.linalg.eigvalsh(M)))
        assert eigdelta<1e-12
        allM.append(M);allG.append(raw);allW.append(whit);all3.append(per);allWord.append(I);allD.append(D)
        check.append(dict(edge=e,receiver=i,sender=j,sigma1=a0,sigma2=a1,condition=a0/a1,det=np.linalg.det(D),
                       sym_min=np.linalg.eigvalsh((D+D.T)/2)[0],commutator=np.linalg.norm(D@rot(90)-rot(90)@D,2),
                       info_drift=abs(M-M[0]).max(),closed_error=gap,biased_drift=changes,archive_eigen_error=eigdelta,**err))
        for k,ang in enumerate(ANGLES):
            pair=pairs[raw[k].argmin()]
            word=tri[per[k].argmin()]
            detail.append(dict(e=e,sender=j,receiver=i,angle_deg=ang,phiU=mn[k,0],phiF=mn[k,1],
                   raw_min=G[k],closed=closed[k],white2_min=whit[k].min(),white2_floor=G[k]**2/np.linalg.eigvalsh(Om)[-1],
                   worst_word3=per[k].min(),mean_min3_U=expect[k,0],mean_min3_F=expect[k,1],
                   worst_pair='-'.join(map(str,pair)),worst_word='-'.join(map(str,word)),
                   biased_phiF=np.linalg.eigvalsh(biased[k])[0]))
            assert whit[k].min()+1e-12>=G[k]**2/np.linalg.eigvalsh(Om)[-1]
        for k in (0,60,90,180):
            for a,arm in enumerate(P):
                m=M[k,a]
                links.append(dict(sender=j,receiver=i,phi_deg=ANGLES[k],arm=arm,I11=m[0,0],I12=m[0,1],I22=m[1,1],
                    lam_min=mn[k,a],raw_min=G[k],white2_min=whit[k].min(),worst_word3=per[k].min(),
                    expected_min3=expect[k,a],biased_min=np.linalg.eigvalsh(biased[k])[0] if a else ""))
    M=np.stack(allM);raw=np.stack(allG);white=np.stack(allW);I3=np.stack(all3)
    mean_eig=np.linalg.eigvalsh(M)[...,0]
    summary=[]
    idx=np.array([r['sender'] for r in check])
    for k,ang in enumerate(ANGLES):
        g=raw[:,k].min()
        summary.append(dict(angle_deg=ang,phiU=mean_eig[:,k,0].min(),phiF=mean_eig[:,k,1].min(),
                     gamma_raw=g,normalized=g/(2*ALPHA),critical_sender=idx[raw[:,k].min(1).argmin()],
                     min_white2=white[:,k].min(),min_white2_sender=idx[white[:,k].min(1).argmin()],
                     min_word3=I3[:,k].min(),min_word3_sender=idx[I3[:,k].min(1).argmin()],
                     min_mean_eig_U=(I3[:,k]@laws[0]).min(),min_mean_eig_F=(I3[:,k]@laws[1]).min(),
                     d=math.sqrt(.5)))
    np.savez_compressed(OUT/'orientation.npz',angles=ANGLES,edges=data['links'],D=np.array(allD),pairs=pairs,triples=tri,
        word_weight=laws,mean_info=M,raw_sv=raw,whitened_two=white,normalized_info3=np.stack(allWord))
    save('links.csv',check);save('edge_angle.csv',detail);save('selected.csv',links);save('curve.csv',summary)
    # Actual singular-value threshold, including anisotropic and conformal examples.
    t1=3+2*math.sqrt(2);t2=5+4*math.sqrt(2)
    kg=[1,1.01,1.25,2,5,t1-1e-5,t1,t1+1e-5,6,8,10,t2-1e-5,t2,t2+1e-5,12,16,50,100]
    maxerr=0.;n=0
    for k in kg:
        for l,r in [(0,0),(13,82),(114,231),(-27,66)]:
            D=rot(l)@np.diag([k,1])@rot(r)
            direct=sv(book[:,pairs[:,1]]@D-D@book[:,pairs[:,0]]).min(1)
            calc=formula((k,1),ANGLES)
            maxerr=max(maxerr,float(abs(direct-calc).max()));n+=len(direct)*12
            assert abs(direct-calc).max()<3.e-12
            assert direct.max()<=max(direct[0],direct[-1])+2.e-12
            if k>t2+1e-7:assert direct[-1]>direct[0]
            if 1.0000001<k<t2-1e-7:assert direct[-1]<direct[0]
            stress.append(dict(kappa=k,left=l,right=r,axis=direct[0],rotated=direct[-1],
                  min_sample=direct.min(),max_error=abs(direct-calc).max()))
    save('condition_check.csv',stress)
    def pct(name):return (summary[-1][name]/summary[0][name]-1)*100
    info=dict(angle_count=len(ANGLES),sv_pairs=raw.size,three_template_geometries=I3.size,
        three_weighted_terms=2*I3.size,raw_formula_error=max(r['closed_error'] for r in check),
        mean_entry_drift=np.max(abs(M-M[:,0:1])),raw_change_percent=pct('gamma_raw'),
        white2_change_percent=pct('min_white2'),word3_change_percent=pct('min_word3'),
        higher_condition_tests=n,max_extended_formula_error=maxerr,condition_formula=t1,condition_switch=t2,
        nonuniform_phase_drift_min=min(r["biased_drift"] for r in check),nonuniform_phase_drift_max=max(r["biased_drift"] for r in check))
    dump('audit.json',info)
    print(info)
    for i in (0,60,90,180):print(summary[i])
if __name__=='__main__':run()
