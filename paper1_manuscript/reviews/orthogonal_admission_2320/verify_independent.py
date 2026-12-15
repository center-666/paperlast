"""Second implementation via observation differences and direct 2-by-2 products."""
from pathlib import Path
from itertools import product
from math import pi,sin,cos,sqrt,asin,log
import json,hashlib,csv
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"tables"
def trig(a):return np.array([[cos(a),-sin(a)],[sin(a),cos(a)]])
def e2(M):
    u,v,w=M[...,0,0],M[...,1,1],(M[...,1,0]+M[...,0,1])/2
    return ((u+v)-np.hypot(u-v,2*w))*.5
def minimum(B):
    a,b,c,d=B[...,0,0],B[...,0,1],B[...,1,0],B[...,1,1]
    return abs(np.hypot(a+d,c-b)-np.hypot(a-d,c+b))*.5
def main():
    mp.mp.dps=70
    base=ROOT/'input/original_platform.npz'
    assert hashlib.sha256(base.read_bytes()).hexdigest()=="68c5884de284c81e83bd3d987483da39f049f19e84b1527f44d3ea29c6258647"
    data=np.load(base)
    z=np.load(OUT/'orientation.npz')
    angles=z['angles']; pairs=z["pairs"]; trip=z["triples"]
    outputs=[];diffs=[]
    theta=np.array([[trig(np.deg2rad(t)+k*pi/2) for k in range(4)] for t in angles])
    for l,(i,j) in enumerate(data['links']):
        H=data['H'][j]; D=H@data["A"]@np.linalg.inv(H)
        R=data['R'][j]
        K=np.kron(np.eye(7,8,k=1),np.eye(2))-np.kron(np.eye(7,8),D)
        cov=np.kron(np.eye(7),H@data['Q']@H.T)+K@np.kron(np.eye(8),R)@K.T
        W=np.linalg.solve(np.linalg.cholesky(cov),K)
        ep=np.stack([np.eye(2),D,D@D])
        E=sum(x.T@x for x in ep)
        # Unique positive square root of a 2 by 2 real positive definite matrix.
        det=sqrt(np.linalg.det(E))
        N=np.linalg.solve(E+det*np.eye(2),np.eye(2))*sqrt(np.trace(E)+2*det)
        B=theta[:,pairs[:,1]]@D-D@theta[:,pairs[:,0]]
        raw=minimum(B);white=e2(B.swapaxes(-1,-2)@np.linalg.solve(cov[:2,:2],B))
        d=minimum(theta[:,pairs[:,1]]-theta[:,pairs[:,0]]).min(1)/2
        X=sum(W[:,-6+2*r:(-4+2*r) or None]@theta[:,trip[:,r]]@ep[r]@N for r in range(3))
        G=X.swapaxes(-1,-2)@X
        errs=dict(raw=float(abs(raw-z['raw_sv'][l]).max()),w2=float(abs(white-z['whitened_two'][l]).max()),
                    w3=float(abs(G-z['normalized_info3'][l]).max()),separation=float(abs(d-sqrt(.5)).max()))
        for a,(arm,p) in enumerate([("U",1/3),("F",.45)]):
            T=np.zeros((4,4))
            for f0 in range(4):
                T[f0,(f0+2)%4]=p;T[f0,(f0+1)%4]=T[f0,(f0-1)%4]=(1-p)/2
            w=T[trip[:,0],trip[:,1]]*T[trip[:,1],trip[:,2]]/4
            G0=np.stack([sum(gg*wt for gg,wt in zip(g,w)) for g in G])
            errs[arm]=float(abs(G0-z['mean_info'][l,:,a]).max())
        for r in (0,60,90,180):
            a=angles[r]
            outputs.append(dict(sender=int(j),receiver=int(i),deg=a,
                 min_white2=white[r].min(),arg_white2=pairs[white[r].argmin()].tolist(),
                 min_word3=e2(G[r]).min(),arg_word3=trip[e2(G[r]).argmin()].tolist()))
        diffs.append(errs)
    assert max(max(d.values()) for d in diffs)<1e-12
    # Analytic breakpoints and both branches at the extremes using high precision.
    k0=3+2*mp.sqrt(2); k1=5+4*mp.sqrt(2)
    def scalar(k,ph):
        m=mp.matrix([[k,0],[0,1]])
        def R(t):return mp.matrix([[mp.cos(t),-mp.sin(t)],[mp.sin(t),mp.cos(t)]])
        def pair(a,b):
            B=R(b)*m-m*R(a)
            s=mp.svd(B,compute_uv=False)
            return s[1]
        v=min(pair(ph+u*mp.pi/2,ph+w*mp.pi/2) for u,w in pairs.tolist())
        calc=min(abs((k+1)/mp.sqrt(2)-(k-1)*mp.sin(mp.pi/4+ph)),k+1-(k-1)*mp.cos(ph))
        return v,abs(v-calc)
    high=[];worst=mp.mpf(0)
    for k in [mp.mpf(1),mp.mpf(2),k0,mp.mpf(8),k1,mp.mpf(12),mp.mpf(100)]:
        qa=[0,mp.pi/8,mp.pi/4]
        if k>k0:qa.append(mp.asin((k+1)/((k-1)*mp.sqrt(2)))-mp.pi/4)
        for ph in qa:
            v,err=scalar(k,ph)
            worst=max(worst,err)
            high.append(dict(cond=mp.nstr(k,25),phi=mp.nstr(ph*180/mp.pi,25),margin=mp.nstr(v,24)))
    assert worst<mp.mpf('1e-60')
    # A full-rank word is not needed to constrain the terminal block.
    # Independently check the original positive bank, actual covered families and masks.
    words=np.array([[0]+list(z) for z in product(range(4),repeat=7)])
    words=np.vstack([((words[(np.diff(words,axis=1)!=0).all(1)]+k)%4) for k in range(4)])
    assert len(words)==8748
    book=data['rotation_book'][words]
    flips=(np.diff(words,axis=1)%4==2).all(axis=1)
    cert=[]
    for l,(i,j) in enumerate(data["links"]):
        D=z['D'][l];W=data['time_blocks_8_0'][l].transpose(1,0,2).reshape(14,16)
        P=np.stack([np.linalg.matrix_power(D,t) for t in range(-7,1)])
        blocks=W.reshape(14,8,2).transpose(1,0,2)@(book@P)
        cum=blocks[:,::-1].cumsum(1)
        alt=(blocks[:,::-1]*((-1.)**np.arange(8))[None,:,None,None]).cumsum(1)
        q=np.linalg.qr(cum,mode='reduced')[0]
        # RMS of all projected signals is a lower bound on their maximum.
        S=q.transpose(0,2,1,3).reshape(len(words),14,16)
        sm=np.linalg.svd(S,compute_uv=False)[:,-1]
        assert sm.min()>.01
        for sign,mat in (('positive',cum),('alternating',alt)):
            sv=np.linalg.svd(S.swapaxes(1,2)[:,None]@mat,compute_uv=False)[...,-1]/sqrt(8)
            for h in range(1,9):
                ok=sv[:,h-1]>1.e-9
                fail=flips&(words[:,0]%2==0) if sign=="alternating" and h==8 else np.zeros(len(words),bool)
                assert np.array_equal(~ok,fail)
                assert sv[ok,h-1].min()>1e-6
                cert.append(dict(sender=int(j),receiver=int(i),wave=sign,h=h,total=len(words),rank_fail=int(fail.sum()),
                        min_bank_sv=sm.min(),kappa_rank=sv[ok,h-1].min(),kappa_seven=sv[~flips,h-1].min()))
    with (OUT/'certificate.csv').open("w",encoding="utf-8-sig",newline='') as f:
        r=csv.DictWriter(f,list(cert[0]),lineterminator='\n');r.writeheader();r.writerows(cert)
    F=data["F_lookup"]
    rho=float(np.linalg.svd(F,compute_uv=False)[...,0].max())
    r5=float(np.linalg.svd(F[:,data['receiver_ids']],compute_uv=False)[...,0].max())
    assert rho<=.097 and r5<.049
    ans=dict(differences=diffs,high_precision=high,high_error=mp.nstr(worst,5),
        endpoints=outputs,mask_rho_all=rho,mask_rho_five=r5,kappa_all=min(float(r["kappa_seven"]) for r in cert))
    (OUT/"independent.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf8")
    print("Independent errors",max(max(v.values()) for v in diffs),'70 decimal digits',mp.nstr(worst,8))
    print('bank',ans['mask_rho_all'],ans['mask_rho_five'],ans['kappa_all'])
if __name__=="__main__":main()
