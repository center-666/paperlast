"""Finite-window admission from a prescribed per-link energy bound. See Supplement S7."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import csv,os,json
for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[n]="1"
import numpy as np
from replay import plant,edges,nodes,H,A
R=Path(__file__).resolve().parent
I=R/'input';OUT=R/'tables'
def protocol():
    b=(I/'design_v1.json').read_bytes()
    assert sha256(b).hexdigest()=='2d27ec45a4685234e9ed2689396673edb13b62ef0d0b6151ad6e334a8c709ea0'
    return json.loads(b)
def read(f):
    with f.open(encoding='utf-8-sig') as z:return list(csv.DictReader(z))
def write(f,rows):
    with (OUT/f).open('w',encoding='utf-8-sig',newline='') as v:
        w=csv.DictWriter(v,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
plan=protocol()
cuts={x['arm']:float(x['tau']) for x in read(I/'confirmation_health.csv')}
arms=list(plan['schedules']);rules=plan['rules'];words_count=4*3**7
def word_order():
    digits=np.array(list(product(range(4),*(7*[range(3)]))),int)
    words=np.cumsum(digits+np.array([0]+[1]*7),axis=-1)%4
    return digits,words
def op():
    digits,words=word_order()
    book=plant['rotation_book'][words]
    qbank=[];coeff=[];fail_joint=[];joint_gain=[]
    # A full positive-sign bank, indexed by the applied eight-sample word.
    for e,(i,j) in enumerate(edges):
        D=H[j]@A@np.linalg.inv(H[j])
        powers=np.stack([np.linalg.matrix_power(D,k) for k in range(-7,1)])
        blocks=plant['time_blocks_8_0'][e]@(book@powers)
        rev=blocks[:,::-1]
        plus=rev.cumsum(1);minus=(rev*((-1.)**np.arange(8))[None,:,None,None]).cumsum(1)
        q,r=np.linalg.qr(plus,mode='reduced')
        assert abs(np.diagonal(r,axis1=-2,axis2=-1)).min()>1e-10
        qbank.append(q)
        V=q.transpose(0,2,1,3).reshape(words_count,14,16).swapaxes(-1,-2)
        X=V[:,None]@plus; Y=V[:,None]@minus
        # Independent even/odd components for a superposition with a shared onset.
        # Terminal block is an orthogonal image of the even component.
        B=(X+Y)/2;N=(X-Y)/2
        z=np.linalg.svd(N,compute_uv=False)
        assert z[:,0].max()<1e-11 and z[:,1:,-1].min()>1e-6
        Q=np.linalg.qr(N[:,1:],mode='reduced')[0]
        C=B.copy()
        C[:,1:]-=Q@(Q.swapaxes(-1,-2)@B[:,1:])
        mixed=np.linalg.svd(C,compute_uv=False)[...,-1]/np.sqrt(8)
        bad=mixed.min(1)<plan['tol']
        assert mixed[:,:7].min()>1.e-6 and mixed[~bad].min()>1.e-6
        joint_gain.append(mixed.min(1));fail_joint.append(bad)
        k=np.minimum(np.linalg.svd(X,compute_uv=False)[...,-1],np.linalg.svd(Y,compute_uv=False)[...,-1])/np.sqrt(8)
        coeff.append(k.min(1))
    kappa=np.stack(coeff);joint=np.stack(joint_gain)
    turns=(digits[:,1:]!=1).any(1)
    valid=kappa>plan['tol'];jvalid=~np.stack(fail_joint)
    assert (valid.sum(1)==8746).all() and turns.sum()==8744
    assert np.all(~jvalid|valid)
    decisions={};table=[]
    for a in arms:
        p=plan['schedules'][a]
        probs=np.prod(np.where(digits[:,1:]==1,p,(1-p)/2),axis=1)/4
        assert abs(probs.sum()-1)<1e-12
        gate=[np.ones_like(valid),valid,np.broadcast_to(turns,valid.shape)]
        for energy in plan['energy']:
            gate.append(kappa**2*energy>=cuts[a]+1)
        gate.append(jvalid)
        decisions[a]=np.stack(gate,axis=-1)
        assert np.all(np.diff(decisions[a][...,3:-1].astype(int),axis=-1)>=0)
        for idx,rname in enumerate(rules):
            for e,(i,j) in enumerate(edges):
                ok=decisions[a][e,:,idx]
                mn=(joint if rname=='joint_rank' else kappa)[e,ok].min() if ok.any() else 0
                table.append(dict(arm=a,rule=rname,edge=f'{j}->{i}',kept=int(ok.sum()),excluded=int((~ok).sum()),
                  trigger_probability=float(probs[~ok].sum()),minimum=mn,
                  bound=(cuts[a]+1)/mn**2 if mn>1e-9 else None,
                  incompatible_joint=int((ok&~jvalid[e]).sum())))
    write('admission_design.csv',table)
    np.savez_compressed(OUT/'admission_lookup.npz',kappa=kappa,joint=joint,words=words,**decisions)
    return np.stack(qbank),decisions
if __name__=='__main__':
    bank,dec=op()
    for r in read(OUT/'admission_design.csv'):
        if r['arm']=='F' and r['edge'] in ('1->0','31->17'):print(r['edge'],r['rule'],r['excluded'],round(float(r['trigger_probability']),6),r['incompatible_joint'],r['bound'])
