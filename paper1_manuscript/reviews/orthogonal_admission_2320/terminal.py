"""Verify the design conversion, full parity condition, terminal rank equivalence and coefficient bounds."""
from pathlib import Path
from itertools import product
import json,csv
import numpy as np
from scipy.linalg import null_space
from orientation import load,plant
R=Path(__file__).resolve().parent
D=R/'tables'
def main():
    data=load()
    tests=0
    for n in (2,3,4):
        for m in (1,2):
            for A in (np.eye(n),np.roll(np.eye(n),1,axis=0),np.diag(np.arange(1,n+1)/n)):
                for H in (np.eye(m,n),np.ones((m,n))):
                    for length in (2,3,4,5,8):
                        O=np.vstack([H@np.linalg.matrix_power(A,k) for k in range(length)])
                        W=null_space(O.T).T
                        if not len(W):continue
                        assert np.max(np.abs(W@O))<1e-12
                        assert len(W)==len(O)-np.linalg.matrix_rank(O)
                        full=np.linalg.eigvalsh(W[:,-m:].T@W[:,-m:])[0]>1e-11
                        assert full==(np.linalg.matrix_rank(O[:-m])==np.linalg.matrix_rank(O))
                        tests+=1
    O=np.vstack([np.eye(2),np.eye(2)])
    W=np.hstack([-np.eye(2),np.eye(2)])/np.sqrt(2)
    v=np.array([0,0,0,1.])
    assert np.linalg.matrix_rank(np.column_stack((O,v)))==3
    assert np.allclose(W[:1]@O,0) and np.allclose(W[:1]@W[:1].T,1)
    assert np.linalg.norm(W[:1]@v)==0 and np.linalg.norm(W@v)>0
    coeff=[]
    for e in range(6):
        i,j,A,W,U,_=plant(data,e)
        c=np.linalg.svd(W[:,-2:],compute_uv=False)[-1]
        first=1/np.sqrt(np.linalg.eigvalsh(U)[-1])
        other=first*np.sqrt(2)*1.02/np.linalg.norm(A,2)
        assert c>=first-1.e-12
        coeff.append([j,c,first,other])
    cmin=min(x[1] for x in coeff)
    tau=json.loads((R/'input/THRESHOLDS.json').read_bytes())['thresholds']['F']
    examples=[]
    for amp in (12,14,16):
        psi=np.degrees(2*np.arcsin(np.sqrt(tau)/cmin/amp))
        n=int(180//psi);q=180/n
        w=min(q,(2*n*psi-180)/(n-1))
        count=2*n if psi>=(1-.5/n)*q else 6*n-2
        examples.append(dict(A0=amp,angle=psi,keys=count,gamma=np.cos(np.radians(w/2))))
    assert [r['keys'] for r in examples]==[4,4,10]
    assert [round(r['angle'],2) for r in examples]==[89.31,74.09,63.63]
    result=dict(terminal_cases=tests,partial_residual_counterexample=True,threshold=tau,
                coefficients=coeff,examples=examples)
    (D/'terminal.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(tests,'terminal tests, partial projection counterexample, 6 coefficient checks, 3 design examples.')
if __name__=='__main__':main()
