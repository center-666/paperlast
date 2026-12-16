"""Check the manuscript's regional pairs and independent link-rank claims."""
from pathlib import Path
from fractions import Fraction as F
import json, csv, itertools
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'orthogonal_admission_2321'
def rank(rows):
    a=[[F(z) for z in r] for r in rows]
    j=0
    for col in range(len(a[0])):
        pick=next((i for i in range(j,len(a)) if a[i][col]),None)
        if pick is None:continue
        a[j],a[pick]=a[pick],a[j]
        pivot=a[j][col]
        a[j]=[x/pivot for x in a[j]]
        for i in range(j+1,len(a)):
            scale=a[i][col]
            a[i]=[x-scale*y for x,y in zip(a[i],a[j])]
        j+=1
    return j
def powers(H,d,L):
    return [[F(v)*d[i]**k for i,v in enumerate(row)] for k in range(L) for row in H]
def check():
    params=json.loads((OLD/'design.json').read_text(encoding='utf-8-sig'),parse_float=F)['regional']
    d=params['A']
    H=[[[int(t==i) for i in range(4)] for t in comps] for comps in params['components']]
    def regional(i,neighbors):
        return H[i]+([[sum(H[j][t][z] for j in neighbors) for z in range(4)] for t in range(2)] if neighbors else [])
    a,b=regional(0,[1,2]),regional(0,[2])
    matrices={'network':sum(H,[]),'node_1':H[0],'both':a,'only_3':b,'sender_2':H[1]}
    ranks={n:[rank(powers(Hx,d,L)) for L in (1,2,4)] for n,Hx in matrices.items()}
    assert ranks==dict(network=[4,4,4],node_1=[2,2,2],both=[3,4,4],only_3=[3,3,3],sender_2=[2,2,2])
    assert d[2]-d[3]==F(3,200)
    assert [rank(powers(H[1],d,L)) for L in range(1,9)]==[2]*8
    assert all(row[2]==0 for row in b) and d[2]==F(199,200)
    with (OLD/'results/regional_modes.csv').open(encoding='utf-8-sig') as fp:
        refs=list(csv.DictReader(fp))
    seen=set()
    for r in refs:
        i=int(r['receiver'])-1
        ns=tuple(int(j)-1 for j in r['senders'].split(',') if j)
        assert i not in ns
        M=regional(i,ns)
        assert rank(powers(M,d,4))==int(r['regional_rank'])
        for j,lam in enumerate(d):
            if abs(lam)>=1:
                test=[[int(i1==j1)*(lam-d[j1]) for j1 in range(4)] for i1 in range(4)]
                assert rank(test+M)==4
        seen.add((i,ns))
    assert len(seen)==12 and max(float(x['norm']) for x in refs)<.997
    # A separate algebraic counterexample, not an additional simulation.
    weights=[F('1.02'),F('.99'),F('.98')]
    local=[[0,1,0],[0,0,1]]
    left=[[1,0,0],[0,1,0]];right=[[-1,0,0],[0,1,0]]
    summed=local+[[a+b for a,b in zip(r1,r2)] for r1,r2 in zip(left,right)]
    assert rank(powers(local+left+right,weights,3))==3 and rank(powers(summed,weights,3))==2
    assert all(r[0]==0 for r in summed) and weights[0]>1
    return dict(lengths=[1,2,4],ranks=ranks,regional_full=a,regional_only3=b,unstable_visible=True,unobserved_eigenvalue=str(d[2]),modes=len(seen),max_archived_norm=max(float(x['norm']) for x in refs),counterexample_ranks=[3,2])
def verify_gains():
    import numpy as np
    from scipy.linalg import solve_discrete_are
    p=json.loads((OLD/'design.json').read_text(encoding='utf-8-sig'))['regional']
    A=np.diag(p['A']);Q=p['Q']*np.eye(4)
    H=np.eye(4)[p['components']]
    with (OLD/'results/regional_modes.csv').open(encoding='utf-8-sig') as fp:
        refs=list(csv.DictReader(fp))
    worst=0.;margin=1.;err=0.
    for r in refs:
        i=int(r['receiver'])-1
        neighbors=[int(j)-1 for j in r['senders'].split(',') if j]
        M=np.vstack([H[i],H[neighbors].sum(0)]) if neighbors else H[i]
        N=np.diag([p['R']]*2+[p['R']*len(neighbors)]*(2 if neighbors else 0))
        P=solve_discrete_are(A.T,M.T,Q,N)
        K=np.linalg.solve(M@P@M.T+N,M@P).T
        closed=(np.eye(4)-K@M)@A
        norm=np.linalg.norm(closed,2)
        err=max(err,abs(norm-float(r['norm'])))
        worst=max(worst,norm);margin=min(margin,np.linalg.eigvalsh(.997**2*np.eye(4)-closed.T@closed)[0])
    assert err<1.e-10 and margin>0
    print('Twelve mode norms recomputed. Maximum %.12f, minimum contraction slack %.9g.'%(worst,margin))
if __name__=='__main__':
    print(json.dumps(check()))
    verify_gains()
