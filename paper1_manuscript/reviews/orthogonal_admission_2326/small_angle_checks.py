"""Deterministic checks of the angle constructions and of the two template parameterizations."""
from fractions import Fraction as F
from itertools import combinations
from math import cos,radians,sqrt
def distance(x,y):
    return abs((x-y+180)%360-180)
def verify_rows(psi,layered):
    n=180//psi
    h=F(180,n)
    rows={}
    if layered:
        w=(2*n*psi-180)/(n-1)
        a,b=2*psi-w,w-psi
        assert (n+1)*a+2*b==180 and 0<2*b<=a
        for origin in (0,180):
            for s in range(1,n+1):
                xs=[s*a+b]
                if s<n:xs.append(s*a)
                if s>1:xs.append(s*a+2*b)
                targets=[(s-1)*a,s*a+b,(s+1)*a+2*b]
                for x in xs:
                    rows[origin+x]=[(origin+180+y)%360 for y in targets]
            rows[origin]=[(origin+180+v)%360 for v in (-psi,0,psi)]
        assert len(rows)==6*n-2
    else:
        w=h
        for s in range(2*n):
            x=h*s
            rows[x]=[(x+180+offset)%360 for offset in (-h,0,h)]
        assert len(rows)==2*n
    worst=0
    for x,ys in rows.items():
        assert len(set(ys))==3 and x not in ys
        assert min(distance(v,u) for u,v in combinations(ys,2))>=psi
        for y in ys:
            assert y in rows
            assert x in (0,180) or y in (0,180) or (x<180)!=(y<180)
            worst=max(worst,distance(x+180,y))
    assert worst==w
    return len(rows),w

def check():
    angles={F(x,2) for x in range(40,181)}
    for n in range(2,11):
        edge=F(180,n)*(1-F(1,2*n))
        angles.update([edge-F(1,100000),edge,edge+F(1,100000),F(180,n)])
    tests=0
    for psi in sorted(angles):
        n=180//psi
        h=F(180,n)
        cut=h*(1-F(1,2*n))
        for layered in ([False,True] if psi==cut else [psi<cut]):
            size,w=verify_rows(psi,layered)
            assert w==min(h,(2*n*psi-180)/(n-1)) and psi<=w<=90
            tests+=1
    assert verify_rows(F(135,2),False)==(4,90)
    assert verify_rows(F(135,2),True)==(10,90)
    assert verify_rows(F(65),True)==(10,80)
    assert verify_rows(F(48),True)==(16,54)
    assert 1.05*cos(radians(36))-.05>1/sqrt(2)
    print('Rational angle checks:',len(angles),'angles and',tests,'tables. Both boundary solutions verified.')

def matrix():
    import numpy as np
    from scipy.linalg import null_space
    from math import pi
    def rot(x):
        return np.array([[np.cos(x),-np.sin(x)],[np.sin(x),np.cos(x)]])
    def sv(D,u,v):return np.linalg.svd(rot(v)@D-D@rot(u),compute_uv=False)[-1]
    maxerr=0
    for D in (np.eye(2),np.array([[1.08,.05],[.01,1.05]]),np.diag([3+2*sqrt(2),1]),np.diag([9.,1.])):
        a,b=np.linalg.svd(D,compute_uv=False)
        for offset in np.linspace(0,pi/4,19):
            worst=np.inf
            for i in range(4):
                for j in range(4):
                    if i==j:continue
                    u,v=offset+i*pi/2,offset+j*pi/2
                    z=sv(D,u,v)
                    ref=abs((a+b)*abs(np.sin((v-u)/2))-(a-b)*abs(np.sin((v+u)/2)))
                    maxerr=max(maxerr,abs(z-ref))
                    worst=min(worst,z)
            if a/b<=3+2*sqrt(2):
                pred=(a+b)/sqrt(2)-(a-b)*np.sin(pi/4+offset)
                maxerr=max(maxerr,abs(worst-pred))
    D=np.array([[1.08,.05],[.01,1.05]])
    H=np.eye(4)[:2]
    A=np.zeros((4,4))
    A[:2,:2]=D
    A[2:,2:]=np.diag([.95,.9])
    for L in (2,3,8):
        O=np.vstack([H@np.linalg.matrix_power(A,r) for r in range(L)])
        Z=null_space(O.T).T
        W=np.diag(np.linspace(.9,1.1,len(Z)))@Z
        for offset in range(L):
            out=np.vstack([rot(r*pi/2)@np.linalg.matrix_power(D,r-offset) if r>=offset else np.zeros((2,2)) for r in range(L)])
            state=np.vstack([rot(r*pi/2)@H@np.linalg.matrix_power(A,r-offset) if r>=offset else np.zeros((2,4)) for r in range(L)])
            def projector(X):return W@X@np.linalg.pinv(W@X)
            maxerr=max(maxerr,np.max(abs(state-out@H)),np.max(abs(projector(state)-projector(out))))
    assert maxerr<1e-12
    print('Singular-value and projection checks, maximum discrepancy %.3g.'%maxerr)
if __name__=='__main__':
    check()
    matrix()
