"""Independent circular feasibility, peeling and minimality, exact rational grids."""
from geometry import F,H,ROOT,OUT,write,save,dist,f
from itertools import combinations
from math import gcd
from functools import reduce

def scaled(values):
    return reduce(gcd,[int(2*v) for v in values]) if all((2*v).denominator==1 for v in values) else None
def peel(s,w,tick=F(1,2),initial=None):
    # No claims about the continuum from these finite-grid checks.
    assert (180/tick).denominator==1
    N=int(180/tick)
    data=set(range(2*N)) if initial is None else {int(a/tick) for a in initial}
    d=(s/tick).__ceil__()
    r=(w/tick).__floor__()
    assert 0<r<=N//2
    for it in range(2*N+1):
        notok=[]
        for x in data:
            # Consecutive admissible points on the centered arc. Earliest greedy
            # selection is exact for spacing within a semicircle.
            count=0;stop=-N
            for a in range(-r,r+1):
                if a<stop:continue
                y=(x+N+a)%(2*N)
                if y not in data:continue
                if (0<x<N and 0<y<N) or (x>N and y>N):continue
                count+=1;stop=a+d
                if count==3:break
            if count<3:notok.append(x)
        if not notok:break
        data.difference_update(notok)
    return {tick*v for v in data},it

def independent_frontier():
    from geometry import family,build,regular,offset
    out=[];drops=[]
    for u in range(40,181):
        s=F(u,2);n,w,label,k=family(s)
        l=u-1;h=180
        while h-l>1:
            mid=(h+l)//2
            if peel(s,F(mid,2))[0]:h=mid
            else:l=mid
        assert h>=w*2
        # Integer projection can make a half-degree grid coarser than the optimum.
        q=F(1,2*w.denominator)
        # Refine only as needed to represent BOTH the continuum optimum and the construction.
        from math import lcm
        q=F(1,lcm(s.denominator,w.denominator))
        nodes,it=peel(s,w,q)
        assert nodes and set(build(s))<=nodes
        fail,r=peel(s,w-q,q)
        assert not fail,(s,w,q)
        out.append(dict(s_exact=f(s),threshold_exact=f(w),integer_grid_halfdegree=h/2,
                        refined_tick=f(q),states_surviving=len(nodes),sweep_rounds=it,
                        below_surviving=len(fail),empty_rounds=r))
    examples=[(F(180,n),regular(2*n)) for n in (2,3,4,5,6,7)]
    examples += [(F(180,n+1)+F(1,2),offset(n,F(180,n+1)+F(1,2))) for n in (2,3,4,5,6)]
    examples+=[(F(65),offset(2,F(65)))]
    for s,book in examples:
        n,w,label,k=family(s)
        q=F(1,lcm(s.denominator,w.denominator))
        assert k==len(book)
        for x in book:
            rest=set(book)-{x}
            surviving,it=peel(s,w,q,rest)
            assert not surviving
            drops.append(dict(s=f(s),K=k,deleted=f(x),survivors=len(surviving),rounds=it))
    write('grid.csv',out);write('drop.csv',drops)
    print('Continuum constructor vs exact finite grid:',len(out),'deletion tests:',len(drops),
          'coarse grid disparities',sum(r["integer_grid_halfdegree"]!=float(F(r["threshold_exact"])) for r in out))
if __name__=='__main__':independent_frontier()
