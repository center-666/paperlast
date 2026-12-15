"""Exact angle arithmetic in degrees. All sets are finite. No simulated trajectories."""
from fractions import Fraction as F
from itertools import product,combinations
from math import sin,cos,radians,sqrt,pi,ceil
from pathlib import Path
from hashlib import sha256
import csv,json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
H=F(180)
def sine(x):return sin(radians(float(x)))
def cosine(x):return cos(radians(float(x)))
def dist(x,y):
    t=(x-y)%360
    return min(t,360-t)
def f(x):
    return str(x.numerator) if x.denominator==1 else str(x)
def write(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as o:
        w=csv.DictWriter(o,fieldnames=list(data[0].keys()),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def family(s):
    s=F(s)
    if not 0<s<=90:raise ValueError("positive uniform margin requires 0<s<=90")
    n=int(H//s)
    q=H/n
    b=(n+1)*s-H
    h=b/(n-1)
    w=min(s+h,q)
    kind='regular' if w==q else 'offset'
    return n,w,kind,2*n if w==q else 6*n-2
def regular(k,jump=1,phase=0):
    assert k>=4 and k%2==0
    t=F(360,k)
    angles=sorted((phase+i*t)%360 for i in range(k))
    return {x:tuple((x+H+j*t*jump)%360 for j in (-1,0,1)) for x in angles}
def offset(n,s):
    s=F(s); h=((n+1)*s-H)/(n-1)
    a=s-h
    assert 0<h and a>=2*h
    points={F(0),H}
    rows={F(0):(H-s,H,H+s),H:(360-s,F(0),s)}
    for side in (0,H):
        for i in range(1,n+1):
            c=i*a+h
            triple=tuple((side+H+c+y)%360 for y in (-s,0,s))
            for x in (c-h,c,c+h):
                if (i==1 and x==c+h) or (i==n and x==c-h): continue
                assert x+side not in points
                rows[x+side]=triple
                points.add(x+side)
    assert len(rows)==6*n-2
    return dict(sorted(rows.items()))
def build(s):
    n,w,label,k=family(s)
    return regular(k) if label=='regular' else offset(n,s)
def compatible(x,y):
    return x in (0,180) or y in (0,180) or (x<180)!=(y<180)
def stats(book):
    allnodes=set(book)
    for x,ys in book.items():
        assert len(set(ys))>=3 and x not in ys and set(ys)<=allnodes
    theta=min(dist(x,y) if compatible(x,y) else 0 for x,v in book.items() for y in v)
    sep=min(dist(y,z) for v in book.values() for y,z in combinations(v,2))
    w=H-theta
    return w,sep,cosine(w/2) if theta else 0.,sine(sep/2)
def connected(book):
    def visit(adj):
        queue=[next(iter(book))];seen=set(queue)
        while queue:
            x=queue.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y);queue.append(y)
        return len(seen)==len(book)
    reverse={x:[] for x in book}
    for x,v in book.items():
        for y in v:reverse[y].append(x)
    return visit(book) and visit(reverse)
def admissible(book,s,w):
    return stats(book)[0]<=w and stats(book)[1]>=s
def table():
    tabs=[];cases=[];delrows=[];pointlist={}
    for s in (F(x,2) for x in range(40,181)):
        n,w,label,k=family(s)
        book=build(s); ww,ss,g,d=stats(book)
        assert w==ww and ss>=s and k==len(book) and g*g+d*d<1+2e-14
        tabs.append(dict(s_deg=float(s),n=n,w_exact=f(w),w_deg=float(w),gamma=g,
                         d_required=sine(s/2),d_real=d,s_actual_deg=float(ss),
                         min_states=k,construction=label,strongly_connected=int(connected(book))))
    for n in range(2,67):
        meet=H*F(2*n-1,2*n*n)
        for branch,s in [('regular',H/n),('tie',meet),('below',(meet+H/(n+1))/2),
                         ('above',(meet+H/n)/2),('other_tie',meet)]:
            book=offset(n,s) if branch=='other_tie' else build(s)
            bound=family(s)
            w,d,_,_=stats(book)
            assert w==bound[1] and d>=s and len(book)>=bound[3]
            cases.append(dict(n=n,case=branch,s=f(s),w=f(w),actual_s=f(d),K=len(book),
                              strongly_connected=int(connected(book))))
    for name,book in [('K4',regular(4)),('K6',regular(6)),('K8',regular(8)),
               ('K10s65',offset(2,65)),('K10s67.5',offset(2,F(135,2))),
               ('K16s48',offset(3,48)),('K10s72',regular(10,2)),('K14s77',regular(14,3))]:
        pointlist[name]={f(x):[f(y) for y in z] for x,z in book.items()}
    write("frontier.csv",tabs);write("constructions.csv",cases)
    save("examples.json",pointlist)
    print("exact designs",len(tabs),len(cases),"strong connectivity failures",sum(1-t['strongly_connected'] for t in cases))
    for r in tabs:
        if r['s_deg'] in [45,47,48,49,50,51,55,60,65,67.5,70,80,90]:print(r['s_deg'],r['min_states'],r['gamma'],r['s_actual_deg'])
if __name__=='__main__':table()
