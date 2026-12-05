"""Analytic geometry for axial and jointly rotated four-state alphabets."""
import csv
import itertools
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_fusion"))
import projection
import numpy as np
from scipy.linalg import null_space

rec=projection.rec
ROT=np.asarray(rec.book)
S=np.array([[np.cos(np.pi/4),-np.sin(np.pi/4)],[np.sin(np.pi/4),np.cos(np.pi/4)]])
ROT45=np.einsum("ab,sbc->sac",S,ROT)
WORDS={m:np.array([w for w in itertools.product(range(4),repeat=m)
                    if all(a!=b for a,b in zip(w,w[1:]))]) for m in range(2,9)}

def sigmin(mat):
    return np.linalg.svd(mat,compute_uv=False)[...,-1]

def all_transition_margins(D,book):
    vals=[]
    vectors=[]
    for a,b in itertools.product(range(4),repeat=2):
        if a==b:continue
        N=book[b]@D-D@book[a]
        u,s,v=np.linalg.svd(N)
        vals.append(s[-1]);vectors.append(v[-1])
    return np.asarray(vals),np.asarray(vectors)

def info_spectra(edge,D,book,W=None):
    if W is None:W=rec.W[edge].reshape(14,16)
    rows=[]
    for m,codes in WORDS.items():
        start=8-m
        raw=np.zeros((len(codes),16,2))
        powers=np.array([np.linalg.matrix_power(D,t) for t in range(m)])
        # Fill two-coordinate blocks in ordinary row-major order.
        for j in range(m):
            raw[:,2*(start+j):2*(start+j+1),:]=book[codes[:,j]]@powers[j]
        X=W@raw
        lam=np.linalg.eigvalsh(np.einsum("nri,nrj->nij",X,X))[:,0]
        rows.extend((edge,m,float(v)) for v in lam)
    return rows

def scalar_whitener(edge,c):
    from types import SimpleNamespace
    from matched_glrt import build_sender_geometry
    sender=int(rec.senders[edge]);H=rec.model.H[sender]
    A=c*np.eye(2)
    O=np.vstack([H@np.linalg.matrix_power(A,k) for k in range(5)])
    Z=null_space(O.T).T
    model=SimpleNamespace(A=A,H=H[None],Q=rec.model.Q,R=rec.R[edge][None],
                          Z=Z[None],links=np.array([[0,0]]))
    geom=build_sender_geometry(model,0,False,8)
    return geom.whitening_map

def main():
    data=np.load(rec.screen.GEOM,allow_pickle=False)
    lines=[]; infos=[]
    for label,D,books in [
        ("actual",rec.D, (ROT,ROT45)),
        ("scalar_c1.05",np.broadcast_to(1.05*np.eye(2),(6,2,2)),(ROT,ROT45)),
    ]:
        for edge in range(6):
            for name,book in zip(("axial","rot45"),books):
                margins,v=all_transition_margins(D[edge],book)
                lines.append(dict(model=label,edge=edge,codebook=name,worst_sigma=float(margins.min()),
                                  transition_index=int(margins.argmin()),v0=float(v[margins.argmin(),0]),
                                  v1=float(v[margins.argmin(),1])))
                W=scalar_whitener(edge,1.05) if label=="scalar_c1.05" else None
                infos.extend(dict(model=label,edge=e,codebook=name,m=m,lambda_min=lam)
                             for e,m,lam in info_spectra(edge,D[edge],book,W))
    for t in (3.,3+2*np.sqrt(2)):
        D=np.diag([1.,t])
        for name,book in (("axial",ROT),("rot45",ROT45)):
            margins,v=all_transition_margins(D,book)
            lines.append(dict(model=f"diag1_{t:.9f}",edge=-1,codebook=name,
                              worst_sigma=float(margins.min()),transition_index=int(margins.argmin()),
                              v0=float(v[margins.argmin(),0]),v1=float(v[margins.argmin(),1])))
    with (Path(__file__).parent/"geometry.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=lines[0],lineterminator="\n");w.writeheader();w.writerows(lines)
    with (Path(__file__).parent/"information.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=infos[0],lineterminator="\n");w.writeheader();w.writerows(infos)
    for r in lines:print(r)
if __name__=="__main__":main()
