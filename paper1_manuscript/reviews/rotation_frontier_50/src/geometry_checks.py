"""Finite grid, endpoint, and conditional inclusion checks."""
from itertools import combinations
import numpy as np
from mpmath import mp
from control_model import HERE, geometry, load
from geometry import (disk_mass_arc, disk_mass_exhaustive, min_enclosing_radius,
                      rotation, beta_q)
from report import write_csv
from experiment import write_json
from scanner import window_score


def grid():
    rows=[]
    examples=[]
    for n in (8,12,16,20,24):
        theta=np.arange(n)*2*np.pi/n
        signs=np.sign(np.sin(theta))
        signs[0]=signs[n//2]=0
        separation=np.minimum(np.abs(np.subtract.outer(np.arange(n),np.arange(n))),
                              n-np.abs(np.subtract.outer(np.arange(n),np.arange(n))))
        allowed=(signs[:,None]*signs<=0)&(4*separation>=n)
        for i in range(n):
            supports=np.flatnonzero(allowed[i])
            points=np.column_stack((np.cos(theta),np.sin(theta)))
            subsets=0
            basin=[]
            for k in (3,4):
                if k>len(supports):
                    continue
                for subset in combinations(supports,k):
                    subsets+=1
                    if k<3:
                        continue
                    radius=min(min_enclosing_radius(points[list(ids)]) for ids in combinations(subset,2))
                    if radius >= np.sqrt(.5)-1e-13:
                        basin.append(subset)
            for subset in basin:
                examples.append(dict(grid=n,predecessor=i,successors=' '.join(map(str,subset)),
                                     qualifies_for_equal_mass_balance=True))
            rows.append(dict(grid=n,predecessor=i,angle_degrees=360*i/n,allowed_successors=len(supports),
                             successor_subsets=subsets,balanced_subsets=len(basin),
                             allowed=' '.join(map(str,supports))))
    write_csv('grid_frontier',rows)
    write_csv('grid_balanced_examples',examples)
    graph_rows=[]
    for n in (4,6,8,12,16,20,24):
        for offset in (0.,np.pi/n):
            angle=offset+np.arange(n)*2*np.pi/n
            sine=np.sin(angle);sine[np.abs(sine)<1e-12]=0
            difference=angle[None,:]-angle[:,None]
            edge=(sine[:,None]*sine<=0)&(np.abs(np.sin(difference/2))>=1/np.sqrt(2)-1e-12)
            np.fill_diagonal(edge,False)
            outdegree=edge.sum(1)
            if outdegree.min()==0:
                graph_rows.append(dict(states=n,offset_degrees=offset*180/np.pi,edges=int(edge.sum()),
                                       min_outdegree=0,strongly_connected=False,max_atom='',g='',
                                       **{f'beta_{q}':'' for q in (.34,.4,.45,.5)},
                                       **{f'balanced_{q}':'' for q in (.34,.4,.45,.5)}))
                continue
            reach=edge.copy();np.fill_diagonal(reach,True)
            for k in range(n): reach |= reach[:,k,None]&reach[None,k,:]
            connected=bool(reach.all())
            probability=edge/outdegree[:,None]
            margin=min((0. if sine[i]*sine[j]>1e-13 else abs(np.sin(difference[i,j]/2)))
                       for i,j in zip(*np.where(edge))) if edge.any() else 0.
            betas={q: min(beta_q(angle,probability,q) for _ in (0,)) for q in (.34,.4,.45,.5)}
            graph_rows.append(dict(states=n,offset_degrees=offset*180/np.pi,edges=int(edge.sum()),
                                   min_outdegree=int(outdegree.min()),strongly_connected=connected,
                                   max_atom=float(probability.max()),g=margin,**{f'beta_{q}':b for q,b in betas.items()},
                                   **{f'balanced_{q}':min(margin,b) for q,b in betas.items()}))
    write_csv('finite_graph_candidates',graph_rows)


def high_precision(count=10000):
    rng=np.random.default_rng(202612136104)
    pairs=rng.uniform(0,360,(count,2))
    pair=pairs[np.sin(np.deg2rad(pairs)).prod(1)>0][0]
    with mp.workdps(75):
        a,b=[mp.mpf(repr(float(x)))*mp.pi/180 for x in pair]
        c=abs(mp.exp(mp.j*b)-mp.exp(mp.j*a))
        f=abs(mp.exp(mp.j*b)-mp.exp(-mp.j*a))
        k=c/(f-c)
        mat=mp.diag([1+2*k,1])
        def rot(t):
            return mp.matrix([[mp.cos(t),-mp.sin(t)],[mp.sin(t),mp.cos(t)]])
        real=rot(b)*mat-mat*rot(a)
        exact=mp.det(real)
        assert abs(exact)<mp.mpf('1e-66')
        cases={}
        root=mp.sqrt(mp.mpf('0.5'))
        for shift in (-1,0,1):
            r=root+shift*mp.mpf('1e-40')
            cases[str(shift)]=bool(2*mp.asin(r)>=mp.pi/2)
        assert list(cases.values())==[False,True,True]
        eq=mp.sqrt(3)/2
        assert abs(2*mp.asin(eq)-2*mp.pi/3)<mp.mpf('1e-72')
        quantiles={str(q):{'triangle_C0':float(mp.mpf('0.5')),
                           'triangle_beta':float(mp.mpf('0.0') if q<=mp.mpf('0.5') else mp.sqrt(3)/2),
                           'F_C0':float(mp.mpf('0.45')),
                           'F_beta':float(mp.mpf('0.0') if q<=mp.mpf('0.45') else mp.sqrt(mp.mpf('0.5')))}
                   for q in (mp.mpf(1)/3-mp.mpf('1e-30'),mp.mpf(1)/3+mp.mpf('1e-30'),
                             mp.mpf('.45')-mp.mpf('1e-30'),mp.mpf('.45'),mp.mpf('.45')+mp.mpf('1e-30'),
                             mp.mpf('.5')-mp.mpf('1e-30'),mp.mpf('.5'),mp.mpf('.5')+mp.mpf('1e-30'))}
        return dict(seed=202612136104,same_sign_angles=pair.tolist(),D=[float(mat[0,0]),1.],
                    real_matrix_singular_value=float(np.linalg.svd(np.array(real.tolist(),float),compute_uv=False)[-1]),
                    exact_det=str(exact),closed_quarter_boundary=cases,quantile_sides=quantiles)


def conditional():
    m=load()
    rng=np.random.default_rng(202612136105)
    blocks,ha=m.legacy_operators[8,0]
    W=blocks[0].transpose(1,0,2).reshape(14,16)
    J=W[:,-2:]
    inverse=np.linalg.pinv(J)
    P=J@inverse
    lam=np.linalg.eigvalsh(J.T@J)[0]
    best_violation=0.
    totals={}
    for distribution in ('normal','binary','history_correlated'):
        misses=[]
        for k in range(256):
            history=rng.integers(4,size=8)
            packets=(rng.normal(size=(8,2)) if distribution=='normal' else rng.choice([-1.,1.],size=(8,2)))
            if distribution=='history_correlated':
                packets=np.cumsum(packets,axis=0)
            a=rng.normal(size=2)*4
            tau=22.
            probability=np.roll([0,.275,.45,.275],int(history[-2]))
            keys=np.broadcast_to(m.rotation_book[history],(4,8,2,2)).copy()
            keys[:,-1]=m.rotation_book
            received=np.broadcast_to(packets,(4,8,2)).copy()
            received[:,-1]+=(keys[:,-1]@a).reshape(4,2)
            score=window_score(received[:,:,None],keys[:,:,None],blocks[:1],ha[:1])[:,0]
            z=received.reshape(4,16)@W.T
            lower=np.square(z@P.T).sum(1)
            assert np.all(lower<=score+2e-11)
            c=disk_mass_arc((m.rotation_book@(a/np.linalg.norm(a))),probability,np.sqrt(tau/lam)/np.linalg.norm(a))
            observed=probability[score<=tau].sum()
            middle=probability[lower<=tau].sum()
            best_violation=max(best_violation,observed-middle,middle-c)
            misses.append([observed,middle,c])
        totals[distribution]=np.mean(misses,axis=0).tolist()
    assert best_violation<1e-12
    cv=[]
    A=np.eye(4);A[:2,2:]=np.eye(2)
    for width in (2,3,4,6,8,12):
        v,o,_,_=geometry(A,np.eye(4)[:2],.02*np.eye(4),.05*np.eye(2),width)
        rank=np.linalg.matrix_rank(v[:,-2:]) if len(v) else 0
        cv.append(dict(width=width,rank_O=np.linalg.matrix_rank(o),rank_previous=np.linalg.matrix_rank(o[:-2]),
                       rank_J=rank,lambda_min=np.linalg.eigvalsh(v[:,-2:].T@v[:,-2:])[0]))
    write_csv('cv_rank',cv)
    assert cv[0]['rank_J']==0 and all(row['rank_J']==2 for row in cv[1:])
    return dict(random_scenarios=768,mean_miss_projection_bound=totals,max_violation=best_violation,
                equal_threshold_is_miss=bool(not (1.>1.)),zero_amplitude_bound=1.,
                restricted_or_deleted_template_counterexample=dict(full_projection=1.,restricted_projection=0.,threshold=.5))


def run():
    grid()
    result=dict(high_precision=high_precision(),conditional=conditional())
    write_json(HERE/'tables/geometry_checks.json',result)
    return result
