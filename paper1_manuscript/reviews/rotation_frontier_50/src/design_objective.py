"""Reconstruct the main13 three-packet white-information objectives."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
INPUT=ROOT/'reviews/dual_residual_common_g_20261212/inputs'
ROT=np.array([[[1.,0.],[0.,1.]],[[0.,-1.],[1.,0.]],
              [[-1.,0.],[0.,-1.]],[[0.,1.],[-1.,0.]]])


def covariance(A,H,Q,R,width):
    out=np.zeros((2*width,2*width))
    for r in range(width):
        for s in range(width):
            lo=min(r,s)
            for ell in range(lo):
                ar=np.linalg.matrix_power(A,r-1-ell)
                ass=np.linalg.matrix_power(A,s-1-ell)
                out[2*r:2*r+2,2*s:2*s+2]+=H@ar@Q@ass.T@H.T
            if r==s:
                out[2*r:2*r+2,2*s:2*s+2]+=R
    return out


def design_matrices():
    with np.load(INPUT/'original_platform.npz',allow_pickle=False) as d:
        A,Q,H,R=d['A'],d['Q'],d['H'],d['R']
        senders=d['links'][:,1]
    rows=[]
    for edge,sender in enumerate(senders):
        h=H[sender];obs=np.vstack([h@np.linalg.matrix_power(A,k) for k in range(8)])
        z=null_space(obs.T).T
        sigma=covariance(A,h,Q,R[sender],8)
        gram=z@sigma@z.T
        w=np.linalg.solve(np.linalg.cholesky(gram),z)
        powers=np.stack([np.linalg.matrix_power(h@A@np.linalg.inv(h),k) for k in range(3)])
        energy=powers.reshape(6,2).T@powers.reshape(6,2)
        norm=np.linalg.inv(np.linalg.cholesky(energy).T)
        rows.append((w,powers,norm))
    return rows


def objective(p, matrices=None):
    if not 0<=p<=.5:
        raise ValueError('p outside closed design comparison range')
    matrices=design_matrices() if matrices is None else matrices
    words=np.array([(a,b,c) for a in range(4) for b in range(4) for c in range(4)
                    if a!=b and b!=c],dtype=int)
    steps=np.diff(words,axis=1)%4
    weights=np.prod(np.where(steps==2,p,(1-p)/2),axis=1)/4
    out={name:[] for name in ('Phi_plus','Phi_minus','Psi_minus')}
    for w,powers,norm in matrices:
        coded=np.einsum('ntij,tjk->ntik',ROT[words],powers).reshape(36,6,2)
        xplus=np.einsum('ra,nab->nrb',w[:,-6:],coded)@norm
        coded_minus=coded.copy()
        # The second waveform changes the sign of the middle packet block.
        coded_minus[:,2:4]*=-1
        xminus=np.einsum('ra,nab->nrb',w[:,-6:],coded_minus)@norm
        mplus=np.einsum('n,nri,nrj->ij',weights,xplus,xplus)
        mminus=np.einsum('n,nri,nrj->ij',weights,xminus,xminus)
        psi=np.zeros((2,2))
        for weight,xp,xm in zip(weights,xplus,xminus):
            projector=xp@np.linalg.pinv(xp)
            psi+=weight*(xm.T@projector@xm)
        out['Phi_plus'].append(float(np.linalg.eigvalsh(mplus)[0]))
        out['Phi_minus'].append(float(np.linalg.eigvalsh(mminus)[0]))
        out['Psi_minus'].append(float(np.linalg.eigvalsh(psi)[0]))
    return {key:float(min(value)) for key,value in out.items()}


def coefficient_audit(matrices):
    words=np.array([(a,b,c) for a in range(4) for b in range(4) for c in range(4) if a!=b and b!=c])
    opposites=(np.diff(words,axis=1)%4==2).sum(1)
    assert np.bincount(opposites).tolist()==[16,16,4]
    evaluators=[]
    results=[]
    for edge,(w,powers,norm) in enumerate(matrices):
        unprojected=(ROT[words]@powers)
        plus=w[:,-6:]@unprojected.reshape(-1,6,2)@norm
        unprojected[:,1]*=-1
        minus=w[:,-6:]@unprojected.reshape(-1,6,2)@norm
        projected=plus@(np.linalg.pinv(plus)@minus)
        grams=np.stack([z.transpose(0,2,1)@z for z in (plus,minus,projected)])
        loss=grams[1]-grams[2]
        assert np.linalg.eigvalsh(loss).min()>-1e-12
        k=np.stack([grams[:,opposites==n].mean(axis=1) for n in range(3)],axis=1)
        polynomial=np.stack((k[:,0],2*(k[:,1]-k[:,0]),k[:,0]-2*k[:,1]+k[:,2]),axis=1)
        np.testing.assert_allclose(polynomial[0]*np.array([1,-1,1])[:,None,None],polynomial[1],atol=2e-13)
        derivative=np.stack((polynomial[:,1],polynomial[:,1]+polynomial[:,2]),axis=1)
        eig=np.linalg.eigvalsh(derivative)
        assert eig[0].min()>0 and eig[1:].max()<0
        for p in (0.,.1,.3333333333333333,.45,.5):
            weights=np.prod(np.where(np.diff(words,axis=1)%4==2,p,(1-p)/2),axis=1)/4
            direct=np.einsum('gnij,n->gij',grams,weights)
            np.testing.assert_allclose(direct,polynomial[:,0]+p*polynomial[:,1]+p*p*polynomial[:,2],atol=2e-14)
        results.append(dict(edge=edge,groups=k.tolist(),polynomial=polynomial.tolist(),
                            endpoint_derivative_eigenvalues=eig.tolist(),
                            minimum_projection_loss=float(np.linalg.eigvalsh(loss).min())))
        evaluators.append(polynomial)
    a=np.stack(evaluators)
    changes=[]
    worst=None
    for p in np.linspace(0,.5,2001):
        current=np.argmin(np.linalg.eigvalsh(a[:,:,0]+p*a[:,:,1]+p*p*a[:,:,2])[...,0],axis=0).tolist()
        if current!=worst:
            changes.append(dict(p=float(p),worst_edge=current))
            worst=current
    return dict(edges=results,worst_senders_grid=changes,
                derivative_plus_min=min(np.asarray(r['endpoint_derivative_eigenvalues'])[0].min() for r in results),
                derivative_minus_max=max(np.asarray(r['endpoint_derivative_eigenvalues'])[1].max() for r in results),
                derivative_projected_max=max(np.asarray(r['endpoint_derivative_eigenvalues'])[2].max() for r in results))


def run():
    matrices=design_matrices()
    grid=np.linspace(0,.5,2001)
    rows=[]
    for p in grid:
        values=objective(float(p),matrices)
        rows.append({'p':float(p),**values})
    with (HERE/'tables/design_objective_grid.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    maxima={key:max(row[key] for row in rows) for key in ('Phi_plus','Phi_minus','Psi_minus')}
    selected={}
    for target in ('Phi_minus','Psi_minus'):
        def difference(p):
            v=objective(float(p),matrices)
            return v['Phi_plus']/maxima['Phi_plus']-v[target]/maxima[target]
        pstar=float(brentq(difference,0.,.5,xtol=5e-15))
        values=objective(pstar,matrices)
        retained=min(values['Phi_plus']/maxima['Phi_plus'],values[target]/maxima[target])
        selected[target]={'p':pstar,'retained_fraction':float(retained),
                          'values':values,'closed_box_maxima':maxima,
                          'crossing_residual':difference(pstar),
                          'attained_in_open_interval':bool(0<pstar<.5)}
    result={'p_values':{str(p):objective(p,matrices) for p in (0.,1/3,.45,.5)},
            'closed_box_reference_maxima':maxima,
            'relative_designs':selected,
            'note':'Grid brackets the global search. The objective is a minimum of finite continuous eigenvalue functions; report any boundary or near-tie rather than rounding to a spurious interior optimum.'}
    (HERE/'tables/design_objective_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\r\n')
    certificate=coefficient_audit(matrices)
    (HERE/'tables/design_coefficients.json').write_text(json.dumps(certificate,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
