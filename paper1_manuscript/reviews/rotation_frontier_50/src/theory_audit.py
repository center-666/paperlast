"""Reproduce finite-codebook geometry checks and emit numeric tables."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import (rotation, planar_margin, graph_C, disk_mass_arc,
                      disk_mass_exhaustive)


def codebook(angle_degrees):
    return np.deg2rad(np.asarray(angle_degrees, float))


def transition(rows):
    return np.asarray(rows, float)


def schemes():
    axes = [0., 90., 180., 270.]
    tri = [0., 120., 240.]
    out = {
        "T_uniform": (tri, np.array([[0,.5,.5],[.5,0,.5],[.5,.5,0.]])),
        "U_uniform": (axes, (np.ones((4,4))-np.eye(4))/3),
        "F_p045": (axes, np.array([[0,.275,.45,.275],[.275,0,.275,.45],
                                    [.45,.275,0,.275],[.275,.45,.275,0]])),
        "A10": (axes, np.array([[0,.45,.10,.45],[.45,0,.45,.10],
                                 [.10,.45,0,.45],[.45,.10,.45,0]])),
        "Q0": (axes, np.array([[0,.5,0,.5],[.5,0,.5,0],[0,.5,0,.5],[.5,0,.5,0.]])),
    }
    return {name:(codebook(a),p) for name,(a,p) in out.items()}


def run():
    rng = np.random.default_rng(2026121301)
    cases = schemes()
    radii = [0., .25, .5, 1/np.sqrt(2)-1e-10, 1/np.sqrt(2),
             np.sqrt(3)/2-1e-10, np.sqrt(3)/2, .95, 1.]
    rows=[]
    for name,(angles,p) in cases.items():
        points=np.stack((np.cos(angles),np.sin(angles)),axis=-1)
        for radius in radii:
            arc=max(graph_C(angles,p,radius),0.)
            brute=max(disk_mass_exhaustive(points,p[i],radius) for i in range(len(angles)))
            rows.append(dict(scheme=name,radius=radius,C_arc=arc,C_exhaustive=brute,
                             beta_half='',gamma=planar_margin(angles)))
            if abs(arc-brute)>1e-12:
                raise AssertionError((name,radius,arc,brute))
    with (HERE/'tables/disk_mass_checks.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    # Exact axial support mass and q-threshold diagnostics.
    qrows=[]
    for name,(angles,p) in cases.items():
        for q in (1/3-1e-8,1/3+1e-8,.45-1e-8,.45,.45+1e-8,.5-1e-8,.5,.5+1e-8):
            c0=graph_C(angles,p,0.)
            cside=graph_C(angles,p,1/np.sqrt(2))
            qrows.append(dict(scheme=name,q=q,C0=c0,C_side_closed=cside,
                              beta_q_zero=(c0>=q),gamma=planar_margin(angles)))
    with (HERE/'tables/quantile_thresholds.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=qrows[0].keys());w.writeheader();w.writerows(qrows)

    rotated=[]
    for offset in np.linspace(0,90,19):
        angles=codebook(np.array([0.,120.,240.])+offset)
        p=cases['T_uniform'][1]
        rotated.append(dict(offset_degrees=offset,gamma=planar_margin(angles),
                            C_at_zero=graph_C(angles,p,0.),
                            C_below_sqrt_half=graph_C(angles,p,1/np.sqrt(2)-1e-9),
                            C_at_sqrt_half=graph_C(angles,p,1/np.sqrt(2)),
                            C_at_half_chord=graph_C(angles,p,np.sqrt(3)/2)))
    with (HERE/'tables/rotated_triangle.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rotated[0].keys());w.writeheader();w.writerows(rotated)

    # 10,000 continuous angle pairs, including deterministic near-axis cases.
    pair_angles=rng.uniform(-np.pi,np.pi,(10000,2))
    eps=np.geomspace(1e-12,1e-2,200)
    pair_angles=np.concatenate((pair_angles,np.stack((np.zeros_like(eps),eps),axis=1),
                                np.stack((np.zeros_like(eps),np.pi-eps),axis=1)))
    min_defect=np.inf; worst=None
    max_formula_error=0.
    for a,b in pair_angles:
        ra,rb=rotation(a),rotation(b)
        theta=((b-a+np.pi)%(2*np.pi))-np.pi
        matrix=rotation(b)-rotation(a)
        base_exact=2*abs(np.sin(theta/2))
        real=float(np.linalg.svd(matrix,compute_uv=False)[-1])
        max_formula_error=max(max_formula_error,abs(real-base_exact))
        if np.sin(a)*np.sin(b)>1e-13:
            exact=0.
        else:
            exact=base_exact
        # Random D=I+S+K satisfies sym(D)>=I; the infimum cannot fall below the limit.
        for _ in range(3):
            g=rng.normal(size=(2,2)); sym=g@g.T
            k=rng.normal()*np.array([[0.,-1.],[1.,0.]])
            d=np.eye(2)+sym+k
            value=np.linalg.svd(rb@d-d@ra,compute_uv=False)[-1]
            defect=value-exact
            if defect<min_defect:
                min_defect,worst=defect,(float(a),float(b),value,exact,d.tolist())
    geometry={"seed":2026121301,"angle_pairs":len(pair_angles),"random_D_checks":len(pair_angles)*3,
              "minimum_sigma_minus_D_equals_I_formula":float(min_defect),"worst_case":worst,
              "maximum_real_matrix_formula_error":max_formula_error,
              "axial_gamma_alpha1":planar_margin(codebook([0,90,180,270])),
              "triangular_gamma_alpha1":planar_margin(codebook([0,120,240])),
              "triangular_Gamma_over_alpha":np.sqrt(3),"triangular_expected_energy_fraction":.75,
              "triangular_closed_beta_half":0.}
    (HERE/'tables/geometry_stress.json').write_text(json.dumps(geometry,indent=2)+'\n',encoding='utf-8')
    return geometry


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
