import numpy as np
from geometry import (disk_mass_arc,disk_mass_exhaustive,graph_C,planar_margin)
from theory_audit import schemes,codebook


def test_dual_disk_algorithms_agree_for_finite_support():
    rng=np.random.default_rng(6031)
    for count in range(1,9):
        for _ in range(20):
            angles=rng.uniform(-np.pi,np.pi,count)
            points=np.c_[np.cos(angles),np.sin(angles)]
            probabilities=rng.dirichlet(np.ones(count))
            radius=rng.uniform(0,1)
            assert abs(disk_mass_arc(points,probabilities,radius)-
                       disk_mass_exhaustive(points,probabilities,radius))<1e-12


def test_named_scheme_geometry():
    designs=schemes()
    assert abs(planar_margin(codebook([0,90,180,270]))-np.sqrt(2))<1e-12
    assert abs(planar_margin(codebook([0,120,240]))-np.sqrt(3))<1e-12
    tri,p=designs['T_uniform']
    assert graph_C(tri,p,0)==.5
    assert graph_C(tri,p,np.sqrt(3)/2)==1.
    axes,p=designs['U_uniform']
    assert graph_C(axes,p,0)==1/3
    assert abs(graph_C(axes,p,1/np.sqrt(2))-2/3)<1e-12


def test_lower_quantile_uses_closed_endpoint():
    tri,p=schemes()['T_uniform']
    assert graph_C(tri,p,0.)==.5
    assert graph_C(tri,p,1e-9)==.5
    assert abs(graph_C(tri,p,np.sqrt(3)/2)-1.)<1e-12
