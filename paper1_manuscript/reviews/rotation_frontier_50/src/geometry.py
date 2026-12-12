"""Exact finite-support disk-mass and planar rotation geometry helpers."""
from __future__ import annotations
from itertools import combinations
import numpy as np


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=float)


def planar_margin(angles, alpha=1.0):
    """Worst pairwise formula on sym(D) >= alpha I, including same-sign zeros."""
    angles = np.asarray(angles, float)
    values = []
    for i, a in enumerate(angles):
        for j, b in enumerate(angles):
            if i == j:
                continue
            sa, sb = np.sin(a), np.sin(b)
            if sa*sb > 1e-13:
                value = 0.
            else:
                value = 2*alpha*abs(np.sin((b-a)/2))
            values.append(value)
    if not values:
        return 0.
    return float(min(values))


def disk_mass_arc(points, probabilities, radius):
    """Unit-circle arc sweep for the maximum closed-disk mass."""
    points = np.asarray(points, float)
    probabilities = np.asarray(probabilities, float)
    if radius < 0:
        return 0.
    if radius >= 1:
        return float(probabilities.sum())
    angles = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2*np.pi)
    width = 2*np.arcsin(radius)
    best = 0.
    for left in angles:
        deltas = np.mod(angles-left, 2*np.pi)
        best = max(best, float(probabilities[deltas <= width+2e-14].sum()))
    return best


def min_enclosing_radius(points):
    """Finite minimum-circle radius via 1/2/3-point boundary supports."""
    p = np.asarray(points, float)
    if len(p) <= 1:
        return 0.
    candidates = []
    for i in range(len(p)):
        candidates.append(p[i])
    for i, j in combinations(range(len(p)), 2):
        candidates.append((p[i]+p[j])/2)
    for i, j, k in combinations(range(len(p)), 3):
        a, b, c = p[i], p[j], p[k]
        mat = 2*np.stack((b-a, c-a))
        if abs(np.linalg.det(mat)) <= 1e-14:
            continue
        rhs = np.array([b@b-a@a, c@c-a@a])
        candidates.append(np.linalg.solve(mat, rhs))
    return min(float(np.linalg.norm(p-center, axis=1).max()) for center in candidates)


def disk_mass_exhaustive(points, probabilities, radius):
    """Subset/minimum-circle enumeration, independent of the arc sweep."""
    points = np.asarray(points, float)
    probabilities = np.asarray(probabilities, float)
    n, best = len(points), 0.
    for mask in range(1, 1 << n):
        ids = [i for i in range(n) if mask & (1 << i)]
        if min_enclosing_radius(points[ids]) <= radius+5e-13:
            best = max(best, float(probabilities[ids].sum()))
    return best


def row_disk_mass(angles, probabilities, radius):
    points = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    return disk_mass_arc(points, probabilities, radius)


def graph_C(angles, transition, radius):
    angles, transition = np.asarray(angles, float), np.asarray(transition, float)
    return max(row_disk_mass(angles, transition[i], radius) for i in range(len(angles)))


def beta_q(angles, transition, q):
    """Lower q-quantile radius for closed disks."""
    lo, hi = 0., 1.
    if graph_C(angles, transition, lo) >= q:
        return 0.
    for _ in range(60):
        mid = (lo+hi)/2
        if graph_C(angles, transition, mid) >= q:
            hi = mid
        else:
            lo = mid
    return hi
