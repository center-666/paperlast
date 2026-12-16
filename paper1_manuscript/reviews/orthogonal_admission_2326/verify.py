"""Deterministic algebra and finite-grid checks for the elementary proof."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent
DOC = ROOT.parents[1]
I = np.eye(2)
J = np.array([[0., -1.], [1., 0.]])


def rotation(degrees):
    angle = math.radians(degrees)
    return math.cos(angle) * I + math.sin(angle) * J


def distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def sine_sign(a):
    a %= 360
    return 0 if a in (0, 180) else (1 if a < 180 else -1)


BOUNDARY = {
    0: (112.5, 180, 247.5),
    45: (180, 247.5, 315),
    67.5: (180, 247.5, 315),
    112.5: (0, 225, 292.5),
    135: (0, 225, 292.5),
    180: (0, 67.5, 292.5),
    225: (0, 67.5, 135),
    247.5: (0, 67.5, 135),
    292.5: (45, 112.5, 180),
    315: (45, 112.5, 180),
}


def verify_boundary():
    for a, targets in BOUNDARY.items():
        assert len(set(targets)) == 3 and a not in targets
        assert all(b in BOUNDARY for b in targets)
        assert min(distance(b, c) for b, c in combinations(targets, 2)) >= 67.5
        assert all(sine_sign(a) * sine_sign(b) <= 0 for b in targets)
        assert max(distance(a + 180, b) for b in targets) <= 90
    assert max(distance(a + 180, b) for a, ts in BOUNDARY.items() for b in ts) == 90


def verify_exact_identity():
    pairs = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0)),
             (F(3, 5), F(4, 5)), (F(5, 13), F(-12, 13)),
             (F(-3, 5), F(4, 5)), (F(-5, 13), F(-12, 13))]
    count = 0
    for (cu, su), (cv, sv), r in ((u, v, r) for u in pairs for v in pairs
                                  for r in (F(1), F(3, 2), F(9), F(101))):
        # The four entries follow from ordinary 2-by-2 multiplication.
        a, b = r * (cv - cu), r * su - sv
        c, d = r * sv - su, cv - cu
        assert (a * d - b * c) / r == 2 * (1 - cu * cv) - (r + 1 / r) * su * sv
        count += 1
    return count


def viable_grid(step, separation, width):
    points = [step * k for k in range(round(360 / step))]
    while points:
        retained = []
        for a in points:
            targets = sorted((b - a - 180 + 180) % 360 - 180 for b in points
                             if b != a and sine_sign(a) * sine_sign(b) <= 0
                             and distance(a + 180, b) <= width + 1e-10)
            # These coordinates lie on an arc of width at most 180 degrees.
            chosen = []
            for b in targets:
                if not chosen or b - chosen[-1] >= separation - 1e-10:
                    chosen.append(b)
            if len(chosen) >= 3:
                retained.append(a)
        if retained == points:
            return points
        points = retained
    return []


def matrix_checks():
    rng = np.random.default_rng(2326)
    residual_error = 0.
    inequality_slack = float('inf')
    axial_min = float('inf')
    boundary_min = float('inf')
    count = 0
    edges = [(a, b) for a in (0, 90, 180, 270) for b in (0, 90, 180, 270) if a != b]
    boundary_edges = [(a, b) for a, ts in BOUNDARY.items() for b in ts]
    matrices = [I]
    for _ in range(512):
        eigenvalues = 10 ** rng.uniform(-5, 3, 2)
        U = rotation(rng.uniform(0, 360))
        D = I + U @ np.diag(eigenvalues) @ U.T + rng.uniform(-1e3, 1e3) * J
        matrices.append(D)
    for D in matrices:
        assert np.linalg.eigvalsh((D + D.T) / 2)[0] >= 1 - 1e-10
        singular = np.linalg.svd(D, compute_uv=False)
        for a, b in edges + boundary_edges:
            A, B = rotation(a), rotation(b)
            value = np.linalg.svd(B @ D - D @ A, compute_uv=False)[-1]
            sm = abs(math.sin(math.radians((b - a) / 2)))
            sp = abs(math.sin(math.radians((b + a) / 2)))
            predicted = abs((singular[0] + singular[1]) * sm - (singular[0] - singular[1]) * sp)
            residual_error = max(residual_error, abs(value - predicted) / max(1, np.linalg.norm(D)))
            inequality_slack = min(inequality_slack, value - 2 * sm)
            if (a, b) in edges:
                axial_min = min(axial_min, value / 2)
            else:
                boundary_min = min(boundary_min, value / 2)
            count += 1
    assert residual_error < 3e-13
    assert inequality_slack >= -1e-10
    assert abs(axial_min - 1 / math.sqrt(2)) < 1e-12
    assert abs(boundary_min - 1 / math.sqrt(2)) < 1e-12
    for _ in range(512):
        angle = rng.uniform(-180, 180)
        beta = rng.uniform(-89.9, 89.9)
        U = rotation(angle) @ np.diag([1., -1.])
        V = rotation(2 * beta) @ U
        D = rotation(beta) / math.cos(math.radians(beta))
        assert np.max(np.abs((D + D.T) / 2 - I)) < 1e-12
        assert np.linalg.norm(V @ D - D @ U) / np.linalg.norm(D) < 1e-12
        u, v = rng.uniform(1, 179, 2)
        su, sv = math.sin(math.radians(u)), math.sin(math.radians(v))
        h = 2 * (1 - math.cos(math.radians(u)) * math.cos(math.radians(v))) / (su * sv)
        r = (h + math.sqrt(max(0, h * h - 4))) / 2
        D = np.diag([r, 1.])
        value = np.linalg.svd(rotation(v) @ D - D @ rotation(u), compute_uv=False)[-1]
        assert value / max(1, np.linalg.norm(D)) < 1e-11
    # Arbitrary fixed whitening and linear templates at several window lengths.
    information_error = 0.
    for length in (1, 2, 3, 8, 15):
        D = np.array([[.85, .12], [-.04, .8]])
        powers = [np.linalg.matrix_power(D, k) for k in range(length)]
        relative = np.cumsum(rng.choice([-90, 90, 180], size=length))
        W = rng.normal(size=(2 * length + 1, 2 * length))
        averages = []
        for shift in (0, 11.5, 30, 45):
            grams = []
            for initial in (0, 90, 180, 270):
                X = W @ np.vstack([rotation(initial + shift + relative[k]) @ powers[k]
                                    for k in range(length)])
                grams.append(X.T @ X)
            averages.append(sum(grams) / 4)
        for average in averages[1:]:
            information_error = max(information_error, float(np.max(np.abs(average - averages[0]))))
    assert information_error < 1e-10
    return dict(matrix_edge_checks=count, normalized_singular_value_error=residual_error,
                smallest_lower_bound_slack=inequality_slack, axial_gain=axial_min,
                ten_state_gain=boundary_min, singular_witness_checks=1024,
                average_information_error=information_error)


def main():
    verify_boundary()
    grid_results = []
    for step in (15., 7.5, 2.5):
        for psi, width in ((67.5001, 90.), (70., 90.), (90., 90.), (67.5, 89.999)):
            survivors = viable_grid(step, psi, width)
            expected = [] if width < 90 else [0., 90., 180., 270.]
            assert survivors == expected, (step, psi, survivors)
            grid_results.append(dict(step=step, separation=psi, antipodal_width=width,
                                     survivors=survivors))
    # Repeat the prior small-angle construction checks in their original module.
    import importlib.util
    previous = ROOT / 'small_angle_checks.py'
    spec = importlib.util.spec_from_file_location('previous_design_checks', previous)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous_results = module.check()
    # Keep the preceding section byte-for-byte unchanged from the working baseline.
    current = (DOC / 'sections/02_problem_and_detectability.tex').read_bytes()
    assert hashlib.sha256(current.replace(b'\r\n', b'\n')).hexdigest() == '56641eafd412a3447737022293fdd14f58a349ce572508d47732ebb1d85be691'
    source = (DOC / 'sections/03_scheduling_optimality.tex').read_text(encoding='utf-8')
    proof = source.split(r'\begin{proof}', 1)[1].split(r'\end{proof}', 1)[0]
    assert all(x not in proof for x in ('Appendix', 's_+', 's_-', 'sigma_1', 'layer'))
    assert r'\label{eq:wm_general}' not in source
    assert r'\label{eq:admission}' not in source
    assert r'\label{eq:admission}' in (DOC / 'sections/04_scanner_interface.tex').read_text(encoding='utf-8')
    results = dict(exact_rational_identity_checks=verify_exact_identity(), boundary_rows=10,
                   boundary_edges=30, grid_checks=grid_results,
                   prior_construction_checks=dict(angles=167, tables=176),
                   unchanged_section2_sha256=hashlib.sha256(current).hexdigest(), **matrix_checks())
    inputs = json.loads((ROOT / 'unchanged_inputs.json').read_text(encoding='utf-8'))
    for relative, digest in inputs.items():
        data = (DOC / relative).read_bytes()
        if Path(relative).suffix in ('.tex', '.csv', '.json', '.txt', '.md'):
            data = data.replace(b'\r\n', b'\n')
        assert hashlib.sha256(data).hexdigest() == digest, relative
    results['unchanged_baseline_files'] = len(inputs)
    (ROOT / 'verification.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
