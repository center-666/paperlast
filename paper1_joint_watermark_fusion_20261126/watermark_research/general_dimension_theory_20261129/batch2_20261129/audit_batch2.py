"""Deterministic covariance, long-window, even-output and graph certificates."""
import ast
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.linalg import cholesky, eigh, solve_triangular
import sympy as sp

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent
REPO = FIRST.parents[2]
BASE = "569887d760ca965a86bed93a9660b658da708ea0"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name, value):
    (HERE/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n",
                          encoding="utf-8", newline="\n")


def write_csv(name, values):
    with (HERE/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def matrix_text(matrix):
    return [[str(value) for value in row] for row in matrix.tolist()]


def numeric(matrix):
    return np.asarray(matrix.tolist(), dtype=float)


def exact_psd(matrix):
    """Rational symmetric-pivot congruence certificate, including zero pivots."""
    if matrix != matrix.T:
        raise ValueError("Expected a symmetric exact matrix")
    current = matrix.copy()
    pivots = []
    while current.rows:
        if any(current[i,i] < 0 for i in range(current.rows)):
            return False, pivots
        for i in range(current.rows):
            if current[i,i] == 0 and any(current[i,j] != 0 for j in range(current.cols)):
                return False, pivots
        candidates = [i for i in range(current.rows) if current[i,i] > 0]
        if not candidates:
            return True, pivots
        first = candidates[0]
        order = [first]+[i for i in range(current.rows) if i != first]
        current = current.extract(order, order)
        pivot = current[0,0]
        pivots.append(str(pivot))
        current = current[1:,1:]-current[1:,:1]*current[:1,1:]/pivot
    return True, pivots


def covariance(a, h, q, r, length):
    output = sp.zeros(length*h.rows)
    for row in range(length):
        for column in range(length):
            block = sp.zeros(h.rows)
            for noise in range(min(row,column)):
                block += h*a**(row-1-noise)*q*(a**(column-1-noise)).T*h.T
            if row == column:
                block += r
            output[row*h.rows:(row+1)*h.rows,column*h.rows:(column+1)*h.rows] = block
    return output


def noise_loading_covariance(a, h, q, r, length):
    load_process = sp.zeros(length*h.rows, (length-1)*a.rows)
    for time in range(length):
        for noise in range(time):
            load_process[time*h.rows:(time+1)*h.rows,noise*a.rows:(noise+1)*a.rows] = (
                h*a**(time-1-noise))
    return (load_process*sp.diag(*([q]*(length-1)))*load_process.T
            +sp.diag(*([r]*length)))


def difference_map(d, length):
    output = sp.zeros((length-1)*d.rows,length*d.rows)
    for time in range(length-1):
        output[time*d.rows:(time+1)*d.rows,time*d.rows:(time+1)*d.rows] = -d
        output[time*d.rows:(time+1)*d.rows,(time+1)*d.rows:(time+2)*d.rows] = sp.eye(d.rows)
    return output


def observability(a, h, length):
    return sp.Matrix.vstack(*[h*a**time for time in range(length)])


def read_first_model():
    data = json.loads((FIRST/"EXACT_WITNESSES.json").read_text(encoding="utf-8"))["n5_closure"]
    return tuple(sp.Matrix(data[name]) for name in ("A","H","D"))


def covariance_audit():
    a5,h5,d5 = read_first_model()
    a4 = sp.eye(4)
    a4[0,3] = 1
    h4 = sp.eye(4)[:3,:]
    records = []
    for name,a,h in (("closed_n5_m2",a5,h5),("nonclosed_n4_m3",a4,h4)):
        length = 5
        q,r = sp.eye(a.rows),sp.eye(h.rows)/2
        direct = covariance(a,h,q,r,length)
        loading = noise_loading_covariance(a,h,q,r,length)
        assert direct == loading
        assert direct[:h.rows,:h.rows] == r
        records.append({
            "model":name,"A":matrix_text(a),"H":matrix_text(h),"Q":matrix_text(q),
            "R":matrix_text(r),"L":length,"Sigma":matrix_text(direct),
            "exact_block_sum_equals_noise_loading":True,
            "exact_first_block_equals_R":True,
        })
    # Execute only the repository's actual geometry function with independent inputs.
    frontend_path = REPO/"paper1_joint_watermark_fusion_20261126/frontend.py"
    tree = ast.parse(frontend_path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="geometry")
    module = ast.Module(body=[function],type_ignores=[])
    scope = {"np":np,"cholesky":cholesky,"solve_triangular":solve_triangular}
    exec(compile(ast.fix_missing_locations(module),str(frontend_path),"exec"),scope)
    model = SimpleNamespace(A=numeric(a5),H=np.asarray([numeric(h5)]),
                            Q=np.eye(5),R=np.asarray([np.eye(2)/2]))
    frontend_errors = []
    for length in (3,5,8):
        result = scope["geometry"](model,0,length)
        expected = numeric(covariance(a5,h5,sp.eye(5),sp.eye(2)/2,length))
        error = float(np.max(np.abs(result["raw_covariance"]-expected)))
        assert error < 1e-11
        frontend_errors.append({"width":length,"maximum_covariance_error":error})
    # Rational verification of all pair correlations and matching block diagonals.
    raw = covariance(a5,h5,sp.eye(5),sp.eye(2)/2,6)
    difference = difference_map(d5,6)
    actual = difference*raw*difference.T
    v2 = h5*h5.T+sp.eye(2)/2+d5*d5.T/2
    expected = sp.zeros(10)
    for time in range(5):
        expected[2*time:2*time+2,2*time:2*time+2] = v2
        if time<4:
            expected[2*time:2*time+2,2*time+2:2*time+4] = -d5.T/2
            expected[2*time+2:2*time+4,2*time:2*time+2] = -d5/2
    assert actual == expected
    for starts in ([0,2,4],[1,3]):
        indices = [2*t+c for t in starts for c in (0,1)]
        assert actual.extract(indices,indices) == sp.diag(*([v2]*len(starts)))
    record = {
        "status":"PASS_covariance_text_and_implementation",
        "corrected_model_sha256":sha(FIRST/"MODEL_ZH.md"),
        "frontend_source_sha256":sha(frontend_path),
        "frontend_geometry_checks":frontend_errors,
        "rational_window_checks":records,
        "pair_covariance_exactly_tridiagonal":True,
        "both_disjoint_pair_group_covariances_exactly_block_diagonal":True,
        "first_batch_difference_covariance_uses_plus":True,
        "first_batch_functional_data_changes":False,
    }
    write_json("COVARIANCE_AUDIT.json",record)


def long_window_audit():
    a,h,d = read_first_model()
    dn = numeric(d)
    q,r = sp.eye(a.rows),sp.eye(h.rows)/2
    v2 = numeric(h*q*h.T+r+d*r*d.T)
    j = np.array([[0.,-1.],[1.,0.]])
    rotations = [np.eye(2),j,-np.eye(2),-j]
    pair_energy = np.eye(2)+dn.T@dn
    gamma = min(float(eigh(
        (rb@dn-dn@ra).T@np.linalg.solve(v2,rb@dn-dn@ra),
        pair_energy,eigvals_only=True)[0])
        for ia,ra in enumerate(rotations) for ib,rb in enumerate(rotations) if ia != ib)
    records = []
    for length in range(2,9):
        raw = numeric(covariance(a,h,q,r,length))
        diff = numeric(difference_map(d,length))
        info = diff.T@np.linalg.solve(diff@raw@diff.T,diff)
        old_bound = gamma/(length-1)
        bound = gamma if length%2==0 else gamma/2
        minimum = math.inf
        word_count = 0
        for word in itertools.product(range(4),repeat=length):
            if any(x==y for x,y in zip(word,word[1:])):
                continue
            design = np.vstack([rotations[code]@np.linalg.matrix_power(dn,time)
                                for time,code in enumerate(word)])
            value = float(eigh(design.T@info@design,design.T@design,eigvals_only=True)[0])
            assert value >= bound-2e-11
            minimum = min(minimum,value)
            word_count += 1
        records.append({
            "L":length,"enumerated_words":word_count,"gamma_pair":gamma,
            "old_gamma_over_L_minus_1":old_bound,
            "new_length_independent_bound":bound,"enumerated_minimum_g":minimum,
            "minimum_minus_new_bound":minimum-bound,
            "noise_and_input":"closed n5/m2 model-consistent input, Q=I5,R=I2/2",
        })
    write_csv("LONG_WINDOW_BOUNDS.csv",records)


def even_dimension_audit():
    # An arbitrary symbolic 4x4 D checks the factor placements for all 12 edges.
    symbols = sp.symbols("d0:16",real=True)
    symbolic_d = sp.Matrix(4,4,symbols)
    j2 = sp.Matrix([[0,-1],[1,0]])
    j4 = sp.diag(j2,j2)
    rotations = [sp.eye(4),j4,-sp.eye(4),-j4]
    factors = []
    for a,b in itertools.permutations(range(4),2):
        n = rotations[b]*symbolic_d-symbolic_d*rotations[a]
        if a%2==0 and b%2==0:
            scalar = (1 if b==0 else -1)-(1 if a==0 else -1)
            expected = scalar*symbolic_d
            kind = "opposite_scalar"
        elif a%2==0:
            s = 1 if a==0 else -1
            q = 1 if b==1 else -1
            factor = q*j4-s*sp.eye(4)
            assert factor.T*factor==2*sp.eye(4)
            expected = factor*symbolic_d
            kind = "left_mixed_factor"
        elif b%2==0:
            s = 1 if b==0 else -1
            q = 1 if a==1 else -1
            factor = s*sp.eye(4)-q*j4
            assert factor.T*factor==2*sp.eye(4)
            expected = symbolic_d*factor
            kind = "right_mixed_factor"
        else:
            scalar = -1 if a==1 else 1
            expected = scalar*(j4*symbolic_d+symbolic_d*j4)
            kind = "opposite_quarter"
        assert n==expected
        factors.append({"from":a,"to":b,"class":kind,
                        "exact_matrix_difference_zero":True})
    assert -j4*(j4*symbolic_d+symbolic_d*j4)==symbolic_d+j4.T*symbolic_d*j4
    sym = lambda x:(x+x.T)/2
    assert sym(symbolic_d+j4.T*symbolic_d*j4)==sym(symbolic_d)+j4.T*sym(symbolic_d)*j4
    write_json("C2_SYMBOLIC_FACTORS.json",factors)
    records,matrices = [],[]
    for m in (2,4,6,8):
        j = sp.diag(*([j2]*(m//2)))
        b = sp.zeros(m)
        b[0,m-1] = 1
        d = 2*sp.eye(m)+b-b.T
        alpha = sp.Integer(2)
        assert sym(d)==alpha*sp.eye(m)
        assert j.T*j==sp.eye(m) and j.T==-j
        rotations = [sp.eye(m),j,-sp.eye(m),-j]
        v2 = sp.eye(m)+sp.eye(m)/2+d*d.T/2
        energy = sp.eye(m)+d.T*d
        v_bound = max(sum(abs(v2[row,col]) for col in range(m)) for row in range(m))
        d_frobenius_sq = sum(value**2 for value in d)
        certified_gamma = 2*alpha**2/(v_bound*(1+d_frobenius_sq))
        v2n,dn = numeric(v2),numeric(d)
        lambda_max = float(np.linalg.eigvalsh(v2n)[-1])
        norm_d_sq = float(np.linalg.norm(dn,2)**2)
        numeric_gamma_bound = float(2*alpha**2)/(lambda_max*(1+norm_d_sq))
        certificates = []
        for a,b in itertools.permutations(range(4),2):
            n = rotations[b]*d-d*rotations[a]
            ok,pivots = exact_psd(n.T*n-2*alpha**2*sp.eye(m))
            assert ok
            white_gram = n.T*v2.inv()*n
            ok,gamma_pivots = exact_psd(white_gram-certified_gamma*energy)
            assert ok
            minimum = float(np.linalg.svd(numeric(n),compute_uv=False)[-1])
            actual_gamma = float(eigh(numeric(white_gram),numeric(energy),eigvals_only=True)[0])
            records.append({
                "report_dimension":m,"from_code":a,"to_code":b,
                "alpha":2,"analytic_sigma_min_bound":float(sp.sqrt(2)*alpha),
                "svd_sigma_min":minimum,"exact_Gram_minus_8I_psd":True,
                "whitened_current_energy_bound":8/lambda_max,
                "whitened_two_report_energy_bound":numeric_gamma_bound,
                "actual_generalized_pair_gamma":actual_gamma,
                "rational_certified_two_report_gamma":str(certified_gamma),
            })
            certificates.append({"from":a,"to":b,"singular_bound_pivots":pivots,
                                 "rational_energy_bound_pivots":gamma_pivots})
        matrices.append({
            "m":m,"D":matrix_text(d),"J":matrix_text(j),"V2":matrix_text(v2),
            "symmetric_part":matrix_text(sym(d)),"alpha":"2",
            "cross_rotation_plane_coupling":m>2,
            "rational_gamma":str(certified_gamma),"certificates":certificates,
        })
    write_csv("C2_TRANSITION_BOUNDS.csv",records)
    write_json("C2_EXACT_MATRICES.json",matrices)


def graph_audit():
    a=sp.eye(4)
    a[0,3]=1
    h=sp.eye(4)[:3,:]
    p=sp.Matrix([[0,0,1],[1,0,0],[0,1,0]])
    alphabet=[sp.eye(3),p,p**2,-sp.eye(3),-p,-p**2]
    length=3
    o=observability(a,h,length)
    z=sp.Matrix.hstack(*o.T.nullspace()).T
    raw=covariance(a,h,sp.eye(4),sp.eye(3)/2,length)
    info=z.T*(z*raw*z.T).inv()*z
    threshold=sp.Rational(1,100)
    assert h*a-(h*a*h.T)*h != sp.zeros(3,4)
    assert observability(a,h,2).rank()==4
    assert 2*3-4 < 4
    allowed,certificates = set(),[]
    for word in itertools.product(range(6),repeat=3):
        f=sp.Matrix.vstack(*[alphabet[code]*h*a**time for time,code in enumerate(word)])
        assert f.rank()==4
        ok,pivots=exact_psd(f.T*info*f-threshold*f.T*f)
        if ok:
            allowed.add(word)
        certificates.append({
            "word":list(word),"g_at_least_one_over_100":ok,
            "exact_congruence_pivots":pivots if ok else [],
        })
    nodes=set(itertools.product(range(6),repeat=2))
    while True:
        viable={word[:2] for word in allowed if word[:2] in nodes and word[1:] in nodes}
        if viable==nodes:
            break
        nodes=viable
    cycles=[]
    for tail in itertools.permutations(range(1,6)):
        cycle=(0,*tail)
        windows=[tuple(cycle[(t+k)%6] for k in range(3)) for t in range(6)]
        if all(word in allowed for word in windows):
            cycles.append(cycle)
    assert cycles
    edge_counts=Counter()
    for cycle in cycles:
        for t in range(6):
            edge_counts[tuple(cycle[(t+k)%6] for k in range(3))]+=1
    total=sum(edge_counts.values())
    flow={edge:Fraction(count,total) for edge,count in edge_counts.items()}
    outgoing=defaultdict(Fraction)
    incoming=defaultdict(Fraction)
    symbol=defaultdict(Fraction)
    for edge,mass in flow.items():
        outgoing[edge[:2]]+=mass
        incoming[edge[1:]]+=mass
        symbol[edge[-1]]+=mass
    assert dict(incoming)==dict(outgoing)
    assert all(symbol[code]==Fraction(1,6) for code in range(6))
    assert all(edge[:2] in nodes and edge[1:] in nodes for edge in flow)
    entropy=-sum(float(mass)*math.log2(float(mass/outgoing[edge[:2]]))
                 for edge,mass in flow.items())
    flow_rows=[]
    for edge,mass in sorted(flow.items()):
        flow_rows.append({
            "history":json.dumps(edge[:2]),"new_code":edge[-1],
            "next_history":json.dumps(edge[1:]),"edge_stationary_mass":str(mass),
            "initial_history_mass":str(outgoing[edge[:2]]),
            "conditional_transition_probability":str(mass/outgoing[edge[:2]]),
        })
    write_csv("C3_CERTIFIED_STATIONARY_FLOW.csv",flow_rows)
    write_json("C3_GRAPH_CERTIFICATE.json",{
        "A":matrix_text(a),"H":matrix_text(h),"Q":matrix_text(sp.eye(4)),
        "R":matrix_text(sp.eye(3)/2),"alphabet":[matrix_text(x) for x in alphabet],
        "output_closure":False,"two_report_rank_O":4,"two_report_parity_dimension":2,
        "two_report_rank_F":4,"two_reports_uniform_detection_impossible":True,
        "L":3,"rank_O":4,"parity_dimension":5,"rank_F":4,
        "threshold":str(threshold),"all_words":216,"certified_words":len(allowed),
        "viable_history_count":len(nodes),"viable_histories":[list(x) for x in sorted(nodes)],
        "uniform_six_symbol_cycles":[list(x) for x in cycles],
        "positive_stationary_flow_edges":len(flow),"stationary_flow_exact":True,
        "single_symbol_marginal":"1/6 each, exact",
        "initial_history_distribution":"outgoing marginal in C3_CERTIFIED_STATIONARY_FLOW.csv",
        "conditional_entropy_bits":entropy,
        "online_history_length":2,"alphabet_size":6,
        "implementation_stage":"Finite graph and feasible stationary transition certificate; not deployed to physical receiver.",
        "word_certificates":certificates,
    })


def main():
    current = subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    covariance_audit()
    long_window_audit()
    even_dimension_audit()
    graph_audit()
    output_names=(
        "COVARIANCE_AUDIT.json","LONG_WINDOW_BOUNDS.csv","C2_SYMBOLIC_FACTORS.json",
        "C2_TRANSITION_BOUNDS.csv","C2_EXACT_MATRICES.json",
        "C3_CERTIFIED_STATIONARY_FLOW.csv","C3_GRAPH_CERTIFICATE.json",
    )
    record={
        "status":"PASS_BATCH2_DETERMINISTIC_AUDIT","baseline_commit":BASE,
        "run_parent_commit":current,"new_physical_paths":0,"new_calibrations":0,
        "scope":["covariance correction","restricted-input quantifiers","C1c+","C2","C3 certification"],
        "python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"sympy":sp.__version__,
        "script_sha256":sha(Path(__file__)),
        "input_first_batch_model_sha256":sha(FIRST/"EXACT_WITNESSES.json"),
        "outputs_sha256":{name:sha(HERE/name) for name in output_names},
    }
    write_json("RUN.json",record)
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
