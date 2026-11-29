"""Exact/symbolic and deterministic numerical checks for tasks A, B and C1.

The program reads Git blobs and frozen matrices. It generates no physical path,
threshold calibration, attack sample or prospective confirmation dataset.
"""
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.linalg import eigh
import sympy as sp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = "3446174557999f568a6a9b172873e6464f28f7b0"
FIRST3 = "paper1_joint_watermark_fusion_20261126/watermark_research/first3_receiver_theory_20261129"
SOURCES = [
    ("S1", BASE, "revision_control_20261112/理论衔接与检测定义_待审补充.md",
     "Sections 1,2,4,6", "Existing complete-left-nullspace, finite-event and information assumptions"),
    ("S2", "4653505", "paper1_watermark_early_detection_20261125/comparators/MECHANISM_AND_THEORY_ZH.md",
     "Two-report identifiability and strict-positive no-repeat signal", "Existing two-dimensional determinant and pair-energy result"),
    ("S3", "b5d2bb9", "paper1_watermark_early_detection_20261125/comparators/transfer_validation/THEORY.md",
     "Entropy and allowed transitions", "Existing Markov schedule and equal-dependence comparator"),
    ("S4", BASE, FIRST3 + "/THEORY_ZH.md",
     "Sections 2,3,4,5", "Existing true-onset scanner/projection and first-three-report bound"),
    ("S5", "599a250", "paper1_joint_watermark_fusion_20261126/RESULTS_ZH.md",
     "Task 2B four-dimensional frontend", "Existing numerical platform and different constant/burst input family"),
    ("S5I", "599a250", "paper1_joint_watermark_fusion_20261126/INTERFACE_CONTRACT.md",
     "New matched frontend conditions", "Existing four-state/two-report closure and actual templates"),
    ("S5A", "599a250", "paper1_joint_watermark_fusion_20261126/FRONTEND_AUDIT.json",
     "Archived rows", "Read-only existing closure audit; not a new four-dimensional score replay"),
    ("G2", BASE, FIRST3 + "/FROZEN_GEOMETRY.npz",
     "Two-dimensional frozen matrices", "Regression input, no physical paths"),
    ("G2R", BASE, FIRST3 + "/SENDER_MARGINS.csv",
     "gamma2_legacy", "Previous two-report numerical regression target"),
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def blob(revision, path):
    return git("show", f"{revision}:{path}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(name, value):
    (HERE/name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2)+"\n",
        encoding="utf-8", newline="\n")


def write_csv(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def exact_matrix(matrix):
    return [[str(value) for value in row] for row in matrix.tolist()]


def array(matrix):
    return np.asarray(matrix.tolist(), dtype=float)


def observability(a, h, length):
    return sp.Matrix.vstack(*[h*a**time for time in range(length)])


def complete_residual(o):
    columns = o.T.nullspace()
    if not columns:
        return sp.zeros(0, o.rows)
    return sp.Matrix.hstack(*columns).T


def exact_case(name, a, h, length, f, sigma=None, prefix=None, tail=None):
    o = observability(a, h, length)
    z = complete_residual(o)
    sigma = sp.eye(o.rows) if sigma is None else sigma
    covariance = z*sigma*z.T
    effective = int(f.rank())
    parity = int(z.rows)
    full_covariance_rank = int(covariance.rank()) == parity
    residual_rank = int((z*f).rank())
    join_rank = int(o.row_join(f).rank())
    disjoint = join_rank == o.rank()+effective
    if not full_covariance_rank:
        raise ValueError("Use the explicit singular-covariance audit for this case")
    assert disjoint == (residual_rank == effective)
    g_numerical = None
    if effective:
        if not parity:
            g_numerical = 0.0
        else:
            whitening = np.linalg.solve(
                np.linalg.cholesky(array(covariance)), array(z))
            u = np.linalg.svd(array(f), full_matrices=False)[0][:, :effective]
            singular = np.linalg.svd(whitening@u, compute_uv=False)
            g_numerical = float(singular[-1]**2) if effective <= parity else 0.0
    row = {
        "case":name, "state_dimension":a.rows, "report_dimension":h.rows,
        "window_length":length, "rank_O":int(o.rank()),
        "parity_dimension":parity, "parameter_dimension":f.cols,
        "rank_F":effective, "rank_ZF":residual_rank,
        "rank_concatenation":join_rank,
        "intersection_dimension":int(o.rank()+effective-join_rank),
        "effective_input_status":"NONEMPTY" if effective else "NO_EFFECTIVE_INPUT",
        "positive_g_exact":bool(disjoint) if effective else None,
        "g_double":g_numerical,
        "rank_healthy_prefix":int(o[:prefix*h.rows,:].rank()) if prefix else None,
        "rank_healthy_tail":int(o[-tail*h.rows:,:].rank()) if tail else None,
    }
    data = {
        "A":exact_matrix(a),"H":exact_matrix(h),"O":exact_matrix(o),
        "F":exact_matrix(f),"Z_basis":exact_matrix(z),"Sigma":exact_matrix(sigma),
        "exact_ranks":row,
    }
    return row,data


def main():
    git("cat-file", "-e", f"{BASE}^{{commit}}")
    source_records = []
    for label, revision, path, section, role in SOURCES:
        data = blob(revision,path)
        source_records.append({
            "id":label, "commit":git("rev-parse",f"{revision}^{{commit}}").decode().strip(),
            "path":path,"git_blob":git("rev-parse",f"{revision}:{path}").decode().strip(),
            "sha256_git_blob_bytes":sha(data),"bytes":len(data),
            "read_sections":section,"evidence_role":role,
        })
    write_json("SOURCES.json",source_records)

    # Polynomial identities for all 12 ordered distinct-state transitions.
    u,v,w,z = sp.symbols("u v w z", real=True)
    d_symbolic = sp.Matrix([[u,v],[w,z]])
    j = sp.Matrix([[0,-1],[1,0]])
    rotations = [sp.eye(2),j,-sp.eye(2),-j]
    determinant_checks = []
    for a,b in itertools.permutations(range(4),2):
        n = rotations[b]*d_symbolic-d_symbolic*rotations[a]
        if {a,b} == {0,2}:
            expected = 4*d_symbolic.det()
            kind = "scalar_opposites"
        elif {a,b} == {1,3}:
            expected = (u+z)**2+(v-w)**2
            kind = "quarter_opposites"
        else:
            expected = 2*d_symbolic.det()
            kind = "scalar_quarter"
        residual = sp.factor(n.det()-expected)
        assert residual == 0
        determinant_checks.append({
            "from_code":a,"to_code":b,"class":kind,
            "matrix":exact_matrix(n),"determinant":str(sp.factor(n.det())),
            "expected":str(sp.factor(expected)),"exact_difference":str(residual),
        })
    write_json("SYMBOLIC_TRANSITIONS.json",determinant_checks)

    cases, exact = [], {}
    def add(name,*args,**kwargs):
        row, matrices = exact_case(name,*args,**kwargs)
        cases.append(row)
        exact[name] = matrices

    add("no_parity_two_reports",sp.Matrix([[0,1],[0,0]]),sp.Matrix([[1,0]]),2,sp.eye(2))
    add("rank_deficient_effective_parameter",sp.eye(2),sp.Matrix([[1,0]]),2,
        sp.Matrix([[0,0],[1,0]]),prefix=1)
    add("locally_unobservable_healthy_prefix",sp.diag(1,2,3),sp.Matrix([[1,0,0]]),3,
        sp.Matrix([[0,0],[1,0],[1,0]]),prefix=1)
    add("no_effective_input",sp.eye(2),sp.Matrix([[1,0]]),2,sp.zeros(2,2))
    nonclosed_a = sp.Matrix([[1,1],[0,1]])
    nonclosed_h = sp.Matrix([[1,0]])
    add("nonclosed_startup_prefix_rank_fails",nonclosed_a,nonclosed_h,3,
        sp.Matrix([0,1,2]),prefix=1)
    add("nonclosed_longer_healthy_prefix",nonclosed_a,nonclosed_h,3,
        sp.Matrix([0,0,1]),prefix=2)
    add("stop_transition_singular_dynamics",sp.zeros(1),sp.ones(1),2,
        sp.Matrix([1,0]),tail=1)
    add("stop_transition_visible",sp.ones(1),sp.ones(1),2,
        sp.Matrix([1,0]),tail=1)
    add("dimension_condition_not_sufficient",sp.ones(1),sp.ones(1),2,sp.ones(2,1))
    nonclosed_d = nonclosed_h*nonclosed_a*nonclosed_h.T/(nonclosed_h*nonclosed_h.T)[0]
    assert nonclosed_h*nonclosed_a-nonclosed_d*nonclosed_h != sp.zeros(1,2)
    exact["nonclosed_witness"] = {
        "A":exact_matrix(nonclosed_a),"H":exact_matrix(nonclosed_h),
        "HA_minus_DH":exact_matrix(nonclosed_h*nonclosed_a-nonclosed_d*nonclosed_h),
        "kernel_vector":exact_matrix(sp.Matrix([0,1])),
        "HA_kernel_vector":exact_matrix(nonclosed_h*nonclosed_a*sp.Matrix([0,1])),
    }

    # Rectangular H, five-dimensional state, nontrivial state-coordinate mixing.
    d = sp.Matrix([[sp.Rational(27,25),sp.Rational(1,20)],
                   [sp.Rational(1,100),sp.Rational(21,20)]])
    hidden = sp.diag(sp.Rational(6,5),sp.Rational(4,5),0)
    triangular = sp.zeros(5)
    triangular[:2,:2] = d
    triangular[2:,2:] = hidden
    triangular[2:,:2] = sp.Matrix([[1,0],[0,1],[1,1]])
    similarity = sp.eye(5)
    similarity[0,2] = 1
    similarity[1,3] = -1
    similarity[2,4] = 1
    a5 = similarity*triangular*similarity.inv()
    h5 = sp.eye(5)[:2,:]*similarity.inv()
    dagger = h5.T*(h5*h5.T).inv()
    assert h5*a5 == d*h5
    assert h5*a5*dagger == d
    assert h5*a5*(sp.eye(5)-dagger*h5) == sp.zeros(2,5)
    assert observability(a5,h5,8).rank() == 2
    f5 = sp.Matrix.vstack(h5,j*h5*a5)
    add("closed_n5_m2_internal_no_repeat",a5,h5,2,f5)
    assert cases[-1]["rank_F"] == 2 and cases[-1]["positive_g_exact"]
    add("closed_n5_m2_iid_repeat",a5,h5,2,observability(a5,h5,2))
    assert not cases[-1]["positive_g_exact"]
    expected_classification = {
        "no_parity_two_reports":False,
        "rank_deficient_effective_parameter":True,
        "locally_unobservable_healthy_prefix":True,
        "no_effective_input":None,
        "nonclosed_startup_prefix_rank_fails":False,
        "nonclosed_longer_healthy_prefix":True,
        "stop_transition_singular_dynamics":False,
        "stop_transition_visible":True,
        "dimension_condition_not_sufficient":False,
        "closed_n5_m2_internal_no_repeat":True,
        "closed_n5_m2_iid_repeat":False,
    }
    for case in cases:
        assert case["positive_g_exact"] == expected_classification[case["case"]]
    rank_deficient = next(row for row in cases if row["case"]=="rank_deficient_effective_parameter")
    assert abs(rank_deficient["g_double"]-0.5)<1e-12
    exact["n5_closure"] = {
        "similarity":exact_matrix(similarity),
        "A":exact_matrix(a5),"H":exact_matrix(h5),"D":exact_matrix(d),
        "H_dagger":exact_matrix(dagger),"HA_minus_DH":exact_matrix(h5*a5-d*h5),
        "unobservable_dimension":3,"rank_O8":2,
        "A_singular":a5.det()==0,"det_D":str(d.det()),"trace_D":str(sp.trace(d)),
    }

    # Positive definite noise on parity is necessary for the full kernel identity.
    singular_o = sp.Matrix([1,0,0])
    singular_z = complete_residual(singular_o)
    sigma = sp.diag(1,1,0)
    truncated = sp.Matrix([[0,1,0]])
    deterministic_signal = sp.Matrix([0,0,1])
    assert singular_z*sigma*singular_z.T == sp.diag(1,0)
    assert truncated*deterministic_signal == sp.zeros(1,1)
    assert singular_z*deterministic_signal != sp.zeros(2,1)
    exact["singular_covariance_truncation"] = {
        "O":exact_matrix(singular_o),"Z":exact_matrix(singular_z),
        "Sigma":exact_matrix(sigma),"W_positive_noise_support":exact_matrix(truncated),
        "signal":exact_matrix(deterministic_signal),
        "full_residual_changes":True,"truncated_score_sees_signal":False,
        "kernel_dimension_full":1,"kernel_dimension_truncated":2,
    }
    exact["reduced_receiver_even_with_spd_noise"] = {
        "O":exact_matrix(singular_o),"Sigma":exact_matrix(sp.eye(3)),
        "W_actual":exact_matrix(truncated),"F":exact_matrix(deterministic_signal),
        "original_rank_concat":int(singular_o.row_join(deterministic_signal).rank()),
        "original_rank_sum":2,"actual_rank_WF":0,
        "original_O_criterion_insufficient_for_reduced_W":True,
    }
    # A trace-positive assumption is sufficient, not necessary.
    negative_d = -sp.eye(2)
    negative_d_determinants = {
        f"{a}->{b}":str((rotations[b]*negative_d-negative_d*rotations[a]).det())
        for a,b in itertools.permutations(range(4),2)
    }
    assert all(sp.sympify(value)!=0 for value in negative_d_determinants.values())
    exact["sufficient_not_necessary"] = {
        "D":exact_matrix(negative_d),"trace_D":-2,"det_D":1,
        "all_legal_transition_determinants":negative_d_determinants,
    }
    epsilon = sp.Rational(1,10**12)
    near_d = sp.diag(1,epsilon)
    near_n = (j-sp.eye(2))*near_d
    singular = np.linalg.svd(array(near_n),compute_uv=False)
    assert near_n.rank() == 2
    exact["near_singular_exact_vs_tolerance"] = {
        "D":exact_matrix(near_d),"N":exact_matrix(near_n),
        "exact_determinant":str(near_n.det()),"exact_rank":2,
        "double_singular_values":singular.tolist(),
        "double_rank_relative_1e_10":int(np.count_nonzero(singular>1e-10*singular[0])),
        "strict_positive_basis":"Exact determinant 2/10^12; no claim of useful finite-threshold power.",
    }
    write_csv("EXACT_CASES.csv",cases)
    write_json("EXACT_WITNESSES.json",exact)

    # Recompute all W5 pair constants from previously archived matrices.
    geometry_bytes = blob(BASE,FIRST3+"/FROZEN_GEOMETRY.npz")
    previous = list(csv.DictReader(io.StringIO(blob(BASE,FIRST3+"/SENDER_MARGINS.csv").decode())))
    rotations_np = [array(r) for r in rotations]
    pair_rows = []
    with np.load(io.BytesIO(geometry_bytes)) as archive:
        for model in ("unstable","stable"):
            for edge,(_,sender) in enumerate(archive[model+"_links"]):
                prefix = f"{model}_e{edge}_"
                dnum,hnum,rnum = [archive[prefix+key] for key in ("D","H","R")]
                qnum = archive[model+"_Q"]
                v2 = hnum@qnum@hnum.T+rnum+dnum@rnum@dnum.T
                energy = np.eye(2)+dnum.T@dnum
                values = []
                determinant_errors = []
                for a,b in itertools.permutations(range(4),2):
                    n = rotations_np[b]@dnum-dnum@rotations_np[a]
                    value = eigh(n.T@np.linalg.solve(v2,n),energy,eigvals_only=True)[0]
                    values.append(float(value))
                    if {a,b} == {0,2}:
                        expected_det = 4*np.linalg.det(dnum)
                    elif {a,b} == {1,3}:
                        expected_det = np.trace(dnum)**2+(dnum[0,1]-dnum[1,0])**2
                    else:
                        expected_det = 2*np.linalg.det(dnum)
                    determinant_errors.append(abs(np.linalg.det(n)-expected_det))
                old = next(row for row in previous if row["model"]==model
                           and int(row["sender_zero_based"])==sender)
                error = abs(min(values)-float(old["gamma2_legacy"]))
                assert error < 1e-11
                assert min(values)>0
                pair_rows.append({
                    "model":model,"sender_zero_based":int(sender),
                    "sender_one_based":int(sender)+1,
                    "legal_transitions":12,"gamma_pair":min(values),
                    "previous_gamma_pair":float(old["gamma2_legacy"]),
                    "absolute_error":error,"maximum_determinant_identity_error":max(determinant_errors),
                })
    write_csv("W5_PAIR_REGRESSION.csv",pair_rows)

    # A finite full-window check of the proved gamma/(L-1) corollary.
    hnum = array(h5)
    dnum = array(d)
    qnum = np.eye(5)
    rnum = np.eye(2)/2
    length = 4
    diff = np.zeros((2*(length-1),2*length))
    covariance = np.zeros((2*(length-1),2*(length-1)))
    v2 = hnum@qnum@hnum.T+rnum+dnum@rnum@dnum.T
    for step in range(length-1):
        diff[2*step:2*step+2,2*step:2*step+2] = -dnum
        diff[2*step:2*step+2,2*step+2:2*step+4] = np.eye(2)
        covariance[2*step:2*step+2,2*step:2*step+2] = v2
        if step<length-2:
            covariance[2*step:2*step+2,2*step+2:2*step+4] = -rnum@dnum.T
            covariance[2*step+2:2*step+4,2*step:2*step+2] = -dnum@rnum
    white = np.linalg.solve(np.linalg.cholesky(covariance),diff)
    pair_gamma = min(float(eigh(
        (rb@dnum-dnum@ra).T@np.linalg.solve(v2,rb@dnum-dnum@ra),
        np.eye(2)+dnum.T@dnum,eigvals_only=True)[0])
        for ia,ra in enumerate(rotations_np) for ib,rb in enumerate(rotations_np) if ia!=ib)
    long_values = []
    for word in itertools.product(range(4),repeat=length):
        if any(a==b for a,b in zip(word,word[1:])):
            continue
        f = np.vstack([rotations_np[code]@np.linalg.matrix_power(dnum,time)
                       for time,code in enumerate(word)])
        value = float(eigh(f.T@white.T@white@f,f.T@f,eigvals_only=True)[0])
        assert value+1e-12 >= pair_gamma/(length-1)
        long_values.append(value)
    full_window = {
        "example":"Exact closed n=5,m=2 model, numerical noise covariance",
        "window_length":length,"legal_sequence_count":len(long_values),
        "gamma_two_reports":pair_gamma,
        "proved_lower_bound":pair_gamma/(length-1),
        "enumerated_minimum_g":min(long_values),
        "iid_all_I_residual_map_frobenius_squared":float(np.linalg.norm(white@np.vstack([
            np.linalg.matrix_power(dnum,time) for time in range(length)]))**2),
        "iid_all_I_g_exact":0,
        "strict_positivity_basis":"C1b/C1c analytic proof; doubles are deterministic instance checks.",
    }
    write_json("C1_FULL_WINDOW_CHECK.json",full_window)

    # Source identity audit of actual four-dimensional templates, without claiming E completed.
    joint = json.loads(blob("599a250","paper1_joint_watermark_fusion_20261126/FRONTEND_AUDIT.json").decode())
    joint_rows = joint["rows"]
    identity = {
        "source":"599a250/FRONTEND_AUDIT.json","archived_rows":len(joint_rows),
        "maximum_archived_relative_closure_error":max(
            row["relative_output_closure_error"] for row in joint_rows),
        "report_shapes":sorted({tuple(row["H_shape"]) for row in joint_rows}),
        "actual_family":"constant and six-on/four-off amplitude templates",
        "actual_active_pair":"R_b - D R_a",
        "C1_family":"model-consistent dynamic input",
        "C1_active_pair":"R_b D - D R_a",
        "scope":"Read-only existing evidence, actual four-dimensional score regression belongs to batch 3 E.",
    }
    write_json("FOUR_DIMENSIONAL_SCOPE_READOUT.json",identity)
    receipt = {
        "status":"PASS_BATCH1_DETERMINISTIC_CHECKS",
        "scope":["A","B","C1"],"baseline_commit":BASE,
        "run_parent_commit":git("rev-parse","HEAD").decode().strip(),
        "symbolic_ordered_transition_identities":12,"exact_boundary_examples":len(cases),
        "closure_example_state_dimension":5,"closure_example_report_dimension":2,
        "closure_example_unobservable_dimension":3,"closure_example_A_singular":True,
        "W5_pair_transition_evaluations":len(pair_rows)*12,
        "W5_maximum_gamma_error":max(row["absolute_error"] for row in pair_rows),
        "full_window_legal_words":len(long_values),
        "new_physical_paths":0,"new_calibrations":0,"prospective_confirmation":False,
        "proof_review_status":"Author derivation plus deterministic verification; independent proof review pending.",
        "python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"sympy":sp.__version__,
        "source_blob_manifest_sha256":sha((HERE/"SOURCES.json").read_bytes()),
        "script_sha256":sha(Path(__file__).read_bytes()),
        "deterministic_outputs_sha256":{
            name:sha((HERE/name).read_bytes()) for name in (
                "SYMBOLIC_TRANSITIONS.json","EXACT_CASES.csv","EXACT_WITNESSES.json",
                "W5_PAIR_REGRESSION.csv","C1_FULL_WINDOW_CHECK.json",
                "FOUR_DIMENSIONAL_SCOPE_READOUT.json")
        },
    }
    write_json("RUN.json",receipt)
    print(json.dumps(receipt,indent=2,ensure_ascii=False))
    print(json.dumps(full_window,indent=2))


if __name__=="__main__":
    main()
