"""Exact algebra and deterministic numerical checks for A2.

No random numbers or physical paths are generated.
"""
import csv
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE = "e6c9322f147b3ca954ea082dff09087d5df64096"
W5 = REPO.parent / "paperlast-w5-frozen-b5d2bb9"


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def exact_matrix(matrix):
    return [[str(value) for value in row] for row in matrix.tolist()]


def numeric(matrix):
    return np.asarray(matrix.tolist(),dtype=float)


def write_json(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",
                           encoding="utf-8",newline="\n")


def main():
    sym={1:sp.eye(2),3:sp.Matrix([[0,-1],[1,0]])}
    u,v,w,z=sp.symbols("d11 d12 d21 d22",real=True)
    D2=sp.Matrix([[u,v],[w,z]])
    J2=sym[3]
    Rs=[sp.eye(2),J2,-sp.eye(2),-J2]
    factor_rows=[]
    for a,b in itertools.permutations(range(4),2):
        N=Rs[b]*D2-D2*Rs[a]
        if {a,b}=={0,2}:
            expected=4*D2.det()
            kind="scalar_opposites"
            exact_formula="2*sigma_min(D)"
        elif {a,b}=={1,3}:
            expected=(u+z)**2+(v-w)**2
            kind="quarter_opposites"
            exact_formula="sigma_min(JD+DJ)"
        else:
            expected=2*D2.det()
            kind="mixed"
            exact_formula="sqrt(2)*sigma_min(D)"
        difference=sp.factor(N.det()-expected)
        if difference!=0:
            raise AssertionError((a,b,difference))
        factor_rows.append({
            "from":a,"to":b,"class":kind,"N":exact_matrix(N),
            "determinant":str(sp.factor(N.det())),
            "formula_for_minimum_singular_value":exact_formula,
            "identity_difference":str(difference),
        })
    assert Counter(row["class"] for row in factor_rows)=={
        "scalar_opposites":2,"mixed":8,"quarter_opposites":2}
    write_json("EXACT_FACTOR_IDENTITIES.json",factor_rows)

    # Boundary witness D = alpha I.
    boundary=[]
    for m in (2,4,6,8):
        J=sp.diag(*([J2]*(m//2)))
        rotations=[sp.eye(m),J,-sp.eye(m),-J]
        values={}
        for a,b in itertools.permutations(range(4),2):
            N=rotations[b]*sp.eye(m)-sp.eye(m)*rotations[a]
            gram=sp.simplify(N.T*N)
            if {a,b} in ({0,2},{1,3}):
                target=4*sp.eye(m)
                category="opposite"
            else:
                target=2*sp.eye(m)
                category="mixed"
            assert gram==target
            values[f"{a}->{b}"]=category
        boundary.append({
            "m":m,"D":"alpha I","J":exact_matrix(J),
            "sigma_min_D":"alpha",
            "same_kind_transition_sigma":"2 alpha",
            "mixed_transition_sigma":"sqrt(2) alpha",
            "no_repeat_min_sigma":"sqrt(2) alpha",
            "transition_classes":values,
        })
    write_json("BOUNDARY_ALPHA_I.json",boundary)

    # Noncommuting D = I + 3K, with K orthogonal skew and KJ=-JK.
    J4=sp.diag(J2,J2)
    B=sp.diag(1,-1)
    K=sp.Matrix.vstack(sp.Matrix.hstack(sp.zeros(2),B),
                       sp.Matrix.hstack(-B,sp.zeros(2)))
    D4=sp.eye(4)+3*K
    assert K.T==-K and K.T*K==sp.eye(4)
    assert K*J4+J4*K==sp.zeros(4)
    assert D4*J4-J4*D4!=sp.zeros(4)
    assert (D4+D4.T)/2==sp.eye(4)
    assert D4.T*D4==10*sp.eye(4)
    assert (J4*D4+D4*J4).T*(J4*D4+D4*J4)==4*sp.eye(4)
    noncommuting={
        "m":4,"alpha":1,"D":exact_matrix(D4),"J":exact_matrix(J4),
        "K":exact_matrix(K),"commutator":exact_matrix(D4*J4-J4*D4),
        "sigma_min_D":"sqrt(10)",
        "sqrt2_sigma_min_D":"sqrt(20)",
        "sigma_min_JD_plus_DJ":2,
        "fixed_D_no_repeat_min":2,
        "controlled_by":"quarter_opposite_class",
    }
    write_json("BOUNDARY_NONCOMMUTING.json",noncommuting)

    # Entropy-rate policy matrices.
    P3=sp.zeros(4)
    P2=sp.zeros(4)
    Popp=sp.zeros(4)
    Piid=sp.ones(4)/4
    for state in range(4):
        for move in (1,2,3):
            P3[state,(state+move)%4]=sp.Rational(1,3)
        P2[state,(state+1)%4]=sp.Rational(1,2)
        P2[state,(state+3)%4]=sp.Rational(1,2)
        Popp[state,(state+2)%4]=1
    stationary=sp.ones(1,4)/4
    policies=[]
    for label,P in (("uniform_no_repeat_three_choice",P3),
                    ("uniform_two_quarter_turns",P2),
                    ("deterministic_opposite_only",Popp),
                    ("iid_uniform",Piid)):
        assert stationary*P==stationary
        row_entropy=[]
        for row in range(4):
            probabilities=[P[row,column] for column in range(4)]
            row_entropy.append(float(-sum(
                float(probability)*math.log2(float(probability))
                for probability in probabilities if probability)))
        entropy_rate=sum(row_entropy)/4
        positive_edges=[(row,column) for row in range(4) for column in range(4)
                        if stationary[0,row]*P[row,column]>0]
        policies.append({
            "name":label,"transition_matrix":exact_matrix(P),
            "stationary_marginal":["1/4"]*4,
            "entropy_rate_bits":entropy_rate,
            "transition_support":[list(edge) for edge in positive_edges],
            "repeated_transition_supported":any(row==column for row,column in positive_edges),
            "quarter_mixed_edge_supported":any(
                (row%2==0)!=(column%2==0) for row,column in positive_edges),
            "fixed_class_Gamma":"0" if any(row==column for row,column in positive_edges)
                else ("sqrt(2)*alpha" if any((row%2==0)!=(column%2==0)
                                           for row,column in positive_edges)
                      else "2*alpha"),
        })

    # Uniform phase over a de Bruijn/Eulerian cycle: uniform ordered edges but
    # zero entropy rate due to a finite random phase followed deterministically.
    adjacency={state:[target for target in range(4) if target!=state]
               for state in range(4)}
    stack=[0]
    circuit=[]
    while stack:
        current=stack[-1]
        if adjacency[current]:
            stack.append(adjacency[current].pop(0))
        else:
            circuit.append(stack.pop())
    cycle=list(reversed(circuit))[:-1]
    pair_counts=Counter((cycle[t],cycle[(t+1)%len(cycle)]) for t in range(len(cycle)))
    assert len(cycle)==12 and all(pair_counts[a,b]==1 for a,b in itertools.permutations(range(4),2))
    pair_entropy_counterexample={
        "cycle":cycle,"random_initial_phase_count":12,
        "stationary_single_marginal":["1/4"]*4,
        "transition_support_count":12,
        "pair_conditional_entropy_bits":math.log2(3),
        "entropy_rate_bits":0,
        "proof":"All future symbols are deterministic given the finite initial phase.",
    }
    write_json("POLICY_EXAMPLES.json",policies)
    write_json("PAIR_ENTROPY_COUNTEREXAMPLE.json",pair_entropy_counterexample)

    numerical=[]
    for m in (2,4,6,8):
        J=sp.diag(*([J2]*(m//2)))
        B=sp.zeros(m)
        B[0,m-1]=1
        D=2*sp.eye(m)+B-B.T
        dnum,jnum=numeric(D),numeric(J)
        matrices=[np.eye(m),jnum,-np.eye(m),-jnum]
        sigma_d=float(np.linalg.svd(dnum,compute_uv=False)[-1])
        sigma_j=float(np.linalg.svd(jnum@dnum+dnum@jnum,compute_uv=False)[-1])
        predicted=min(math.sqrt(2)*sigma_d,sigma_j)
        transitions=[]
        for x,y in itertools.permutations(range(4),2):
            sigma=float(np.linalg.svd(
                matrices[y]@dnum-dnum@matrices[x],compute_uv=False)[-1])
            transitions.append({"from":x,"to":y,"sigma_min":sigma})
        observed=min(row["sigma_min"] for row in transitions)
        expected={2:math.sqrt(10),4:2*math.sqrt(2),
                  6:2*math.sqrt(2),8:2*math.sqrt(2)}[m]
        assert abs(observed-predicted)<1e-12 and abs(observed-expected)<1e-12
        numerical.append({
            "m":m,"D":exact_matrix(D),"J":exact_matrix(J),"alpha":2,
            "sigma_min_D":sigma_d,"sigma_min_JD_plus_DJ":sigma_j,
            "predicted_fixed_D_minimum":predicted,
            "enumerated_12_minimum":observed,"task_matrix_expected":expected,
            "absolute_error":abs(observed-expected),"transitions":transitions,
        })
    # Also check the explicitly noncommuting m=4 boundary example.
    Dn=numeric(D4);Jn=numeric(J4)
    rotations4=[np.eye(4),Jn,-np.eye(4),-Jn]
    noncommuting_values=[
        float(np.linalg.svd((rotations4[ib]@Dn-Dn@rotations4[ia]),compute_uv=False)[-1])
        for ia,ib in itertools.permutations(range(4),2)
    ]
    assert abs(min(noncommuting_values)-2.)<1e-12
    numerical.append({
        "m":4,"D":exact_matrix(D4),"J":exact_matrix(J4),"alpha":1,
        "sigma_min_D":float(np.linalg.svd(Dn,compute_uv=False)[-1]),
        "sigma_min_JD_plus_DJ":float(np.linalg.svd(Jn@Dn+Dn@Jn,compute_uv=False)[-1]),
        "predicted_fixed_D_minimum":2.0,
        "enumerated_12_minimum":min(noncommuting_values),
        "task_matrix_expected":2.0,
        "absolute_error":abs(min(noncommuting_values)-2.0),
        "transitions":[{"from":a,"to":b,"sigma_min":float(np.linalg.svd(
            rotations4[b]@Dn-Dn@rotations4[a],compute_uv=False)[-1])}
            for a,b in itertools.permutations(range(4),2)],
    })
    with (HERE/"SVD_CHECKS.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(numerical[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows([{**row,"transitions":json.dumps(row["transitions"])}
                          for row in numerical])

    # Cite only frozen repository sources and exact Git objects.
    refs=[
        ("integrated_baseline",BASE,
         "paper1_joint_watermark_fusion_20261126/watermark_research/general_dimension_theory_20261129/batch2_20261129/THEORY_BATCH2_ZH.md",
         "C2a,C2b and batch evidence"),
        ("existing_transition_entropy", "b5d2bb9db633dc30a607a493ff4964fc30b9f5c3",
         "paper1_watermark_early_detection_20261125/comparators/transfer_validation/THEORY.md",
         "Section: maximum conditional entropy under no-repeat constraint"),
        ("existing_frozen_scheduler","b5d2bb9db633dc30a607a493ff4964fc30b9f5c3",
         "paper1_watermark_early_detection_20261125/comparators/transfer_validation/METHOD_FREEZE.md",
         "Section: sender schedule and uniform three-choice"),
    ]
    source_records=[]
    for label,commit,path,role in refs:
        data=subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=REPO)
        source_records.append({
            "label":label,
            "commit":subprocess.check_output(["git","rev-parse",f"{commit}^{{commit}}"],
                                              cwd=REPO,text=True).strip(),
            "path":path,
            "blob":subprocess.check_output(["git","rev-parse",f"{commit}:{path}"],
                                            cwd=REPO,text=True).strip(),
            "sha256_git_bytes":sha_bytes(data),"bytes":len(data),
            "role":role,
        })
    write_json("SOURCES.json",source_records)

    expected_method_entropies={
        "uniform_no_repeat_three_choice":math.log2(3),
        "uniform_two_quarter_turns":1.0,
        "deterministic_opposite_only":0.0,
        "iid_uniform":2.0,
    }
    for row in policies:
        assert abs(row["entropy_rate_bits"]-expected_method_entropies[row["name"]])<1e-12
    result={
        "status":"PASS_A2_EXACT_AND_NUMERICAL_CHECKS",
        "fixed_D_formula":"min{sqrt(2)*sigma_min(D),sigma_min(JD+DJ)}",
        "fixed_D_formula_status":"proved and all 12 symbolic transition factorizations checked",
        "positive_entropy_uniform_stationary_class":"Gamma supremum equals sqrt(2)*alpha and is attained",
        "optimal_policy_unique":False,
        "max_entropy_law_unique_within_gamma_optimal_no_repeat_family":True,
        "maximum_entropy_with_no_repeat":"log2(3) bits; equality iff the process is first-order Markov with uniform choice among the three other states",
        "maximum_entropy_without_no_repeat":"2 bits, attained by iid uniform; its Gamma is zero",
        "pair_entropy_is_not_entropy_rate":"Eulerian-cycle counterexample stored",
        "numeric_transition_tests":len(numerical),
        "maximum_svd_formula_error":max(row["absolute_error"] for row in numerical),
        "svd_check_file_sha256":sha(HERE/"SVD_CHECKS.csv"),
        "no_random_or_physical_data":True,
        "sources":source_records,
        "script_sha256":sha(Path(__file__)),
        "deliverable_sha256":{
            name:sha(HERE/name) for name in (
                "THEORY_OPTIMALITY_ZH.md","PROOF_REVIEW_ZH.md","RESULTS_A2_ZH.md",
                "SOURCES.json","EXACT_FACTOR_IDENTITIES.json","SVD_CHECKS.csv",
                "BOUNDARY_ALPHA_I.json","BOUNDARY_NONCOMMUTING.json",
                "POLICY_EXAMPLES.json","PAIR_ENTROPY_COUNTEREXAMPLE.json")
        },
        "python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__,
    }
    write_json("REVIEW.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
