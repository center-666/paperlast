"""Separate exact verification of archived certificates without the audit code."""
import csv
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import sympy as sp

HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symmetric_psd_by_polynomial(matrix):
    """det(t I + G) has nonnegative coefficients iff symmetric G is PSD.

    Sufficiency follows because nonnegative coefficients prevent positive roots,
    whereas a negative eigenvalue of symmetric G would create such a root.
    """
    assert matrix==matrix.T
    return all(coefficient>=0 for coefficient in (-matrix).charpoly().all_coeffs())


def main():
    run=load("RUN.json")
    assert sha(HERE/"audit_batch2.py")==run["script_sha256"]
    for name,expected in run["outputs_sha256"].items():
        assert sha(HERE/name)==expected,name
    assert "+\\mathbf1" in (HERE.parent/"MODEL_ZH.md").read_text(encoding="utf-8")
    c2_count=0
    for case in load("C2_EXACT_MATRICES.json"):
        d,j,v=[sp.Matrix(case[key]) for key in ("D","J","V2")]
        m=d.rows
        alpha=sp.Rational(case["alpha"])
        assert (d+d.T)/2==alpha*sp.eye(m)
        assert j.T==-j and j.T*j==sp.eye(m)
        inv=v.inv()
        energy=sp.eye(m)+d.T*d
        gamma=sp.Rational(case["rational_gamma"])
        alphabet=[sp.eye(m),j,-sp.eye(m),-j]
        for a,b in itertools.permutations(range(4),2):
            n=alphabet[b]*d-d*alphabet[a]
            assert symmetric_psd_by_polynomial(n.T*n-2*alpha**2*sp.eye(m))
            assert symmetric_psd_by_polynomial(n.T*inv*n-gamma*energy)
            c2_count+=1

    graph=load("C3_GRAPH_CERTIFICATE.json")
    a,h,q,r=[sp.Matrix(graph[key]) for key in ("A","H","Q","R")]
    length=int(graph["L"])
    m=h.rows
    o=sp.Matrix.vstack(*[h*a**time for time in range(length)])
    z=sp.Matrix.hstack(*o.T.nullspace()).T
    loading=sp.zeros(length*m,(length-1)*a.rows)
    for time in range(length):
        for previous in range(time):
            loading[time*m:(time+1)*m,previous*a.rows:(previous+1)*a.rows]=h*a**(time-1-previous)
    sigma=loading*sp.diag(*([q]*(length-1)))*loading.T+sp.diag(*([r]*length))
    assert sigma[:m,:m]==r
    info=z.T*(z*sigma*z.T).inv()*z
    alphabet=[sp.Matrix(value) for value in graph["alphabet"]]
    threshold=sp.Rational(graph["threshold"])
    allowed=set()
    independent_principal_minor_checks=0
    for case in graph["word_certificates"]:
        word=tuple(case["word"])
        f=sp.Matrix.vstack(*[alphabet[code]*h*a**time for time,code in enumerate(word)])
        certificate=f.T*info*f-threshold*f.T*f
        # All principal minors is a separate exact PSD test, not a pivot method.
        ok=True
        for size in range(1,certificate.rows+1):
            for indices in itertools.combinations(range(certificate.rows),size):
                if certificate.extract(indices,indices).det()<0:
                    ok=False
                    break
            if not ok:
                break
        assert ok==case["g_at_least_one_over_100"],word
        if ok:
            allowed.add(word)
        independent_principal_minor_checks+=1
    assert len(allowed)==graph["certified_words"]
    flows={}
    probabilities={}
    stated_pi={}
    with (HERE/"C3_CERTIFIED_STATIONARY_FLOW.csv").open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            state=tuple(json.loads(row["history"]))
            new=int(row["new_code"])
            word=(*state,new)
            assert word in allowed
            assert tuple(json.loads(row["next_history"]))==word[1:]
            flows[word]=Fraction(row["edge_stationary_mass"])
            probabilities[word]=Fraction(row["conditional_transition_probability"])
            pi=Fraction(row["initial_history_mass"])
            if state in stated_pi:
                assert stated_pi[state]==pi
            stated_pi[state]=pi
    incoming={state:Fraction(0) for state in stated_pi}
    outgoing=dict(incoming)
    labels=[Fraction(0)]*len(alphabet)
    for word,mass in flows.items():
        outgoing[word[:-1]]+=mass
        incoming[word[1:]]+=mass
        labels[word[-1]]+=mass
        assert probabilities[word]==mass/stated_pi[word[:-1]]
    assert sum(flows.values())==1
    assert incoming==outgoing==stated_pi
    assert all(mass==Fraction(1,6) for mass in labels)
    entropy=-sum(float(mass)*math.log2(float(probabilities[word]))
                 for word,mass in flows.items())
    assert abs(entropy-graph["conditional_entropy_bits"])<1e-12
    record={
        "status":"PASS_SEPARATE_EXACT_CERTIFICATE_VERIFICATION",
        "does_not_import_audit_batch2":True,
        "C2_ordered_transitions_checked":c2_count,
        "C2_second_PSD_method":"Exact characteristic polynomial nonnegative coefficients for det(tI+G), G symmetric.",
        "C3_words_checked_by_all_principal_minors":independent_principal_minor_checks,
        "C3_accepted_words":len(allowed),
        "stationary_histories":len(stated_pi),"positive_edges":len(flows),
        "stationary_and_uniform_marginal_exact":True,
        "conditional_entropy_bits":entropy,
        "script_sha256":sha(Path(__file__)),
        "RUN_sha256":sha(HERE/"RUN.json"),
    }
    (HERE/"VERIFY.json").write_text(json.dumps(record,indent=2)+"\n",
                                   encoding="utf-8",newline="\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
