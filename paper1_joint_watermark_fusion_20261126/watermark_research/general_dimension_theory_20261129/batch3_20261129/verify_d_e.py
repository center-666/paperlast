"""Independent checks of D/E tables and a separate W5 bound reconstruction."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, null_space, solve_triangular
from scipy.stats import beta, ncx2

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[2]
FIRST3=JOINT/"watermark_research/first3_receiver_theory_20261129"
ROT=np.asarray([[[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]],dtype=float)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def direct_w5_values():
    receipt=read_json(JOINT/"watermark_research/confirm_20261129_v10/BALDONI_W5_CONFIRM_RECEIPT.json")
    threshold=float(receipt["thresholds"]["unstable"]["A_no_repeat"])
    with np.load(FIRST3/"FROZEN_GEOMETRY.npz") as archive:
        links=archive["unstable_links"]
        worst=[];average=[]
        for angle_index in range(3):
            for edge in range(6):
                W=archive[f"unstable_e{edge}_W"]
                D=archive[f"unstable_e{edge}_D"]
                v=archive["unstable_fixture_first3"][angle_index,0,edge]
                misses=[]
                for codes in itertools.product(range(4),repeat=3):
                    if codes[0]==codes[1] or codes[1]==codes[2]:
                        continue
                    F=np.zeros((16,2))
                    for lag,code in enumerate(codes):
                        F[2*(5+lag):2*(6+lag)]=(
                            ROT[code]@np.linalg.matrix_power(D,lag))
                    X=W@F
                    rank=int(np.linalg.matrix_rank(X,tol=np.linalg.svd(X,compute_uv=False)[0]*1e-10))
                    lam=float(np.linalg.norm(X@v)**2)
                    misses.append(float(ncx2.cdf(threshold,rank,lam)))
                worst.append(max(misses))
                average.append(float(np.mean(misses)))
        return {
            "threshold":threshold,
            "six_cell_worst_key_equal_weight":100*(1-float(np.mean(worst))),
            "six_cell_key_average_equal_weight":100*(1-float(np.mean(average))),
            "registered_set_worst_sender_direction":100*(1-max(worst)),
        }


def independent_4d_early_bound():
    """Rebuild target whitening directly from A,H,Q,R and enumerate 36 onset keys."""
    name="U_unstable_R35x2"
    with np.load(JOINT/f"quality_models/{name}.npz") as archive:
        A,Q,H,R=[np.array(archive[key]) for key in ("A","Q","H","R")]
    sender=35
    width=8
    O=np.vstack([H[sender]@np.linalg.matrix_power(A,t) for t in range(width)])
    Z=null_space(O.T).T
    raw_cov=np.zeros((2*width,2*width))
    for row in range(width):
        for col in range(width):
            shared=np.zeros_like(Q)
            for ell in range(min(row,col)):
                shared+=np.linalg.matrix_power(A,row-1-ell)@Q@np.linalg.matrix_power(A,col-1-ell).T
            block=H[sender]@shared@H[sender].T
            if row==col:
                block+=R[sender]
            raw_cov[2*row:2*row+2,2*col:2*col+2]=block
    V=Z@raw_cov@Z.T
    W=solve_triangular(cholesky(V,lower=True),Z,lower=True)
    keys=[]
    for first in range(4):
        for move1 in (1,2,3):
            second=(first+move1)%4
            for move2 in (1,2,3):
                third=(second+move2)%4
                keys.append((first,second,third))
    # Read the named no-repeat row rather than depending on its row position.
    cfg=next(row for row in read_json(JOINT/"frontend_health/RUN.json")["results"]
             if row["spec"][0]==name)
    threshold=float(next(row["threshold"] for row in cfg["rows"]
                         if row["family"]=="no_repeat_matched"))
    union=[];per_tick=[[],[],[]]
    for word in keys:
        probs=[]
        for n in (1,2,3):
            start=8-n
            F=np.zeros((16,2))
            for lag,code in enumerate(word[:n]):
                F[2*(start+lag):2*(start+lag+1)]=ROT[code]
            X=W@F
            rank=np.linalg.matrix_rank(X,tol=np.linalg.svd(X,compute_uv=False)[0]*1e-10)
            lam=np.linalg.norm(X@np.array([6.,0.]))**2
            prob=float(ncx2.sf(threshold,rank,lam))
            probs.append(prob)
            per_tick[n-1].append(prob)
        union.append(max(probs))
    return {
        "configuration":name,"threshold":threshold,
        "word_count":len(keys),
        "exact_uniform_key_average_first3_lower":float(np.mean(union)),
        "exact_worst_key_first3_lower":float(np.min(union)),
        "per_tick_key_average":[float(np.mean(x)) for x in per_tick],
        "covariance_rank":V.shape[0],
        "O_rank":int(np.linalg.matrix_rank(O)),
    }


def main():
    run=read_json(HERE/"D_E_RUN.json")
    if run["status"]!="PASS_D_E_EXISTING_DATA_REPLAY":
        raise AssertionError(run["status"])
    for name,expected in run["output_sha256"].items():
        if sha(HERE/name)!=expected:
            raise AssertionError((name,"output hash"))
    path_rows=read_csv(HERE/"E2_4D_PATHWISE.csv")
    windows=read_csv(HERE/"E2_4D_WINDOW_SUMMARY.csv")
    early=read_csv(HERE/"E2_4D_EARLY3_BOUNDS.csv")
    geometry=read_csv(HERE/"E2_4D_GEOMETRY.csv")
    score=read_csv(HERE/"E2_4D_SCORE_REPLAY.csv")
    archive_checks=read_csv(HERE/"TASK4_ARCHIVE_SHA256.csv")
    assert len(archive_checks)==48 and all(r["status"]=="PASS" for r in archive_checks)
    assert len(path_rows)==208896
    assert len(early)==24 and len(windows)==408 and len(score)==24 and len(geometry)==84
    # Independently recover target-edge early rates from pathwise rows.
    early_recomputed=[]
    early_interval_rows=[]
    groups={(r["configuration"],r["input"]) for r in early}
    for config,input_name in sorted(groups):
        selected=[r for r in path_rows if r["configuration"]==config and
                  r["input"]==input_name and int(r["decision_time"]) in (50,51,52)]
        ids=sorted({int(r["path_id"]) for r in selected})
        if len(ids)!=512 or len(selected)!=1536:
            raise AssertionError((config,input_name,len(ids),len(selected)))
        by_path={path:[] for path in ids}
        for row in selected:
            by_path[int(row["path_id"])].append(int(row["target_alarm"]))
        rate=float(np.mean([max(values) for values in by_path.values()]))
        events=int(sum(max(values) for values in by_path.values()))
        count=len(by_path)
        cp95=[
            0. if events==0 else float(beta.ppf(.025,events,count-events+1)),
            1. if events==count else float(beta.ppf(.975,events+1,count-events)),
        ]
        stored=float(next(r for r in early if r["configuration"]==config
                          and r["input"]==input_name)["archived_target_empirical_early3_rate"])
        assert abs(rate-stored)<1e-12
        early_recomputed.append({"configuration":config,"input":input_name,"rate":rate})
        early_interval_rows.append({
            "configuration":config,"input":input_name,"events":events,
            "paths":count,"empirical_early3_rate":rate,"clopper_pearson_95":json.dumps(cp95),
            "data_identity":"Task4 namespace85 existing target-edge paths",
        })
    write_rows=early_interval_rows
    with (HERE/"E2_4D_EARLY3_EMPIRICAL.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(write_rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(write_rows)
    # New independent Gaussian-projection calculation for a primary 4D cell.
    direct4=independent_4d_early_bound()
    saved=next(row for row in early if row["configuration"]=="U_unstable_R35x2"
               and row["input"]=="continuous")
    assert abs(direct4["exact_uniform_key_average_first3_lower"]-
               float(saved["exact_key_average_early3_lower"]))<2e-9
    assert abs(direct4["exact_worst_key_first3_lower"]-
               float(saved["exact_key_worst_early3_lower"]))<2e-9
    max_rank_error=max(abs(int(r["rank_O_8"])-2) for r in geometry)
    max_closure=max(float(r["closure_relative_error"]) for r in geometry)
    max_archive_score=max(float(r["max_compiled_minus_archived_score"]) for r in score)
    max_direct_score=max(float(r["max_direct_svd_minus_compiled_score"]) for r in score)
    report={
        "status":"PASS_INDEPENDENT_D_E_READOUT",
        "audit_source_sha256":sha(HERE/"audit_d_e.py"),
        "W5_original_probability_identity":{
            "recomputed":direct_w5_values(),
            "expected_percent":[99.991890,99.998784,99.893860],
        },
        "E2_primary_cell_direct_reconstruction":direct4,
        "E2_actual_early_rates_reaggregated":early_recomputed,
        "E2_actual_early_rate_intervals":"E2_4D_EARLY3_EMPIRICAL.csv, exact path-level binomial interval conditional on the already confirmed namespace85 archive",
        "E2_early_rate_interval_file_sha256":sha(HERE/"E2_4D_EARLY3_EMPIRICAL.csv"),
        "archive_files_verified":len(archive_checks),
        "attack_score_replay_cells":len(score),
        "compiled_vs_archived_max_abs_error":max_archive_score,
        "direct_SVD_vs_compiled_max_abs_error":max_direct_score,
        "four_dimensional_geometry_rows":len(geometry),
        "max_rank_O8_error_from_two":max_rank_error,
        "max_output_closure_relative_error":max_closure,
        "four_dimensional_input_cells":len(early),
        "pathwise_replay_rows":len(path_rows),
        "new_paths":0,"new_thresholds":0,
    }
    (HERE/"D_E_VERIFY.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
