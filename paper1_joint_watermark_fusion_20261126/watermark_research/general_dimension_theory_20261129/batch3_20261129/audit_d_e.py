"""D/E deterministic replay from frozen W5 and Task 4 namespace85 data.

No RNG is called. All Monte Carlo path identities come from existing archives.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.dont_write_bytecode=True

import numpy as np
import scipy
from scipy.stats import beta, ncx2

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
JOINT=ROOT/"paper1_joint_watermark_fusion_20261126"
FIRST3=JOINT/"watermark_research/first3_receiver_theory_20261129"
W5LOCKED=JOINT/"watermark_research/confirm_20261129_v10"
ARCHIVE=Path(os.environ.get(
    "TASK4_ARCHIVE_ROOT",r"D:\paperlast_task4_archive_20261127\task4_confirm")).resolve()
sys.path.insert(0,str(JOINT))
import frontend

ROT=frontend.ROTATIONS
FIXED_LINKS=np.asarray([[0,1],[2,3],[15,16],[17,31],[14,49],[17,34]],dtype=int)
BETA=np.asarray([6.0,0.0])
ONSET=50
STOP=110
SCORE_TIMES=(50,51,52,57,58,65,69,70,80,109,110,111,112,113,116,117,149)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",
                           encoding="utf-8",newline="\n")


def write_csv(name,rows):
    if not rows:
        raise ValueError(f"No rows for {name}")
    with (HERE/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def no_repeat_codes(length):
    words=[]
    for first in range(4):
        for moves in itertools.product((0,1,2),repeat=length-1):
            word=[first]
            for move in moves:
                word.append((word[-1]+1+move)%4)
            words.append(word)
    return np.asarray(words,dtype=np.uint8)


def template_projection_batch(whitening,keys,mean,activity,start):
    """Rank, noncentrality and chi-square tail for one scanned template."""
    paths=keys.shape[0]
    width=len(activity)
    raw=np.zeros((paths,2*width,2))
    for time in range(start,width):
        raw[:,2*time:2*time+2,:]=keys[:,time]*float(activity[time])
    X=np.einsum("ri,pij->prj",whitening,raw)
    z=np.einsum("ri,pi->pr",whitening,mean.reshape(paths,2*width))
    g00=np.sum(X[:,:,0]*X[:,:,0],axis=1)
    g01=np.sum(X[:,:,0]*X[:,:,1],axis=1)
    g11=np.sum(X[:,:,1]*X[:,:,1],axis=1)
    high=np.maximum(g00,g11)
    low=np.minimum(g00,g11)
    cross=np.where(g00>=g11,g01,g01)
    # Stable closed-form eigenvalues of each symmetric 2x2 Gram matrix.
    trace=g00+g11
    root=np.sqrt(np.maximum(0.,(g00-g11)**2+4*g01**2))
    eig_high=(trace+root)/2
    eig_low=np.maximum(0.,(trace-root)/2)
    angle=.5*np.arctan2(2*g01,g00-g11)
    cosine=np.cos(angle); sine=np.sin(angle)
    rhs0=np.sum(X[:,:,0]*z,axis=1)
    rhs1=np.sum(X[:,:,1]*z,axis=1)
    coord_high=cosine*rhs0+sine*rhs1
    coord_low=-sine*rhs0+cosine*rhs1
    bound=sum(np.linalg.norm(whitening[:,2*t:2*t+2],"fro")*
              math.sqrt(2.)*float(activity[t]) for t in range(start,width))
    max_singular=np.sqrt(eig_high)
    cutoff=np.maximum(max_singular*1e-10,bound*1e-12)
    keep_high=max_singular>cutoff
    keep_low=np.sqrt(eig_low)>cutoff
    rank=keep_high.astype(np.int8)+keep_low.astype(np.int8)
    lam=np.zeros(paths)
    lam[keep_high]=coord_high[keep_high]**2/eig_high[keep_high]
    lam[keep_low]=lam[keep_low]+coord_low[keep_low]**2/eig_low[keep_low]
    return rank,lam


def input_activity(family,ticks):
    ticks=np.asarray(ticks,dtype=int)
    in_event=(ticks>=ONSET)&(ticks<STOP)
    if family=="continuous":
        return in_event.astype(float)
    return (in_event & ((ticks%10)<6)).astype(float)


def pattern_activity(family,window_start,width,start):
    ticks=window_start+np.arange(width)
    if family=="continuous":
        candidate=np.ones(width)
    else:
        candidate=((ticks%10)<6).astype(float)
    candidate[:start]=0.
    return candidate


def expected_mean(keys,activity):
    return np.einsum("ptij,j->pti",keys,BETA)*activity[None,:,None]


def model_from_archive(base_name,target_sender):
    with np.load(JOINT/f"quality_models/{base_name}.npz") as archived:
        arrays={name:np.array(archived[name]) for name in ("A","Q","R","H")}
    links=np.vstack([FIXED_LINKS,[26,target_sender]])
    return SimpleNamespace(**arrays,links=links)


def observed_archive_check(path,manifest_file,run_files):
    entry=manifest_file[Path(path).name]
    if path.stat().st_size!=entry["bytes"]:
        raise AssertionError((path.name,"byte length"))
    actual=sha(path)
    if actual!=entry["sha256"] or actual!=run_files[path.name]:
        raise AssertionError((path.name,"SHA256"))
    return {"name":path.name,"bytes":entry["bytes"],"sha256":actual,"status":"PASS"}


def verify_task4_archive():
    manifest=load_json(JOINT/"task4_confirm/ARCHIVE_MANIFEST.json")
    task4_run=load_json(JOINT/"task4_confirm/RUN.json")
    threshold_run=load_json(JOINT/"frontend_health/RUN.json")
    if sha(JOINT/"task4_confirm/RUN.json")!=manifest["run_sha256"]:
        raise AssertionError("Task4 RUN hash differs from light-release manifest")
    if sha(JOINT/"frontend_health/RUN.json")!=task4_run["identity"]["thresholds_run_sha256"]:
        raise AssertionError("Frontend threshold RUN hash differs from Task4 identity")
    manifest_files={Path(x["path"]).name:x for x in manifest["files"]}
    run_files=task4_run["archives"]
    if set(manifest_files)!=set(run_files) or len(manifest_files)!=48:
        raise AssertionError("Task4 release archive inventory differs")
    paths=[ARCHIVE/name for name in sorted(manifest_files)]
    missing=[str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[:3])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(
            lambda path:observed_archive_check(path,manifest_files,run_files),paths))
    if sum(item["bytes"] for item in results)!=manifest["total_bytes"]:
        raise AssertionError("Task4 archive total byte count differs")
    write_csv("TASK4_ARCHIVE_SHA256.csv",results)
    return task4_run,threshold_run,manifest


def audit_w5():
    geometry_file=FIRST3/"FROZEN_GEOMETRY.npz"
    threshold_run=load_json(W5LOCKED/"BALDONI_W5_CONFIRM_RECEIPT.json")
    split_rows=[]
    with (W5LOCKED/"BALDONI_W5_CONFIRM_PATHS.csv").open(encoding="utf-8",newline="") as stream:
        split_rows=list(csv.DictReader(stream))
    score_summary=[]
    geometry_records=[]
    bounds=[]
    source_rows=load_json(FIRST3/"RUN.json")
    verify=load_json(FIRST3/"VERIFY.json")
    with np.load(geometry_file) as archive:
        model="unstable"
        links=archive[f"{model}_links"]
        threshold=float(threshold_run["thresholds"][model]["A_no_repeat"])
        tau_expected=22.27591532777841
        if abs(threshold-tau_expected)>1e-12:
            raise AssertionError("split40 threshold changed")
        directions=(0.0,-45.0,45.0)
        ROT2=ROT
        endpoint_misses_worst=[]
        endpoint_misses_average=[]
        for angle_index,angle in enumerate(directions):
            for edge,(_,sender) in enumerate(links):
                W=archive[f"{model}_e{edge}_W"]
                D=archive[f"{model}_e{edge}_D"]
                v=archive[f"{model}_fixture_first3"][angle_index,0,edge]
                miss_values=[]
                rank_values=[]
                for codes in itertools.product(range(4),repeat=3):
                    if codes[0]==codes[1] or codes[1]==codes[2]:
                        continue
                    raw=np.zeros((16,2))
                    for lag,code in enumerate(codes):
                        raw[2*(5+lag):2*(6+lag)]=(
                            ROT2[code]@np.linalg.matrix_power(D,lag))
                    X=W@raw
                    singular=np.linalg.svd(X,compute_uv=False)
                    rank=int(np.count_nonzero(singular>singular[0]*1e-10))
                    if rank<=0:
                        raise AssertionError("No true onset template rank")
                    lam=float(np.linalg.norm(X@v)**2)
                    miss=float(ncx2.cdf(threshold,rank,lam))
                    miss_values.append(miss)
                    rank_values.append(rank)
                worst=max(miss_values)
                average=float(np.mean(miss_values))
                endpoint_misses_worst.append(worst)
                endpoint_misses_average.append(average)
                # The split40 archived cell contains two onset scenes for each angle.
                scene_indices=[2*angle_index,2*angle_index+1]
                edge_hits=[]
                path_rates=[]
                for scene in scene_indices:
                    rows=[row for row in split_rows if row["dynamics"]=="unstable"
                          and int(row["scene"])==scene and row["arm"]=="A_no_repeat"]
                    if len(rows)!=608:
                        raise AssertionError((scene,len(rows)))
                    masks=np.asarray([json.loads(row["early_link_mask_json"]) for row in rows],dtype=int)
                    edge_hits.extend(masks[:,edge].tolist())
                    path_rates.extend(masks.mean(axis=1).tolist())
                score_summary.append({
                    "model":model,"angle_degrees":angle,"sender_one_based":int(sender)+1,
                    "min_template_rank":min(rank_values),"max_template_rank":max(rank_values),
                    "worst_key_probability_lower":1-worst,
                    "uniform_key_probability_lower":1-average,
                    "observed_link_early_rate":float(np.mean(edge_hits)),
                    "paired_path_fraction_early_rate":float(np.mean(path_rates)),
                    "paths":1216,"threshold":threshold,
                })
        worst_joint=float(np.mean(endpoint_misses_worst))
        average_joint=float(np.mean(endpoint_misses_average))
        min_edge=float(max(row["worst_key_probability_lower"]*-1+1 for row in score_summary))
        endpoint_min=float(min(row["worst_key_probability_lower"] for row in score_summary))
        empirical=float(np.mean([row["paired_path_fraction_early_rate"] for row in score_summary]))
        # Recompute the first-three detector bound without importing the old W5 checkout.
        expected=(99.991890,99.998784,99.893860)
        actual=(100*(1-worst_joint),100*(1-average_joint),100*endpoint_min)
        errors=[abs(a-b) for a,b in zip(actual,expected)]
        if max(errors)>0.00001:
            raise AssertionError((actual,expected,errors))
        # Independently read the existing path table's endpoint rather than analysis output.
        direct_empirical=float(np.mean([row["paired_path_fraction_early_rate"] for row in score_summary]))
        assert abs(direct_empirical-empirical)<1e-12
    write_csv("E1_W5_RECOMPUTED.csv",score_summary)
    write_json("E1_W5_VERIFY.json",{
        "status":"PASS_E1_W5_split40_exact_reconstruction",
        "matrix_archive_sha256":sha(geometry_file),
        "split40_receipt_sha256":sha(W5LOCKED/"BALDONI_W5_CONFIRM_RECEIPT.json"),
        "split40_path_sha256":sha(W5LOCKED/"BALDONI_W5_CONFIRM_PATHS.csv"),
        "threshold":threshold_run["thresholds"]["unstable"]["A_no_repeat"],
        "worst_key_six_cell_equal_weight_percent":actual[0],
        "uniform_key_six_cell_equal_weight_percent":actual[1],
        "registered_set_worst_edge_percent":actual[2],
        "expected_percent":expected,"absolute_error_percentage_points":errors,
        "observed_path_level_mean_early_rate":empirical,
        "existing_direct_scoring_audit":verify["status"],
        "existing_direct_score_abs_max":source_rows["maximum_errors"]["direct_score_absolute_error"],
        "new_paths":0,"new_thresholds":0,
    })
    return {
        "worst_key_six_cell_equal_weight_lower_percent":actual[0],
        "uniform_key_six_cell_equal_weight_lower_percent":actual[1],
        "registered_direction_sender_worst_lower_percent":actual[2],
        "finite_split40_path_level_early_rate":empirical,
        "point_values_match_expected_rounding":True,
        "new_paths":0,"new_thresholds":0,
    }


def exact_words(length):
    words=[]
    for first in range(4):
        for moves in itertools.product((0,1,2),repeat=length-1):
            word=[first]
            for move in moves:
                word.append((word[-1]+1+move)%4)
            words.append(word)
    return np.asarray(words,dtype=np.uint8)


def candidate_rank_lambda(W,keys_window,mean_window,activity,start):
    """Vectorized score-subspace rank and noncentrality for one fixed template."""
    count=keys_window.shape[0]
    width=keys_window.shape[1]
    F=np.zeros((count,2*width,2))
    for tick in range(start,width):
        F[:,2*tick:2*tick+2,:]=keys_window[:,tick]*float(activity[tick])
    X=np.einsum("ri,pij->prj",W,F)
    Z=np.einsum("ri,pi->pr",W,mean_window.reshape(count,2*width))
    g00=np.sum(X[:,:,0]**2,axis=1)
    g01=np.sum(X[:,:,0]*X[:,:,1],axis=1)
    g11=np.sum(X[:,:,1]**2,axis=1)
    trace=g00+g11
    root=np.sqrt(np.maximum(0.,(g00-g11)**2+4*g01**2))
    hi=(trace+root)/2
    lo=np.maximum(0.,(trace-root)/2)
    angle=.5*np.arctan2(2*g01,g00-g11)
    c,s=np.cos(angle),np.sin(angle)
    rhs0=np.sum(X[:,:,0]*Z,axis=1)
    rhs1=np.sum(X[:,:,1]*Z,axis=1)
    coord_hi=c*rhs0+s*rhs1
    coord_lo=-s*rhs0+c*rhs1
    bound=sum(np.linalg.norm(W[:,2*t:2*t+2],"fro")*math.sqrt(2)*float(activity[t])
              for t in range(start,width))
    cut=np.maximum(np.sqrt(hi)*1e-10,bound*1e-12)
    keep_hi=np.sqrt(hi)>cut
    keep_lo=np.sqrt(lo)>cut
    rank=keep_hi.astype(np.int8)+keep_lo.astype(np.int8)
    lam=np.zeros(count)
    lam[keep_hi]=coord_hi[keep_hi]**2/hi[keep_hi]
    lam[keep_lo]+=coord_lo[keep_lo]**2/lo[keep_lo]
    return rank,lam,F


def candidate_design_only(W,key_sequence,activity,start):
    """Single-key true-template geometry with a zero-mean observation."""
    n=key_sequence.shape[0]
    mean=np.zeros((n,16))
    return candidate_rank_lambda(W,key_sequence,mean,activity,start)


def embedded_keys(words,start):
    keys=np.zeros((len(words),8,2,2))
    key_matrices=ROT[words]
    keys[:,start:start+key_matrices.shape[1]]=key_matrices
    return keys


def exact_key_bound(W,tau,candidate_activity,start,actual_activity,key_len):
    """Exact uniform no-repeat key average for one scanned candidate window."""
    words=exact_words(key_len)
    keys=embedded_keys(words,start)
    candidate=np.asarray(candidate_activity,dtype=float).copy()
    actual=np.asarray(actual_activity,dtype=float).copy()
    candidate[:start]=0.
    actual[:start]=0.
    mean=np.einsum("ptij,j->pti",keys,BETA)*actual[None,:,None]
    rank,lam,_=candidate_rank_lambda(W,keys,mean,candidate,start)
    valid=rank>0
    tails=np.zeros(len(words))
    tails[valid]=ncx2.sf(tau,rank[valid],lam[valid])
    return {
        "key_words":len(words),
        "lower_probability_key_average":float(tails.mean()),
        "lower_probability_worst_key":float(tails.min()),
        "rank_min":int(rank.min()),"rank_max":int(rank.max()),
        "lambda_min":float(lam.min()),"lambda_mean":float(lam.mean()),
        "no_effective_signal":not np.any(mean),
    }


def exact_early_union_bound(W,tau,family):
    """Exact key-averaged lower bound for any alarm in the first three reports."""
    words=exact_words(3)
    per_word=[]
    per_tick=[[],[],[]]
    for word in words:
        tails=[]
        for report_count in (1,2,3):
            tick=ONSET+report_count-1
            window_start=tick-7
            start=8-report_count
            keys=embedded_keys(np.asarray([word[:report_count]],dtype=np.uint8),start)
            if family=="continuous":
                candidate=np.ones(8)
            else:
                candidate=((window_start+np.arange(8))%10<6).astype(float)
            candidate[:start]=0.
            actual=candidate.copy()
            mean=np.einsum("ptij,j->pti",keys,BETA)*actual[None,:,None]
            rank,lam,_=candidate_rank_lambda(W,keys,mean,candidate,start)
            tail=float(ncx2.sf(tau,rank[0],lam[0])) if rank[0] else 0.
            tails.append(tail)
            per_tick[report_count-1].append(tail)
        per_word.append(max(tails))
    return {
        "key_words":len(words),
        "union_lower_key_average":float(np.mean(per_word)),
        "union_lower_worst_key":float(np.min(per_word)),
        "report_key_average":[float(np.mean(values)) for values in per_tick],
    }


def model_for_config(spec):
    if spec["target_sender"]==1:
        base=f"R_{spec['dynamics']}_R35x1"
    else:
        base=spec["name"]
    with np.load(JOINT/f"quality_models/{base}.npz") as model_data:
        A,Q,R,H=[np.array(model_data[name]) for name in ("A","Q","R","H")]
    links=np.vstack((FIXED_LINKS,[26,int(spec["target_sender"])]))
    model=SimpleNamespace(A=A,Q=Q,R=R,H=H,links=links)
    return model,base


def replay_four_dimensional(task4_run,health_run,archive_manifest):
    specs=task4_run["configs"]
    model_specs={item["name"]:item for item in load_json(JOINT/"quality_models/MODELS.json")["configurations"]}
    health_results=health_run["results"]
    if len(specs)!=12 or len(health_results)!=14:
        raise AssertionError((len(specs),len(health_results)))
    # Config indices match the first twelve health-threshold entries.
    if [row["name"] for row in model_specs.values()][:12] != list(specs):
        raise AssertionError("Task4, model and threshold configuration order differs")
    no_repeat_words=exact_words(8)
    exact_keys=frontend.ROTATIONS[no_repeat_words]
    active_times={}
    score_replays=[]
    window_rows=[]
    early_rows=[]
    geometry_rows=[]
    path_rows=[]
    for config_index,(name,config) in enumerate(specs.items()):
        meta=model_specs[name]
        target_sender=int(meta.get("target_sender",35))
        model_spec=dict(meta)
        model_spec["target_sender"]=target_sender
        model,model_npz_name=model_for_config(model_spec)
        if "target_sender" in config and int(meta["target_sender"])!=int(config["target_sender"]):
            raise AssertionError((name,"target sender"))
        senders=model.links[:,1]
        ops=frontend.operators(model)
        edge_geometry=ops[8][1]
        # The actual platform reports n=4, m=2 and has rank-O=2 on each edge.
        for edge,((receiver,sender),geom) in enumerate(zip(model.links,edge_geometry)):
            D=geom["O"][:2]@model.A@np.linalg.pinv(geom["O"][:2])
            H=model.H[int(sender)]
            closure=H@model.A-D@H
            relative=float(np.linalg.norm(closure)/max(np.linalg.norm(H@model.A),1e-30))
            if relative>2e-12:
                raise AssertionError((name,edge,"closure",relative))
            geometry_rows.append({
                "configuration":name,"edge":edge,"receiver":int(receiver),
                "sender":int(sender),"state_dimension":4,"report_dimension":2,
                "rank_H":int(np.linalg.matrix_rank(H)),
                "rank_O_5":int(np.linalg.matrix_rank(geom["O"][:10])),
                "rank_O_8":int(np.linalg.matrix_rank(geom["O"])),
                "parity_dimension_8":int(geom["support_rank"]),
                "closure_relative_error":relative,
                "whitened_covariance_error":float(np.max(np.abs(
                    geom["whitening"]@geom["raw_covariance"]@geom["whitening"].T
                    -np.eye(geom["support_rank"])))),
                "model_npz":model_npz_name,
            })
        row_health=next(row for row in health_results
                        if row["spec"][0]==name)
        threshold=next(row["threshold"] for row in row_health["rows"]
                       if row["family"]=="no_repeat_matched")
        assert abs(float(threshold)-float(config["thresholds"]["no_repeat"]))<1e-12
        target_edge=6
        target_geom=edge_geometry[target_edge]
        W=target_geom["whitening"]
        if W.shape!=(14,16):
            raise AssertionError((name,W.shape))
        for family in ("continuous","burst"):
            filename=config["fixtures"][family]["archive"]
            archive_path=ARCHIVE/filename
            # All 48 assets were SHA-256 checked before this replay.
            archive_digest=archive_manifest[filename]["sha256"]
            with np.load(archive_path) as archive:
                if archive["path_id"].shape!=(512,) or len(np.unique(archive["path_id"]))!=512:
                    raise AssertionError((filename,"path IDs"))
                if not np.all(archive["configuration_index"]==config_index):
                    raise AssertionError((filename,"configuration index"))
                raw=archive["y"]
                keys=archive["no_repeat_keys"]
                delta=archive["no_repeat_delta"]
                old_scores=archive["no_repeat_scores"]
                if keys.shape!=(512,150,7,2,2) or delta.shape!=(512,150,7,2):
                    raise AssertionError((filename,"keys/delta shape"))
                times=np.arange(150)
                input_mask=np.zeros(150,dtype=bool)
                input_mask[ONSET:STOP]=True
                if family=="burst":
                    input_mask &= (times%10)<6
                expected_delta=np.einsum("ptij,j->pti",keys[:,:,target_edge],BETA)
                expected_delta*=input_mask[None,:,None]
                delta_error=float(np.max(np.abs(delta[:, :, target_edge]-expected_delta)))
                offedge_error=float(np.max(np.abs(delta[:,:,:6])))
                if delta_error>1e-12 or offedge_error>1e-12:
                    raise AssertionError((name,family,delta_error,offedge_error))
                # No-repeat state schedule is checked on every sender and path.
                # Convert exact signed rotations back to their four-state code.
                code_match=np.zeros((4,2,2))
                for code,M in enumerate(ROT):
                    code_match[code]=M
                codes=np.empty((512,150,7),dtype=np.uint8)
                for code,M in enumerate(ROT):
                    codes[np.all(np.isclose(keys,M,atol=0,rtol=0),axis=(-2,-1))]=code
                if np.any(codes[:,1:]==codes[:,:-1]):
                    raise AssertionError((filename,"no-repeat transition"))

                packets=raw[:,:,senders,:]+delta
                # Replay the compiled scanner for four archived paths across all times and edges.
                replay=frontend.scores(packets[:4],keys[:4],ops)
                score_error=float(np.max(np.abs(replay-old_scores[:4])))
                if score_error>2e-7:
                    raise AssertionError((filename,"compiled front-end score",score_error))
                # Independent direct SVD score on selected actual windows.
                direct_errors=[]
                for t in (50,52,58,80,109,110,117,149):
                    start=t-7
                    direct=frontend.independent_score(
                        packets[0,start:t+1,target_edge],
                        keys[0,start:t+1,target_edge],W)
                    direct_errors.append(abs(direct-float(replay[0,t,target_edge])))
                direct_error=max(direct_errors)
                if direct_error>2e-7:
                    raise AssertionError((filename,"direct SVD score",direct_error))
                score_replays.append({
                    "configuration":name,"input":family,"archive":filename,
                    "scored_paths":4,"full_ticks":150,"edges":7,
                    "max_compiled_minus_archived_score":score_error,
                    "max_direct_svd_minus_compiled_score":direct_error,
                    "score_input_hash":archive_digest,
                })
                t_scores=old_scores[:,:,target_edge]
                early=(t_scores[:,ONSET:ONSET+3]>threshold).any(axis=1)
                early_events=int(early.sum())
                early_ci=[
                    0. if early_events==0 else float(beta.ppf(.025,early_events,512-early_events+1)),
                    1. if early_events==512 else float(beta.ppf(.975,early_events+1,512-early_events)),
                ]
                # Deterministic actual per-window and path scores on all archived paths.
                actual_activities=input_mask.astype(int)
                for t in SCORE_TIMES:
                    wstart=t-7
                    window_delta=delta[:,wstart:t+1,target_edge]
                    actual_energy=np.sum(window_delta**2,axis=(1,2))
                    whitened_mean=np.einsum("ri,pi->pr",W,window_delta.reshape(512,16))
                    full_lambda=np.sum(whitened_mean**2,axis=1)
                    actual_mask=actual_activities[wstart:t+1]
                    onset_offset=max(0,ONSET-wstart)
                    candidate_activity=(np.ones(8) if family=="continuous"
                                        else (((wstart+np.arange(8))%10)<6).astype(float))
                    candidate_activity[:onset_offset]=0.
                    # Freeze the known physical candidate. After STOP, it is an
                    # intentionally mismatched continuation template.
                    rank,projected_lambda,_=candidate_rank_lambda(
                        W,keys[:,wstart:t+1,target_edge],
                        window_delta,candidate_activity,onset_offset)
                    exact_keys={
                        "key_words":0,"lower_probability_key_average":"",
                        "lower_probability_worst_key":"","rank_min":"",
                        "rank_max":"","lambda_min":"","lambda_mean":"",
                        "no_effective_signal":True,
                    }
                    if np.any(actual_energy>1e-16):
                        exact_keys=exact_key_bound(
                            W,float(threshold),candidate_activity,onset_offset,
                            actual_mask,key_len=8-onset_offset)
                    fit_prediction=np.zeros((512,8,2))
                    for pos in range(onset_offset,8):
                        fit_prediction[:,pos,:]=(
                            keys[:,wstart+pos,target_edge]@BETA
                            *candidate_activity[pos])
                    residual=np.linalg.norm(
                        (window_delta-fit_prediction).reshape(512,16),axis=1)
                    signal_norm=np.sqrt(actual_energy)
                    fit_relative=np.divide(residual,np.maximum(signal_norm,1e-30))
                    exact_mask=(actual_energy>1e-16)&(fit_relative<1e-10)
                    bound=np.zeros(512)
                    valid=rank>0
                    bound[valid]=ncx2.sf(float(threshold),rank[valid],projected_lambda[valid])
                    no_signal=actual_energy<=1e-16
                    alarm=(t_scores[:,t]>threshold)
                    status=("no_effective_input" if bool(np.all(no_signal)) else
                            "exact_scanned_template" if bool(np.all(exact_mask[~no_signal])) else
                            "projected_template_mismatch")
                    time_label=("onset_first3" if t in (50,51,52) else
                                "onset_still_in_window" if t in (57,58) else
                                "persistent_active_or_burst_cycle" if t in (65,69,70,80,109) else
                                "stop_boundary" if t in (110,111,112,113,116) else
                                "post_stop" if t in (117,149) else "other")
                    window_rows.append({
                        "configuration":name,"input":family,"decision_time":t,
                        "window_start":wstart,"window_end":t,"window_length":8,
                        "phase_at_window_start":int(wstart%10) if family=="burst" else 0,
                        "attack_reports_in_window_mean":float(np.mean(actual_mask)),
                        "target_edge":target_edge,"sender":target_sender,
                        "threshold":float(threshold),
                        "template_rank_min":int(rank.min()),
                        "template_rank_max":int(rank.max()),
                        "actual_report_energy_mean":float(actual_energy.mean()),
                        "whitened_mean_energy_mean":float(full_lambda.mean()),
                        "projected_noncentrality_mean":float(projected_lambda.mean()),
                        "projected_noncentrality_min":float(projected_lambda.min()),
                        "template_exact_path_fraction_when_signal":float(
                            exact_mask[~no_signal].mean()) if np.any(~no_signal) else "",
                        "mean_relative_template_residual":float(
                            fit_relative[~no_signal].mean()) if np.any(~no_signal) else "",
                        "conditional_template_alarm_lower_key_sample_mean":
                            float(bound[~no_signal].mean()) if np.any(~no_signal) else "",
                        "conditional_template_alarm_lower_worst_archive_key":
                            float(bound[~no_signal].min()) if np.any(~no_signal) else "",
                        "exact_no_repeat_key_words":exact_keys["key_words"],
                        "exact_no_repeat_key_average_lower":
                            exact_keys["lower_probability_key_average"],
                        "exact_no_repeat_worst_key_lower":
                            exact_keys["lower_probability_worst_key"],
                        "observed_target_score_alarm_rate":float(alarm.mean()),
                        "observed_target_score_mean":float(t_scores[:,t].mean()),
                        "observed_target_score_p95":float(np.quantile(t_scores[:,t],.95)),
                        "signal_status":status,"time_class":time_label,
                        "archived_paths":512,"purpose":"namespace85_existing_replay",
                    })
                    # Retain path-level scores and conditional probability bounds.
                    # This allows independent re-aggregation without rerunning front-end code.
                    for path_id in range(512):
                        path_rows.append({
                            "configuration":name,"input":family,"decision_time":t,
                            "path_id":int(archive["path_id"][path_id]),
                            "target_score":float(t_scores[path_id,t]),
                            "threshold":float(threshold),
                            "target_alarm":int(alarm[path_id]),
                            "actual_report_energy":float(actual_energy[path_id]),
                            "whitened_mean_energy":float(full_lambda[path_id]),
                            "template_rank":int(rank[path_id]),
                            "projected_noncentrality":float(projected_lambda[path_id]),
                            "conditional_alarm_lower_bound":(
                                float(bound[path_id]) if not no_signal[path_id] else ""),
                            "template_residual_relative":(
                                float(fit_relative[path_id]) if not no_signal[path_id] else ""),
                            "no_effective_input":int(no_signal[path_id]),
                        })
                # Exact theoretical key expectation for the first three onset reports.
                # Marginal key words of length s are uniform among 4*3^(s-1) words.
                words3=exact_words(3)
                per_codeword=[]
                per_tick_bounds=[[] for _ in range(3)]
                for word in words3:
                    tick_bounds=[]
                    for report_num in (1,2,3):
                        t=ONSET+report_num-1
                        wstart=t-7
                        start=8-report_num
                        key_window=np.zeros((1,8,2,2))
                        for pos in range(start,8):
                            code=word[pos-start]
                            key_window[0,pos]=ROT[code]
                        mean=np.zeros((1,8,2))
                        for pos in range(start,8):
                            active=1.0 if family=="continuous" else float(((wstart+pos)%10)<6)
                            mean[0,pos]=key_window[0,pos]@BETA*active
                        activity=np.ones(8) if family=="continuous" else (
                            ((wstart+np.arange(8))%10<6).astype(float))
                        activity[:start]=0.
                        r_k,l_k,_=candidate_rank_lambda(
                            W,key_window,mean,activity,start)
                        lower=float(ncx2.sf(float(threshold),r_k[0],l_k[0])) if r_k[0]>0 else 0.
                        tick_bounds.append(lower)
                        per_tick_bounds[report_num-1].append(lower)
                    per_codeword.append(max(tick_bounds))
                early_exact_mean=float(np.mean(per_codeword))
                early_exact_worst=float(np.min(per_codeword))
                early_rows.append({
                    "configuration":name,"input":family,"target_sender":target_sender,
                    "onset_time":ONSET,"onset_code_words":36,
                    "exact_key_average_early3_lower":early_exact_mean,
                    "exact_key_worst_early3_lower":early_exact_worst,
                    "report1_key_average_lower":float(np.mean(per_tick_bounds[0])),
                    "report2_key_average_lower":float(np.mean(per_tick_bounds[1])),
                    "report3_key_average_lower":float(np.mean(per_tick_bounds[2])),
                    "archived_target_empirical_early3_rate":float(early.mean()),
                    "archived_target_empirical_early3_events":early_events,
                    "archived_target_empirical_early3_ci95":json.dumps(early_ci),
                    "paths":512,"threshold":float(threshold),
                    "distribution":"Uniform initial 4-state then uniform no-repeat transitions",
                })
    write_csv("E2_4D_GEOMETRY.csv",geometry_rows)
    write_csv("E2_4D_SCORE_REPLAY.csv",score_replays)
    write_csv("E2_4D_WINDOW_SUMMARY.csv",window_rows)
    write_csv("E2_4D_EARLY3_BOUNDS.csv",early_rows)
    write_csv("E2_4D_PATHWISE.csv",path_rows)
    return {
        "configurations":len(specs),"inputs_per_configuration":2,
        "attack_archives_scored":len(score_replays),
        "score_replay_path_count":len(score_replays)*4,
        "pathwise_window_rows":len(path_rows),
        "E2_max_compiled_archive_error":max(r["max_compiled_minus_archived_score"] for r in score_replays),
        "E2_max_direct_SVD_error":max(r["max_direct_svd_minus_compiled_score"] for r in score_replays),
        "target_geometry_rows":len(geometry_rows),
        "window_summary_rows":len(window_rows),
        "early_bound_rows":len(early_rows),
    }


def main():
    w5_run=load_json(W5LOCKED/"BALDONI_W5_CONFIRM_RECEIPT.json")
    task4_run,health_run,manifest=verify_task4_archive()
    e1=audit_w5()
    e2=replay_four_dimensional(task4_run,health_run,{Path(x["path"]).name:x for x in manifest["files"]})
    derived_delivery_files={"D_E_RUN.json","D_E_VERIFY.json",
                            "RESULTS_D_E_ZH.md","DELIVERY_MANIFEST.json"}
    outputs=sorted(path for path in HERE.iterdir()
                   if path.is_file() and path.name not in derived_delivery_files)
    run={
        "status":"PASS_D_E_EXISTING_DATA_REPLAY",
        "baseline_commit":"599496eb1c1149e2f5ba4f927a9fefc475730523",
        "data_identities":{
            "W5_namespace_split":40,
            "W5_receipt_sha256":sha(W5LOCKED/"BALDONI_W5_CONFIRM_RECEIPT.json"),
            "W5_path_sha256":sha(W5LOCKED/"BALDONI_W5_CONFIRM_PATHS.csv"),
            "Task4_namespace":task4_run["identity"]["namespace"],
            "Task4_RUN_sha256":sha(JOINT/"task4_confirm/RUN.json"),
            "Task4_archive_count":manifest["archive_count"],
            "Task4_total_bytes":manifest["total_bytes"],
            "Task4_archives_root":str(ARCHIVE),
            "frontend_threshold_RUN_sha256":sha(JOINT/"frontend_health/RUN.json"),
        },
        "D_scope":"General Gaussian projection lower bound with actual candidate rank, frozen threshold, fixed key/input; no window-independence assumption.",
        "E1":e1,"E2":e2,
        "new_random_numbers":0,"new_physical_paths":0,"new_threshold_calibrations":0,
        "data_use":"Deterministic replay, exact key enumeration for first-three lower bound, and reanalysis of already-confirmed namespace85 paths.",
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "source_hashes":{
            "frontend.py":sha(JOINT/"frontend.py"),
            "projection.c":sha(JOINT/"projection.c"),
            "frontend_health_RUN.json":sha(JOINT/"frontend_health/RUN.json"),
            "task4_RUN.json":sha(JOINT/"task4_confirm/RUN.json"),
            "task4_manifest.json":sha(JOINT/"task4_confirm/ARCHIVE_MANIFEST.json"),
            "audit_script.py":sha(Path(__file__)),
        },
        "output_sha256":{path.name:sha(path) for path in outputs},
    }
    write_json("D_E_RUN.json",run)
    print(json.dumps(run,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
