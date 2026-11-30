"""Half-amplitude W5 evaluation for existing development paths and locked runs."""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.stats import beta, ncx2

REPO = Path(__file__).resolve().parents[3]
W5_ROOT = Path(os.environ.get("W5_ROOT", r"D:\paperlast-w5-frozen-b5d2bb9")).resolve()
COMP = W5_ROOT / "paper1_watermark_early_detection_20261125" / "comparators"
STUDY = COMP / "transfer_validation"
sys.path.insert(0, str(STUDY))
import study_transfer as frozen
import experiment as exp
import matched_glrt

HERE = Path(__file__).resolve().parent
ARMS = ("no_repeat", "iid", "no_opposite")
THRESHOLD_ARMS = {"no_repeat": "no_repeat_exact", "iid": "iid_exact",
                  "no_opposite": "no_opposite_exact"}
SCENES = tuple(range(6))
ONSETS = (50, 65)
ANGLES = (0.0, -45.0, 45.0)
HALF_SCALE = 0.5
CHUNK = 32
ATTACK_PATHS_DEV = 256
BOOTSTRAP = 20000
MIN_CONFIRM_BATCHES = 20
MAIN_HCIZ = 0.01
CONFIRM_SPLIT = 41
CALIBRATION_AND_HOLDOUT_PATHS = 4096


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path=Path(path)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",
                         encoding="utf-8",newline="\n")
    temporary.replace(path)


def write_csv(path,rows):
    path=Path(path)
    with path.open("w",encoding="utf-8",newline="") as stream:
        columns=sorted({key for row in rows for key in row})
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair_counts(left,right):
    left=np.asarray(left,dtype=bool)
    right=np.asarray(right,dtype=bool)
    return {
        "left_only":int(np.count_nonzero(left&~right)),
        "right_only":int(np.count_nonzero(~left&right)),
        "both":int(np.count_nonzero(left&right)),
        "neither":int(np.count_nonzero(~left&~right)),
    }


def inputs(split,scene,population,batch,count):
    return frozen.inputs(split,0,scene,population,batch,count)


def confirmation_inputs(scene,population,batch,count,model_index=0):
    root=[20261130,883701,CONFIRM_SPLIT,model_index,scene,population,batch]
    source,model,physical_fn,estimator,operators=exp.old.backend(
        frozen.MODELS[model_index])
    physical=physical_fn(model,count,np.random.SeedSequence([*root,0]))
    uniforms=np.random.default_rng(np.random.SeedSequence([*root,1])).random(
        (count,150,50))
    seeds=[np.random.SeedSequence([*root,2,component]) for component in range(3)]
    draws=exp.old.make_key_draws(count,*seeds)
    all_negative=exp.old.matrices(draws,"negative_fixed")
    negative=all_negative[:,:,model.links[:,1]]
    return source,model,estimator,operators,physical,uniforms,negative


def run_methods(split,scene,population,batch,count,thresholds,include_losses=True,
                confirmation=False,model_index=0):
    if confirmation:
        source,model,estimator,operators,physical,uniforms,negative=confirmation_inputs(
            scene,population,batch,count,model_index)
    else:
        source,model,estimator,operators,physical,uniforms,negative=inputs(
            split,scene,population,batch,count)
    raw=physical.y[:,:,model.links[:,1]]
    onset=ONSETS[scene%2]
    stop=onset+60
    angle=ANGLES[scene//2]
    fixture=source.rotated_raw_attack(model,angle)[0][50:110]
    per_arm={}
    scale_checks={}
    for arm in ARMS:
        codes=frozen.rotation_codes(uniforms,arm)
        keys=exp.ROTATION[codes][:,:,model.links[:,1]]
        delta=np.zeros_like(raw)
        delta[:,onset:stop]=(keys[:,onset:stop]@fixture[None,...,None])[...,0]*HALF_SCALE
        expected_norm=float(np.linalg.norm(fixture))
        observed_norm=np.sqrt(np.sum(delta[:,onset:stop]**2,axis=(1,2,3)))
        if not np.allclose(observed_norm,HALF_SCALE*expected_norm,
                           rtol=1e-12,atol=1e-12):
            raise AssertionError((arm,"per-path half-scale norm"))
        original_edge_energy=np.sum(fixture**2)
        scaled_event_energy=np.sum(delta[:,onset:stop]**2,axis=(1,2,3))
        if not np.allclose(scaled_event_energy,HALF_SCALE**2*original_edge_energy,
                           rtol=1e-12,atol=1e-12):
            raise AssertionError((arm,"per-path half-scale total energy"))
        scale_checks[arm]={
            "max_norm_ratio_error":float(np.max(np.abs(
                observed_norm/expected_norm-HALF_SCALE))),
            "max_squared_energy_ratio_error":float(np.max(np.abs(
                scaled_event_energy/original_edge_energy-HALF_SCALE**2))),
        }
        scores=exp.receiver.matched(raw+delta,keys,operators)
        gate=scores>thresholds[arm]
        early=gate[:,onset:onset+3].any(axis=1)
        record={
            "early_link_mask":early.astype(np.uint8),
            "early_path_rate":early.mean(axis=1),
            "prior_alarm":gate[:,:onset].any(axis=(1,2)).astype(np.uint8),
        }
        if include_losses:
            world=estimator(model,physical,delta,sender_packets=physical.y,
                            gate_override=gate)
            error=np.sum((world.post-physical.x[:,:,None,:])**2,axis=-1)
            record["attack_five_mse"]=error[:,onset:stop,model.receiver_ids].mean(axis=(1,2))
            record["recovery_five_mse"]=error[:,stop:,model.receiver_ids].mean(axis=(1,2))
            late=np.zeros((count,6),dtype=np.uint8)
            for edge in range(6):
                for path in range(count):
                    alarms=np.flatnonzero(gate[path,onset:stop,edge])
                    if not alarms.size:
                        continue
                    first_alarm=onset+int(alarms[0])
                    later=np.arange(first_alarm+1,stop)
                    accepted=later[~gate[path,later,edge]]
                    large=np.linalg.norm(delta[path,accepted,edge],axis=1)>=100
                    late[path,edge]=int(np.any(large))
            record["late_large_accept_mask"]=late
        per_arm[arm]=record
    # Frozen negative-reference arm is used only to reproduce the registered tail label.
    if include_losses:
        key=negative
        delta=np.zeros_like(raw)
        delta[:,onset:stop]=(key[:,onset:stop]@fixture[None,...,None])[...,0]*HALF_SCALE
        scores=exp.receiver.matched(raw+delta,key,operators)
        world=estimator(model,physical,delta,sender_packets=physical.y,
                        gate_override=scores>thresholds["negative_exact"])
        error=np.sum((world.post-physical.x[:,:,None,:])**2,axis=-1)
        per_arm["negative_reference"]={
            "attack_five_mse":error[:,onset:stop,model.receiver_ids].mean(axis=(1,2))}
    return physical,uniforms,per_arm,scale_checks


def load_frozen_thresholds():
    run=json.loads((STUDY/"confirm/RUN.json").read_text(encoding="utf-8"))
    thresholds={arm:float(run["thresholds"]["unstable"][threshold_arm]["threshold"])
                for arm,threshold_arm in THRESHOLD_ARMS.items()}
    thresholds["negative_exact"]=float(
        run["thresholds"]["unstable"]["negative_exact"]["threshold"])
    return run,thresholds


def deterministic_half_geometry(output):
    """Third-report true-onset geometry and half-input probability constants."""
    geometry_file=(REPO/"paper1_joint_watermark_fusion_20261126/watermark_research/"
                   "first3_receiver_theory_20261129/FROZEN_GEOMETRY.npz")
    w5_run=json.loads((STUDY/"confirm/RUN.json").read_text(encoding="utf-8"))
    arm_thresholds={arm:float(w5_run["thresholds"]["unstable"][f"{arm}_exact"]["threshold"])
                    for arm in ARMS}
    rows=[]
    with np.load(geometry_file) as archived:
        for edge,(receiver,sender) in enumerate(archived["unstable_links"]):
            W=archived[f"unstable_e{edge}_W"]
            D=archived[f"unstable_e{edge}_D"]
            for direction_index,angle in enumerate(ANGLES):
                v=archived["unstable_fixture_first3"][direction_index,0,edge]
                words=[]
                for codes in itertools.product(range(4),repeat=3):
                    design=np.zeros((16,2))
                    for lag,code in enumerate(codes):
                        design[2*(5+lag):2*(6+lag)]=(
                            exp.ROTATION[code]@np.linalg.matrix_power(D,lag))
                    X=W@design
                    singular=np.linalg.svd(X,compute_uv=False)
                    rank=int(np.count_nonzero(singular>singular[0]*1e-10))
                    if rank!=2:
                        raise AssertionError(("true onset template rank",edge,angle,codes,rank))
                    sigma=float(singular[-1])
                    nominal_lambda=float(np.linalg.norm(X@v)**2)
                    half_lambda=HALF_SCALE**2*nominal_lambda
                    tails={arm:float(ncx2.sf(threshold,rank,half_lambda))
                           for arm,threshold in arm_thresholds.items()}
                    allowed=codes[0]!=codes[1] and codes[1]!=codes[2]
                    row={
                        "model":"unstable","sender_one_based":int(sender)+1,
                        "receiver_one_based":int(receiver)+1,"edge":edge,
                        "angle_degrees":angle,"triple":json.dumps(codes),
                        "no_repeat_allowed":int(allowed),"onset_state_norm":float(np.linalg.norm(v)),
                        "third_report_template_rank":rank,"sigma_min":sigma,
                        "full_scale_lambda":nominal_lambda,"half_scale_lambda":half_lambda,
                        "threshold_no_repeat":arm_thresholds["no_repeat"],
                        "threshold_iid":arm_thresholds["iid"],
                        "threshold_no_opposite":arm_thresholds["no_opposite"],
                        "window_length":8,
                        "true_onset_offset_at_report3":5,
                    }
                    for arm in ARMS:
                        row[f"single_true_template_power_{arm}"]=tails[arm]
                    row["half_scale_single_true_template_detection_lower"] = tails["no_repeat"]
                    rows.append(row)
                    if allowed:
                        words.append((tails["no_repeat"],sigma,half_lambda,codes))
                worst=min(words,key=lambda x:x[0])
                rows.append({
                    "model":"unstable","sender_one_based":int(sender)+1,
                    "receiver_one_based":int(receiver)+1,"edge":edge,
                    "angle_degrees":angle,"triple":"no_repeat_summary",
                    "no_repeat_allowed":1,"onset_state_norm":float(np.linalg.norm(v)),
                    "third_report_template_rank":2,
                    "sigma_min":min(x[1] for x in words),
                    "full_scale_lambda":max(x[2]/.25 for x in words),
                    "half_scale_lambda":worst[2],
                    "half_scale_single_true_template_detection_lower":worst[0],
                    "worst_triple":json.dumps(worst[3]),
                    "threshold_no_repeat":arm_thresholds["no_repeat"],
                    "threshold_iid":arm_thresholds["iid"],
                    "threshold_no_opposite":arm_thresholds["no_opposite"],
                    "window_length":8,
                    "true_onset_offset_at_report3":5,
                })
    write_csv(output/"HALF_AMPLITUDE_GEOMETRY.csv",rows)
    triples=[r for r in rows if r["triple"]!="no_repeat_summary"]
    arm_power={}
    arm_valid_counts={}
    for arm in ARMS:
        vals=[]
        for r in triples:
            codes=tuple(json.loads(r["triple"]))
            if arm=="no_repeat":
                allowed=codes[0]!=codes[1] and codes[1]!=codes[2]
            elif arm=="iid":
                allowed=True
            else:
                allowed=(codes[1]!=(codes[0]+2)%4 and
                         codes[2]!=(codes[1]+2)%4)
            if allowed:
                vals.append(float(r[f"single_true_template_power_{arm}"]))
        arm_power[arm]=float(np.mean(vals))
        arm_valid_counts[arm]=len(vals)
    legal=[r for r in rows if r["triple"]=="no_repeat_summary"]
    worst_sender=min(legal,key=lambda r:float(
        r["half_scale_single_true_template_detection_lower"]))
    return {
        "status":"PASS_frozen_W5_half_geometry",
        "source_geometry_sha256":sha(geometry_file),
        "threshold_RUN_sha256":sha(STUDY/"confirm/RUN.json"),
        "rows_all_64_triples":sum(r["triple"]!="no_repeat_summary" for r in rows),
        "legal_transition_triples_per_sender_direction":36,
        "rows_no_repeat_summaries":len(legal),
        "sender_code_geometry_rows_per_direction":6*64,
        "half_scale_lambda_ratio":HALF_SCALE**2,
        "window":"zero-based onset t0, third report t0+2, eight-report window [t0-5,t0+2], true onset offset 5",
        "minimum_half_amplitude_template_bound":float(worst_sender["half_scale_single_true_template_detection_lower"]),
        "equal_sender_direction_schedule_weight_true_template_power":arm_power,
        "schedule_weighted_triple_counts_across_senders_and_directions":arm_valid_counts,
        "method_thresholds":arm_thresholds,
        "worst_sender_angle":worst_sender["sender_one_based"],"worst_angle_degrees":worst_sender["angle_degrees"],
        "worst_triple":worst_sender["worst_triple"],
        "strict_alarm_comparison":"score > frozen split22 threshold",
    }


def verify_scan_candidate_dominance(raw,keys,scores,model,onset):
    """Rebuild all steady eight-report candidate scores at the first three reports."""
    max_reconstruction_error=0.0
    minimum_scan_minus_true_candidate=float("inf")
    comparisons=0
    for report_index in range(3):
        tick=onset+report_index
        window_start=tick-7
        true_offset=7-report_index
        for edge,sender in enumerate(model.links[:,1]):
            geometry=matched_glrt.build_sender_geometry(
                model,int(sender),zero_first_report=False,report_count=8)
            record=raw[:,window_start:tick+1,edge,:].reshape(raw.shape[0],16)
            whitened_record=np.einsum(
                "ri,bi->br",geometry.whitening_map,record)
            matrices=keys[:,window_start:tick+1,edge,:,:]
            designs=matched_glrt.sender_template_maps(
                model,int(sender),matrices,geometry.attack_state_maps)
            whitened_design=np.einsum(
                "ri,bsic->bsrc",geometry.whitening_map,designs)
            candidates=matched_glrt.template_subspace_score_batch(
                whitened_record,whitened_design)
            scanner=scores[:,tick,edge]
            reconstructed=np.max(candidates,axis=1)
            max_reconstruction_error=max(
                max_reconstruction_error,
                float(np.max(np.abs(scanner-reconstructed))))
            minimum_scan_minus_true_candidate=min(
                minimum_scan_minus_true_candidate,
                float(np.min(scanner-candidates[:,true_offset])))
            if np.any(scanner+2e-8<reconstructed) or np.any(
                    scanner+2e-8<candidates[:,true_offset]):
                raise AssertionError(("full scan below candidate",tick,edge))
            comparisons+=raw.shape[0]
    return {
        "comparisons":comparisons,
        "maximum_abs_full_scan_vs_rebuilt_candidate_max":max_reconstruction_error,
        "minimum_full_scan_minus_true_onset_candidate":minimum_scan_minus_true_candidate,
    }


def run_development_precheck(output):
    """Deterministic half-amplitude replay of old split-21 development paths."""
    w5_run,thresholds=load_frozen_thresholds()
    geometry_check=deterministic_half_geometry(output)
    split=21
    cell_rows=[]
    path_rows=[]
    outcome_path_rows=[]
    batch_differences={scene:[] for scene in SCENES}
    path_means=[]
    regression_errors=[]
    scale_errors=[]
    legacy_score_errors=[]
    candidate_dominance=[]
    dev_run=json.loads((STUDY/"dev/RUN.json").read_text(encoding="utf-8"))
    for scene in SCENES:
        cell=[]
        for batch in range(ATTACK_PATHS_DEV//CHUNK):
            physical,uniforms,records,scale_checks=run_methods(
                split,scene,2,batch,CHUNK,thresholds,include_losses=True)
            for arm,check in scale_checks.items():
                scale_errors.append({"scene":scene,"batch":batch,"arm":arm,**check})
            source,model,_,operators,_,_,_=inputs(split,scene,2,batch,CHUNK)
            raw=physical.y[:,:,model.links[:,1]]
            fixture=source.rotated_raw_attack(model,ANGLES[scene//2])[0][50:110]
            codes=frozen.rotation_codes(uniforms,"no_repeat")
            keys=exp.ROTATION[codes][:,:,model.links[:,1]]
            half_codes_by_arm={arm:frozen.rotation_codes(uniforms,arm) for arm in ARMS}
            full_delta=np.zeros_like(raw)
            full_delta[:,ONSETS[scene%2]:ONSETS[scene%2]+60]=(
                keys[:,ONSETS[scene%2]:ONSETS[scene%2]+60]@fixture[None,...,None])[...,0]
            full_scores=exp.receiver.matched(raw+full_delta,keys,operators)
            for arm in ARMS:
                arm_keys=exp.ROTATION[half_codes_by_arm[arm]][:,:,model.links[:,1]]
                arm_delta=np.zeros_like(raw)
                arm_delta[:,ONSETS[scene%2]:ONSETS[scene%2]+60]=(
                    arm_keys[:,ONSETS[scene%2]:ONSETS[scene%2]+60]@
                    fixture[None,...,None])[...,0]*HALF_SCALE
                arm_scores=exp.receiver.matched(raw+arm_delta,arm_keys,operators)
                candidate_dominance.append({
                    "scene":scene,"batch":batch,"arm":arm,
                    **verify_scan_candidate_dominance(
                        raw+arm_delta,arm_keys,arm_scores,model,ONSETS[scene%2]),
                })
            dev_threshold=float(dev_run["thresholds"]["unstable"]["no_repeat_exact"]["threshold"])
            full_gate=(full_scores[:,ONSETS[scene%2]:ONSETS[scene%2]+3]>dev_threshold).any(axis=1)
            with np.load(STUDY/f"dev/unstable_p2_s{scene}.npz") as archived:
                expected=archived["early"][:,8,3].astype(bool)[batch*CHUNK:(batch+1)*CHUNK]
                np.testing.assert_array_equal(full_gate,expected)
            legacy_score_errors.append({
                "scene":scene,"batch":batch,"path_mask_mismatches":int(np.count_nonzero(full_gate!=expected)),
                "physical_identity":"exact split21 CRN replay",
                "W5_dev_source_file":"unstable_p2_s%d.npz"%scene,
            })
            with np.load(STUDY/f"dev/unstable_p2_s{scene}.npz") as old:
                start=batch*CHUNK
                stop=start+CHUNK
                physical_error=float(np.max(np.abs(
                    physical.y[:,1,0]-old["physical_probe"][start:stop])))
                key_error=float(np.max(np.abs(
                    uniforms[:,1,0]-old["key_probe"][start:stop])))
                path_error=int(np.max(np.abs(
                    np.arange(start,stop)-old["path_id"][start:stop])))
            if physical_error>0 or key_error>0 or path_error>0:
                raise AssertionError((scene,batch,physical_error,key_error,path_error))
            regression_errors.append({
                "scene":scene,"batch":batch,"physical_probe_max_error":physical_error,
                "key_probe_max_error":key_error,"path_id_max_error":path_error,
            })
            difference=records["no_repeat"]["early_path_rate"]-records["iid"]["early_path_rate"]
            batch_mean=float(difference.mean())
            batch_differences[scene].append(batch_mean)
            cell.extend(difference.tolist())
            for local in range(CHUNK):
                a_mask=records["no_repeat"]["early_link_mask"][local].astype(bool)
                b_mask=records["iid"]["early_link_mask"][local].astype(bool)
                discordant_edges=int(np.count_nonzero(a_mask!=b_mask))
                path_rows.append({
                    "scene":scene,"dynamics":"unstable","angle":ANGLES[scene//2],
                    "onset":ONSETS[scene%2],"batch":batch,"path_id":batch*CHUNK+local,
                    "A_early_link_rate":float(records["no_repeat"]["early_path_rate"][local]),
                    "B_early_link_rate":float(records["iid"]["early_path_rate"][local]),
                    "C_early_link_rate":float(records["no_opposite"]["early_path_rate"][local]),
                    "A_edge_mask":json.dumps(records["no_repeat"]["early_link_mask"][local].tolist()),
                    "B_edge_mask":json.dumps(records["iid"]["early_link_mask"][local].tolist()),
                    "C_edge_mask":json.dumps(records["no_opposite"]["early_link_mask"][local].tolist()),
                    "discordant_edge_count_A_B":discordant_edges,
                    "any_edge_discordance_A_B":int(discordant_edges>0),
                    "signed_path_difference_A_minus_B":float(difference[local]),
                })
                negative=records["negative_reference"]["attack_five_mse"][local]
                for arm in ARMS:
                    outcome_path_rows.append({
                        "scene":scene,"arm":arm,"path_id":batch*CHUNK+local,
                        "attack_five_mse":float(records[arm]["attack_five_mse"][local]),
                        "recovery_five_mse":float(records[arm]["recovery_five_mse"][local]),
                        "late":int(records[arm]["late_large_accept_mask"][local].any()),
                        "mse_gt1":int(float(records[arm]["attack_five_mse"][local])>1),
                        "registered_tail":int(
                            float(records[arm]["attack_five_mse"][local])>1 and
                            float(records[arm]["attack_five_mse"][local])>=10*float(negative)),
                    })
        path_means.append(float(np.mean(cell)))
        values=np.asarray(batch_differences[scene],dtype=float)
        cell_rows.append({
            "scene":scene,"angle":ANGLES[scene//2],"onset":ONSETS[scene%2],
            "paths":ATTACK_PATHS_DEV,"independent_batches":len(values),
            "A_minus_B_path_mean":float(np.mean(cell)),
            "A_minus_B_batch_variance":float(np.var(values,ddof=1)),
            "A_success_B_failure":int(sum(
                sum((np.asarray(json.loads(r["A_edge_mask"]))==1) &
                    (np.asarray(json.loads(r["B_edge_mask"]))==0))
                for r in path_rows if r["scene"]==scene)),
            "A_failure_B_success":int(sum(
                sum((np.asarray(json.loads(r["A_edge_mask"]))==0) &
                    (np.asarray(json.loads(r["B_edge_mask"]))==1))
                for r in path_rows if r["scene"]==scene)),
            "any_edge_discordant_paths":int(sum(
                r["any_edge_discordance_A_B"] for r in path_rows if r["scene"]==scene)),
        })
    variances=np.asarray([row["A_minus_B_batch_variance"] for row in cell_rows])
    k_sample=max(MIN_CONFIRM_BATCHES,int(math.ceil(
        (1.96/MAIN_HCIZ)**2*float(variances.sum())/36)))
    discordance_upper=[]
    for row in cell_rows:
        k=row["any_edge_discordant_paths"]
        n=ATTACK_PATHS_DEV
        upper=1. if k==n else float(beta.ppf(.95,k+1,n-k))
        discordance_upper.append(upper)
    # The path endpoint lies in [-1,1] and is exactly zero if no monitored edge
    # disagrees, so Var(path difference) <= P(any edge discordance).
    conservative_variances=np.asarray(discordance_upper)/CHUNK
    k_discordance=max(MIN_CONFIRM_BATCHES,int(math.ceil(
        (1.96/MAIN_HCIZ)**2*float(conservative_variances.sum())/36)))
    required=max(k_sample,k_discordance)
    planning_se_sample=math.sqrt(float(variances.sum())/(36*required))
    planning_se_conservative=math.sqrt(float(conservative_variances.sum())/(36*required))
    outcome_summary=[]
    for arm in ARMS:
        values=[row for row in outcome_path_rows if row["arm"]==arm]
        attack=np.asarray([r["attack_five_mse"] for r in values])
        recovery=np.asarray([r["recovery_five_mse"] for r in values])
        outcome_summary.append({
            "arm":arm,"paths":len(values),"attack_mse_mean":float(attack.mean()),
            "attack_mse_median":float(np.median(attack)),
            "attack_mse_p99":float(np.quantile(attack,.99)),
            "attack_mse_max":float(attack.max()),
            "recovery_mse_mean":float(recovery.mean()),
            "late_large_accept_events":sum(r["late"] for r in values),
            "mse_gt1_events":sum(r["mse_gt1"] for r in values),
            "registered_tail_events":sum(r["registered_tail"] for r in values),
        })
    write_csv(output/"DEV_SCENE_PLANNING.csv",cell_rows)
    write_csv(output/"DEV_PATHS.csv",path_rows)
    write_csv(output/"DEV_OUTCOME_PATHS.csv",outcome_path_rows)
    write_csv(output/"DEV_OUTCOME_SUMMARY.csv",outcome_summary)
    point=float(np.mean(path_means))
    return {
        "status":"PASS_half_amplitude_development_precheck",
        "source_split":split,"source_path_identity":"Existing W5 transfer development split21, regenerated deterministically from its frozen seeds.",
        "input_scale":HALF_SCALE,"attack_input_norm_ratio":HALF_SCALE,
        "attack_input_squared_energy_ratio":HALF_SCALE**2,
        "scenes":6,"paths_per_scene":ATTACK_PATHS_DEV,
        "batches_per_scene":ATTACK_PATHS_DEV//CHUNK,
        "A_minus_B_equal_scene_point_difference":point,
        "planning_formula":"K=max(20,ceil((1.96/0.01)^2 * sum_scene Var(batch_mean_scene) / 36))",
        "main_interval_target_halfwidth":MAIN_HCIZ,
        "sample_variance_batches_required":k_sample,
        "discordance_sensitivity":{
            "method":"One-sided 95% Clopper-Pearson upper probability of any per-path edge discordance; Var(Y)<=P(discordant) for Y in [-1,1] equal to zero when no edge discordance; batch mean variance <= bound/32.",
            "per_scene_upper_probability":discordance_upper,
            "per_scene_batch_mean_variance_upper":conservative_variances.tolist(),
            "batches_required":k_discordance,
        },
        "batch_mean_variances":{str(row["scene"]):row["A_minus_B_batch_variance"] for row in cell_rows},
        "sum_scene_batch_variances":float(variances.sum()),
        "confirm_batches_per_scene":required,
        "confirm_paths_per_scene":required*CHUNK,
        "planned_standard_error_from_sample_variance":planning_se_sample,
        "planned_standard_error_from_discordance_sensitivity":planning_se_conservative,
        "paired_discordances":cell_rows,
        "outcomes":outcome_summary,
        "thresholds":thresholds,
        "deterministic_half_amplitude_geometry":geometry_check,
        "threshold_SOURCE_identity":{
            "W5_confirm_RUN_sha256":sha(STUDY/"confirm/RUN.json"),
            "development_source_sha256":sha(Path(__file__)),
        },
        "old_split21_probe_regression":{
            "status":"PASS exact physical and common-key probe equality against archived split21",
            "maximum_physical_probe_error":max(r["physical_probe_max_error"] for r in regression_errors),
            "maximum_key_probe_error":max(r["key_probe_max_error"] for r in regression_errors),
            "maximum_path_id_error":max(r["path_id_max_error"] for r in regression_errors),
            "checks":len(regression_errors),
            "rows":regression_errors,
            "original_dev_RUN_sha256":sha(STUDY/"dev/RUN.json"),
        },
        "full_scale_legacy_detector_regression":{
            "status":"PASS","archive_scene_batch_checks":len(legacy_score_errors),
            "early_edge_mask_mismatches":sum(r["path_mask_mismatches"] for r in legacy_score_errors),
            "thresholds_from_existing_split21_RUN":dev_run["thresholds"]["unstable"]["no_repeat_exact"],
            "rows":legacy_score_errors,
        },
        "full_scanner_candidate_dominance":{
            "status":"PASS_full_scanner_equals_max_of_all_eight_candidates_at_first_three_reports",
            "checks":len(candidate_dominance),
            "comparisons":sum(row["comparisons"] for row in candidate_dominance),
            "maximum_abs_reconstruction_error":max(
                row["maximum_abs_full_scan_vs_rebuilt_candidate_max"]
                for row in candidate_dominance),
            "minimum_full_scan_minus_true_onset_candidate":min(
                row["minimum_full_scan_minus_true_onset_candidate"]
                for row in candidate_dominance),
            "rows":candidate_dominance,
        },
        "half_scale_energy_regression":{
            "status":"PASS","scene_batch_arm_checks":len(scale_errors),
            "maximum_per_path_norm_ratio_error":max(r["max_norm_ratio_error"] for r in scale_errors),
            "maximum_total_squared_energy_ratio_error":max(r["max_squared_energy_ratio_error"] for r in scale_errors),
            "rows":scale_errors,
        },
        "new_independent_paths":0,
        "new_thresholds":0,
    }


def run_confirmation_attack_batch(scene,batch,count,thresholds):
    """New namespace41 CRN batch, one path array shared by A/B/C/N."""
    source,model,estimator,operators,physical,uniforms,negative=confirmation_inputs(
        scene,2,batch,count,0)
    raw=physical.y[:,:,model.links[:,1]]
    onset=ONSETS[scene%2]
    stop=onset+60
    angle=ANGLES[scene//2]
    fixture=source.rotated_raw_attack(model,angle)[0][50:110]
    records={}
    for arm in ARMS:
        codes=frozen.rotation_codes(uniforms,arm)
        keys=exp.ROTATION[codes][:,:,model.links[:,1]]
        delta=np.zeros_like(raw)
        full_input=(keys[:,onset:stop]@fixture[None,...,None])[...,0]
        delta[:,onset:stop]=full_input*HALF_SCALE
        original_norm=np.sqrt(np.sum(full_input**2,axis=(1,2,3)))
        half_norm=np.sqrt(np.sum(delta[:,onset:stop]**2,axis=(1,2,3)))
        if not np.allclose(half_norm,original_norm*HALF_SCALE,rtol=1e-12,atol=1e-12):
            raise AssertionError((scene,batch,arm,"input scaling"))
        score=exp.receiver.matched(raw+delta,keys,operators)
        gate=score>float(thresholds[arm])
        early=gate[:,onset:onset+3].any(axis=1)
        early_by_report=np.stack([
            gate[:,onset:onset+report].any(axis=1) for report in (1,2,3)],axis=1)
        world=estimator(model,physical,delta,sender_packets=physical.y,gate_override=gate)
        error=np.sum((world.post-physical.x[:,:,None,:])**2,axis=-1)
        attacked=error[:,onset:stop,model.receiver_ids].mean(axis=(1,2))
        recovery=error[:,stop:,model.receiver_ids].mean(axis=(1,2))
        prior=gate[:,:onset].any(axis=(1,2))
        late=np.zeros((count,6),dtype=np.uint8)
        for edge in range(6):
            for path in range(count):
                alarm=np.flatnonzero(gate[path,onset:stop,edge])
                if not alarm.size:
                    continue
                first_alarm=onset+int(alarm[0])
                later=np.arange(first_alarm+1,stop)
                accepted=later[~gate[path,later,edge]]
                late[path,edge]=int(np.any(
                    np.linalg.norm(delta[path,accepted,edge],axis=1)>=100))
        records[arm]={
            "early_link_mask":early.astype(np.uint8),
            "early_by_report_mask":early_by_report.astype(np.uint8),
            "early_path_rate":early.mean(axis=1),
            "prior_alarm":prior.astype(np.uint8),
            "attack_five_mse":attacked,
            "recovery_five_mse":recovery,
            "late_large_accept_mask":late,
            "alarm_mask":gate.astype(np.uint8),
            "path_id":batch*CHUNK+np.arange(count),
            "half_scale_norm_ratio":half_norm/original_norm,
            "half_scale_energy_ratio":np.sum(delta[:,onset:stop]**2,axis=(1,2,3))/
                                     np.sum(full_input**2,axis=(1,2,3)),
        }
    ref_score=exp.receiver.matched(raw,negative,operators)
    ref_world=estimator(model,physical,np.zeros_like(raw),sender_packets=physical.y,
                        gate_override=ref_score>float(thresholds["negative_exact"]))
    ref_error=np.sum((ref_world.post-physical.x[:,:,None,:])**2,axis=-1)
    records["negative_attack_five_mse"]=ref_error[
        :,onset:stop,model.receiver_ids].mean(axis=(1,2))
    reference=records["negative_attack_five_mse"]
    for arm in ARMS:
        attack=records[arm]["attack_five_mse"]
        records[arm]["mse_gt1"]=attack>1
        records[arm]["registered_tail"]=(attack>1)&(attack>=10*reference)
    return records


def run_confirmation_health_batch(model_name,batch,count,thresholds):
    model_index=frozen.MODELS.index(model_name)
    source,model,estimator,operators,physical,uniforms,negative=confirmation_inputs(
        0,1,batch,count,model_index)
    raw=physical.y[:,:,model.links[:,1]]
    results={"path_id":batch*CHUNK+np.arange(count)}
    for arm in ARMS:
        codes=frozen.rotation_codes(uniforms,arm)
        keys=exp.ROTATION[codes][:,:,model.links[:,1]]
        scores=exp.receiver.matched(raw,keys,operators)
        gate=scores>float(thresholds[model_name][arm])
        results[arm]=gate[:,5:].any(axis=(1,2)).astype(np.uint8)
    return results


if __name__=="__main__":
    result=run_development_precheck(HERE)
    atomic_json(HERE/"DEVELOPMENT_PRECHECK.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
