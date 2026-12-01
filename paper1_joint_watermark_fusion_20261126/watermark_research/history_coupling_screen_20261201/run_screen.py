"""Development and screening runner for history-coupled orthogonal watermarking."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
W5 = Path(os.environ.get("W5_ROOT", r"D:\paperlast-w5-frozen-b5d2bb9")).resolve()
W5_BASE = W5 / "paper1_watermark_early_detection_20261125"
COMPARATORS = W5_BASE / "comparators"
TRANSFER = COMPARATORS / "transfer_validation"
SEED_ROOT = (20261201, 917601)
PERIODS = (4, 8)
PHASE_COEFFICIENTS = (0.0, 0.05, 0.15, 0.30)
DEVELOPMENT_PATHS_PER_SCENE = 64
EVALUATION_PATHS_PER_SCENE = 160
SCALE_PATHS = 512
HEALTH_CALIBRATION_PATHS = 4096
HEALTH_HOLDOUT_PATHS = 4096
ONE_SHOT_PATHS_PER_SCENE = 64
BATCH = 32
BOOTSTRAP_REPLICATES = 20000
ARMS = ("frozen_glrt", "energy_timestamp", "energy_synchronized", "energy_recursive")
ENERGY_ARMS = ARMS[1:]
SCENES = tuple(range(6))
ONSETS = (50, 65)
ANGLES = (0.0, -45.0, 45.0)
ROTATION = np.array([
    [[1.0, 0.0], [0.0, 1.0]],
    [[0.0, -1.0], [1.0, 0.0]],
    [[-1.0, 0.0], [0.0, -1.0]],
    [[0.0, 1.0], [-1.0, 0.0]],
])

sys.path.insert(0, str(COMPARATORS))
sys.path.insert(0, str(TRANSFER))
import experiment as frozen_experiment
import study_transfer as frozen_study


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result file: {path}")
    fields = sorted({field for row in rows for field in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def atomic_csv(path:Path,rows:list[dict])->None:
    temporary=path.with_name(path.name+".tmp")
    write_csv(temporary,rows)
    temporary.replace(path)


def atomic_npz(path:Path,**arrays)->None:
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_csv_rows(path:Path)->list[dict]:
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def evaluation_batch_paths(output:Path,stage:str,scene:int,batch:int):
    directory=output/"evaluation_batches"/stage
    stem=f"scene_{scene:02d}_batch_{batch:03d}"
    return directory,directory/f"{stem}.csv",directory/f"{stem}.npz",directory/f"{stem}.json"


def read_completed_batch(output:Path,stage:str,scene:int,batch:int,lock_hash:str):
    directory,csv_path,npz_path,receipt_path=evaluation_batch_paths(
        output,stage,scene,batch
    )
    present=[p.exists() for p in (csv_path,npz_path,receipt_path)]
    if not any(present):
        return None
    if not all(present):
        raise RuntimeError(
            f"Incomplete {stage} batch artifacts must be retained and audited: "
            f"scene={scene}, batch={batch}, present={present}"
        )
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("status")!="PASS_complete_batch" or receipt.get("lock_sha256")!=lock_hash:
        raise RuntimeError(f"Batch receipt identity mismatch: {receipt_path}")
    if receipt["csv_sha256"]!=sha(csv_path) or receipt["npz_sha256"]!=sha(npz_path):
        raise RuntimeError(f"Batch artifact hash mismatch: scene={scene}, batch={batch}")
    with np.load(npz_path) as archive:
        arrays={key:archive[key].copy() for key in archive.files}
    return read_csv_rows(csv_path),arrays,receipt


def write_complete_batch(output:Path,stage:str,scene:int,batch:int,lock_hash:str,
                         rows:list[dict],arrays:dict,stream_purpose:int,
                         replay_identity:dict|None=None)->dict:
    directory,csv_path,npz_path,receipt_path=evaluation_batch_paths(
        output,stage,scene,batch
    )
    directory.mkdir(parents=True,exist_ok=True)
    if any(path.exists() for path in (csv_path,npz_path,receipt_path)):
        raise FileExistsError(
            f"Refusing to overwrite a partial or existing batch: {stage}/{scene}/{batch}"
        )
    atomic_csv(csv_path,rows)
    atomic_npz(npz_path,**arrays)
    receipt={
        "status":"PASS_complete_batch","stage":stage,"scene":scene,"batch":batch,
        "rows":len(rows),"lock_sha256":lock_hash,"purpose_id":stream_purpose,
        "seed_root":make_seeds(stream_purpose,scene,batch),
        "csv_sha256":sha(csv_path),"npz_sha256":sha(npz_path),
        "replay_identity":replay_identity,
    }
    atomic_json(receipt_path,receipt)
    return receipt


def source_hashes() -> dict[str, str]:
    files = [
        Path(__file__), HERE / "PROTOCOL_DRAFT_ZH.md",
        TRANSFER / "study_transfer.py", COMPARATORS / "experiment.py",
        W5_BASE / "run_stage1.py", W5_BASE / "online_scores.py",
        W5_BASE / "matched_glrt.py", W5_BASE / "projection.c",
        W5_BASE / "watermark_keys.py",
        W5 / "paper1_common_g50_gain_acceptance_20261121/physical_configuration.json",
        W5 / "paper1_common_g50_gain_acceptance_20261121/gain_table.json",
        W5 / "paper1_50node_tv_gate_theory_20261121/source_model.py",
        W5 / "paper1_sscd_commonrandom_20261122/run_crn_development.py",
        W5 / "paper1_50node_tv_gate_theory_20261121/replay.py",
        W5 / "paper1_common_g50_gain_acceptance_20261121/run_common_g_50.py",
        TRANSFER / "confirm/RUN.json", TRANSFER / "confirm/health_fwer.csv",
        REPO / "paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/NAMESPACE_AUDIT.json",
    ]
    return {str(path): sha(path) for path in files}


def load_model():
    source, model, physical_generator, estimator, operators = (
        frozen_experiment.old.backend("unstable")
    )
    return source, model, physical_generator, estimator, operators


def scenario(scene: int) -> dict:
    onset = ONSETS[scene % 2]
    return {"scene":scene, "angle_degrees":ANGLES[scene // 2],
            "onset":onset, "stop":onset + 60}


def config_id(coefficient: float, period: int) -> str:
    return f"c{coefficient:.2f}_p{period}"


def candidate_configs() -> list[dict]:
    configs = [{"c":0.0, "period":4}]
    configs.extend({"c":c, "period":p}
                   for c in PHASE_COEFFICIENTS[1:] for p in PERIODS)
    return configs


def load_geometry(model, operators):
    adjacency = np.asarray(model.cfg["graph"]["adjacency"], dtype=np.uint8)
    graph_receivers, graph_senders = np.nonzero(adjacency)
    pairs = list(zip(graph_receivers.tolist(), graph_senders.tolist()))
    edge_index = {pair:index for index,pair in enumerate(pairs)}
    monitored_pairs = [tuple(map(int,pair)) for pair in model.links]
    monitored_graph_edges = np.array([edge_index[pair] for pair in monitored_pairs],dtype=int)
    return {
        "graph_receivers":graph_receivers.astype(int),
        "graph_senders":graph_senders.astype(int),
        "edge_index":edge_index,
        "monitored_pairs":monitored_pairs,
        "monitored_graph_edges":monitored_graph_edges,
        "monitored_senders":model.links[:,1].astype(int),
        "bits":np.left_shift(1,np.arange(len(model.links),dtype=np.int64)),
        "incoming_graph_edges":[np.flatnonzero(graph_receivers==i).astype(int)
                                for i in range(model.H.shape[0])],
        "operators":operators,
        "frozen_threshold":float(json.loads(
            (TRANSFER/"confirm/RUN.json").read_text(encoding="utf-8")
        )["thresholds"]["unstable"]["no_repeat_exact"]["threshold"]),
        "negative_threshold":float(json.loads(
            (TRANSFER/"confirm/RUN.json").read_text(encoding="utf-8")
        )["thresholds"]["unstable"]["negative_exact"]["threshold"]),
    }


def make_seeds(purpose: int, scene: int, batch: int) -> list[int]:
    return [*SEED_ROOT,purpose,scene,batch]


def generate_batch(source,model,physical_generator,scene,batch,count,purpose):
    root=make_seeds(purpose,scene,batch)
    physical=physical_generator(model,count,np.random.SeedSequence([*root,0]))
    uniforms=np.random.default_rng(np.random.SeedSequence([*root,1])).random(
        (count,150,model.H.shape[0])
    )
    phases=np.random.default_rng(np.random.SeedSequence([*root,2])).integers(
        0,8,size=count
    ).astype(np.int8)
    negative_seeds=[np.random.SeedSequence([*root,3,k]) for k in range(3)]
    negative_draws=frozen_experiment.old.make_key_draws(count,*negative_seeds)
    negative_keys=frozen_experiment.old.matrices(negative_draws,"negative_fixed")
    return physical,uniforms,phases,negative_keys


def rotation_matrix(theta: np.ndarray) -> np.ndarray:
    matrix=np.empty((*theta.shape,2,2),dtype=float)
    cosine,sine=np.cos(theta),np.sin(theta)
    matrix[...,0,0]=cosine; matrix[...,0,1]=-sine
    matrix[...,1,0]=sine; matrix[...,1,1]=cosine
    return matrix


def make_attack(source,model,scene,count,one_shot):
    spec=scenario(scene)
    wave=source.rotated_raw_attack(model,spec["angle_degrees"])[0]
    attack=np.zeros((count,150,len(model.links),2),dtype=float)
    if one_shot:
        attack[:,spec["onset"]]=.5*wave[50]
    else:
        attack[:,spec["onset"]:spec["stop"]]=.5*wave[50:110]
    return attack,wave


def build_packets(physical,uniforms,phases,attack,coefficient,period,scales,
                  geometry,mode):
    count,ticks,nodes,_=physical.y.shape
    edge_senders=geometry["graph_senders"]
    monitored_edges=geometry["monitored_graph_edges"]
    monitored_senders=geometry["monitored_senders"]
    codes=frozen_study.rotation_codes(uniforms,"no_repeat")
    decoded_graph=np.empty((count,ticks,len(edge_senders),2),dtype=float)
    true_theta=np.zeros((count,ticks,nodes),dtype=float)
    estimated_theta=np.zeros((count,ticks,len(edge_senders)),dtype=float)
    phase_ids=np.zeros((count,ticks),dtype=np.uint8)
    last_decoded=np.zeros((count,len(edge_senders),2),dtype=float)
    kappa=np.asarray(scales,dtype=float)*0.0 if coefficient==0 else coefficient/np.asarray(scales)
    for tick in range(ticks):
        anchor=(tick==0)|((tick%period)==phases%period)
        phase_ids[:,tick]=anchor
        if tick and coefficient and mode in ("synchronized","recursive"):
            raw_angle=kappa[None,:]*physical.y[:,tick-1,:,0]
            true_theta[:,tick]=np.where(anchor[:,None],0.0,raw_angle)
        sender_matrix=rotation_matrix(true_theta[:,tick]) @ frozen_experiment.ROTATION[codes[:,tick]]
        encoded=np.einsum("bnji,bnj->bni",sender_matrix,physical.y[:,tick])
        packets=encoded[:,edge_senders].copy()
        packets[:,monitored_edges]+=attack[:,tick]
        if mode in ("timestamp","synchronized"):
            theta_hat=true_theta[:,tick,edge_senders]
        elif mode=="recursive":
            theta_hat=kappa[edge_senders][None,:]*last_decoded[:,:,0]
            theta_hat=np.where(anchor[:,None],0.0,theta_hat)
        else:
            raise ValueError(f"Unknown decoder: {mode}")
        estimated_theta[:,tick]=theta_hat
        if mode=="timestamp":
            decoder=frozen_experiment.ROTATION[codes[:,tick,edge_senders]]
        else:
            decoder=rotation_matrix(theta_hat) @ frozen_experiment.ROTATION[
                codes[:,tick,edge_senders]
            ]
        last_decoded=np.einsum("beij,bej->bei",decoder,packets)
        decoded_graph[:,tick]=last_decoded
    return {
        "decoded_graph":decoded_graph,
        "decoded_monitored":decoded_graph[:,:,monitored_edges],
        "true_theta":true_theta,
        "estimated_theta":estimated_theta[:,:,monitored_edges],
        "anchor":phase_ids,
    }


def graph_raw_reports(physical,geometry):
    return physical.y[:,:,geometry["graph_senders"]]


def decoded_group_graphs(physical,uniforms,phases,attack,config,scales,geometry):
    raw=graph_raw_reports(physical,geometry)
    codes=frozen_study.rotation_codes(uniforms,"no_repeat")
    base_keys=frozen_experiment.ROTATION[codes][:,:,geometry["monitored_senders"]]
    delta=np.einsum("bteij,btej->btei",base_keys,attack)
    timestamp=raw.copy()
    timestamp[:,:,geometry["monitored_graph_edges"]]+=delta
    sync=build_packets(physical,uniforms,phases,attack,config["c"],config["period"],
                       scales,geometry,"synchronized")
    recursive=build_packets(physical,uniforms,phases,attack,config["c"],config["period"],
                            scales,geometry,"recursive")
    return {
        "frozen_glrt":timestamp,
        "energy_timestamp":timestamp,
        "energy_synchronized":sync["decoded_graph"],
        "energy_recursive":recursive["decoded_graph"],
    },base_keys,{"energy_synchronized":sync,"energy_recursive":recursive}


def whitened_energy(values,geometry):
    count,ticks,edges,_=values.shape
    score=np.zeros((count,ticks,edges),dtype=float)
    for (width,startup),(blocks,_) in geometry["operators"].items():
        start=max(5,width-1 if startup else 8)
        end=min(ticks,width if startup else ticks)
        for tick in range(start,end):
            window=values[:,tick-width+1:tick+1].transpose(0,2,1,3)
            white=np.einsum("bewm,ewrm->ber",window,blocks,optimize=True)
            score[:,tick]=np.sum(white*white,axis=-1)
    return score


def score_maxima(scores:np.ndarray)->np.ndarray:
    return np.max(scores[:,5:150],axis=(1,2))


def path_fwer_threshold(maxima,target=.05):
    values=np.asarray(maxima,dtype=float)
    rank=math.ceil((len(values)+1)*(1-target))
    if rank>len(values):
        return float("inf"),rank
    return float(np.partition(values,rank-1)[rank-1]),rank


def estimator_common_g(model,physical,decoded_graph,gates,geometry):
    count,ticks,nodes,_=physical.y.shape
    post=np.zeros((count,ticks,nodes,2),dtype=float)
    mask=np.sum(gates.astype(np.int64)*geometry["bits"],axis=-1)
    incoming=geometry["incoming_graph_edges"]
    senders=geometry["graph_senders"]
    edge_index=geometry["edge_index"]
    monitor_map={pair:e for e,pair in enumerate(geometry["monitored_pairs"])}
    incoming_monitor=[]
    for receiver,edge_ids in enumerate(incoming):
        incoming_monitor.append(np.array(
            [monitor_map.get((receiver,int(senders[e])),-1) for e in edge_ids],dtype=int
        ))
    for tick in range(1,ticks):
        pred=post[:,tick-1]@model.A.T
        local=physical.y[:,tick]-np.einsum("nij,bnj->bni",model.H,pred)
        innovation=np.zeros((count,nodes,2),dtype=float)
        for receiver,edge_ids in enumerate(incoming):
            if not len(edge_ids):
                continue
            source_nodes=senders[edge_ids]
            packet=decoded_graph[:,tick,edge_ids]
            predicted_report=np.einsum(
                "nb,eab->nea",pred[:,receiver],model.H[source_nodes]
            )
            keep=np.ones((count,len(edge_ids)),dtype=bool)
            monitored=incoming_monitor[receiver]
            valid=monitored>=0
            if valid.any():
                keep[:,valid]=~gates[:,tick,monitored[valid]]
            innovation[:,receiver]=np.sum((packet-predicted_report)*keep[...,None],axis=1)
        gain_k=model.K_lookup[mask[:,tick]]
        gain_g=model.G_lookup[mask[:,tick]]
        post[:,tick]=(
            pred+np.einsum("bnij,bnj->bni",gain_k,local)
            +np.einsum("bnij,bnj->bni",gain_g,innovation)
        )
    return post,mask


def path_mse(post,physical,model,start,stop):
    error=np.sum((post-physical.x[:,:,None,:])**2,axis=-1)
    return error[:,start:stop,model.receiver_ids].mean(axis=(1,2))


def frozen_glrt_score(physical,graph,keys,geometry):
    raw=physical.y[:,:,geometry["monitored_senders"]]
    reports=graph[:,:,geometry["monitored_graph_edges"]]
    return frozen_experiment.receiver.matched(
        reports,keys,geometry["operators"]
    )


def all_scores(physical,graphs,keys,geometry):
    scores={}
    raw=physical.y[:,:,geometry["monitored_senders"]]
    for arm,graph in graphs.items():
        monitor=graph[:,:,geometry["monitored_graph_edges"]]
        if arm=="frozen_glrt":
            scores[arm]=frozen_glrt_score(physical,graph,keys,geometry)
        else:
            scores[arm]=whitened_energy(monitor,geometry)
    return scores


def path_fwer_threshold(maxima,target=.05):
    values=np.asarray(maxima,dtype=float)
    rank=math.ceil((len(values)+1)*(1-target))
    return float(np.partition(values,rank-1)[rank-1]),rank


def scenario_early(gate,onset):
    return np.stack(
        [gate[:,onset:onset+n].any(axis=1) for n in (1,2,3)],axis=1
    ).astype(np.uint8)


def estimator_run_for_arm(model,physical,graph,score,threshold,geometry):
    gate=score>threshold
    post,masks=estimator_common_g(model,physical,graph,gate,geometry)
    return gate,post,masks


def first_alarm_late(gate,attack,onset,stop):
    count,_,edges,_=attack.shape
    late=np.zeros(count,dtype=np.uint8)
    for edge in range(edges):
        for path in range(count):
            alarms=np.flatnonzero(gate[path,onset:stop,edge])
            if not alarms.size:
                continue
            first=onset+int(alarms[0])
            later=np.arange(first+1,stop)
            accepted=later[~gate[path,later,edge]]
            if accepted.size and np.any(np.linalg.norm(attack[path,accepted,edge],axis=1)>=100):
                late[path]=1
    return late


def negative_reference_mse(physical,negative_keys,attack,source,model,geometry,scene):
    spec=scenario(scene)
    waveform=source.rotated_raw_attack(model,spec["angle_degrees"])[0]
    negative_link_keys=negative_keys[:,:,geometry["monitored_senders"]]
    negative_attack=np.zeros_like(attack)
    negative_attack[:,spec["onset"]:spec["stop"]]=(
        negative_link_keys[:,spec["onset"]:spec["stop"]]@waveform[50:110][None,...,None]
    )[...,0]*.5
    raw=physical.y[:,:,geometry["monitored_senders"]]
    delta=np.einsum("bteij,btej->btei",negative_link_keys,negative_attack)
    score=frozen_experiment.receiver.matched(raw+delta,
        negative_link_keys,geometry["operators"])
    gate=score>geometry["negative_threshold"]
    graph=graph_raw_reports(physical,geometry).copy()
    graph[:,:,geometry["monitored_graph_edges"]]+=delta
    post,_=estimator_common_g(model,physical,graph,gate,geometry)
    return path_mse(post,physical,model,spec["onset"],spec["stop"])


def all_arm_results(source,model,physical,uniforms,phases,scene,config,scales,
                    geometry,thresholds,attack,negative_keys,save_ticks=False,
                    single_event=False,estimation_arms=ARMS,
                    compute_reference=True):
    spec=scenario(scene)
    graphs,keys,decoder_meta=decoded_group_graphs(
        physical,uniforms,phases,attack,config,scales,geometry
    )
    scores=all_scores(physical,graphs,keys,geometry)
    output={}
    tick_output={}
    raw=physical.y[:,:,geometry["monitored_senders"]]
    for arm in ARMS:
        threshold=geometry["frozen_threshold"] if arm=="frozen_glrt" else thresholds[arm]
        gate=scores[arm]>threshold
        post=None
        masks=None
        if arm in estimation_arms:
            post,masks=estimator_common_g(model,physical,graphs[arm],gate,geometry)
        output[arm]={
            "scores":scores[arm],"gate":gate,"post":post,"masks":masks,
            "early":scenario_early(gate,spec["onset"]),
            "prior_alarm":gate[:,:spec["onset"]].any(axis=(1,2)).astype(np.uint8),
            "late_large_accept":first_alarm_late(
                gate,attack,spec["onset"],spec["stop"]
            ),
        }
        if post is not None:
            output[arm]["attack_mse"]=path_mse(
                post,physical,model,
                spec["onset"]+1 if single_event else spec["onset"],
                min(150,spec["onset"]+17) if single_event else spec["stop"]
            )
            output[arm]["recovery_mse"]=path_mse(
                post,physical,model,spec["stop"],150
            )
        if save_ticks:
            decoder_error=graphs[arm][:,:,geometry["monitored_graph_edges"]]-raw
            we2=whitened_energy(decoder_error,geometry)
            if arm in ("energy_synchronized","energy_recursive"):
                phase_error=decoder_meta[arm]["estimated_theta"]-decoder_meta[arm][
                    "true_theta"
                ][:,:,geometry["monitored_senders"]]
                anchor=decoder_meta[arm]["anchor"].astype(bool)
            else:
                phase_error=np.zeros_like(scores[arm])
                anchor=np.zeros((len(physical.x),150),dtype=bool)
                for tick in range(150):
                    anchor[:,tick]=(tick==0)|((tick%config["period"])==(phases%config["period"]))
            since_anchor=np.zeros(anchor.shape,dtype=np.int16)
            for tick in range(1,anchor.shape[1]):
                since_anchor[:,tick]=np.where(
                    anchor[:,tick],0,since_anchor[:,tick-1]+1
                )
            tick_output[arm]={
                "score":scores[arm].astype(np.float32),
                "phase_error":phase_error.astype(np.float32),
                "decoded_error_norm":np.linalg.norm(decoder_error,axis=-1).astype(np.float32),
                "whitened_error_energy":we2.astype(np.float32),
                "alarm":gate.astype(np.uint8),
                "raw_measurement_norm":np.broadcast_to(
                    np.linalg.norm(raw,axis=-1),scores[arm].shape
                ).astype(np.float32),
                "anchor_age":np.broadcast_to(
                    since_anchor[:,:,None],scores[arm].shape
                ).astype(np.int16),
            }
    negative=None
    if estimation_arms and compute_reference:
        negative=negative_reference_mse(
            physical,negative_keys,attack,source,model,geometry,scene
        )
        for arm in estimation_arms:
            mse=output[arm]["attack_mse"]
            output[arm]["mse_gt1"]=(mse>1).astype(np.uint8)
            output[arm]["registered_tail"]=((mse>1)&(mse>=10*negative)).astype(np.uint8)
    return output,tick_output,graphs,decoder_meta,negative


def verify_common_g_regression(source,model,physical_generator,geometry):
    physical,uniforms,phases,negative=generate_batch(
        source,model,physical_generator,0,0,2,purpose=89
    )
    attack,_=make_attack(source,model,0,2,False)
    config={"c":0.0,"period":4}
    scales=np.ones(model.H.shape[0])
    graphs,keys,_=decoded_group_graphs(
        physical,uniforms,phases,attack,config,scales,geometry
    )
    raw=physical.y[:,:,geometry["monitored_senders"]]
    delta=graphs["frozen_glrt"][:,:,geometry["monitored_graph_edges"]]-raw
    score=frozen_experiment.receiver.matched(raw+delta,keys,geometry["operators"])
    gate=score>geometry["frozen_threshold"]
    old_estimator=frozen_experiment.old.backend("unstable")[3](
        model,physical,delta,sender_packets=physical.y,gate_override=gate
    )
    custom,_=estimator_common_g(model,physical,graphs["frozen_glrt"],gate,geometry)
    error=float(np.max(np.abs(old_estimator.post-custom)))
    return {"max_state_abs_difference":error,"tolerance":1e-8,"pass":error<1e-8}


def run_smoke(output:Path):
    source,model,physical_generator,_,geometry=load_model()
    geometry=load_geometry(model,geometry)
    scale_path=output/"HEALTH_SCALES.json"
    if not scale_path.is_file():
        raise FileNotFoundError("Run health-scales before the scale-normalized smoke test.")
    scales=np.asarray(json.loads(scale_path.read_text(encoding="utf-8"))["s_j"])
    regression=verify_common_g_regression(source,model,physical_generator,geometry)
    if not regression["pass"]:
        raise AssertionError(("Frozen common-G regression failed",regression))
    checks=[]
    for scene in SCENES:
        physical,uniforms,phases,_=generate_batch(
            source,model,physical_generator,scene,0,2,purpose=90
        )
        raw=graph_raw_reports(physical,geometry)
        for config in ({"c":0.0,"period":4},{"c":0.05,"period":4}):
            clean_graphs=[]
            clean_attack=np.zeros((2,150,len(model.links),2))
            for mode in ("timestamp","synchronized","recursive"):
                result=build_packets(
                    physical,uniforms,phases,clean_attack,config["c"],
                    config["period"],scales,geometry,mode
                )
                clean_graphs.append(result["decoded_graph"])
            timestamp,sync,recursive=clean_graphs
            score_timestamp=whitened_energy(
                timestamp[:,:,geometry["monitored_graph_edges"]],geometry)
            for label,graph in (("synchronous",sync),("recursive",recursive)):
                score=whitened_energy(
                    graph[:,:,geometry["monitored_graph_edges"]],geometry)
                checks.append({
                    "scene":scene,"config":config,"test":"healthy_roundtrip",
                    "decoder":label,
                    "max_relative_report_error":float(np.max(
                        np.linalg.norm(graph-raw,axis=-1)/
                        np.maximum(1.0,np.linalg.norm(raw,axis=-1))
                    )),
                    "max_energy_score_difference":float(np.max(np.abs(score-score_timestamp))),
                })
        continuous_attack,_=make_attack(source,model,scene,2,False)
        zero_groups,zero_keys,_=decoded_group_graphs(
            physical,uniforms,phases,continuous_attack,
            {"c":0.0,"period":4},scales,geometry
        )
        zero_scores=all_scores(physical,zero_groups,zero_keys,geometry)
        zero_gate={
            arm:zero_scores[arm]>(geometry["frozen_threshold"] if arm=="frozen_glrt"
                                  else 1.0)
            for arm in ARMS
        }
        for arm in ("energy_synchronized","energy_recursive"):
            checks.append({
                "scene":scene,"test":"zero_coupling_equals_timestamp_energy",
                "arm":arm,
                "max_decoded_difference":float(np.max(np.abs(
                    zero_groups[arm]-zero_groups["energy_timestamp"]
                ))),
                "max_energy_score_difference":float(np.max(np.abs(
                    zero_scores[arm]-zero_scores["energy_timestamp"]
                ))),
                "gate_disagreements":int(np.count_nonzero(
                    zero_gate[arm]!=zero_gate["energy_timestamp"]
                )),
            })
        # One-shot error identity is checked on each target edge at the event tick.
        attack,_=make_attack(source,model,scene,2,True)
        config={"c":.05,"period":4}
        continuous_attack,_=make_attack(source,model,scene,2,False)
        sync_continuous=build_packets(
            physical,uniforms,phases,continuous_attack,config["c"],
            config["period"],scales,geometry,"synchronized"
        )
        rec_continuous=build_packets(
            physical,uniforms,phases,continuous_attack,config["c"],
            config["period"],scales,geometry,"recursive"
        )
        rec=build_packets(physical,uniforms,phases,attack,config["c"],config["period"],
                          scales,geometry,"recursive")
        onset=scenario(scene)["onset"]
        theta=rec["true_theta"][:,:,geometry["monitored_senders"]]
        theta_hat=rec["estimated_theta"]
        base_rotation=frozen_experiment.ROTATION[
            frozen_study.rotation_codes(uniforms,"no_repeat")[
                :,onset,geometry["monitored_senders"]
            ]
        ]
        raw_event=physical.y[:,onset,geometry["monitored_senders"]]
        actual=(rec["decoded_monitored"]-raw_event[:,None])[:,onset]
        phase_rotation=rotation_matrix(theta_hat[:,onset]-theta[:,onset])
        predicted=(np.einsum("beij,bej->bei",phase_rotation,raw_event)-raw_event
            +np.einsum("beij,bej->bei",
                rotation_matrix(theta_hat[:,onset])@base_rotation,attack[:,onset]))
        checks.append({
            "scene":scene,"test":"single_packet_error_identity",
            "max_abs_error":float(np.max(np.abs(actual-predicted))),
        })
        checks.append({
            "scene":scene,"test":"first_report_sync_recursive_agreement",
            "first_attack_tick":onset,
            "max_abs_packet_difference":float(np.max(np.abs(
                sync_continuous["decoded_monitored"][:,onset]
                -rec_continuous["decoded_monitored"][:,onset]
            ))),
            "max_abs_phase_difference":float(np.max(np.abs(
                sync_continuous["true_theta"][:,onset,geometry["monitored_senders"]]
                -rec_continuous["estimated_theta"][:,onset]
            ))),
        })
        checks.append({
            "scene":scene,"test":"sync_recursive_reportwise_difference",
            "max_abs_packet_difference_by_report":[
                float(np.max(np.abs(
                    sync_continuous["decoded_monitored"][:,onset+offset]
                    -rec_continuous["decoded_monitored"][:,onset+offset]
                ))) for offset in (0,1,2)
            ],
        })
        # At a common anchor after the one-shot injection, decode error resets;
        # the whole estimator state and receiver measurement window are retained.
        anchor_tick=onset+1
        anchor_attack=attack.copy()
        anchor_attack[:,anchor_tick:]=0.0
        fixed_phase=np.full_like(phases,anchor_tick%4)
        clean_anchor=build_packets(
            physical,uniforms,fixed_phase,anchor_attack,.05,4,scales,geometry,"recursive"
        )
        checks.append({
            "scene":scene,"test":"clean_anchor_roundtrip","anchor_tick":anchor_tick,
            "max_abs_error":float(np.max(np.abs(
                clean_anchor["decoded_graph"][:,anchor_tick]-
                graph_raw_reports(physical,geometry)[:,anchor_tick]
            ))),
        })
    report={
        "status":"PASS_smoke",
        "common_g_regression":regression,
        "paths_per_scene":2,
        "seed_root":list(SEED_ROOT),
        "checks":checks,
        "clean_anchor_tolerance":2e-10,
        "error_identity_tolerance":2e-10,
        "source_hashes":source_hashes(),
    }
    atomic_json(output/"SMOKE.json",report)
    return report


def run_health_scales(output:Path):
    source,model,physical_generator,_,_=load_model()
    rows=[]
    for batch,start in enumerate(range(0,SCALE_PATHS,BATCH)):
        count=min(BATCH,SCALE_PATHS-start)
        physical,_,_,_=generate_batch(
            source,model,physical_generator,0,batch,count,purpose=10
        )
        for local in range(count):
            for sender in range(model.H.shape[0]):
                rows.append({
                    "path_id":start+local,"sender_zero_based":sender,
                    "times_start":50,"times_stop_exclusive":110,
                    "projected_measurement_square_mean":float(np.mean(
                        physical.y[local,50:110,sender,0]**2
                    )),
                })
    write_csv(output/"HEALTH_SCALE_PATHS.csv",rows)
    scales=np.array([
        math.sqrt(np.mean([
            r["projected_measurement_square_mean"]
            for r in rows if r["sender_zero_based"]==sender
        ]))
        for sender in range(model.H.shape[0])
    ])
    data={
        "status":"PASS_health_scale_estimation","paths":SCALE_PATHS,
        "purpose_id":10,"v":[1.0,0.0],"time_range":[50,110],
        "s_j":scales.tolist(),"kappa_formula":"kappa_j = c/s_j",
        "source_hashes":source_hashes(),
    }
    atomic_json(output/"HEALTH_SCALES.json",data)
    return data


def energy_threshold_profiles(output,configs):
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    scales=np.asarray(json.loads(
        (output/"HEALTH_SCALES.json").read_text(encoding="utf-8")
    )["s_j"])
    health_count=int(os.environ.get("HISTORY_HEALTH_DEV_PATHS","512"))
    profiles=[]
    for config in configs:
        score_parts={arm:[] for arm in ENERGY_ARMS}
        report_err={arm:0.0 for arm in ENERGY_ARMS}
        rel_err={arm:0.0 for arm in ENERGY_ARMS}
        score_diff={arm:0.0 for arm in ENERGY_ARMS}
        for batch,start in enumerate(range(0,health_count,BATCH)):
            n=min(BATCH,health_count-start)
            physical,uniforms,phases,_=generate_batch(
                source,model,physical_generator,0,batch,n,purpose=11
            )
            base_graph=graph_raw_reports(physical,geometry)
            raw_monitor=physical.y[:,:,geometry["monitored_senders"]]
            base_score=whitened_energy(raw_monitor,geometry)
            for arm,mode in (("energy_synchronized","synchronized"),
                             ("energy_recursive","recursive")):
                bundle=build_packets(physical,uniforms,phases,
                    np.zeros((n,150,len(model.links),2)),config["c"],
                    config["period"],scales,geometry,mode)
                dec=bundle["decoded_graph"]
                edge_dec=bundle["decoded_monitored"]
                score=whitened_energy(edge_dec,geometry)
                score_parts[arm].append(score)
                err=dec-base_graph
                report_err[arm]=max(report_err[arm],
                    float(np.max(np.linalg.norm(err,axis=-1))))
                rel_err[arm]=max(rel_err[arm],float(np.max(
                    np.linalg.norm(err,axis=-1)/
                    np.maximum(1.0,np.linalg.norm(base_graph,axis=-1))
                )))
                score_diff[arm]=max(score_diff[arm],
                    float(np.max(np.abs(score-base_score))))
            score_parts["energy_timestamp"].append(base_score)
        all_scores={arm:np.concatenate(parts,axis=0) for arm,parts in score_parts.items()}
        maxima={arm:score_maxima(value) for arm,value in all_scores.items()}
        thresholds={}
        for arm in ENERGY_ARMS:
            threshold,rank=path_fwer_threshold(maxima[arm])
            thresholds[arm]={"threshold":threshold,"rank":rank,"paths":len(maxima[arm])}
        common=thresholds["energy_timestamp"]["threshold"]
        relative_score_diff={
            arm:score_diff[arm]/max(1.0,common) for arm in ENERGY_ARMS
        }
        mismatches={
            arm:int(np.count_nonzero(
                (all_scores[arm][:,5:150]>common)
                !=(all_scores["energy_timestamp"][:,5:150]>common)
            )) for arm in ("energy_synchronized","energy_recursive")
        }
        profiles.append({
            "config":config,"paths":health_count,"thresholds":thresholds,
            "max_report_error_norm":report_err,
            "max_relative_report_error":rel_err,
            "max_abs_score_difference":score_diff,
            "max_relative_score_difference_to_threshold":relative_score_diff,
            "gate_disagreements_at_shared_threshold":mismatches,
            "_maxima":maxima,
        })
    write_csv(output/"HEALTH_DEV_PATH_MAXIMA.csv",[
        {"config_id":config_id(p["config"]["c"],p["config"]["period"]),
         "arm":arm,"path_id":path_id,"path_max_score":float(value)}
        for p in profiles for arm,values in p["_maxima"].items()
        for path_id,value in enumerate(values)
    ])
    public=[{k:v for k,v in p.items() if k!="_maxima"} for p in profiles]
    atomic_json(output/"HEALTH_DEV.json",{
        "status":"PASS_health_dev_profiles","purpose_id":11,"profiles":public,
        "proposed_equivalence_tolerances":{
            "max_relative_report_error":1e-10,
            "max_relative_whitened_energy_score_difference":1e-6,
            "shared_threshold_gate_disagreements":0,
        },
    })
    return profiles


def run_health_development(output:Path):
    if not (output/"HEALTH_SCALES.json").is_file():
        raise FileNotFoundError("Run health-scales before health-dev.")
    profiles=energy_threshold_profiles(output,candidate_configs())
    public=[{key:value for key,value in profile.items() if key!="_maxima"}
            for profile in profiles]
    result={
        "status":"PASS_health_dev_profiles",
        "purpose_id":11,
        "paths_per_config":int(profiles[0]["paths"]),
        "candidate_configs":len(profiles),
        "profiles":public,
        "source_hashes":source_hashes(),
        "predeclared_tolerances":{
            "max_relative_report_error":1e-10,
            "max_relative_whitened_energy_score_difference":1e-6,
            "shared_threshold_gate_disagreements":0,
        },
    }
    atomic_json(output/"HEALTH_DEV.json",result)
    return result


def candidate_configs():
    return ([{"c":0.0,"period":4}]+
        [{"c":c,"period":period}
         for c in PHASE_COEFFICIENTS[1:] for period in PERIODS])


def run_development(output:Path):
    scale_file=output/"HEALTH_SCALES.json"
    health_file=output/"HEALTH_DEV.json"
    if not scale_file.is_file() or not health_file.is_file():
        raise FileNotFoundError("Run health-scales and health-dev before development.")
    scales=np.asarray(json.loads(scale_file.read_text(encoding="utf-8"))["s_j"])
    health=json.loads(health_file.read_text(encoding="utf-8"))
    profiles={config_id(p["config"]["c"],p["config"]["period"]):p
              for p in health["profiles"]}
    configs={config_id(c["c"],c["period"]):c for c in candidate_configs()}
    excluded={}
    eligible_configs={}
    for cid,profile in profiles.items():
        health_ok=all(
            profile["max_relative_report_error"][arm]<=1e-10
            and profile["max_relative_score_difference_to_threshold"][arm]<=1e-6
            for arm in ("energy_synchronized","energy_recursive")
        )
        if health_ok:
            eligible_configs[cid]=configs[cid]
        else:
            excluded[cid]={
                "reason":"healthy roundtrip/score/gate equivalence screen failed",
                "max_relative_report_error":profile["max_relative_report_error"],
                "max_abs_score_difference":profile["max_abs_score_difference"],
                "max_relative_score_difference_to_threshold":
                    profile["max_relative_score_difference_to_threshold"],
                "gate_disagreements_at_shared_threshold":profile[
                    "gate_disagreements_at_shared_threshold"
                ],
            }
    thresholds={cid:{arm:float(p["thresholds"][arm]["threshold"])
                     for arm in ENERGY_ARMS} for cid,p in profiles.items()}
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    path_rows=[]
    for scene in SCENES:
        spec=scenario(scene)
        for batch,start in enumerate(range(0,DEVELOPMENT_PATHS_PER_SCENE,BATCH)):
            count=min(BATCH,DEVELOPMENT_PATHS_PER_SCENE-start)
            physical,uniforms,phases,negative=generate_batch(
                source,model,physical_generator,scene,batch,count,purpose=20
            )
            attack,_=make_attack(source,model,scene,count,False)
            one_shot,_=make_attack(source,model,scene,count,True)
            for cid,config in eligible_configs.items():
                results,_,graphs,meta,negative_reference=all_arm_results(
                    source,model,physical,uniforms,phases,scene,config,scales,
                    geometry,thresholds[cid],attack,negative,save_ticks=False,
                    estimation_arms=("frozen_glrt","energy_recursive")
                )
                shot_results,_,_,_,_=all_arm_results(
                    source,model,physical,uniforms,phases,scene,config,scales,
                    geometry,thresholds[cid],one_shot,negative,save_ticks=False,
                    single_event=True,
                    estimation_arms=("frozen_glrt","energy_synchronized","energy_recursive"),
                    compute_reference=False,
                )
                for local in range(count):
                    row={
                        "scene":scene,"direction_degrees":spec["angle_degrees"],
                        "onset":spec["onset"],"batch":batch,
                        "path_id":start+local,"config":cid,
                        "anchor_phase":int(phases[local]%config["period"]),
                        "distance_to_next_anchor":int(
                            (config["period"]-
                            ((spec["onset"]-int(phases[local]))%config["period"]))
                            %config["period"]
                        ),
                    }
                    for arm in ARMS:
                        rec=results[arm]
                        for report in range(1,4):
                            row[f"{arm}_report{report}_edge_mask"]=json.dumps(
                                rec["early"][local,report-1].astype(int).tolist()
                            )
                        row[f"{arm}_prior_alarm"]=int(rec["prior_alarm"][local])
                        row[f"{arm}_late_large_accept"]=int(rec["late_large_accept"][local])
                    for arm in ("frozen_glrt","energy_synchronized","energy_recursive"):
                        shot=shot_results[arm]
                        row[f"{arm}_one_shot_16tick_mse"]=float(
                            shot["attack_mse"][local]
                        )
                        row[f"{arm}_one_shot_clean_rejects_next_16"]=int(
                            shot["gate"][local,spec["onset"]+1:
                                min(150,spec["onset"]+17)].sum()
                        )
                    for arm in ("energy_synchronized","energy_recursive"):
                        decoder=meta[arm]
                        phase_delta=decoder["estimated_theta"]-decoder["true_theta"][
                            :,:,geometry["monitored_senders"]
                        ]
                        decoded_error=graphs[arm][:,:,geometry["monitored_graph_edges"]]-physical.y[
                            :,:,geometry["monitored_senders"]
                        ]
                        energy_error=whitened_energy(decoded_error,geometry)
                        row[f"{arm}_max_phase_error"]=float(np.max(np.abs(phase_delta[local])))
                        row[f"{arm}_max_decoder_error_norm"]=float(np.max(
                            np.linalg.norm(decoded_error[local],axis=-1)
                        ))
                        row[f"{arm}_max_whitened_error_energy"]=float(
                            np.max(energy_error[local,5:150])
                        )
                    path_rows.append(row)
    write_csv(output/"DEV_PATHS.csv",path_rows)
    selection=select_development(path_rows,health)
    selection["health_excluded_candidates"]=excluded
    selection["source_hashes"]=source_hashes()
    atomic_json(output/"DEV_SELECTION.json",selection)
    return selection


def _mask_mean(row,arm,report):
    return float(np.mean(json.loads(row[f"{arm}_report{report}_edge_mask"])))


def select_development(rows,health):
    by_config={}
    for row in rows:
        by_config.setdefault(row["config"],[]).append(row)
    profiles={config_id(p["config"]["c"],p["config"]["period"]):p
              for p in health["profiles"]}
    summaries=[]
    for cid,group in by_config.items():
        profile=profiles[cid]
        health_ok=all(
            profile["max_relative_report_error"][arm]<=1e-10
            and profile["max_abs_score_difference"][arm]<=1e-8
            and profile["gate_disagreements_at_shared_threshold"][arm]==0
            for arm in ("energy_synchronized","energy_recursive")
        )
        rates={}
        for arm in ARMS:
            rates[arm]=[
                float(np.mean([
                    np.mean([_mask_mean(row,arm,report)
                             for row in group if int(row["scene"])==scene])
                    for scene in SCENES
                ]))
                for report in (1,2,3)
            ]
        base_one=np.mean([float(r["frozen_glrt_one_shot_16tick_mse"]) for r in group])
        rec_one=np.mean([float(r["energy_recursive_one_shot_16tick_mse"]) for r in group])
        recovery_increase=float(rec_one/base_one-1) if base_one>0 else float("inf")
        summaries.append({
            "config":profile["config"],"config_id":cid,
            "health_equivalence_pass":health_ok,
            "health_profile":profile,
            "one_shot_recovery_mse_mean":{
                "frozen_glrt":float(base_one),"energy_recursive":float(rec_one)},
            "recursive_one_shot_mse_increase_vs_frozen":recovery_increase,
            "early_edge_rate_by_report":{
                arm:[float(x) for x in rates[arm]] for arm in ARMS
            },
            "per_cell_early_rate":{
                arm:[float(np.mean([
                    _mask_mean(r,arm,3) for r in group if int(r["scene"])==scene
                ])) for scene in SCENES] for arm in ARMS
            },
        })
        for summary in summaries[-1:]:
            summary["recursive_minus_frozen_pp_report3"]=100*(
                summary["early_edge_rate_by_report"]["energy_recursive"][2]
                -summary["early_edge_rate_by_report"]["frozen_glrt"][2]
            )
            summary["recursive_minus_sync_pp_report3"]=100*(
                summary["early_edge_rate_by_report"]["energy_recursive"][2]
                -summary["early_edge_rate_by_report"]["energy_synchronized"][2]
            )
    eligible=[s for s in summaries if s["health_equivalence_pass"]
              and s["recursive_one_shot_mse_increase_vs_frozen"]<=0.05]
    eligible.sort(key=lambda s:(-s["early_edge_rate_by_report"]["energy_recursive"][2],
                                s["config"]["c"],s["config"]["period"]))
    return {
        "status":"PASS_candidate_selected" if eligible else "NO_CANDIDATE_PASSED_SCREEN",
        "development_paths_per_scene":DEVELOPMENT_PATHS_PER_SCENE,
        "health_equivalence_tolerances":{
            "relative_report_error":1e-10,"max_whitened_score_difference":1e-8,
            "gate_disagreements":0,
        },
        "one_shot_recovery_relative_mse_gate":0.05,
        "selection_rule":"among passing configurations maximize the six-cell equally weighted recursive first-three per-edge rate; ties use lower c then shorter period",
        "selected_config":eligible[0]["config"] if eligible else None,
        "candidates":summaries,
    }


def analyze_development(output:Path):
    with (output/"DEV_PATHS.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    health=json.loads((output/"HEALTH_DEV.json").read_text(encoding="utf-8"))
    selection=select_development(rows,health)
    profiles={config_id(p["config"]["c"],p["config"]["period"]):p
              for p in health["profiles"]}
    included=set(r["config"] for r in rows)
    selection["health_excluded_candidates"]={
        cid:{
            "reason":"healthy roundtrip/score/gate equivalence screen failed",
            "max_relative_report_error":profile["max_relative_report_error"],
            "max_abs_score_difference":profile["max_abs_score_difference"],
            "gate_disagreements_at_shared_threshold":profile[
                "gate_disagreements_at_shared_threshold"
            ],
        }
        for cid,profile in profiles.items() if cid not in included
    }
    selection["source_hashes"]=source_hashes()
    atomic_json(output/"DEV_SELECTION.json",selection)
    return selection


def calibrate_health(output:Path):
    selection=json.loads((output/"DEV_SELECTION.json").read_text(encoding="utf-8"))
    selected=selection.get("selected_config")
    selected_summary=next(
        (item for item in selection.get("candidates",[])
         if item["config"]==selected),None
    )
    if selected_summary is None or not selected_summary["health_equivalence_pass"]:
        raise RuntimeError("Selected development configuration failed health equivalence.")
    if selected_summary["recursive_one_shot_mse_increase_vs_frozen"]>0.05:
        raise RuntimeError("Selected configuration exceeds the one-shot recovery gate.")
    if selection["status"]!="PASS_candidate_selected":
        raise RuntimeError("No candidate passed development health and recovery gates.")
    scales=np.asarray(json.loads(
        (output/"HEALTH_SCALES.json").read_text(encoding="utf-8")
    )["s_j"])
    config=selected
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    score_parts={arm:[] for arm in ENERGY_ARMS}
    max_rel_error={arm:0.0 for arm in ENERGY_ARMS}
    max_score_diff={arm:0.0 for arm in ENERGY_ARMS}
    maxima_rows=[]
    calibration_count=0
    for batch,start in enumerate(range(0,HEALTH_CALIBRATION_PATHS,BATCH)):
        n=min(BATCH,HEALTH_CALIBRATION_PATHS-start)
        physical,uniforms,phases,_=generate_batch(
            source,model,physical_generator,0,batch,n,purpose=30
        )
        raw_graph=graph_raw_reports(physical,geometry)
        raw_monitor=physical.y[:,:,geometry["monitored_senders"]]
        timestamp_score=whitened_energy(raw_monitor,geometry)
        score_parts["energy_timestamp"].append(timestamp_score)
        for arm,mode in (("energy_synchronized","synchronized"),
                         ("energy_recursive","recursive")):
            bundle=build_packets(
                physical,uniforms,phases,np.zeros((n,150,len(model.links),2)),
                config["c"],config["period"],scales,geometry,mode
            )
            decoded_error=bundle["decoded_graph"]-raw_graph
            relative=np.linalg.norm(decoded_error,axis=-1)/np.maximum(
                1.0,np.linalg.norm(raw_graph,axis=-1)
            )
            max_rel_error[arm]=max(max_rel_error[arm],float(np.max(relative)))
            score=whitened_energy(bundle["decoded_monitored"],geometry)
            max_score_diff[arm]=max(max_score_diff[arm],float(np.max(np.abs(score-timestamp_score))))
            score_parts[arm].append(score)
        for arm in ENERGY_ARMS:
            current=score_parts[arm][-1]
            maxima=score_maxima(current)
            for local,value in enumerate(maxima):
                maxima_rows.append({
                    "arm":arm,"path_id":start+local,"path_max_score":float(value)
                })
        calibration_count+=n
    all_scores={arm:np.concatenate(parts,axis=0) for arm,parts in score_parts.items()}
    thresholds={}
    for arm,scores in all_scores.items():
        maxima=score_maxima(scores)
        threshold,rank=path_fwer_threshold(maxima)
        thresholds[arm]={"threshold":threshold,"rank":rank,"paths":len(maxima)}
    common_threshold=thresholds["energy_timestamp"]["threshold"]
    gate_disagreements={
        arm:int(np.count_nonzero(
            (all_scores[arm][:,5:150]>common_threshold)
            !=(all_scores["energy_timestamp"][:,5:150]>common_threshold)
        ))
        for arm in ("energy_synchronized","energy_recursive")
    }
    score_scale=max(1.0,common_threshold)
    relative_score_diff={
        arm:max_score_diff[arm]/score_scale for arm in ENERGY_ARMS
    }
    equivalent=all(
        max_rel_error[arm]<=1e-10 and relative_score_diff[arm]<=1e-6
        for arm in ("energy_synchronized","energy_recursive")
    )
    shared=equivalent and all(value==0 for value in gate_disagreements.values())
    if shared:
        for arm in ENERGY_ARMS:
            thresholds[arm]["threshold"]=common_threshold
            thresholds[arm]["shared_threshold"]=True
    else:
        for arm in ENERGY_ARMS:
            thresholds[arm]["shared_threshold"]=False
    calibration={
        "status":"PASS_health_calibration",
        "paths":calibration_count,
        "threshold_rule":"ceil((n+1)*0.95)-th ordered path maximum; strict score > threshold",
        "thresholds":thresholds,
        "healthy_equivalence":{
            "passed":equivalent,"shared_energy_threshold":shared,
            "max_relative_report_error":max_rel_error,
            "max_energy_score_difference":max_score_diff,
            "max_relative_energy_score_difference":relative_score_diff,
            "gate_disagreements_at_common_energy_threshold":gate_disagreements,
            "tolerances":{"relative_report_error":1e-10,
                          "relative_score_difference":1e-6,
                          "shared_threshold_requires_zero_gate_disagreements":True},
        },
        "purpose_id":30,
        "config":config,
        "seed_root":list(SEED_ROOT),
    }
    atomic_json(output/"HEALTH_CALIBRATION.json",calibration)
    write_csv(output/"HEALTH_CALIBRATION_MAXIMA.csv",maxima_rows)
    return calibration


def clopper_pearson(hits:int,total:int,alpha=.05):
    from scipy.stats import beta
    low=0.0 if hits==0 else float(beta.ppf(alpha/2,hits,total-hits+1))
    high=1.0 if hits==total else float(beta.ppf(1-alpha/2,hits+1,total-hits))
    return [low,high]


def holdout_health(output:Path):
    calibration=json.loads((output/"HEALTH_CALIBRATION.json").read_text(encoding="utf-8"))
    thresholds={arm:float(info["threshold"])
                for arm,info in calibration["thresholds"].items()}
    config=calibration["config"]
    scales=np.asarray(json.loads(
        (output/"HEALTH_SCALES.json").read_text(encoding="utf-8")
    )["s_j"])
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    counts={arm:0 for arm in ARMS}
    path_rows=[]
    for batch,start in enumerate(range(0,HEALTH_HOLDOUT_PATHS,BATCH)):
        n=min(BATCH,HEALTH_HOLDOUT_PATHS-start)
        physical,uniforms,phases,_=generate_batch(
            source,model,physical_generator,0,batch,n,purpose=31
        )
        graphs=graph_raw_reports(physical,geometry)
        keys=frozen_experiment.ROTATION[
            frozen_study.rotation_codes(uniforms,"no_repeat")
        ][:,:,geometry["monitored_senders"]]
        graph_dict={
            "frozen_glrt":graphs,
            "energy_timestamp":graphs,
        }
        sync=build_packets(physical,uniforms,phases,np.zeros((n,150,len(model.links),2)),
            config["c"],config["period"],scales,geometry,"synchronized")
        recursive=build_packets(physical,uniforms,phases,np.zeros((n,150,len(model.links),2)),
            config["c"],config["period"],scales,geometry,"recursive")
        graph_dict["energy_synchronized"]=sync["decoded_graph"]
        graph_dict["energy_recursive"]=recursive["decoded_graph"]
        monitor_raw=physical.y[:,:,geometry["monitored_senders"]]
        for arm in ARMS:
            monitor=graph_dict[arm][:,:,geometry["monitored_graph_edges"]]
            if arm=="frozen_glrt":
                score=frozen_experiment.receiver.matched(
                    monitor,keys,geometry["operators"]
                )
                threshold=geometry["frozen_threshold"]
            else:
                score=whitened_energy(monitor,geometry)
                threshold=thresholds[arm]
            false_alarm=(score[:,5:150]>threshold).any(axis=(1,2))
            counts[arm]+=int(false_alarm.sum())
            for local in range(n):
                path_rows.append({
                    "path_id":start+local,"arm":arm,
                    "false_alarm":int(false_alarm[local]),
                    "path_max_score":float(score[local,5:150].max()),
                })
    result={
        "status":"PASS_independent_healthy_holdout",
        "paths":HEALTH_HOLDOUT_PATHS,
        "purpose_id":31,
        "pathwise_fwer":{
            arm:{
                "hits":count,"paths":HEALTH_HOLDOUT_PATHS,
                "rate":count/HEALTH_HOLDOUT_PATHS,
                "exact_95_ci":clopper_pearson(count,HEALTH_HOLDOUT_PATHS),
            } for arm,count in counts.items()
        },
        "primary_fairness_screen":{
            "arms":["frozen_glrt","energy_recursive"],
            "each_rate_in_4_to_6_percent":all(
                .04<=counts[arm]/HEALTH_HOLDOUT_PATHS<=.06
                for arm in ("frozen_glrt","energy_recursive")
            ),
            "absolute_difference_at_most_1pp":
                abs(counts["frozen_glrt"]-counts["energy_recursive"])
                /HEALTH_HOLDOUT_PATHS<=.01,
        },
    }
    atomic_json(output/"HEALTH_HOLDOUT.json",result)
    write_csv(output/"HEALTH_HOLDOUT_PATHS.csv",path_rows)
    return result


def verify_evaluation_lock(output:Path):
    lock_path=HERE/"EVALUATION_LOCK_V2.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Commit EVALUATION_LOCK.json before evaluation.")
    lock=json.loads(lock_path.read_text(encoding="utf-8"))
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    parent=subprocess.check_output(["git","rev-parse","HEAD^"],cwd=REPO,text=True).strip()
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=REPO,text=True).strip()
    if branch!=lock["branch"] or parent!=lock["code_freeze_commit"]:
        raise RuntimeError("Evaluation branch or frozen source commit differs from the lock.")
    relative=lock_path.relative_to(REPO).as_posix()
    indexed=subprocess.check_output(["git","show",f"HEAD:{relative}"],cwd=REPO)
    if indexed!=lock_path.read_bytes():
        raise RuntimeError("Indexed evaluation lock differs from its working copy.")
    status=subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True)
    permitted=[]
    for line in status.splitlines():
        if "history_coupling_screen_20261201/results/" in line.replace("\\","/"):
            continue
        permitted.append(line)
    if permitted:
        raise RuntimeError(f"Working tree contains uncommitted files: {permitted}")
    if source_hashes()!=lock["source_hashes"]:
        raise RuntimeError("A pinned W5 dependency or experiment source has changed.")
    for relative,digest in lock["artifact_sha256"].items():
        if sha(HERE/relative)!=digest:
            raise RuntimeError(f"A pre-evaluation artifact changed after lock: {relative}")
    if lock["frozen_w5_commit"]!="b5d2bb9db633dc30a607a493ff4964fc30b9f5c3":
        raise RuntimeError("Frozen W5 commit differs from b5d2bb9.")
    failure=json.loads((HERE/"EVALUATION_FAILURE_RECEIPT.json").read_text(encoding="utf-8"))
    if sha(HERE/failure["failed_lock_file"])!=failure["failed_lock_sha256"]:
        raise RuntimeError("The failed evaluation lock receipt changed.")
    if lock["failed_output_replay"]["seed_root"]!=failure["seed_root"]:
        raise RuntimeError("Evaluation replay stream differs from the recorded failed attempt.")
    return lock


def bootstrap_difference(path_rows,arm_left,arm_right,report_index,
                         replicates=BOOTSTRAP_REPLICATES):
    by_scene={
        scene:[row for row in path_rows if int(row["scene"])==scene]
        for scene in SCENES
    }
    observed=[]
    for scene in SCENES:
        values=[
            np.mean(json.loads(row[f"{arm_left}_report{report_index}_edge_mask"]))
            -np.mean(json.loads(row[f"{arm_right}_report{report_index}_edge_mask"]))
            for row in by_scene[scene]
        ]
        observed.append(float(np.mean(values)))
    estimate=float(np.mean(observed))
    seed=np.random.SeedSequence([*SEED_ROOT,90,report_index,
                                 ARMS.index(arm_left),ARMS.index(arm_right)])
    rng=np.random.default_rng(seed)
    draws=np.empty(replicates,dtype=float)
    per_scene=[
        np.array([
            np.mean(json.loads(row[f"{arm_left}_report{report_index}_edge_mask"]))
            -np.mean(json.loads(row[f"{arm_right}_report{report_index}_edge_mask"]))
            for row in by_scene[scene]
        ],dtype=float)
        for scene in SCENES
    ]
    for replicate in range(replicates):
        draws[replicate]=np.mean([
            rng.choice(values,size=len(values),replace=True).mean()
            for values in per_scene
        ])
    return {
        "difference":estimate,
        "ci95":[float(x) for x in np.quantile(draws,[.025,.975])],
        "replicates":replicates,
        "paths_per_scene":[len(by_scene[scene]) for scene in SCENES],
        "unit":"paired physical path; six-edge path-average; six scene means equally weighted",
    }


def bootstrap_scalar_difference(path_rows,left_field,right_field,label,
                                replicates=BOOTSTRAP_REPLICATES):
    by_scene={
        scene:[r for r in path_rows if int(r["scene"])==scene]
        for scene in SCENES
    }
    differences=[
        np.asarray([float(r[left_field])-float(r[right_field])
                    for r in by_scene[scene]],dtype=float)
        for scene in SCENES
    ]
    estimate=float(np.mean([x.mean() for x in differences]))
    seed_words=hashlib.sha256(label.encode("utf-8")).digest()[:8]
    seed_int=int.from_bytes(seed_words,"little")
    rng=np.random.default_rng(np.random.SeedSequence([*SEED_ROOT,91,seed_int&0xffffffff,seed_int>>32]))
    draws=np.empty(replicates,dtype=float)
    for b in range(replicates):
        draws[b]=np.mean([
            rng.choice(values,size=len(values),replace=True).mean()
            for values in differences
        ])
    return {
        "difference":estimate,
        "ci95":[float(v) for v in np.quantile(draws,[.025,.975])],
        "replicates":replicates,
        "paths_per_scene":[len(by_scene[s]) for s in SCENES],
    }


def run_evaluation(output:Path):
    lock=verify_evaluation_lock(output)
    lock_hash=sha(HERE/"EVALUATION_LOCK_V2.json")
    config=lock["selected_config"]
    thresholds={arm:float(info["threshold"])
                for arm,info in lock["thresholds"].items()}
    scales=np.asarray(json.loads(
        (output/"HEALTH_SCALES.json").read_text(encoding="utf-8")
    )["s_j"])
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    path_rows=[]
    tick_batches={arm:{metric:[] for metric in (
        "score","phase_error","decoded_error_norm","whitened_error_energy",
        "alarm","raw_measurement_norm","anchor_age")} for arm in ARMS}
    for scene in SCENES:
        spec=scenario(scene)
        for batch,start in enumerate(range(0,EVALUATION_PATHS_PER_SCENE,BATCH)):
            count=min(BATCH,EVALUATION_PATHS_PER_SCENE-start)
            cached=read_completed_batch(output,"evaluation",scene,batch,lock_hash)
            if cached is not None:
                cached_rows,cached_arrays,_=cached
                path_rows.extend(cached_rows)
                for arm in ARMS:
                    for metric in tick_batches[arm]:
                        key=f"{arm}_{metric}"
                        tick_batches[arm][metric].append(cached_arrays[key])
                continue
            physical,uniforms,phases,negative=generate_batch(
                source,model,physical_generator,scene,batch,count,purpose=40
            )
            attack,_=make_attack(source,model,scene,count,False)
            results,ticks,_,_,negative_reference=all_arm_results(
                source,model,physical,uniforms,phases,scene,config,scales,
                geometry,thresholds,attack,negative,save_ticks=True
            )
            batch_rows=[]
            for local in range(count):
                row={
                    "scene":scene,"direction_degrees":spec["angle_degrees"],
                    "onset":spec["onset"],"batch":batch,"path_id":start+local,
                    "anchor_phase":int(phases[local]%config["period"]),
                    "distance_to_next_anchor":int(
                        (config["period"]-((spec["onset"]-
                         int(phases[local]))%config["period"]))%config["period"]
                    ),
                    "negative_reference_attack_mse":float(negative_reference[local]),
                }
                for arm in ARMS:
                    result=results[arm]
                    for report in range(1,4):
                        row[f"{arm}_report{report}_edge_mask"]=json.dumps(
                            result["early"][local,report-1].astype(int).tolist()
                        )
                    row[f"{arm}_attack_mse"]=float(result["attack_mse"][local])
                    row[f"{arm}_recovery_mse"]=float(result["recovery_mse"][local])
                    row[f"{arm}_late_large_accept"]=int(result["late_large_accept"][local])
                    row[f"{arm}_registered_tail"]=int(result["registered_tail"][local])
                    row[f"{arm}_mse_gt1"]=int(result["mse_gt1"][local])
                    row[f"{arm}_prior_alarm"]=int(result["prior_alarm"][local])
                batch_rows.append(row)
            batch_arrays={
                f"{arm}_{metric}":array
                for arm,metrics in ticks.items()
                for metric,array in metrics.items()
            }
            replay_identity=None
            if scene==0 and batch==0:
                failed_receipt=HERE/"EVALUATION_FAILURE_RECEIPT.json"
                if not failed_receipt.is_file():
                    raise FileNotFoundError(
                        "The consumed first-batch failure receipt must be committed."
                    )
                failure=json.loads(failed_receipt.read_text(encoding="utf-8"))
                replay_identity={
                    "kind":"deterministic_output-repair_replay",
                    "prior_failure_receipt_sha256":sha(failed_receipt),
                    "replays_same_seed_and_path_ids":True,
                }
                if failure["seed_root"]!=make_seeds(40,0,0):
                    raise RuntimeError("Failed batch receipt seed root differs from the replay.")
            receipt=write_complete_batch(
                output,"evaluation",scene,batch,lock_hash,batch_rows,
                batch_arrays,40,replay_identity
            )
            path_rows.extend(batch_rows)
            for arm,metrics in ticks.items():
                for metric,array in metrics.items():
                    tick_batches[arm][metric].append(array)
            print(
                f"evaluation scene={scene} batch={batch+1} paths={count} "
                f"receipt={receipt['csv_sha256'][:12]}",
                flush=True,
            )
    path_rows.sort(key=lambda row:(int(row["scene"]),int(row["path_id"])))
    atomic_csv(output/"EVALUATION_PATHS.csv",path_rows)
    tick_arrays={}
    for arm,metrics in tick_batches.items():
        for metric,batches in metrics.items():
            if batches:
                tick_arrays[f"{arm}_{metric}"]=np.concatenate(batches,axis=0)
    atomic_npz(output/"EVALUATION_TICK_PATHS.npz",**tick_arrays)
    _write_tick_summary(output,tick_arrays,config["period"])
    summary=_analyze_evaluation(path_rows,lock)
    atomic_json(output/"EVALUATION_SUMMARY.json",summary)
    return summary


def _write_tick_summary(output,ticks,period):
    rows=[]
    for arm in ARMS:
        if f"{arm}_score" not in ticks:
            continue
        phase=ticks[f"{arm}_phase_error"]
        error=ticks[f"{arm}_decoded_error_norm"]
        projected=ticks[f"{arm}_whitened_error_energy"]
        score=ticks[f"{arm}_score"]
        anchor_age=ticks[f"{arm}_anchor_age"]
        raw=ticks[f"{arm}_raw_measurement_norm"]
        for relative in range(60):
            tick=50+relative
            for edge in range(error.shape[2]):
                for bucket in range(period):
                    mask=anchor_age[:,tick,edge]==bucket
                    if not mask.any():
                        continue
                    rows.append({
                        "arm":arm,"relative_attack_tick":relative,
                        "monitored_edge":edge,"anchor_age":bucket,
                        "path_observations":int(mask.sum()),
                        "raw_measurement_norm_mean":float(raw[mask,tick,edge].mean()),
                        "phase_error_abs_mean":float(np.abs(phase[mask,tick,edge]).mean()),
                        "phase_error_abs_p95":float(np.quantile(np.abs(phase[mask,tick,edge]),.95)),
                        "decoded_error_norm_mean":float(error[mask,tick,edge].mean()),
                        "decoded_error_norm_p95":float(np.quantile(error[mask,tick,edge],.95)),
                        "whitened_error_energy_mean":float(projected[mask,tick,edge].mean()),
                        "whitened_error_energy_p95":float(np.quantile(projected[mask,tick,edge],.95)),
                        "energy_score_mean":float(score[mask,tick,edge].mean()),
                        "energy_score_p95":float(np.quantile(score[mask,tick,edge],.95)),
                        "alarm_rate":float(ticks[f"{arm}_alarm"][mask,tick,edge].mean()),
                    })
    write_csv(output/"EVALUATION_TICK_SUMMARY.csv",rows)


def _analyze_evaluation(path_rows,lock):
    methods=ARMS
    by_scene={scene:[row for row in path_rows if int(row["scene"])==scene]
              for scene in SCENES}
    absolute={}
    for arm in methods:
        absolute[arm]={}
        for report in range(1,4):
            cells=[]
            for scene in SCENES:
                cells.append(float(np.mean([
                    np.mean(json.loads(row[f"{arm}_report{report}_edge_mask"]))
                    for row in by_scene[scene]
                ])))
            absolute[arm][f"report{report}_equal_scene_rate"]=float(np.mean(cells))
            absolute[arm][f"report{report}_per_scene"]=cells
        attack=np.array([float(r[f"{arm}_attack_mse"]) for r in path_rows])
        recovery=np.array([float(r[f"{arm}_recovery_mse"]) for r in path_rows])
        absolute[arm]["attack_mse"]={
            "mean":float(attack.mean()),"median":float(np.median(attack)),
            "p99":float(np.quantile(attack,.99)),"maximum":float(attack.max()),
        }
        absolute[arm]["recovery_mse"]={
            "mean":float(recovery.mean()),"median":float(np.median(recovery)),
            "p99":float(np.quantile(recovery,.99)),"maximum":float(recovery.max()),
        }
        for event in ("late_large_accept","registered_tail","mse_gt1"):
            absolute[arm][event+"_paths"]=int(sum(int(r[f"{arm}_{event}"]) for r in path_rows))
    comparisons={}
    for left,right in (
        ("energy_recursive","frozen_glrt"),
        ("energy_recursive","energy_synchronized"),
        ("energy_recursive","energy_timestamp"),
    ):
        key=f"{left}_minus_{right}"
        comparisons[key]={
            f"report{report}":bootstrap_difference(path_rows,left,right,report)
            for report in (1,2,3)
        }
    comparisons["energy_recursive_minus_frozen_glrt"][
        "attack_window_mse"
    ]=bootstrap_scalar_difference(
        path_rows,"energy_recursive_attack_mse","frozen_glrt_attack_mse",
        "continuous_attack_mse_rec_minus_glrt"
    )
    comparisons["energy_recursive_minus_frozen_glrt"][
        "recovery_window_mse"
    ]=bootstrap_scalar_difference(
        path_rows,"energy_recursive_recovery_mse","frozen_glrt_recovery_mse",
        "continuous_recovery_mse_rec_minus_glrt"
    )
    one_shot_path=output=Path(__file__).resolve().parent/"results"/"ONE_SHOT_EVALUATION_PATHS.csv"
    one_shot_rows=[]
    if one_shot_path.is_file():
        with one_shot_path.open(encoding="utf-8",newline="") as stream:
            one_shot_rows=list(csv.DictReader(stream))
    one_shot={}
    if one_shot_rows:
        one_shot_arms=tuple(
            arm for arm in ARMS
            if f"{arm}_one_shot_16tick_mse" in one_shot_rows[0]
        )
        for arm in one_shot_arms:
            vals=np.array([float(r[f"{arm}_one_shot_16tick_mse"]) for r in one_shot_rows])
            one_shot[arm]={
                "mean":float(vals.mean()),"median":float(np.median(vals)),
                "p95":float(np.quantile(vals,.95)),
            }
        one_shot["recursive_relative_increase_vs_frozen"]=(
            one_shot["energy_recursive"]["mean"]/one_shot["frozen_glrt"]["mean"]-1
        )
        one_shot["recursive_minus_frozen_16tick_mse"]=bootstrap_scalar_difference(
            one_shot_rows,"energy_recursive_one_shot_16tick_mse",
            "frozen_glrt_one_shot_16tick_mse","one_shot_16tick_mse_rec_minus_glrt"
        )
        if "energy_synchronized" in one_shot_arms:
            one_shot["recursive_minus_sync_16tick_mse"]=bootstrap_scalar_difference(
                one_shot_rows,"energy_recursive_one_shot_16tick_mse",
                "energy_synchronized_one_shot_16tick_mse","one_shot_16tick_mse_rec_minus_sync"
            )
        one_shot["recursive_clean_reject_count"]=sum(
            int(r["energy_recursive_one_shot_clean_rejects_next_16"])
            for r in one_shot_rows
        )
    return {
        "status":"PASS_screening_evaluation",
        "config":lock["selected_config"],
        "thresholds":lock["thresholds"],
        "paths_per_scene":EVALUATION_PATHS_PER_SCENE,
        "total_paths":len(path_rows),
        "absolute":absolute,
        "comparisons":comparisons,
        "one_shot_recovery":one_shot,
        "fairness_screen":lock["health_fairness_screen"],
        "random_stream_purpose":40,
    }


def run_one_shot_evaluation(output:Path):
    lock=verify_evaluation_lock(output)
    config=lock["selected_config"]
    thresholds={arm:float(info["threshold"])
                for arm,info in lock["thresholds"].items()}
    scales=np.asarray(json.loads(
        (output/"HEALTH_SCALES.json").read_text(encoding="utf-8")
    )["s_j"])
    source,model,physical_generator,_,ops=load_model()
    geometry=load_geometry(model,ops)
    rows=[]
    for scene in SCENES:
        for batch,start in enumerate(range(0,ONE_SHOT_PATHS_PER_SCENE,BATCH)):
            count=min(BATCH,ONE_SHOT_PATHS_PER_SCENE-start)
            physical,uniforms,phases,negative=generate_batch(
                source,model,physical_generator,scene,batch,count,purpose=50
            )
            attack,_=make_attack(source,model,scene,count,True)
            results,_,_,_,_=all_arm_results(
                source,model,physical,uniforms,phases,scene,config,scales,
                geometry,thresholds,attack,negative,save_ticks=False,single_event=True
            )
            spec=scenario(scene)
            for local in range(count):
                row={"scene":scene,"direction_degrees":spec["angle_degrees"],
                     "onset":spec["onset"],"batch":batch,"path_id":start+local}
                for arm in ARMS:
                    row[f"{arm}_one_shot_16tick_mse"]=float(
                        results[arm]["attack_mse"][local]
                    )
                    row[f"{arm}_clean_rejects_next_16"]=int(
                        results[arm]["gate"][local,spec["onset"]+1:
                            min(150,spec["onset"]+17)].sum()
                    )
                    row[f"{arm}_alarm_on_contaminated_report"]=int(
                        results[arm]["gate"][local,spec["onset"]].any()
                    )
                rows.append(row)
    write_csv(output/"ONE_SHOT_EVALUATION_PATHS.csv",rows)
    return {"status":"PASS_one_shot_screen","paths":len(rows),
            "paths_per_scene":ONE_SHOT_PATHS_PER_SCENE,
            "purpose_id":50,"config":config}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=(
        "smoke","health-scales","health-dev","development","analyze-development",
        "calibrate","holdout","prepare-lock","evaluate","one-shot"
    ))
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=="smoke":
        result=run_smoke(args.output)
    elif args.stage=="health-scales":
        result=run_health_scales(args.output)
    elif args.stage=="health-dev":
        result=run_health_development(args.output)
    elif args.stage=="development":
        result=run_development(args.output)
    elif args.stage=="analyze-development":
        result=analyze_development(args.output)
    elif args.stage=="calibrate":
        result=calibrate_health(args.output)
    elif args.stage=="holdout":
        result=holdout_health(args.output)
    elif args.stage=="prepare-lock":
        result=prepare_evaluation_lock(args.output)
    elif args.stage=="evaluate":
        result=run_evaluation(args.output)
    else:
        result=run_one_shot_evaluation(args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


def prepare_evaluation_lock(output:Path):
    selection=json.loads((output/"DEV_SELECTION.json").read_text(encoding="utf-8"))
    calibration=json.loads((output/"HEALTH_CALIBRATION.json").read_text(encoding="utf-8"))
    holdout=json.loads((output/"HEALTH_HOLDOUT.json").read_text(encoding="utf-8"))
    if selection["status"]!="PASS_candidate_selected":
        raise RuntimeError("No development candidate passed; no evaluation lock is created.")
    current_sources=source_hashes()
    for artifact_name in ("SMOKE.json","HEALTH_SCALES.json","HEALTH_DEV.json","DEV_SELECTION.json"):
        artifact=json.loads((output/artifact_name).read_text(encoding="utf-8"))
        if artifact.get("source_hashes")!=current_sources:
            raise RuntimeError(
                f"{artifact_name} was generated from a different implementation; "
                "replay required development stages before locking."
            )
    replay=json.loads((output/"DEV_PATH_REPLAY.json").read_text(encoding="utf-8"))
    if not replay.get("exact_csv_replay_match") or replay.get("final_rows")!=6*DEVELOPMENT_PATHS_PER_SCENE:
        raise RuntimeError("Development path replay/hash audit did not pass.")
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=REPO,text=True).strip()
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    prior_audit_path=REPO/"paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/NAMESPACE_AUDIT.json"
    prior_audit=json.loads(prior_audit_path.read_text(encoding="utf-8"))
    checked_roots=[]
    checked_roots.extend(tuple(record["namespace"])
                         for record in prior_audit.get("prior_W5_splits_checked",[]))
    checked_roots.extend(tuple(record["seed_root"])
                         for record in prior_audit.get("prior_Baldoni_namespaces_checked",[]))
    checked_roots.extend(tuple(record["seed_root"])
                         for record in prior_audit.get("prior_half_amplitude_attempts",[]))
    if any(tuple(root[:2])==tuple(SEED_ROOT) for root in checked_roots):
        raise RuntimeError("The proposed random root collides with an existing seed family.")
    namespace_audit={
        "status":"PASS_history_coupling_screen_namespace_audit",
        "new_root":list(SEED_ROOT),
        "prior_audit_sha256":sha(prior_audit_path),
        "prior_roots_checked":[list(root) for root in checked_roots],
        "purpose_ids":{"health_scale":10,"health_dev":11,"attack_development":20,
            "health_calibration":30,"health_holdout":31,"attack_evaluation":40,
            "one_shot_evaluation":50,"bootstrap":90},
        "deterministic_failed_attempts_and_replays":json.loads(
            (output/"DEVELOPMENT_FAILURES.json").read_text(encoding="utf-8")
        )["failures"],
        "replayed_paths_are_not_additional_independent_samples":True,
        "prior_split21_split22_split42_paths_excluded":True,
    }
    atomic_json(HERE/"NAMESPACE_AUDIT.json",namespace_audit)
    failure_receipt_path=HERE/"EVALUATION_FAILURE_RECEIPT.json"
    if not failure_receipt_path.is_file():
        raise FileNotFoundError(
            "Preserve the failed, unarchived purpose-40 evaluation batch before locking."
        )
    artifact_paths=[
        output/"SMOKE.json",output/"HEALTH_SCALE_PATHS.csv",
        output/"HEALTH_SCALES.json",output/"HEALTH_DEV.json",
        output/"HEALTH_DEV_PATH_MAXIMA.csv",output/"DEV_PATHS.csv",
        output/"DEV_SELECTION.json",output/"DEVELOPMENT_FAILURES.json",
        output/"DEV_PATH_REPLAY.json",output/"HEALTH_CALIBRATION.json",
        output/"HEALTH_CALIBRATION_MAXIMA.csv",output/"HEALTH_HOLDOUT.json",
        output/"HEALTH_HOLDOUT_PATHS.csv",HERE/"NAMESPACE_AUDIT.json",
        HERE/"EVALUATION_FAILURE_RECEIPT.json",
        HERE/"EVALUATION_LOCK_FAILED_OUTPUT_ATTEMPT.json",
        failure_receipt_path,
    ]
    missing=[str(path) for path in artifact_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(("Missing pre-evaluation artifact",missing))
    try:
        import mpmath
        mpmath_version=mpmath.__version__
    except ImportError:
        mpmath_version=None
    lock={
        "status":"LOCKED_pre_evaluation",
        "lock_version":2,
        "branch":branch,
        "code_freeze_commit":head,
        "runtime":{"python":sys.version,"numpy":np.__version__,
            "scipy":scipy.__version__,"mpmath":mpmath_version,"platform":sys.platform},
        "selected_config":selection["selected_config"],
        "thresholds":calibration["thresholds"],
        "healthy_equivalence":calibration["healthy_equivalence"],
        "health_fairness_screen":holdout["primary_fairness_screen"],
        "attack_paths_per_scene":EVALUATION_PATHS_PER_SCENE,
        "total_attack_paths":EVALUATION_PATHS_PER_SCENE*len(SCENES),
        "one_shot_paths_per_scene":ONE_SHOT_PATHS_PER_SCENE,
        "total_one_shot_paths":ONE_SHOT_PATHS_PER_SCENE*len(SCENES),
        "bootstrap_replicates":BOOTSTRAP_REPLICATES,
        "bootstrap_unit":"paired physical path, stratified by six scenes",
        "primary_comparison":"energy_recursive - frozen_glrt",
        "secondary_comparisons":["energy_recursive - energy_synchronized",
                                 "energy_recursive - energy_timestamp"],
        "frozen_w5_commit":"b5d2bb9db633dc30a607a493ff4964fc30b9f5c3",
        "source_hashes":current_sources,
        "artifact_sha256":{str(path.relative_to(HERE)):sha(path)
                           for path in artifact_paths},
        "random_stream_root":list(SEED_ROOT),
        "failed_output_replay":{
            "seed_root":[20261201,917601,40,0,0],
            "scene":0,"batch":0,"paths":32,
            "pure_output_repair_same_seed":True,
            "counts_as_additional_independent_sample":False,
        },
        "purpose_ids":{
            "smoke":89,"fixed_smoke":90,"health_scale":10,
            "health_dev":11,"attack_development":20,
            "health_calibration":30,"health_holdout":31,
            "attack_evaluation":40,"one_shot_evaluation":50,
        },
        "threshold_source_split22_run_sha256":sha(TRANSFER/"confirm/RUN.json"),
        "development_selection_sha256":sha(output/"DEV_SELECTION.json"),
        "health_calibration_sha256":sha(output/"HEALTH_CALIBRATION.json"),
        "health_holdout_sha256":sha(output/"HEALTH_HOLDOUT.json"),
        "created_utc":subprocess.check_output(
            ["powershell","-NoProfile","-Command","(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')"],
            text=True
        ).strip(),
    }
    lock["lock_version"]=2
    lock["prior_failed_unarchived_evaluation_batch_receipt_sha256"]=sha(
        failure_receipt_path
    )
    lock["evaluation_batch_policy"]="one atomic path CSV, tick NPZ, and hash receipt per 32-path scene batch; resume only hash-verified complete batches"
    atomic_json(HERE/"EVALUATION_LOCK_V2.json",lock)
    return lock


if __name__=="__main__":
    main()


