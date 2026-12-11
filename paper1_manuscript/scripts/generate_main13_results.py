"""Assemble main_2_3_13 from immutable controls and the p=0.45 arm."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.stats import binomtest

import summarize_unified_benchmark as plot
import run_unified_benchmark as base
import run_weighted_045 as updated
from analyze_review_benchmarks import stratified_paired_bootstrap
from audit_nonclosed_window_example import make_covariance
from manuscript_figure_style import configure_plotting

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/main13"
SOURCE = base.OUTPUT
PERIODIC = ROOT / "results/final_phase_trials_20261208"
ZHOU = ROOT / "review_audit_20261210/zhou_multiplicative_adaptation"
SATURATION = ROOT / "results/innovation_saturation_review"
METHODS = (*base.METHODS, "Zhou")
LABELS = {
    "Passive": r"Passive parity~\cite{chow1984parity,ding2013diagnosis}",
    "Haar": "Haar rotation", "Diagonal": "Diagonal signs",
    "Periodic": "Deterministic four-state cycle",
    "Fibonacci": r"Fibonacci permutation~\cite{baldoni2021fibonacci}",
    "IID": "IID axial", "Uniform": "Uniform no-repeat", "Weighted": "Weighted no-repeat",
    "Zhou": r"Zhou multiplicative~\cite{zhou2023watermarking} (adapt.)",
    "Unprotected": "Unprotected", "Saturation": "Innovation saturation",
}


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    return list(stratified_paired_bootstrap(list(values), replicates=10000, seed=1313))


def information_objective(p, return_matrix=False):
    _, model, *_ = base.setup()
    words = np.array([(a,b,c) for a in range(4) for b in range(4) for c in range(4) if a!=b and b!=c])
    steps = np.diff(words, axis=1) % 4
    weights = np.prod(np.where(steps == 2, p, (1-p)/2), axis=1)/4
    values = []
    matrices = []
    for sender in model.links[:,1]:
        h, a = model.H[sender], model.A
        d = h @ a @ np.linalg.inv(h)
        obs = np.vstack([h @ np.linalg.matrix_power(a,k) for k in range(8)])
        z = null_space(obs.T).T
        covariance = make_covariance(a,h,model.Q,model.R[sender],8)
        w = np.linalg.solve(np.linalg.cholesky(z@covariance@z.T),z)
        powers = np.stack([np.linalg.matrix_power(d,k) for k in range(3)])
        energy = powers.reshape(6,2).T@powers.reshape(6,2)
        unit = np.linalg.inv(np.linalg.cholesky(energy).T)
        x = (w[:,-6:] @ (base.ROT[words]@powers).reshape(36,6,2))@unit
        gram = np.einsum("w,wra,wrb->ab",weights,x,x)
        matrices.append(gram)
        values.append(float(np.linalg.eigvalsh(gram).min()))
    return np.stack(matrices) if return_matrix else min(values)


def mechanism_example():
    selection = json.loads((PERIODIC/"FIG6_SELECTION.json").read_bytes())
    scene, trial = selection["scene"], selection["trial"]
    source, model, generate, estimator, ops, scheduler, policies = base.setup()
    batch, within = divmod(trial,base.BATCH)
    physical,u = base.base.input_batch(generate,model,2,scene,batch)
    senders = model.links[:,1]
    row = [0,0.275,0.45,0.275]
    policy = np.broadcast_to(np.stack([np.roll(row,k) for k in range(4)]),(6,4,4))
    keys = base.ROT[base.base.scheduling.sample_codes(u[:,:,senders],policy)]
    angle,onset = base.SCENES[scene]
    delta = np.zeros_like(physical.y[:,:,senders])
    delta[:,onset:onset+60]=(keys[:,onset:onset+60]@(0.5*source.rotated_raw_attack(model,angle)[0][50:110])[...,None])[...,0]
    scores = base.base.frozen.exp.receiver.matched(physical.y[:,:,senders]+delta,keys,ops)[within]
    threshold = json.loads((updated.OUT/"PROTOCOL.json").read_bytes())["threshold"]
    with np.load(updated.OUT/f"scene_{scene}.npz") as results:
        errors=results["mse"][trial]
    with (PERIODIC/"FIG6_TRAJECTORY.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    for k,r in enumerate(rows):
        r["weighted_min_score"]=float(scores[k].min())
        r["weighted_mse"]=float(errors[k])
    edge=int(np.flatnonzero((model.links[:,0]==selection["receiver"]) & (model.links[:,1]==selection["sender"]))[0])
    selection.update(
        weighted_threshold=threshold,
        weighted_link_score=float(scores[selection["tick"],edge]),
        weighted_attack_window_mean=float(errors[onset:onset+60].mean()),
        weighted_at_iid_peak=float(errors[selection["tick"]]),
        weighted_accepted_links=int((scores[selection["tick"]]<=threshold).sum()),
        weighted_probability=0.45,
    )
    write_csv("FIG6_TRAJECTORY.csv",rows)
    (OUT/"FIG6_SELECTION.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf-8")
    import generate_worst_iid_trial as mechanism
    mechanism.DATA=OUT
    mechanism.main()
    return selection


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    weighted_protocol=json.loads((updated.OUT/"PROTOCOL.json").read_bytes())
    cuts=json.loads((SOURCE/"THRESHOLDS.json").read_bytes())
    cuts["Weighted"]=weighted_protocol["threshold"]
    with np.load(SOURCE/"validation.npz") as data:
        health_max=data["maxima"].copy()
        nominal=data["nominal"].copy()
    with np.load(PERIODIC/"periodic_validation.npz") as data:
        health_max[:,3]=data["maxima"]
        nominal[:,4]=data["nominal"]
    with np.load(updated.OUT/"validation.npz") as data:
        health_max[:,7]=data["maxima"]
        nominal[:,8]=data["nominal"]
    cuts["Periodic"]=json.loads((PERIODIC/"THRESHOLDS.json").read_bytes())["Periodic"]
    zhou=json.loads((ZHOU/"protocol_and_results.json").read_bytes())
    zhou_data=np.load(ZHOU/"trial_fusion_metrics.npz")
    saturation=np.load(SATURATION/"attack.npz")["mse"].reshape(6,1024,150)
    traces,hit_trials,powers,nominal_traces=[],[],[],[]
    for scene,(_,onset) in enumerate(base.SCENES):
        with np.load(SOURCE/f"scene_{scene}.npz") as data:
            errors=data["mse"].copy()
            hits=data["hits"].copy()
            power=data["template_power"].copy()
            nominal_traces.append(data["nominal_trace"])
        with np.load(PERIODIC/f"periodic_scene_{scene}.npz") as data:
            hits[:,3]=data["hits"]
            errors[:,4]=data["mse"]
            power[:,3]=data["template_power"]
        with np.load(updated.OUT/f"scene_{scene}.npz") as data:
            hits[:,7]=data["hits"]
            errors[:,8]=data["mse"]
            power[:,7]=data["template_power"]
        traces.append(errors)
        hit_trials.append(np.maximum.accumulate(hits,axis=2).mean(axis=3))
        powers.append(power.mean(axis=(0,2)))
    traces=np.stack(traces)
    hit_trials=np.stack(hit_trials)
    rate=hit_trials.reshape(3,2,1024,8,3).mean(axis=(1,2))
    zhou_rate=np.zeros((3,3))
    for direction_index,angle in enumerate((0,-45,45)):
        for packet in range(3):
            zhou_rate[direction_index,packet]=np.mean(
                [r[f"zhou_packet_{packet+1}_rate"] for r in zhou["scene_results"] if r["direction_deg"]==angle]
            )
    rate=np.concatenate([rate,zhou_rate[:,None,:]],axis=1)
    detection=[]
    for arm,name in enumerate(METHODS):
        if name=="Zhou":
            threshold=zhou["thresholds"]["zhou"]
            false=zhou["validation"]["zhou"]["false_alarms"]
        else:
            threshold=cuts[name]
            false=int((health_max[:,arm]>threshold).sum())
        ci=binomtest(false,8192).proportion_ci()
        directions=rate[:,arm,2]
        overall=float(directions.mean())
        assert abs(overall-(directions[0]+directions[1]+directions[2])/3)<1e-12
        detection.append(dict(method=name,threshold=threshold,far=false/8192,far_low=ci.low,far_high=ci.high,
                              zero=float(directions[0]),minus45=float(directions[1]),plus45=float(directions[2]),
                              overall=overall,calibration_trials=8192,validation_trials=8192,attack_trials=6144))
    write_csv("DETECTION.csv",detection)
    cells=[]
    for r in detection:
        cells.append([LABELS[r["method"]],f'{r["threshold"]:.2f}',f'{100*r["far"]:.2f}',
                      *[f'{100*r[k]:.2f}' for k in ("zero","minus45","plus45","overall")]])
    lines=[r"\begin{tabular}{@{}lrrrrrr@{}}",r"\toprule",
           r"Encoder & $\tau$ & FAR (\%) & $0^\circ$ (\%) & $-45^\circ$ (\%) & $+45^\circ$ (\%) & All (\%) \\",
           r"\midrule",*[ " & ".join(row)+r" \\" for row in cells],r"\bottomrule",r"\end{tabular}",""]
    (ROOT/"tables/unified_detection.tex").write_text("\n".join(lines),encoding="utf-8")
    attack_means=np.stack([traces[s,:,:,onset:onset+60].mean(axis=2) for s,(_,onset) in enumerate(base.SCENES)])
    recovery=np.stack([traces[s,:,:,onset+60:].mean(axis=2) for s,(_,onset) in enumerate(base.SCENES)])
    curves={name:traces[[0,2,4],:,arm,:].mean(axis=(0,1)) for arm,name in enumerate(base.FUSION)}
    curves["Nominal"]=np.stack(nominal_traces)[[0,2,4]].mean(axis=(0,1))
    curves["Saturation"]=saturation[[0,2,4]].mean(axis=(0,1))
    curves["Zhou"]=zhou_data["zhou_mse_time_by_scene"][[0,2,4]].mean(axis=(0,1))
    sat_means=np.stack([saturation[s,:,onset:onset+60].mean(axis=1) for s,(_,onset) in enumerate(base.SCENES)])
    fusion=[]
    for arm,name in enumerate(base.FUSION):
        fusion.append(dict(method=name,nominal=float(nominal[:,arm].mean()),k52=float(curves[name][52]),
                           attack_mean=float(attack_means[:,:,arm].mean()),
                           attack_max=float(attack_means[:,:,arm].max()),recovery=float(recovery[:,:,arm].mean())))
    saturation_summary=json.loads((SATURATION/"SUMMARY.json").read_bytes())
    z=zhou["pooled_comparison"]["zhou"]
    fusion.extend([
        dict(method="Saturation",nominal=saturation_summary["saturated_nominal_mse"],
             k52=float(curves["Saturation"][52]),attack_mean=float(sat_means.mean()),attack_max=float(sat_means.max()),
             recovery=saturation_summary["recovery_mean"]),
        dict(method="Zhou",nominal=z["nominal_mse"],k52=float(curves["Zhou"][52]),
             attack_mean=z["attack_window_mean_mse"],attack_max=z["attack_window_max_observed_path_mean"],recovery=z["recovery_mse"]),
    ])
    write_csv("FUSION.csv",fusion)
    lines=[r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",r"Method & $k=52$ & Attack mean & Observed max & Recovery \\",r"\midrule"]
    for r in fusion:
        lines.append(" & ".join([LABELS[r["method"]],*[plot.mse_text(r[k]) for k in ("k52","attack_mean","attack_max","recovery")]])+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",""])
    (ROOT/"tables/unified_fusion.tex").write_text("\n".join(lines),encoding="utf-8")
    # p=0.45 is paired against the same uniform trajectories at the same physical indices.
    difference=hit_trials[:,:,7,2]-hit_trials[:,:,6,2]
    ci=interval(difference)
    stats=dict(
        weighted_three_packet=float(rate[:,7,2].mean()),uniform_three_packet=float(rate[:,6,2].mean()),
        weighted_minus_uniform=float(difference.mean()),paired_interval=ci,
        objective_uniform=information_objective(1/3),objective_weighted=information_objective(0.45),
        saturation_minus_weighted_mse=float((sat_means-attack_means[:,:,8]).mean()),
        saturation_minus_weighted_mse_interval=interval(sat_means-attack_means[:,:,8]),
        weighted_nominal_mse=float(nominal[:,8].mean()),
        weight=0.45,threshold=cuts["Weighted"],
    )
    derivative_minimum=min(
        float(np.linalg.eigvalsh(
            (information_objective(p+0.001,True)-information_objective(p-0.001,True))/0.002
        ).min()) for p in (1/3,0.45)
    )
    assert derivative_minimum>0
    stats["minimum_endpoint_derivative_eigenvalue"]=derivative_minimum
    # Every plotted method uses the same per-link cumulative event.
    configure_plotting()
    plot.METHODS=METHODS
    plot.ORDER=("Weighted","Uniform","Periodic","Haar","Fibonacci","Diagonal","IID","Zhou","Passive")
    power=np.append(np.mean(powers,axis=0),np.nan)
    plot.detection_figure(rate,power)
    plot.fusion_figure(curves,fusion,attack_means,sat_means.ravel(),zhou_data["zhou_attack_mean"])
    stats["mechanism_example"]=mechanism_example()
    (OUT/"SUMMARY.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(OUT/"figure_data.npz",rates=rate,powers=power,
                        weighted_uniform_trial_difference=difference,
                        attack_means=attack_means,
                        **{f"curve_{k}":v for k,v in curves.items()})
    write_csv("PACKETS.csv",[dict(method=name,direction=angle,packet=k+1,rate=float(rate[d,j,k]))
                             for d,angle in enumerate((0,-45,45)) for j,name in enumerate(METHODS) for k in range(3)])
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
