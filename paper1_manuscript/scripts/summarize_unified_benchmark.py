"""Build the two result tables and two Monte Carlo figures from the paired paths."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import LogFormatterMathtext, NullLocator
import numpy as np
from scipy.stats import binomtest

from manuscript_figure_style import (COLORS, METHOD_LABELS, ORDER, configure_plotting,
                                     draw_method, mse_text)
from export_worst_iid_trial import main as export_worst_trial
from check_periodic_phase import REVISION
from run_unified_benchmark import ROOT, OUTPUT, METHODS, FUSION, SCENES, base, setup

LABEL = dict(zip(FUSION, ("Unprotected", "Passive parity", "Haar rotation", "Diagonal signs",
                          "Deterministic four-state cycle", "Fibonacci permutation", "IID axial",
                          "Uniform no-repeat", "Weighted no-repeat")))
LABEL["Saturation"] = "Innovation saturation"
LABEL["Zhou"] = "Zhou multiplicative (adapt.)"
CITES = {
    "Passive": r"~\cite{chow1984parity}--\cite{ding2013diagnosis}",
    "Fibonacci": r"~\cite{baldoni2021fibonacci}",
    "Zhou": r"~\cite{zhou2023watermarking}",
}
NBOOT = 20000


def csv_rows(name, records):
    base.write_csv(REVISION / name, records)


def latex_table(name, columns, headers, rows):
    lines = [r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (ROOT / "tables" / name).write_text("\n".join(lines), encoding="utf-8")


def top_legend(fig, handles, names):
    # Matplotlib fills each column first. Place the two proposed policies together.
    pairs = [item for column in zip(names[:4], names[4:]) for item in column]
    return fig.legend([handles[name] for name in pairs], [METHOD_LABELS[name] for name in pairs],
                      loc="upper center", ncol=4, fontsize=7.0, bbox_to_anchor=(.5,.997),
                      handlelength=2.1, columnspacing=1.20, handletextpad=.4, labelspacing=.45)


def detection_figure(rates, powers):
    fig = plt.figure(figsize=(7.2, 3.0))
    left = fig.add_axes([.067,.165,.177,.575])
    middle = fig.add_axes([.294,.165,.177,.575], sharey=left)
    ranking = fig.add_axes([.681,.165,.287,.575])
    handles = {}
    for axis, direction, beta in ((left, 0, "0"), (middle, 2, "+45")):
        for name in reversed(ORDER):
            handles[name] = draw_method(axis, [1, 2, 3], 100*rates[direction,METHODS.index(name)], name,
                                        alpha=1.0 if name in ('Weighted','Uniform') else .78)
        axis.set(title=rf"$\beta={beta}^\circ$", xlabel="Affected packets", xticks=[1,2,3],
                 yticks=[0,25,50,75,100], ylim=(-3,100), xlim=(.89,3.11))
    left.set_ylabel("Cumulative detection (%)")
    middle.tick_params(axis="y", labelleft=False)
    overall = 100*rates[:,:,-1].mean(axis=0)
    order = np.argsort(-overall, kind="stable")
    for y, index in enumerate(order):
        name = METHODS[index]
        ranking.barh(y, overall[index], height=.61, color=COLORS[name], zorder=2)
        ranking.plot(100*powers[index], y, "D", mfc="white", mec="#243746", ms=3.6, mew=.65, zorder=4)
        ranking.annotate(f"{overall[index]:.2f}%", (overall[index],y), xytext=(3,0),
                         textcoords="offset points", va="center", fontsize=7.2)
    ranking.set(yticks=range(len(order)), yticklabels=[METHOD_LABELS[METHODS[i]] for i in order],
                xlim=(0,110), xticks=[0,25,50,75,100], ylim=(len(order)-.48,-.52),
                title="Overall three-packet detection", xlabel="Three-packet detection (%)")
    ranking.title.set_y(1.09)
    ranking.tick_params(axis="y", length=0, pad=3, labelsize=7.0)
    ranking.grid(False)
    ranking.axvline(100/3, color="#858585", lw=.52, ls="--", zorder=1)
    ranking.text(100/3, .985, "−45° floor (33.33%)", transform=ranking.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=5.8, bbox=dict(facecolor="white", edgecolor="none",pad=.15))
    names = list(ORDER)
    legend_handles = [handles[n] for n in names]
    labels = [METHOD_LABELS[n] for n in names]
    legend_handles.append(Line2D([], [], ls="none", marker="D", ms=3.6, mfc="white", mec="#243746"))
    labels.append("True-onset bound (Prop. 3)")
    fig.legend(legend_handles, labels, loc="upper center", ncol=5, fontsize=6.6,
               bbox_to_anchor=(.5,.997), handlelength=1.7, columnspacing=.9, handletextpad=.38)
    fig.savefig(ROOT/"figures/unified_detection.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def fusion_figure(curves, fusion_rows, trial_mse, saturation_mse, zhou_mse):
    fig = plt.figure(figsize=(7.2,3.15))
    onset = fig.add_axes([.082,.165,.369,.575])
    ranking = fig.add_axes([.682,.165,.285,.575])
    names = (*ORDER, "Zhou", "Saturation", "Nominal")
    ticks = np.arange(48,57)
    handles = {}
    for offset, name in enumerate(reversed(names)):
        handles[name] = draw_method(onset, ticks, curves[name][ticks], name, markevery=(offset%3,3))
    onset.set(xlim=(48,56), xticks=[48,50,52,54,56], xlabel="Time step $k$",
              ylabel="Five-receiver MSE", ylim=(.04,.42), yticks=[.05,.15,.25,.35],
              title="(a) Transient fusion error")
    onset.axvline(50,color="#91979A",ls=":",lw=.7)
    inset = onset.inset_axes([.56,.59,.42,.38], facecolor="white", zorder=8)
    for name, style in (("Unprotected","-"),("Passive","--"),("Weighted","-")):
        inset.plot(np.arange(45,116), curves[name][45:116], color=COLORS[name], ls=style,
                   lw=.92, label=METHOD_LABELS[name])
    inset.axvline(50,ls=":",lw=.45,color="#909090")
    inset.axvline(110,ls=":",lw=.45,color="#909090")
    inset.set(yscale="log", xlim=(45,115), ylim=(.028,1e4), xticks=[50,80,110], yticks=[.1,10,1000])
    inset.yaxis.set_major_formatter(LogFormatterMathtext())
    inset.yaxis.set_minor_locator(NullLocator())
    inset.tick_params(axis="both",labelsize=5.6,pad=1,length=2)
    inset.text(52, 1800, "Unprotected / Passive", fontsize=5.4, color="#553934", ha="left")
    inset.text(67, .11, "Weighted", fontsize=5.4, color=COLORS["Weighted"])
    sorted_rows = sorted(fusion_rows, key=lambda r:-r["attack_max"])
    jitter = np.random.default_rng(20261208)
    row_transform = blended_transform_factory(ranking.transAxes, ranking.transData)
    for y, row in enumerate(sorted_rows):
        name = row["method"]
        mean, maximum = row["attack_mean"], row["attack_max"]
        if name == "Saturation":
            points = saturation_mse.ravel()
        elif name == "Zhou":
            points = zhou_mse
        else:
            points = trial_mse[:, :, FUSION.index(name)].ravel()
        points = points[points > .1]
        ranking.scatter(points, y+jitter.uniform(-.17,.17,len(points)), s=2,
                        alpha=.22, color=COLORS[name], lw=0, zorder=1, rasterized=True)
        ranking.hlines(y,mean,maximum,color=COLORS[name],lw=1.1,zorder=2)
        ranking.plot(mean,y,"o",mfc="white",mec=COLORS[name],ms=4,zorder=3)
        ranking.plot(maximum,y,"D",color=COLORS[name],ms=3.4,zorder=4)
        ranking.text(.99,y,mse_text(maximum),transform=row_transform,ha="right",va="center",fontsize=6.7)
    ranking.text(.99,1.005,"Max",transform=ranking.transAxes,ha="right",fontsize=6.6)
    ranking.set(yscale="linear",xscale="log",xlim=(.045,2000), xticks=[.1,1,10,100],
                yticks=range(len(sorted_rows)), yticklabels=[METHOD_LABELS[r["method"]] for r in sorted_rows],
                ylim=(len(sorted_rows)-.48,-.52), xlabel="Attack-window MSE",
                title="(b) Attack-window fusion error")
    ranking.tick_params(axis="y",length=0,pad=3,labelsize=7.0)
    ranking.xaxis.set_minor_locator(NullLocator())
    ranking.grid(False)
    fig.legend(
        [handles[name] for name in names],
        [METHOD_LABELS[name] for name in names],
        loc="upper center",
        ncol=5,
        fontsize=6.3,
        bbox_to_anchor=(.5,.997),
        handlelength=1.7,
        columnspacing=.8,
        handletextpad=.3,
    )
    symbols = [Line2D([],[],ls="none",marker=m,ms=sz,mfc=fill,mec="#56616A",mew=.6)
               for m,sz,fill in [("o",3.6,"white"),("D",3.1,"#56616A"),(".",2.5,"#56616A")]]
    ranking.legend(symbols, ["Mean","Max","Trials > 0.1"], loc="lower left", bbox_to_anchor=(.15,.07),
                   handlelength=.6,handletextpad=.22,columnspacing=.65,ncol=3,fontsize=5.9)

    fig.savefig(ROOT/"figures/unified_fusion_mse.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    receipt=json.loads((OUTPUT/"RECEIPT.json").read_bytes())
    for name,digest in receipt["npz_sha256"].items():
        assert base.sha256(OUTPUT/name) == digest, name
    assert receipt["protocol"] == base.sha256(OUTPUT/"PROTOCOL.json")
    phases = json.loads((REVISION/"PHASE_RECEIPT.json").read_bytes())
    assert phases["parent_protocol_sha256"] == receipt["protocol"]
    assert phases["source_sha256"] == base.sha256(Path(__file__).with_name("check_periodic_phase.py"))
    for name, digest in phases["npz_sha256"].items():
        assert base.sha256(REVISION/name) == digest, name
    periodic = METHODS.index("Periodic")
    fusion_periodic = FUSION.index("Periodic")
    cuts=json.loads((OUTPUT/"THRESHOLDS.json").read_bytes())
    with np.load(OUTPUT/"validation.npz") as data:
        maxima,nominal=data["maxima"],data["nominal"]
    with np.load(REVISION/"periodic_validation.npz") as new:
        maxima[:,periodic]=new["maxima"]
        nominal[:,fusion_periodic]=new["nominal"]
    with np.load(OUTPUT/"calibration.npz") as data:
        for k, name in enumerate(METHODS):
            if name != "Periodic":
                assert base.frozen.cutoff(data["maxima"][:,k])["threshold"] == cuts[name]
    with np.load(REVISION/"periodic_calibration.npz") as new:
        cuts["Periodic"] = base.frozen.cutoff(new["maxima"])["threshold"]
    base.frozen.atomic_json(REVISION/"THRESHOLDS.json", cuts)
    if cuts["Periodic"] != phases["threshold"]:
        raise ValueError("Randomized-phase threshold differs from its run receipt.")
    phase_files=[np.load(REVISION/f"periodic_scene_{i}.npz") for i in range(len(SCENES))]
    period_phase_data=[{key:value.copy() for key,value in data.items()} for data in phase_files]
    for data in phase_files:
        data.close()
    detection,attack,recovery,power,series,clean=[],[],[],[],[],[]
    for i,(_,onset) in enumerate(SCENES):
        with np.load(OUTPUT/f"scene_{i}.npz") as data:
            new=period_phase_data[i]
            flags, errors, bounds = data["hits"], data["mse"], data["template_power"]
            flags[:,periodic], errors[:,fusion_periodic], bounds[:,periodic] = new["hits"], new["mse"], new["template_power"]
            detection.append(np.maximum.accumulate(flags,axis=2).mean(axis=-1))
            attack.append(errors[:,:,onset:onset+60].mean(axis=-1))
            recovery.append(errors[:,:,onset+60:].mean(axis=-1))
            power.append(bounds.mean(axis=(0,2)))
            if onset == 50:
                series.append(errors.mean(axis=0))
                clean.append(data["nominal_trace"].mean(axis=0))
    detection,attack,recovery=map(np.asarray,(detection,attack,recovery))
    rates=detection.reshape(3,2,-1,len(METHODS),3).mean(axis=(1,2))
    powers=np.mean(power,axis=0)
    det_rows,det_table,packet_rows=[],[],[]
    for arm,name in enumerate(METHODS):
        n=len(maxima)
        hits=int((maxima[:,arm]>cuts[name]).sum())
        far=hits/n
        ci=binomtest(hits,n).proportion_ci()
        overall=rates[:,arm,2].mean()
        det_rows.append(dict(method=name,threshold=cuts[name],validation_trials=n,false_alarms=hits,
                             far=far,far_lo95=ci.low,far_hi95=ci.high,attack_trials=6144,
                             zero=rates[0,arm,2],plus45=rates[2,arm,2],minus45=rates[1,arm,2],
                             three_packet=overall,third_packet_true_onset_power=powers[arm]))
        values = [f"{100*v:.2f}" for v in (rates[0,arm,2], rates[2,arm,2], overall)]
        maxima_by_column = (rates[0,:,2].max(), rates[2,:,2].max(), rates[:,:,2].mean(axis=0).max())
        for i, (rate, best) in enumerate(zip((rates[0,arm,2], rates[2,arm,2], overall), maxima_by_column)):
            if name in ("Uniform","Weighted") and np.isclose(rate, best, rtol=0, atol=1e-14):
                values[i] = r"\textbf{" + values[i] + "}"
        det_table.append([LABEL[name]+CITES.get(name,""), f"{cuts[name]:.2f}", f"{100*far:.2f}", *values])
        for d,angle in enumerate((0,-45,45)):
            for k in range(3):
                packet_rows.append(dict(method=name,direction=angle,packet=k+1,trials=2048,rate=rates[d,arm,k]))
    zhou = json.loads((ROOT / "review_audit_20261210/zhou_multiplicative_adaptation/protocol_and_results.json").read_bytes())
    zhou_method = zhou["pooled_comparison"]["zhou"]
    zhou_far = zhou["validation"]["zhou"]
    zhou_threshold = zhou["thresholds"]["zhou"]
    zhou_values = [zhou_method["detection_0deg"], zhou_method["detection_plus45deg"], zhou_method["third_packet_detection"]]
    det_rows.append(dict(method="Zhou multiplicative adaptation",threshold=zhou_threshold,
                         validation_trials=zhou_far["trials"],false_alarms=zhou_far["false_alarms"],
                         far=zhou_far["false_alarm_rate"],
                         far_lo95=zhou_far["false_alarm_rate_95_exact_interval"][0],
                         far_hi95=zhou_far["false_alarm_rate_95_exact_interval"][1],
                         attack_trials=6144,zero=zhou_method["detection_0deg"],
                         plus45=zhou_method["detection_plus45deg"],
                         minus45=zhou_method["detection_minus45deg"],
                         three_packet=zhou_method["third_packet_detection"],
                         third_packet_true_onset_power=float("nan")))
    det_table.append(["Zhou multiplicative (adapt.)"+CITES["Zhou"], f"{zhou_threshold:.2f}",
                      f"{100*zhou_far['false_alarm_rate']:.2f}",
                      f"{100*zhou_values[0]:.2f}", f"{100*zhou_values[1]:.2f}",
                      f"{100*zhou_values[2]:.2f}"])
    csv_rows("DETECTION.csv",det_rows)
    csv_rows("PACKETS.csv",packet_rows)
    with np.load(REVISION/"periodic_validation.npz") as phase_val_file:
        phase_val={key:value.copy() for key,value in phase_val_file.items()}
    phase_rows = []
    for phase in range(4):
        phase_mask = phase_val["phase"] == phase
        false = int((phase_val["maxima"][phase_mask] > cuts["Periodic"]).sum())
        interval = binomtest(false, int(phase_mask.sum())).proportion_ci()
        scene_detection, scene_mse, scene_counts = [], [], []
        for scene, (_, onset) in enumerate(SCENES):
            data=period_phase_data[scene]
            selected=data["phase"]==phase
            scene_counts.append(int(selected.sum()))
            scene_detection.append(float(data["hits"][selected].any(axis=1).mean()))
            scene_mse.append(float(data["mse"][selected,onset:onset+60].mean()))
        phase_rows.append(dict(phase=phase,validation_trials=int(phase_mask.sum()),
                               false_alarm_trials=false,far=false/int(phase_mask.sum()),
                               far_lo95=interval.low,far_hi95=interval.high,
                               attack_trials=int(sum(scene_counts)),
                               trials_per_direction_onset=json.dumps(scene_counts,separators=(",",":")),
                               three_packet_detection=float(np.mean(scene_detection)),
                               attack_window_mean_mse=float(np.mean(scene_mse))))
    csv_rows("PERIODIC_PHASE_SENSITIVITY.csv",phase_rows)
    latex_table("unified_detection.tex",r"lr@{\hspace{1.1em}}rrrr",
                ["Encoder",r"$\tau$",r"FAR (\%)",r"$0^\circ$ (\%)",r"$+45^\circ$ (\%)",r"All (\%)"],det_table)
    curves=dict(zip(FUSION,np.mean(series,axis=0)))
    curves["Nominal"]=np.mean(clean,axis=0)
    csv_rows("MSE_TIME.csv",[dict(tick=t,trials=3072,**{k:y[t] for k,y in curves.items()}) for t in range(150)])
    fusion_rows,fusion_table=[],[]
    for a,name in enumerate(FUSION):
        row=dict(method=name,nominal_trials=len(nominal),attack_trials=6144,nominal=nominal[:,a].mean(),
                 k52=curves[name][52],attack_mean=attack[:,:,a].mean(),attack_max=attack[:,:,a].max(),recovery=recovery[:,:,a].mean())
        fusion_rows.append(row)
    saturation_summary = json.loads((ROOT / "review_audit_20261210/innovation_saturation_paired_comparison.json").read_bytes())
    fusion_rows.append(dict(method="Saturation", nominal_trials=saturation_summary["calibration_trials"],
                            attack_trials=saturation_summary["attack_trials"],
                            nominal=saturation_summary["healthy_mse"]["saturation_mean"],
                            k52=saturation_summary["attack_window"]["saturation_onset_k52_mean"],
                            attack_mean=saturation_summary["attack_window"]["saturation_mean"],
                            attack_max=saturation_summary["attack_window"]["saturation_max_observed"],
                            recovery=0.04916882300349575))
    zhou_method = zhou["pooled_comparison"]["zhou"]
    zhou_trials = np.load(ROOT / "review_audit_20261210/zhou_multiplicative_adaptation/trial_fusion_metrics.npz")
    zhou_attack_values = zhou_trials["zhou_attack_mean"]
    fusion_rows.append(dict(method="Zhou", nominal_trials=zhou["validation"]["zhou"]["trials"],
                            attack_trials=zhou["attack_trials"],
                            nominal=zhou_method["nominal_mse"],
                            k52=zhou_method["k52_mse"],
                            attack_mean=zhou_method["attack_window_mean_mse"],
                            attack_max=float(zhou_attack_values.max()),
                            recovery=zhou_method["recovery_mse"]))
    for row in fusion_rows:
        name = row["method"]
        cells = []
        for metric in ("k52","attack_mean","attack_max","recovery"):
            value = mse_text(row[metric])
            if name in ("Weighted","Uniform") and row[metric] == min(r[metric] for r in fusion_rows):
                value = r"\textbf{" + value + "}"
            cells.append(value)
        fusion_table.append([LABEL[name]+CITES.get(name,""), *cells])
    csv_rows("FUSION.csv",fusion_rows)
    latex_table("unified_fusion.tex","lrrrr",["Method","$k=52$","Attack mean","Attack max","Recovery"],fusion_table)
    # Each draw resamples a physical path with all methods and links attached.
    rng=np.random.default_rng([*base.NAMESPACE, 8])
    values=detection[:,:,:,-1]
    draws=np.empty((NBOOT,len(METHODS)))
    for start in range(0,NBOOT,50):
        idx=rng.integers(1024,size=(50,6,1024))
        draws[start:start+50]=values[np.arange(6)[None,:,None],idx].mean(axis=(1,2))
    diffs=[]
    for i in range(len(METHODS)-1):
        ci=np.quantile(draws[:,-1]-draws[:,i],[.025,.975])
        diffs.append(dict(left="Weighted",right=METHODS[i],trials=6144,difference=values[:,:,-1].mean()-values[:,:,i].mean(),
                          lo95=ci[0],hi95=ci[1]))
    csv_rows("PAIRED_DETECTION.csv",diffs)
    src,model,*_=setup()
    signal=.5*src.rotated_raw_attack(model,0)[0][50:110]
    eig=np.linalg.eigvals(model.A).real.max()
    np.testing.assert_allclose(signal[1:],eig*signal[:-1],rtol=1e-12)
    bias=[]
    for i in model.receiver_ids:
        g=model.G_lookup[0,i] @ signal[0,model.links[:,0]==i].sum(axis=0)
        F=model.F_lookup[0,i]
        rho=float(np.abs(np.linalg.eigvals(F)).max())
        assert rho < 1 and np.linalg.norm(g)>0
        bias.append(dict(receiver=int(i),rho=rho,forcing_norm=np.linalg.norm(g),
                         limit_norm=np.linalg.norm(np.linalg.solve(np.eye(2)-F/eig,g)),lambda_u=eig))
    csv_rows("BIAS_CERTIFICATE.csv",bias)
    export_worst_trial()
    csv_rows("FIG5_TRIAL_MSE.csv", [dict(scene=i, trial=j, **dict(zip(FUSION, attack[i,j])))
                                     for i in range(len(SCENES)) for j in range(base.SCENE_PATHS)])
    configure_plotting()
    detection_figure(rates,powers)
    saturation_mse = np.load(ROOT / "results/innovation_saturation_review/attack.npz")["mse"]
    saturation_mse_by_scene = saturation_mse.reshape(6, -1, saturation_mse.shape[-1])
    saturation_onset50_mse = saturation_mse_by_scene[[0, 2, 4]].mean(axis=(0, 1))
    saturation_trial_means = np.concatenate(
        [
            saturation_mse_by_scene[scene, :, onset:onset + 60].mean(axis=1)
            for scene, (_, onset) in enumerate(SCENES)
        ]
    )
    zhou_mse = zhou_attack_values
    curves["Saturation"] = saturation_onset50_mse
    zhou_trial_metrics = np.load(
        ROOT / "review_audit_20261210/zhou_multiplicative_adaptation/trial_fusion_metrics.npz"
    )
    curves["Zhou"] = zhou_trial_metrics["zhou_mse_time_by_scene"][[0, 2, 4]].mean(axis=(0, 1))
    zhou_mse = zhou_trial_metrics["zhou_attack_mean"]
    fusion_figure(curves, fusion_rows, attack, saturation_trial_means, zhou_mse)
    print("Generated tables, figure data, interval estimates and bias certificate.")


if __name__=="__main__":
    main()
