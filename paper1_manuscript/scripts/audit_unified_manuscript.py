"""Check the compiled final manuscript against the unified trial records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=ROOT/"results/unified_half_amplitude_20261208"
DATA=ROOT/"results/final_phase_trials_20261208"


def records(name):
    with (DATA/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mse(v):
    return format(v,".4f" if v<1 else ".2f" if v<100 else ".1f")


def main(job):
    pdf=ROOT/f"{job}.pdf"
    pdf_text=subprocess.check_output(["pdftotext","-layout",str(pdf),"-"],encoding="utf-8")
    compact=" ".join(pdf_text.split())
    log=(ROOT/f"{job}.log").read_text(encoding="utf-8",errors="replace")
    aux=(ROOT/f"{job}.aux").read_text(encoding="utf-8")
    info=subprocess.check_output(["pdfinfo",str(pdf)])
    pages=int(re.search(rb"Pages:\s+(\d+)",info)[1])
    assert 10<=pages<=11, pages
    assert "??" not in pdf_text
    assert not re.search(r"undefined|multiply defined|Overfull \\[hv]box",log,re.I)
    sources=list((ROOT/"sections").glob("*.tex"))
    src="\n".join(p.read_text(encoding="utf-8") for p in sources)
    forbidden=re.compile(r"\bpaths?\b|\bpathwise\b|always.open|open gate|<[\w\\]+>|d[•·]",re.I)
    assert not forbidden.search(src+pdf_text), forbidden.search(src+pdf_text)
    assert not re.search(r"\d\.\d{5,}",src)
    assert src.count(r"\section{")==6 and src.count(r"\subsection{")==9
    assert not re.search(r"NumPy|holdout sets|saved receiver scores|common-G|Student Member|\b(W5|B0|P99)\b",src+pdf_text,re.I)
    order=list(dict.fromkeys(k for g in re.findall(r"\\citation\{([^}]+)\}",aux) for k in g.split(",")))
    nums={k:int(n) for k,n in re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)",aux)}
    assert [nums[k] for k in order]==list(range(1,35))
    intro=(ROOT/"sections/01_introduction.tex").read_text(encoding="utf-8")
    intro_order=list(dict.fromkeys(k for g in re.findall(r"\\cite\{([^}]+)\}",intro) for k in g.split(",")))
    assert [nums[k] for k in intro_order]==list(range(1,29))
    labels=dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{(\d+)\}",aux))
    for key,n in (("eq:estimator",4),("alg:online",1),("thm:whitened_information",2),
                  ("tab:early_detection",1),("tab:estimation_mse",2)):
        assert labels[key]==str(n),key
    for n,key in enumerate(("link_architecture","two_layer_geometry","network_topology","early_det","mean_fusion","worst_trial"),1):
        assert labels["fig:"+key]==str(n),key
    det_src=(ROOT/"sections/04_scanner_interface.tex").read_text(encoding="utf-8")
    proof=det_src.split(r"\begin{theorem}",1)[1].split(r"\end{proof}",1)[0]
    assert proof.count(r"W_L^\dagger")==3 and r"W_L^\top" not in proof
    assert r"\For{each time step $k\ge1$}" in det_src
    assert nums["miao2017coding"]==21
    assert re.search(r"\\newlabel\{sec:parity_problem\}\{\{2\.2\}",aux)
    bbl=(ROOT/f"{job}.bbl").read_text(encoding="utf-8")
    for doi in ("10.1109/ALLERTON.2009.5394956","10.1109/TCNS.2016.2573039","10.1109/TAC.2022.3171422"):
        assert "https://doi.org/"+doi+"}" in bbl and "doi:"+doi+"}" in bbl
    det=records("DETECTION.csv")
    fus=records("FUSION.csv")
    scatter=records("FIG5_TRIAL_MSE.csv")
    assert len(det)==8 and len(fus)==9 and len(scatter)==6144
    scat_values=np.array([[float(row[arm["method"]]) for arm in fus] for row in scatter])
    first_three=np.zeros((6,len(det),3))
    nominal_mse={}
    cal_receipt=json.loads((ORIGINAL/"RECEIPT.json").read_bytes())
    new_receipt=json.loads((DATA/"PHASE_RECEIPT.json").read_bytes())
    assert new_receipt["parent_protocol_sha256"]==digest(ORIGINAL/"PROTOCOL.json")==cal_receipt["protocol"]
    for folder,lock in ((ORIGINAL,cal_receipt),(DATA,new_receipt)):
        for name,expected in lock["npz_sha256"].items():
            assert digest(folder/name)==expected,name
    assert digest(ROOT/"scripts/check_periodic_phase.py")==new_receipt["source_sha256"]
    with np.load(ORIGINAL/"validation.npz") as v,np.load(DATA/"periodic_validation.npz") as pv:
        for i, row in enumerate(fus):
            nominal_mse[row["method"]]=(pv["nominal"] if row["method"]=="Periodic" else v["nominal"][:,i]).mean()
    onset_trials=[]
    recovery_trials=[]
    maximum=(-1,None,None)
    for scene in range(6):
        onset=(50,65)[scene%2]
        with np.load(ORIGINAL/f"scene_{scene}.npz") as data,np.load(DATA/f"periodic_scene_{scene}.npz") as per:
            err,hit=data["mse"],data["hits"]
            err[:,4],hit[:,3]=per["mse"],per["hits"]
            trial_means=err[:,:,onset:onset+60].mean(axis=2)
            np.testing.assert_allclose(scat_values[scene*1024:(scene+1)*1024],trial_means,atol=1e-12,rtol=0)
            first_three[scene]=np.maximum.accumulate(hit,axis=2).mean(axis=(0,3))
            if onset==50:
                onset_trials.append(err[:,:,52])
            recovery_trials.append(err[:,:,onset+60:].mean(axis=2))
            idx=trial_means[:,6].argmax()
            if trial_means[idx,6]>maximum[0]:
                maximum=(trial_means[idx,6],scene,int(idx))
    third=np.mean(onset_trials,axis=(0,1))
    rec=np.mean(recovery_trials,axis=(0,1))
    methods=[r["method"] for r in det]
    for i,row in enumerate(det):
        tau=float(row["threshold"])
        with np.load(ORIGINAL/"calibration.npz") as cal,np.load(ORIGINAL/"validation.npz") as val:
            c,v=cal["maxima"][:,i],val["maxima"][:,i]
        if row["method"]=="Periodic":
            with np.load(DATA/"periodic_calibration.npz") as cal,np.load(DATA/"periodic_validation.npz") as val:
                c,v=cal["maxima"],val["maxima"]
        assert tau==np.sort(c)[int(np.ceil((len(c)+1)*.95))-1]
        hits=int(np.count_nonzero(v>tau))
        ci=binomtest(hits,len(v)).proportion_ci()
        expected=[hits/len(v),first_three[:2,i,2].mean(),first_three[4:,i,2].mean(),first_three[:,i,2].mean()]
        np.testing.assert_allclose([float(row[k]) for k in ("far","zero","plus45","three_packet")],expected,atol=1e-13,rtol=0)
        assert ci.low<=.05<=ci.high and np.all(first_three[2:4,i,0]==1)
        assert " ".join([f"{tau:.2f}",*[f"{100*x:.2f}" for x in expected]]) in compact,row["method"]
    for i,row in enumerate(fus):
        expected=[third[i],scat_values[:,i].mean(),scat_values[:,i].max(),rec[i]]
        np.testing.assert_allclose([float(row[k]) for k in ("k52","attack_mean","attack_max","recovery")],expected,rtol=2e-13)
        assert " ".join(mse(x) for x in expected) in compact,row["method"]
        assert mse(nominal_mse[row["method"]])=="0.0490"
    selection=json.loads((DATA/"FIG6_SELECTION.json").read_bytes())
    assert (selection["scene"],selection["trial"])==maximum[1:]
    assert selection["iid_attack_window_mean"]==maximum[0]
    selected=records("FIG6_TRAJECTORY.csv")[selection["tick"]]
    assert float(selected["iid_min_score"])==selection["iid_score"]
    assert float(selected["iid_mse"])==selection["iid_peak_mse"]
    assert float(selected["weighted_mse"])==selection["weighted_at_iid_peak"]
    assert selection["iid_score"]<selection["iid_threshold"] and selection["weighted_accepted_links"]==0
    assert len({(int(r["scene"]),int(r["trial"])) for r in scatter})==6144
    link_rows=records("FIG6_LINKS.csv")
    culprit=[r for r in link_rows if r["method"]=="IID"
             and int(r["sender"])==selection["sender"]
             and int(r["receiver"])==selection["receiver"]
             and selection["key_constant_start"]<=int(r["tick"])<=selection["tick"]]
    assert len(culprit)==8 and all(int(r["key"])==0 for r in culprit)
    assert int(culprit[-1]["admitted"])==1
    for name in ("system_architecture","transition_topologies","network_topology",
                 "unified_detection","unified_fusion_mse","worst_iid_trial"):
        image_info=subprocess.check_output(["pdfinfo",str(ROOT/"figures"/(name+".pdf"))])
        assert int(re.search(rb"Pages:\s+(\d+)",image_info)[1])==1,name
    det_figure=subprocess.check_output(["pdftotext","-layout",str(ROOT/"figures/unified_detection.pdf"),"-"],encoding="utf-8")
    assert "True-onset bound (Prop. 3)" in det_figure and "33.33%" in det_figure
    fusion_figure=subprocess.check_output(["pdftotext","-layout",str(ROOT/"figures/unified_fusion_mse.pdf"),"-"],encoding="utf-8")
    assert all(v in fusion_figure for v in ("Mean","Max","Trials > 0.1"))
    assets=[pdf,ROOT/"main.tex",ROOT/"refs.bib",*sources,
            ROOT/"scripts/check_periodic_phase.py",ROOT/"scripts/export_worst_iid_trial.py",
            ROOT/"scripts/generate_worst_iid_trial.py",ROOT/"scripts/summarize_unified_benchmark.py",
            ROOT/"scripts/audit_unified_manuscript.py",DATA/"PHASE_RECEIPT.json",
            DATA/"THRESHOLDS.json",DATA/"FIG6_SELECTION.json",*DATA.glob("*.csv")]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in assets}
    result=dict(status="PASS",pages=pages,sections=6,subsections=9,figures=6,tables=2,
                first_citations=[nums[k] for k in order],unresolved=0,overfull=0,underfull=log.count("Underfull"),
                pseudoinverses_in_theorem2=3,verified_table_rows=17,verified_trial_points=int((scat_values>.1).sum()),
                scatter_counts={r["method"]:int((scat_values[:,i]>.1).sum()) for i,r in enumerate(fus)},
                periodic_threshold=new_receipt["threshold"],selected_iid_trial=selection,
                pdf_sha256=digest(pdf),artifact_sha256=hashes)
    (DATA/f"{job}_AUDIT.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"PASS: {pages} pages, 9 subsections, 34 references, 17 independent numerical row checks.")


if __name__=="__main__":
    options=argparse.ArgumentParser()
    options.add_argument("--job",default="main_2_3_7")
    main(options.parse_args().job)
