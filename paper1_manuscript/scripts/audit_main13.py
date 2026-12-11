"""Verify data arithmetic, provenance, prose requirements, and PDF structure."""

import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/main13"


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def prose_words(source):
    source=re.sub(r"\\cite\{[^}]+\}","",source)
    source=re.sub(r"\$[^$]*\$","",source)
    source=re.sub(r"\\[A-Za-z]+\{[^}]*\}","",source)
    source=re.sub(r"\\[A-Za-z]+","",source)
    return re.findall(r"\b[A-Za-z]+(?:[-'][A-Za-z]+)*\b",source)


def main():
    pdf=ROOT/"main_2_3_13.pdf"
    text=subprocess.check_output(["pdftotext","-layout",str(pdf),"-"],encoding="utf-8")
    info=subprocess.check_output(["pdfinfo",str(pdf)],encoding="utf-8",errors="replace")
    aux=(ROOT/"main_2_3_13.aux").read_text(encoding="utf-8")
    log=(ROOT/"main_2_3_13.log").read_text(encoding="utf-8",errors="replace")
    source_paths=[ROOT/"main.tex",*(ROOT/"sections").glob("*.tex")]
    sources="\n".join(p.read_text(encoding="utf-8") for p in source_paths)
    supplement=ROOT/"supplement_main_2_3_13.pdf"
    supplement_text=subprocess.check_output(["pdftotext","-layout",str(supplement),"-"],encoding="utf-8")
    supplement_source=(ROOT/"supplement_main_2_3_13.tex").read_text(encoding="utf-8")
    supplement_log=(ROOT/"supplement_main_2_3_13.log").read_text(encoding="utf-8",errors="replace")
    abstract=(ROOT/"sections/00_abstract.tex").read_text(encoding="utf-8").split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    intro=(ROOT/"sections/01_introduction.tex").read_text(encoding="utf-8").split(r"\textit{Notation.}")[0]
    banned=r"entropy|bits/step|anisotropy|ablation|archived|old scalar|\bcomparator\b|\bmanifest\b"
    violations=re.findall(banned,sources+"\n"+text+supplement_source+supplement_text,flags=re.I)
    assert not violations,violations
    assert "??" not in text
    assert "??" not in supplement_text
    theorem_source=(ROOT/"sections/04_scanner_interface.tex").read_text(encoding="utf-8")
    theorem_source=theorem_source.split(r"\label{thm:whitened_information}",1)[1].split(r"\end{proof}",1)[0]
    assert not re.search(r"C_\\ell\s*W_L\^\\top",theorem_source)
    assert r"C_\ell W_L^\dagger" in theorem_source
    assert not re.search(r"undefined|multiply defined|Overfull \\hbox",log,flags=re.I)
    assert not re.search(r"undefined|multiply defined|Overfull \\hbox",supplement_log,flags=re.I)
    print("Word counts",len(prose_words(abstract)),len(prose_words(intro)))
    assert 1200<=len(prose_words(intro))<=1350,len(prose_words(intro))
    assert 140<=len(prose_words(abstract))<=175,len(prose_words(abstract))
    order=list(dict.fromkeys(k for group in re.findall(r"\\citation\{([^}]+)\}",aux) for k in group.split(",")))
    numbering={k:int(v) for k,v in re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)",aux)}
    assert [numbering[k] for k in order]==list(range(1,35))
    bib=(ROOT/"refs.bib").read_text(encoding="utf-8")
    bib_keys=re.findall(r"@\w+\{([^,]+),",bib)
    assert set(bib_keys)==set(order)
    assert "TCMS" not in bib
    for key,volume in (("gallo2025switching","177"),("huang2026partial","184")):
        entry=bib.split("{"+key+",",1)[1].split("\n}",1)[0]
        assert re.search(r"volume\s*=\s*\{"+volume+r"\}",entry)
    labels=dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}",aux))
    assert labels["prop:detection_probability"]=="1"
    assert labels["prop:gate_uniform"]=="3"
    assert labels["thm:whitened_information"]=="2"
    normalized=" ".join(text.split())
    detection=rows(OUT/"DETECTION.csv")
    fusion=rows(OUT/"FUSION.csv")
    for r in detection:
        directions=[float(r[k]) for k in ("zero","minus45","plus45")]
        assert abs(sum(directions)/3-float(r["overall"]))<1e-12,r
        values=[f'{float(r["threshold"]):.2f}',*[f'{100*float(r[k]):.2f}' for k in ("far","zero","minus45","plus45","overall")]]
        assert " ".join(values) in normalized,(r["method"],values)
    for r in fusion:
        values=[format(float(r[k]),".4f" if float(r[k])<1 else ".2f" if float(r[k])<100 else ".1f") for k in ("k52","attack_mean","attack_max","recovery")]
        assert " ".join(values) in normalized,(r["method"],values)
    # Independent reconstruction of the periodic table row from its one-phase protocol.
    periodic=ROOT/"results/final_phase_trials_20261208"
    rate=[]; errors=[]
    for s in range(6):
        onset=(50,65)[s%2]
        with np.load(periodic/f"periodic_scene_{s}.npz") as data:
            rate.append(np.maximum.accumulate(data["hits"],axis=1)[:,2].mean())
            errors.extend(data["mse"][:,onset:onset+60].mean(axis=1))
    r=next(r for r in detection if r["method"]=="Periodic")
    assert np.isclose(np.mean(rate),float(r["overall"]))
    r=next(r for r in fusion if r["method"]=="Periodic")
    assert np.isclose(np.mean(errors),float(r["attack_mean"]))
    assert np.isclose(np.max(errors),float(r["attack_max"]))
    # Weighted calibration and independent FAR are read from the new run.
    with np.load(ROOT/"results/weighted_045_main13/calibration.npz") as d:
        v=np.sort(d["maxima"])
        threshold=float(v[int(np.ceil(0.95*(len(v)+1)))-1])
    with np.load(ROOT/"results/weighted_045_main13/validation.npz") as d:
        far=float((d["maxima"]>threshold).mean())
    r=next(r for r in detection if r["method"]=="Weighted")
    assert threshold==float(r["threshold"])
    assert far==float(r["far"])
    # Reconstruct the two-state contrast using its link indicators and early errors.
    two_rates=[]; weighted_rates=[]; two_mse=[]; weighted_mse=[]
    for scene in range(6):
        onset=(50,65)[scene%2]
        with np.load(ROOT/f"results/two_state_main13/scene_{scene}.npz") as d:
            two_rates.append(np.maximum.accumulate(d["hits"],axis=1)[:,2].mean())
            two_mse.append(d["early_mse"].mean())
        with np.load(ROOT/f"results/weighted_045_main13/scene_{scene}.npz") as d:
            weighted_rates.append(np.maximum.accumulate(d["hits"],axis=1)[:,2].mean())
            weighted_mse.append(d["mse"][:,onset:onset+3].mean())
    two=json.loads((ROOT/"results/two_state_main13/SUMMARY.json").read_bytes())
    assert np.isclose(np.mean(two_rates)-np.mean(weighted_rates),two["two_minus_weighted"])
    assert np.isclose(np.mean(two_mse),two["two_state_early_mse"])
    assert np.isclose(np.mean(weighted_mse),two["weighted_early_mse"])
    for value in (f'{100*np.mean(two_rates):.2f}%',f'{100*np.mean(weighted_rates):.2f}%',
                  f'{np.mean(two_mse):.5f}',f'{np.mean(weighted_mse):.5f}'):
        assert value in text,value
    # Supplement S2 is generated from the retained amplitude results.
    supp_normalized=" ".join(supplement_text.split())
    for r in rows(ROOT/"review_audit_20261210/amplitude_trial_rates.csv"):
        values=[f'{100*float(r[k]):.2f}%' for k in ("zero","minus45","plus45")]
        assert " ".join(values) in supp_normalized,values
    refs_page=next(i+1 for i,page in enumerate(text.split("\f")) if re.search(r"(?m)^\s*References\s+",page))
    figure_pages={}
    for i,page in enumerate(text.split("\f"),1):
        for n in re.findall(r"Figure[^\d\n]*(\d+):",page):
            figure_pages[n]=i
    assert set(figure_pages)==set(map(str,range(1,8))),figure_pages
    assert max(figure_pages.values())<=refs_page
    assert not re.search(r"Figure[^\d\n]*(\d+):",text.split("References",1)[1])
    assert "Orthogonal Switching Watermarks with Guaranteed Residual Margins for Distributed State Estimation" in " ".join(info.split())
    report=dict(status="PASS",pages=int(re.search(r"Pages:\s*(\d+)",info)[1]),sections=6,
                figures=7,tables=2,references=len(order),first_use_numbers=[numbering[k] for k in order],
                no_orphan_entries=True,abstract_word_count=len(prose_words(abstract)),introduction_word_count=len(prose_words(intro)),
                banned_terms=violations,table1_direction_means_checked=9,table2_numeric_rows_checked=11,
                overfull_hboxes=0,underfull_boxes=log.count("Underfull"),
                reference_start_page=refs_page,figure_pages=figure_pages,
                revised_weighted_probability=0.45,weighted_threshold=threshold,weighted_validation_far=far,
                two_state_rate=float(np.mean(two_rates)),two_minus_four_state=two["two_minus_weighted"],
                supplement_pages=int(re.search(r"Pages:\s*(\d+)",subprocess.check_output(["pdfinfo",str(supplement)],encoding="utf-8",errors="replace"))[1]),
                supplement_amplitude_rows_checked=6,
                supplement_pdf_sha256=hashlib.sha256(supplement.read_bytes()).hexdigest(),
                main_pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    (OUT/"FINAL_AUDIT.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
