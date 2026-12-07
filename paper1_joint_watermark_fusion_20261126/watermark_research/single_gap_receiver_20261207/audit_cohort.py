"""Reproduce the first holdout after the startup correction, including excess FWER."""
from pathlib import Path
import json
import tempfile
import shutil
import experiment as ex
import summarize as summary
from coverage import HERE

def main():
    with tempfile.TemporaryDirectory(dir=HERE.parent,prefix="w5_audit_") as tmp:
        work=Path(tmp)
        ex.HERE=work
        # Domains 120/140 used identical calibrated thresholds and the corrected scanner.
        # Restrict the historical reproduction to the two evaluated cohorts.
        ex.P["roles"]["healthy_evaluation"]=120
        ex.P["roles"]["attack_confirmation"]=140
        ex.P["healthy_evaluation_paths"]=2048
        shutil.copyfile(HERE/"first_holdout"/"thresholds_used.csv",work/"thresholds.csv")
        for role in ("healthy_evaluation","attack_confirmation"):
            ex.evaluation(role)
        shutil.copyfile(HERE/"attack_development.csv",work/"attack_development.csv")
        summary.HERE=work
        summary.main()
        folder=HERE/"first_holdout"
        folder.mkdir(exist_ok=True)
        for name in ("healthy_evaluation.csv","attack_confirmation.csv","summary.csv","paired_contrasts.csv","detection_changes.csv"):
            shutil.copyfile(work/name,folder/name)
        (folder/"seeds.json").write_bytes((json.dumps(dict(health=120,attack=140,healthy_paths=2048,
            attack_paths_per_scene=512,calibration_domain=10,protocol="first holdout after startup fix"),indent=2)+"\n").encode())

if __name__=="__main__":
    main()
