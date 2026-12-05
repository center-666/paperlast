"""Hash all final-closure inputs, scripts, and outputs into a reproducibility receipt."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).parent
CONF=HERE.parent/"directional_confirmation_20261205"
RESEARCH=HERE.parent
BACKEND=Path("D:/paperlast-w5-frozen-b5d2bb9")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    outputs=[p for p in HERE.iterdir() if p.is_file() and p.name not in ("FINAL_CLOSURE_RECEIPT.json","make_receipt.py")]
    inputs=[CONF/"locked_inputs.json",CONF/"new_paths.npz",CONF/"run_receipt.json",
            RESEARCH/"soft_fusion/split.csv",RESEARCH/"development_records.npz",
            RESEARCH/"directional_fusion/projection.py",
            RESEARCH/"compensation_deepening/receiver.py",
            BACKEND/"paper1_watermark_early_detection_20261125/comparators/projection.c"]
    doc=dict(
        screening_commit="ef601ced7e99b236c7a35cef38820216e16e7c65",
        frozen_backend_commit="b5d2bb9db633dc30a607a493ff4964fc30b9f5c3",
        frozen_rule=dict(opposite_probability=0.4605400092554434,alarm=22.420484007803218,
                         protection_ratio=0.4,scalar_gate=3.841,rho_max=4.,minimum_template_length=2),
        evaluated_path_manifest="locked_inputs.json",
        no_core_source_mutations=True,
        inputs={str(p):sha(p) for p in inputs},
        outputs={p.name:sha(p) for p in outputs},
        scripts={p.name:sha(p) for p in HERE.glob("*.py") if p.name!="make_receipt.py"},
        paired_bootstrap_replicates=20000,
        synthetic_single_link_bootstrap_replicates=10000,
        path_roots=dict(confirmation=[20261205,1787941587,80297355,867],
                        packet_loss=[20261205,1787941587,80297355,867,5],
                        synthetic_ladder=[20261205,91,731]))
    dest=HERE/"FINAL_CLOSURE_RECEIPT.json"
    dest.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
    print(sha(dest),len(outputs))
if __name__=="__main__":main()
