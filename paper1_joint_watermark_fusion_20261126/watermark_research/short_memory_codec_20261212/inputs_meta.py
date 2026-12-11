"""Record exact frozen-code provenance and derived array identities."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    data=HERE/"inputs"/"frozen_arrays.npz"
    with np.load(data,allow_pickle=False) as arrays:
        summaries={name:dict(shape=list(arrays[name].shape),dtype=str(arrays[name].dtype),
                             sha256=hashlib.sha256(np.ascontiguousarray(arrays[name]).tobytes()).hexdigest())
                   for name in sorted(arrays.files)}
    refs=HERE.parent/"paperlast_working_copy"
    import subprocess
    branch="paper1-w5-single-gap-receiver-20261207"
    commit=subprocess.check_output(["git","-C",str(refs),"rev-parse",branch],text=True).strip()
    files={name:subprocess.check_output(["git","-C",str(refs),"show",commit+":"+name]) for name in (
       "paper1_joint_watermark_fusion_20261126/watermark_research/single_gap_receiver_20261207/experiment.py",
       "paper1_joint_watermark_fusion_20261126/watermark_research/single_gap_receiver_20261207/inputs/frozen_arrays.npz")}
    result=dict(source_commit=commit,source_paths={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
       local_source_hashes={name:sha(HERE/"inputs"/name) for name in ("frozen_arrays.npz","projection.c","original60.npy","w5_thresholds.csv")},
       original_attack=dict(
           loader_path="paper1_50node_tv_gate_theory_20261121/source_model.py",
           source_path="paper1_original50_source_20261121/source/simulation_revised_detection_metrics_complete_v2.py",
           source_sha256="2f4694e6180680ccd83ecc4ae60cb587b76276625c9d34c5946cfeca2d3e8a4a",
           fixture="load_model('unstable').attack; ticks 50:110; magnitude 6; original six edges"),
       original_W5_source_commit="b5d2bb9db633dc30a607a493ff4964fc30b9f5c3",
       review_scope="All estimator/decoder arrays are derived from the single-gap W5 validation's frozen arrays. The ACK and shared mypaper workspace was preserved.",
       arrays=summaries)
    (HERE/"provenance.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()
