"""Load the two frozen development policies and the W5 receiver without writing upstream."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "receiver_aware_schedule_20261202"
sys.path.insert(0, str(DEV))
import run_angle_development as dev
sys.path.insert(0, str(dev.W5_STUDY))
import study_transfer as study
import numpy as np

source, model, generate, estimate, ops = study.exp.old.backend("unstable")
receivers, senders = model.links.T
nodes = np.unique(receivers)
node_index = np.searchsorted(nodes, receivers)
policies, books, _ = dev.codes_and_codebooks(DEV / "ANGLE_POLICIES.json", senders)
names = ["IID", "uniform", "weighted"]
book = books["uniform_phi90"]
summary = json.loads((DEV / "development_phi80/DEVELOPMENT_SUMMARY.json").read_bytes())
archive = DEV / "development_phi80/DEVELOPMENT_PATHS.npz"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_inputs():
    import subprocess
    assert subprocess.check_output(["git", "-C", dev.W5_ROOT, "rev-parse", "HEAD"], text=True).strip() == dev.W5_COMMIT
    assert digest(archive) == summary["path_archive_sha256"]
    for path, key in [(dev.__file__, "runner"), (DEV / "ANGLE_POLICIES.json", "policies"),
                      (study.__file__, "frozen_transfer_study"), (study.exp.HERE / "projection.c", "frozen_projection"),
                      (study.exp.__file__, "frozen_experiment")]:
        assert digest(path) == summary["source_hashes"][key]

def keys(uniforms, arm):
    draws = uniforms[:, :, senders]
    if arm == 0:
        return (4 * draws).astype(np.uint8)
    return dev.sample_codes(draws, policies[dev.ARMS[arm - 1]])

def write_rows(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def squared(x):
    return np.sum(x*x, axis=-1)

