"""Rebuild constants and probability tables from the archived matrices only."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.special import erf
from scipy.stats import ncx2

HERE = Path(__file__).resolve().parent
ROT = np.asarray([[[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]],float)


def rows(name):
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gaussian_disk_probability(threshold, noncentrality):
    """Independent 2-D Gaussian disk integral, no noncentral-chi-square call."""
    radius = np.sqrt(threshold)
    mean = np.sqrt(noncentrality)
    def integrand(theta):
        x = radius*np.sin(theta)
        half_width = radius*np.cos(theta)
        return (np.exp(-0.5*(x-mean)**2)/np.sqrt(2*np.pi)
                * erf(half_width/np.sqrt(2))*radius*np.cos(theta))
    return quad(integrand,-np.pi/2,np.pi/2,epsabs=1e-250,epsrel=2e-10,limit=200)[0]


def main():
    margin_rows = rows("SENDER_MARGINS.csv")
    probability_rows = rows("PROBABILITY_BY_SENDER_DIRECTION.csv")
    run = json.loads((HERE/"RUN.json").read_text(encoding="utf-8"))
    if digest(HERE/"analyze_first3.py") != run["script_sha256"]:
        raise AssertionError("Analysis script changed since the recorded run")
    fixture_angles = (0.0,-45.0,45.0)
    gram_by_sender = {}
    max_gram_error = 0.0
    max_projection_error = 0.0
    max_cdf_relative_error = 0.0
    integral_count = 0
    with np.load(HERE/"FROZEN_GEOMETRY.npz") as geometry:
        for row in margin_rows:
            model = row["model"]
            sender = int(row["sender_zero_based"])
            edge = int(np.flatnonzero(geometry[f"{model}_links"][:,1]==sender)[0])
            key = f"{model}_e{edge}_"
            d = geometry[key+"D"]
            h = geometry[key+"H"]
            r = geometry[key+"R"]
            q = geometry[f"{model}_Q"]
            map_to_difference = np.kron(np.eye(7,8,k=1),np.eye(2))-np.kron(np.eye(7,8),d)
            covariance = (
                np.kron(np.eye(7),h@q@h.T+r+d@r@d.T)
                +np.kron(np.eye(7,k=1),-r@d.T)
                +np.kron(np.eye(7,k=-1),-d@r))
            lower = cholesky(covariance,lower=True)
            white = solve_triangular(lower,map_to_difference,lower=True)
            np.testing.assert_allclose(
                white.T@white,geometry[key+"W"].T@geometry[key+"W"],atol=1e-11,rtol=1e-11)
            gram_matrices = []
            mins, generalized, errors = [], [], []
            energy = np.eye(2)+d.T@d+(d@d).T@(d@d)
            for a,b,c in itertools.product(range(4),repeat=3):
                if a==b or b==c:
                    continue
                raw = np.vstack([np.zeros((10,2)),ROT[a],ROT[b]@d,ROT[c]@d@d])
                design = white@raw
                gram = design.T@design
                frozen_design = geometry[key+"W"]@raw
                max_gram_error = max(max_gram_error,float(np.max(np.abs(
                    gram-frozen_design.T@frozen_design))))
                projector = design@np.linalg.solve(gram,design.T)
                max_projection_error = max(max_projection_error,float(
                    np.linalg.norm(projector@design-design)))
                error_map = np.zeros((16,4))
                error_map[12:14,:2] = ROT[b]
                error_map[14:16,:2] = ROT[c]@d
                error_map[14:16,2:] = ROT[c]
                errors.append(np.linalg.svd(projector@white@error_map,compute_uv=False)[0])
                gram_matrices.append(gram)
                mins.append(np.sqrt(np.linalg.eigvalsh(gram)[0]))
                generalized.append(eigh(gram,energy,eigvals_only=True)[0])
            np.testing.assert_allclose(
                [min(mins),min(generalized),max(errors)],
                [float(row["m3_sigma_min"]),float(row["eta3_input_energy"]),
                 float(row["b3_projected_error_norm"])],atol=2e-11,rtol=2e-11)
            gram_by_sender[model,sender] = (gram_matrices,edge)
        for row in probability_rows:
            model = row["model"]
            sender = int(row["sender_zero_based"])
            gram,edge = gram_by_sender[model,sender]
            angle_index = fixture_angles.index(float(row["angle_degrees"]))
            v = geometry[f"{model}_fixture_first3"][angle_index,0,edge]
            lambdas = np.asarray([v@g@v for g in gram])
            np.testing.assert_allclose(lambdas.min(),
                float(row["lambda_registered_direction_worst_key"]),atol=1e-9,rtol=1e-11)
            tau = float(row["threshold"])
            expected = float(row["miss_upper_registered_direction_worst_key"])
            if expected > 1e-240:
                integral = gaussian_disk_probability(tau,float(lambdas.min()))
                relative = abs(integral-expected)/expected
                max_cdf_relative_error = max(max_cdf_relative_error,relative)
                if relative > 1e-8:
                    raise AssertionError(("Gaussian disk CDF",relative,expected,integral))
                integral_count += 1
            np.testing.assert_allclose(np.mean(ncx2.cdf(tau,2,lambdas)),
                float(row["miss_upper_uniform_key_average"]),atol=1e-50,rtol=2e-10)
    artifacts = [path for path in HERE.iterdir()
                 if path.suffix in (".csv",".npz") or path.name in ("RUN.json","REPORT_CORRECTION.json")]
    receipt = {
        "status":"PASS_independent_archived_matrix_and_probability_reconstruction",
        "does_not_import_frozen_receiver":True,
        "matrices_rebuilt":432,
        "maximum_gram_error":max_gram_error,
        "maximum_projection_error":max_projection_error,
        "noncentral_cdf_independent_gaussian_integrals":integral_count,
        "maximum_cdf_relative_error":max_cdf_relative_error,
        "script_sha256":digest(Path(__file__)),
        "input_and_output_hashes":{path.name:digest(path) for path in sorted(artifacts)},
    }
    (HERE/"VERIFY.json").write_text(
        json.dumps(receipt,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
