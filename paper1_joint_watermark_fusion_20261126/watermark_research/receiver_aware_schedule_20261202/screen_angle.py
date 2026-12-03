"""Screen codebook angle and opposite-transition probability on frozen geometry."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / "first3_receiver_theory_20261129" / "FROZEN_GEOMETRY.npz"
WORDS = np.asarray([(a, b, c) for a, b, c in itertools.product(range(4), repeat=3)
                    if a != b and b != c])
A, B, C = WORDS.T
ENTROPY_MAX = np.log2(3)
ENTROPY_LOSS = 0.05
EDGE_FLOOR = 0.05


def entropy(p: float) -> float:
    q = (1.0-p)/2
    return float((-xlogy(p, p) - 2*xlogy(q, q))/np.log(2))


def rotation(angle: float) -> np.ndarray:
    radians = np.deg2rad(angle)
    return np.array([[np.cos(radians), -np.sin(radians)],
                     [np.sin(radians), np.cos(radians)]])


def policy(p: float) -> np.ndarray:
    matrix = np.zeros((4, 4))
    for state in range(4):
        matrix[state, (state+2) % 4] = p
        matrix[state, (state+1) % 4] = (1-p)/2
        matrix[state, (state+3) % 4] = (1-p)/2
    return matrix


def prepare_sender(geometry, edge, codebook):
    prefix = f"unstable_e{edge}_"
    d, w = geometry[prefix+"D"], geometry[prefix+"W"]
    d2 = d@d
    energy = np.eye(2) + d.T@d + d2.T@d2
    ev, evec = np.linalg.eigh(energy)
    inverse_root = (evec / np.sqrt(ev)) @ evec.T
    grams = []
    for a,b,c in WORDS:
        raw = np.vstack((np.zeros((10,2)), codebook[a],
                         codebook[b]@d, codebook[c]@d2))
        design = w@raw
        g = design.T@design
        grams.append(inverse_root@g@inverse_root)
    margin = min(
        float(np.linalg.svd(codebook[b]@d-d@codebook[a],compute_uv=False)[-1])
        for a in range(4) for b in range(4) if a!=b
    )
    return margin, np.asarray(grams)


def schedule_probabilities(pvalues):
    matrices = np.zeros((len(pvalues),4,4))
    for state in range(4):
        matrices[:,state,(state+2)%4] = pvalues
        matrices[:,state,(state+1)%4] = (1-pvalues)/2
        matrices[:,state,(state+3)%4] = (1-pvalues)/2
    return matrices[:,A,B]*matrices[:,B,C]/4


def main():
    lower = brentq(lambda p: entropy(p)-(ENTROPY_MAX-ENTROPY_LOSS),
                   EDGE_FLOOR,1/3)
    upper = brentq(lambda p: entropy(p)-(ENTROPY_MAX-ENTROPY_LOSS),
                   1/3,1-2*EDGE_FLOOR)
    pvalues = np.linspace(lower,upper,1601)
    word_probabilities = schedule_probabilities(pvalues)
    records = []
    with np.load(GEOMETRY) as geometry:
        links = geometry["unstable_links"]
        for phi in np.arange(30.0,150.0001,1.0):
            rphi = rotation(phi)
            codebook = np.stack((np.eye(2),rphi,-np.eye(2),-rphi))
            senders = [prepare_sender(geometry,edge,codebook)
                       for edge in range(len(links))]
            margins = np.asarray([item[0] for item in senders])
            infos = np.stack([
                np.linalg.eigvalsh(np.einsum("pw,wij->pij",word_probabilities,grams))[:,0]
                for _,grams in senders
            ],axis=1)
            worst_info = infos.min(axis=1)
            best = int(np.argmax(worst_info))
            records.append({
                "phi_degrees":float(phi),
                "worst_two_packet_margin":float(margins.min()),
                "worst_two_packet_margin_sender":int(links[int(margins.argmin()),1]),
                "maximum_senderwise_two_packet_margin":float(margins.max()),
                "maximum_two_packet_margin_sender":int(links[int(margins.argmax()),1]),
                "best_common_opposite_probability":float(pvalues[best]),
                "best_common_entropy_bits":entropy(float(pvalues[best])),
                "worst_sender_three_packet_information":float(worst_info[best]),
                "receiver_aware_info_each_sender":infos[best].tolist(),
            })
    ref = next(row for row in records if row["phi_degrees"]==90)
    for row in records:
        row["margin_ratio_to_phi90_worst_sender"] = row["worst_two_packet_margin"]/ref["worst_two_packet_margin"]
        row["information_ratio_to_phi90"] = row["worst_sender_three_packet_information"]/ref["worst_sender_three_packet_information"]
        row["meets_90pct_margin_constraint"] = row["margin_ratio_to_phi90_worst_sender"] >= 0.90-1e-12
    feasible = [row for row in records if row["meets_90pct_margin_constraint"]]
    best = max(feasible,key=lambda row:row["worst_sender_three_packet_information"])
    with (HERE/"ANGLE_GRID.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    result={
        "geometry_sha256":hashlib.sha256(GEOMETRY.read_bytes()).hexdigest(),
        "phi_grid_degrees":[30.0,150.0,1.0],
        "entropy_rate_floor_bits_per_step":ENTROPY_MAX-ENTROPY_LOSS,
        "minimum_allowed_transition_probability":EDGE_FLOOR,
        "two_packet_margin_constraint":"at least 90% of the minimum actual-W5 sender margin at phi=90 degrees",
        "phi90_reference":ref,
        "best_grid_point":best,
        "feasible_angles":[row["phi_degrees"] for row in feasible],
        "all_angles":records,
    }
    (HERE/"ANGLE_GRID.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"p_feasible_interval":[lower,upper],
                      "phi90":ref,"best":best,
                      "best_angles":result["feasible_angles"]},indent=2))


if __name__=="__main__":
    main()
