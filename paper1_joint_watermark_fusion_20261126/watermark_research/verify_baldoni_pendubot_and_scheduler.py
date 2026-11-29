"""Verify Baldoni's Pendubot codebook and p-ramp recurrence before W5 transfer."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PDF = Path(r"C:\Users\zhongxin\Zotero\storage\F4ST4MBM")
EXPECTED = [
    [[0, 1], [1, 0]],
    [[0, -1], [-1, 0]],
    [[0, 1], [-1, 0]],
    [[0, -1], [1, 0]],
    [[1, 0], [0, -1]],
    [[-1, 0], [0, 1]],
]
TABLE_2 = {
    1: [5, 8, 13, 21, 34, 11, 1, 12, 13, 25, 38],
    2: [6, 9, 13, 19, 28, 41, 16, 0, 41, 13, 13],
    3: [7, 10, 14, 19, 26, 36, 6, 25, 7, 43, 5],
    4: [8, 11, 15, 20, 26, 34, 1, 16, 36, 18, 8],
    5: [9, 12, 16, 21, 27, 34, 43, 11, 27, 4, 31],
    6: [10, 13, 17, 22, 28, 35, 43, 9, 22, 39, 17],
    7: [11, 14, 18, 23, 29, 36, 0, 9, 20, 34, 8],
    8: [12, 15, 19, 24, 30, 37, 1, 10, 20, 32, 3],
    9: [13, 16, 20, 25, 31, 38, 2, 11, 21, 32, 1],
    10: [14, 17, 21, 26, 32, 39, 3, 12, 22, 33, 1],
}
PUBLISHED_P = [418, 721, 1, 303, 147, 93, 187, 346, 397, 539,
               420, 686, 205, 879, 28, 671, 418, 559, 141, 199]
N_RANGE = (0, 999)  # Local adaptation because Baldoni does not specify an n range.
P_RANGE = (1, 1000)  # Pendubot experiment explicitly uses this p range.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed_permutations_2d():
    for permutation in ((0, 1), (1, 0)):
        for signs in itertools.product((-1, 1), repeat=2):
            matrix = np.zeros((2, 2), dtype=int)
            matrix[np.arange(2), permutation] = signs
            yield matrix


def pendubot_feasible_codebook():
    A = np.array([[1.001, 0.005, 0., 0.],
                  [0.350, 1.001, -0.135, 0.],
                  [-0.001, 0., 1.001, 0.005],
                  [-0.375, -0.001, 0.590, 1.001]])
    C = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.]])
    eigenvalues, eigenvectors = np.linalg.eig(A)
    unstable = [eigenvectors[:, index].real / np.linalg.norm(eigenvectors[:, index].real)
                for index, value in enumerate(eigenvalues) if abs(value) > 1. + 1e-10]
    records = []
    feasible = []
    for matrix in signed_permutations_2d():
        ratios = []
        for vector in unstable:
            output = C @ vector
            ratio = abs(float(output.T @ matrix @ output)) / (
                np.linalg.norm(matrix @ output) * np.linalg.norm(output))
            ratios.append(ratio)
        accepted = bool(unstable) and all(abs(value - 1.) > 1e-10 for value in ratios)
        records.append({"matrix": matrix.tolist(), "normalized_absolute_inner_products": ratios,
                        "accepted_by_source_predicate": accepted})
        if accepted:
            feasible.append(matrix.tolist())
    if {json.dumps(matrix) for matrix in feasible} != {json.dumps(matrix) for matrix in EXPECTED}:
        raise AssertionError(f"Pendubot codebook mismatch: {feasible}")
    feasible = EXPECTED.copy()
    return eigenvalues, unstable, records, feasible


def p_ramp_values(p, m, count):
    """Equation (10) with the paper's p+3 origin shift and p-ramp prefix.

    Table 2 gives the post-shift prefix for m=44. It is p+4 plus increments
    3,4,...,p+2 before the standard recurrence takes over. This explicit
    representation reproduces every printed Table-2 cell for p=1..10.
    """
    values = [(p + 4 + index * (index + 5) // 2) % m
              for index in range(min(p + 1, count))]
    while len(values) < count:
        n = len(values)
        values.append((values[n - 1] + values[n - p - 1]) % m)
    return values


def main():
    pdfs = list(PDF.glob("*.pdf"))
    if len(pdfs) != 1:
        raise FileNotFoundError(f"Expected one Zotero PDF in {PDF}, found {len(pdfs)}")
    pdf = pdfs[0]
    eigenvalues, unstable, matrix_checks, feasible = pendubot_feasible_codebook()
    matrix_array = np.asarray(feasible, dtype=float)
    identity = np.broadcast_to(np.eye(2), (len(matrix_array), 2, 2))
    np.testing.assert_array_equal(matrix_array @ matrix_array.transpose(0, 2, 1), identity)
    probe = np.array([[.6386, -.7695], [-.2267, .6639], [-.4620, .7891],
                      [.0999, -.7481]], dtype=float)
    encoded = np.einsum("mij,tj->mti", matrix_array, probe)
    decoded = np.einsum("mji,mtj->mti", matrix_array, encoded)
    np.testing.assert_allclose(decoded, np.broadcast_to(probe, decoded.shape), rtol=0, atol=2e-15)
    np.testing.assert_allclose(np.sum(encoded**2, axis=-1),
                               np.broadcast_to(np.sum(probe**2, axis=-1), (len(matrix_array), len(probe))),
                               rtol=0, atol=2e-15)
    table_checks = []
    for p, expected in TABLE_2.items():
        actual = p_ramp_values(p, 44, len(expected))
        if actual != expected:
            raise AssertionError((p, actual, expected))
        table_checks.append({"p": p, "n": list(range(len(expected))), "actual": actual,
                             "matches_printed_table_2": True})
    # Figure 4's p=6,m=4 two origin shifts show a 0,1,2,3 ramp at each origin.
    # The one-origin p-ramp begins with the encoded prefix reproduced by Table 2.
    rng = np.random.default_rng(np.random.SeedSequence([20261129, 9374424, 1]))
    p_schedule = PUBLISHED_P
    n_schedule = rng.integers(N_RANGE[0], N_RANGE[1] + 1, size=100).tolist()
    trace = []
    for tick, n in enumerate(n_schedule):
        p_slot = tick // 5
        p = p_schedule[p_slot]
        value = p_ramp_values(p, len(feasible), n + 1)[n]
        trace.append({"tick_zero_based": tick, "pendubot_instant_one_based": tick + 1,
                      "p_refresh_block_zero_based": p_slot,
                      "p": p, "n": n, "p_sequence_mod_6": value,
                      "matrix_index_zero_based": value,
                      "matrix": feasible[value]})
    with (OUT / "BALDONI_PENDUBOT_MATRIX_CHECK.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matrix_checks[0]), lineterminator="\n")
        writer.writeheader()
        for row in matrix_checks:
            writer.writerow({"matrix": json.dumps(row["matrix"]),
                             "normalized_absolute_inner_products": json.dumps(row["normalized_absolute_inner_products"]),
                             "accepted_by_source_predicate": row["accepted_by_source_predicate"]})
    with (OUT / "BALDONI_TABLE2_CHECK.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table_checks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_checks)
    with (OUT / "BALDONI_PENDUBOT_RANDOM_SCHEDULE.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trace)
    outputs = ("BALDONI_PENDUBOT_MATRIX_CHECK.csv", "BALDONI_TABLE2_CHECK.csv",
               "BALDONI_PENDUBOT_RANDOM_SCHEDULE.csv")
    report = {"status": "PASS_pendubot_matrix_and_table2_regression",
              "paper_pdf_sha256": sha(pdf), "paper_pdf_zotero_storage_name": pdf.name,
              "paper_pdf_bytes": pdf.stat().st_size,
              "pendubot_A_eigenvalues": [[float(v.real), float(v.imag)] for v in eigenvalues],
              "unstable_eigenvector_count": len(unstable),
              "signed_permutation_universe_size": 8,
              "feasible_matrix_count": len(feasible), "feasible_matrices_paper_order": feasible,
              "matrix_orthogonality_max_abs_error": float(np.max(np.abs(
                  matrix_array @ matrix_array.transpose(0, 2, 1) - identity))),
              "matrix_health_roundtrip_max_abs_error": float(np.max(np.abs(
                  decoded - np.broadcast_to(probe, decoded.shape)))),
              "matrix_energy_max_abs_error": float(np.max(np.abs(
                  np.sum(encoded**2, axis=-1) -
                  np.broadcast_to(np.sum(probe**2, axis=-1), (len(matrix_array), len(probe)))))),
              "matrix_predicate":"For each unstable eigenvector xi, |(Cxi)^T Phi(Cxi)|/(||Phi(Cxi)||2 ||Cxi||2) != 1.",
              "table_2_rows_exactly_matched": len(table_checks),
              "origin_rule":"Table-2 post-shift sequence begins at the p-ramp prefix; after index p use Fp(n)=Fp(n-1)+Fp(n-p-1) modulo m.",
              "p_schedule_source":"The 20 p values printed in the Pendubot experiment, each held for five instants.",
              "n_range_source":"Not specified in the source. Local adaptation locked here to discrete uniform integers [0,999] before W5 performance evaluation.",
              "n_random_seed":[20261129,9374424,1],
              "schedule_ticks":len(trace), "p_refresh_interval":5,
              "outputs_sha256":{name: sha(OUT / name) for name in outputs}}
    (OUT / "BALDONI_PENDUBOT_VERIFICATION.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
