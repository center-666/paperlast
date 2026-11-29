"""Export the exact W5 path-0 A/C/D matrix-index schedules for audit."""
import csv
from pathlib import Path

import numpy as np

import run_baldoni_w5_development as dev
import rotation_markov as markov
import experiment as exp

OUT = Path(__file__).resolve().parent


def main():
    model = exp.old.backend("unstable")[1]
    senders = model.links[:, 1]
    c_key, c_schedule = dev.key_schedule(1, 0, 0, 2, 0, senders, 6)
    d_key, d_schedule = dev.key_schedule(1, 0, 0, 2, 0, senders, 4)
    if not np.array_equal(c_schedule["p"], d_schedule["p"]):
        raise AssertionError("C/D p schedule differs")
    if not np.array_equal(c_schedule["n"], d_schedule["n"]):
        raise AssertionError("C/D n schedule differs")
    _, _, _, _, uniforms, _ = markov.streams(1, 16, 0, 0, 0, 2)
    _, a_code = markov.quarter_keys(uniforms, True)
    rows = []
    for tick in range(150):
        block = tick // 5
        for edge, sender in enumerate(senders):
            c_index = int(c_schedule["code"][0, tick, edge])
            d_index = int(d_schedule["code"][0, tick, edge])
            a_index = int(a_code[0, tick, sender])
            rows.append({"path_id": 0, "W5_model": "unstable", "scene": 0,
                         "tick_zero_based": tick, "onset": 50, "stop_exclusive": 110,
                         "edge": edge, "sender": int(sender),
                         "p_block_zero_based": block,
                         "p": int(c_schedule["p"][0, block, edge]),
                         "n": int(c_schedule["n"][0, tick, edge]),
                         "C_sequence_mod_6": c_index,
                         "C_matrix": str(c_key[0, tick, edge].astype(int).tolist()),
                         "D_sequence_mod_4": d_index,
                         "D_matrix": str(d_key[0, tick, edge].astype(int).tolist()),
                         "A_no_repeat_state": a_index,
                         "A_matrix": str(markov.ROT[a_index].astype(int).tolist()),
                         "C_D_share_p_and_n": True})
    out = OUT / "BALDONI_W5_SAMPLE_SCHEDULE_TRACE.csv"
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, "rows", len(rows))


if __name__ == "__main__":
    main()
