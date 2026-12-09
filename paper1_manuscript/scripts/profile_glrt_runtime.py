"""Measure the implemented causal GLRT cost for one monitored link."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BACKEND = Path(
    r"D:\paperlast-w5-frozen-b5d2bb9\paper1_watermark_early_detection_20261125"
)


def main(repetitions: int) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_unified_benchmark import setup, ROT

    _, model, _, _, _, _, _ = setup()
    sys.path.insert(0, str(BACKEND))
    import online_scores

    all_operators = online_scores.operators(model)
    # Time the four startup/full-window geometries for one sender separately.
    from matched_glrt import build_sender_geometry

    geometry_times = []
    for _ in range(20):
        start = time.perf_counter()
        for width, startup in all_operators:
            build_sender_geometry(model, int(model.links[0, 1]), startup, width)
        geometry_times.append(time.perf_counter() - start)
    one_link_operators = {
        key: (np.ascontiguousarray(blocks[:1]), np.ascontiguousarray(maps[:1]))
        for key, (blocks, maps) in all_operators.items()
    }
    rng = np.random.default_rng(20261210)
    packets = rng.standard_normal((1, 150, 1, 2))
    matrices = ROT[rng.choice([1, 2, 3], 150, p=[0.27, 0.46, 0.27]).cumsum() % 4][
        None, :, None
    ]

    # Build or load the C scorer before timing.
    online_scores.kernel()
    online_scores.matched(packets, matrices, one_link_operators, first=5)
    elapsed = []
    for _ in range(repetitions):
        start = time.perf_counter()
        result = online_scores.matched(packets, matrices, one_link_operators, first=5)
        elapsed.append(time.perf_counter() - start)
    if result.shape != (1, 150, 1):
        raise ValueError(f"Unexpected score shape: {result.shape}")

    scorer_bytes = sum(
        blocks.nbytes + maps.nbytes for blocks, maps in one_link_operators.values()
    )
    valid_decisions = 150 - 5
    median_seconds = statistics.median(elapsed)
    result = {
        "backend_source": str(BACKEND),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor(),
        "repetitions": repetitions,
        "geometry_precompute_seconds_median": statistics.median(geometry_times),
        "scored_packets_per_repetition": valid_decisions,
        "single_link_call_seconds_median": median_seconds,
        "single_link_call_seconds_p95": float(np.quantile(elapsed, 0.95)),
        "single_link_per_scored_packet_microseconds_median": median_seconds
        / valid_decisions
        * 1e6,
        "one_link_cached_geometry_bytes": int(scorer_bytes),
        "causal_candidates_per_full_window": 8,
        "possible_eight_key_no_repeat_words": 4 * 3**7,
        "enumerates_all_words_online": False,
        "timing_excludes_geometry_precomputation_and_c_compilation": True,
    }
    print(json.dumps(result, indent=2))
    (ROOT / "review_audit_20261210" / "glrt_runtime_profile.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=200)
    main(parser.parse_args().repetitions)
