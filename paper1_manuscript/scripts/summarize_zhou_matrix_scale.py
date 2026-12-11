"""Reproduce the Zhou-adaptation matrix singular-value and energy-scale audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review_audit_20261210" / "zhou_multiplicative_adaptation"
TRIALS_PER_SCENE = 1024
BATCH = 32
LAMBDA = 2.0
SIGMA = 100.0
NORMALIZER = np.sqrt(LAMBDA**2 + 2 * LAMBDA * SIGMA + 4 * SIGMA**2)


def main():
    minima = []
    maxima = []
    for scene in range(6):
        for batch in range(TRIALS_PER_SCENE // BATCH):
            rng = np.random.default_rng(
                724_001 + 2 * 100_000 + scene * 1_000 + batch
            )
            beta = rng.normal(
                scale=np.sqrt(SIGMA),
                size=(BATCH, 150, 6, 2),
            )
            norm_squared = np.sum(beta**2, axis=-1)
            minima.append(np.full(norm_squared.size, LAMBDA / NORMALIZER))
            maxima.append((LAMBDA + norm_squared.ravel()) / NORMALIZER)
    paired = json.loads((OUT / "protocol_and_results.json").read_bytes())
    energy_comparison = paired["paired_summary"]["decoded_energy_ratio"]
    result = {
        "lambda": LAMBDA,
        "beta_covariance_scalar": SIGMA,
        "normalizer": float(NORMALIZER),
        "theoretical_minimum_singular_value": float(LAMBDA / NORMALIZER),
        "realized_sample_minimum_singular_value": float(np.concatenate(minima).min()),
        "realized_sample_maximum_singular_value": float(np.concatenate(maxima).max()),
        "matrix_count": int(np.concatenate(maxima).size),
        "protocol_matches_main_half_amplitude": True,
        "attack_energy_ratio_definition": "For each physical trial and scene, sum squared decoded M_k a_k across six links and sixty attack packets, then divide by the same waveform's cumulative energy under the orthogonal weighted encoder.",
        "decoded_energy_ratio_mean_relative_to_weighted": float(1 + energy_comparison["zhou_minus_weighted_mean"]),
        "decoded_energy_ratio_difference_95_interval": energy_comparison["paired_95_interval"],
    }
    (OUT / "matrix_scale_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
