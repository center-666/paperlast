"""Summarize and bootstrap the original 60-tick attack on paired paths."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import gzip
import numpy as np
from common import HERE, P, write_csv
from readout import wilson

METRICS = (
    "attack_mse", "attack_peak", "stop_mse", "recovery_mse",
    "recovery_peak", "healthy_mse", "update_fraction",
    "attack_update_fraction", "clip_fraction", "energy_ratio", "encoded_abs_max",
)


def main():
    path = HERE / "full150_original60_paths.csv"
    stream = path.open(encoding="utf8") if path.exists() else gzip.open(str(path)+".gz","rt",encoding="utf8")
    with stream:
        rows = list(csv.DictReader(stream))
    summaries, contrasts, fwers = [], [], []
    for healthy in (0, 1):
        for fmt in P["formats"]:
            for rate in P["rates"]:
                cells = {}
                for arm in P["arms"]:
                    group = sorted(
                        (r for r in rows if int(r["healthy"]) == healthy
                         and r["arm"] == arm and r["format"] == fmt and float(r["rate"]) == rate),
                        key=lambda r: int(r["path"]),
                    )
                    ids = [int(r["path"]) for r in group]
                    if cells:
                        assert ids == cells[next(iter(cells))][0]
                    data = np.array([[float(r[m]) if r[m] else np.nan for m in METRICS]
                                     for r in group])
                    cells[arm] = ids, data
                    for j, metric in enumerate(METRICS):
                        if not healthy and metric == "healthy_mse":
                            continue
                        summaries.append(dict(healthy=healthy, arm=arm, format=fmt,
                                              rate=rate, metric=metric, paths=len(group),
                                              mean=data[:, j].mean()))
                    if healthy:
                        count = sum(int(r["alarm_path"]) for r in group)
                        low, high = wilson(count, len(group))
                        fwers.append(dict(arm=arm, format=fmt, rate=rate, paths=len(group),
                                          alarms=count, FWER=count/len(group),
                                          low95=low, high95=high))
                n = len(cells["identity_guard"][0])
                rng = np.random.default_rng(np.random.SeedSequence(
                    [P["bootstrap_seed"], 150, healthy, int(rate*100), int(fmt=="q16")]))
                weights = rng.multinomial(n, np.full(n, 1/n),
                                          size=P["bootstrap_replicates"]) / n
                metrics = ("healthy_mse", "update_fraction") if healthy else (
                    "attack_mse", "attack_peak", "stop_mse", "recovery_mse", "recovery_peak",
                    "attack_update_fraction")
                indices = [METRICS.index(m) for m in metrics]
                for arm in ("block4", "block8", "block4_unit", "block8_unit"):
                    for reference in ("alternating_guard", "identity_guard", "w5_single_gap"):
                        delta = cells[arm][1][:, indices] - cells[reference][1][:, indices]
                        low, high = np.quantile(weights @ delta, [.025, .975], axis=0)
                        for j, metric in enumerate(metrics):
                            contrasts.append(dict(healthy=healthy, arm=arm, reference=reference,
                                                  format=fmt, rate=rate, metric=metric, paths=n,
                                                  difference=delta[:, j].mean(),
                                                  low95=low[j], high95=high[j],
                                                  bootstrap=P["bootstrap_replicates"]))
    write_csv(HERE / "full150_summary.csv", summaries)
    write_csv(HERE / "full150_paired_contrasts.csv", contrasts)
    write_csv(HERE / "full150_healthy_fwer.csv", fwers)
    print("Original 60-tick paired contrasts", len(contrasts))


if __name__ == "__main__":
    main()
