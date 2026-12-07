"""Rebuild existing arrival masks and count newly scorable historical edge-paths."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def coverage():
    with (HERE/"inputs/historical_paths.csv").open() as stream:
        archived = {(float(r["rate"]), int(r["scene"]), int(r["path"])): r for r in csv.DictReader(stream)}
    summaries = []
    positions = []
    for rate, target in ((.05,4258), (.10,7564)):
        any_lag = np.zeros(8, int)
        earliest_lag = np.zeros(8, int)
        windows = np.zeros(8, int)
        total = 0
        for scene in range(6):
            onset = (50,65)[scene % 2]
            for batch in range(16):
                seed = np.random.SeedSequence([20261205,1787941587,80297355,867,5,scene,batch])
                drop = np.random.default_rng(seed).random((32,onset+12,6)) < rate
                masks = np.stack([drop[:,t-7:t+1, :] for t in range(onset,onset+3)],axis=1)
                gaps = (masks.sum(axis=2)==1) & ~masks[:,:,7]
                lag = 7 - masks.argmax(axis=2)
                for i in range(32):
                    ref = archived[rate,scene,batch*32+i]
                    assert int(drop[i].sum()) == int(ref["drop_count"])
                    clean = np.array([[int(v) for v in t] for t in ref["baseline_alarm_bits"].split("/")],bool)
                    available = ~masks[i].any(axis=1)
                    assert "/".join("".join(str(int(v)) for v in t) for t in available)==ref["opportunity_bits"]
                    lost = clean.any(0) & ~available.any(0)
                    total += lost.sum()
                    for e in np.flatnonzero(lost):
                        opportunities = lag[i,:,e][gaps[i,:,e]]
                        if opportunities.size:
                            earliest_lag[opportunities[0]] += 1
                            any_lag[np.unique(opportunities)] += 1
                            windows += np.bincount(opportunities, minlength=8)
        assert total == target
        n = int(earliest_lag.sum())
        summaries.append(dict(rate=rate,all_edge_paths=18432,lost_no_opportunity=total,covered=n,
                              fraction_all=n/18432,fraction_target=n/total))
        positions.extend(dict(rate=rate,missing_lag=h,earliest_unique_edge_paths=earliest_lag[h],
                              any_edge_paths=any_lag[h],eligible_windows=windows[h]) for h in range(1,8))
    write_csv(HERE/"coverage.csv",summaries)
    write_csv(HERE/"coverage_by_lag.csv",positions)


if __name__=="__main__":
    coverage()
