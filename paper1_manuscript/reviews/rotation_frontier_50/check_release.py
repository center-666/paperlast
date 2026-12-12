"""Check the public SHA-256 manifest and independently recompute the main endpoints."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in entries:
        expected, name = line.split('  ', 1)
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    folder = ROOT / 'compact/confirm'
    arms = json.loads((ROOT / 'CONFIRM_LOCK.json').read_bytes())['arms']
    with (ROOT / 'tables/MAIN_TABLE.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * len(arms)
    for i, arm in enumerate(arms):
        hits, errors = [], []
        for cell in range(6):
            with np.load(folder / f'scene_{cell}.npz', allow_pickle=False) as data:
                hits.append(data['first'][:, i] <= 3)
                errors.append(data['mse'][:, i, :, 1])
        for s, waveform in enumerate(('plus', 'minus')):
            row = next(r for r in rows if r['arm'] == arm and r['waveform'] == waveform)
            values = np.concatenate(errors)[:, s]
            actual = [np.concatenate(hits)[:, s].mean(), values.mean(), values.max()]
            expected = [float(row[key]) for key in ('detect_packet3','mean_attack60','max_trial_mean_attack60')]
            np.testing.assert_allclose(actual, expected, rtol=1e-12)
    print(f'Passed {len(entries)} file hashes and {len(rows)} main-table rows.')


if __name__ == '__main__':
    main()
