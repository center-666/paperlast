# Orthogonal switching watermarks, version 2.3.20

The manuscript studies planar watermark selection, a causal parity test and measurement admission for the distributed estimator with a common neighbor gain.

- In the standalone archive, open `main_2_3_20.pdf` and `supplement_2_3_20.pdf`. The LaTeX project is in `candidate/`.
- In the Git repository, the PDFs and TeX files are in `paper1_manuscript/`. Run the commands below from `paper1_manuscript/reviews/orthogonal_admission_2320/`.

The following commands use temporary directories. They leave the frozen data and manuscript unchanged.

```console
python -B run.py --check
python -B run.py --recompute
python -B run.py --rebuild
```

The first checks the archive and principal numerical claims using the Python standard library. If available, `pdftotext` also checks the compiled pages. The second repeats the analyses and the additional simulations from their documented seeds. The third also typesets the figures, paper and supplement. Install the versions listed in `requirements.txt` for numerical work. Tests used Python 3.12.16, MiKTeX, pdfLaTeX, BibTeX and Poppler. The bundled Elsevier class and bibliography style come from the paper project. Figure builds use TikZ, standalone and newtx.

| Question | Source and calculation | Results |
|---|---|---|
| What is the best complete switching table? | `input/geometry.py` and `input/independent.py`, rational angle arithmetic in degrees | 141 angles, 325 constructions and 174 single-state deletion checks |
| Does a common rotation change average and minimum information? | `orientation.py`, `verify_independent.py` and `extensions.py` | `curve.csv`, `independent.json` and `phase_lengths.json` |
| Which terminal signals can the detector see? | `terminal.py`, `link_check.py` and `admission.py` | `terminal.json`, `link_power.csv`, `certificate.csv` and `admission_design.csv` |
| Does the retained-set estimator implement the equation in the paper? | `replay.py` rebuilds 24 archived paths using QR and individual innovations | `replay.json` |
| What changes with the history check? | `history_effect.py` and `reuse.py` use the archived paired observations | `history_comparison.csv` and `history_cells.csv` |
| What changes with the energy limit? | `input/design_v1.json`, `experiment_2320.py` and `robust_check.py` | `new_primary.json`, `new_paths.csv` and `additional_checks.json` |
| How sensitive is the Gaussian reference? | `sensitivity.py` | `variance.csv` |
| How are the tables made? | `make_tables.py` creates seven numeric row files. `quality.py` checks the paper data and compiled output. | `tables/` and the manuscript tables |

The primary early-detection study uses 6,144 affected paths. The archived history study uses 24,576 different affected paths and 32,768 calibration and 32,768 validation paths. The same paths were reused for the historical secondary comparisons. The new energy experiment has 3,072 affected and 4,096 healthy paths. The variance study has a separate 768 affected paths. The trials for position-only tracking and local sensors were read from the controls at commit `30a68072`. Their stored summaries are accompanied by source hashes. The rank and steady-state matrix calculations were independently repeated. The supplementary amplitude and packet-loss results are historical sensitivity checks.

All derived data are under `tables/`. `input/history_pairs.npz` contains per-path MSE, detection and gate counts. `input/detailed_observations.npz` holds calibration maxima, validation outcomes, first detection times and selected trajectories. `tables/new_paths.npz` has axes scene, trial, schedule, waveform, rule, metric for affected paths. Metrics are MSE, additional rejections, admitted squared displacement per link time and three-sample detection. Healthy paths report trajectory FAR in the last field. Schedule and rule order are recorded in `input/design_v1.json`. A historical rank or eligibility result applies to the stated model family. The simultaneous-input column is a separate stress experiment.

The archive includes the inputs needed for the reported recomputation. The original large cohorts are evaluated from frozen observations. The scripts do not generate new copies of those original large studies.
