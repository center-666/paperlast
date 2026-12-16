# Reproducing version 2.3.21

In the standalone archive, run these commands from the directory containing the two PDFs.

```console
python -B revision21/run.py --check
python -B revision21/run.py --recompute
python -B revision21/run.py --rebuild
```

In the repository, use `reviews/orthogonal_admission_2321/run.py` from `paper1_manuscript/` with the same options. The checks use a temporary directory and preserve the supplied PDFs. The archive's `candidate/` directory holds the LaTeX sources. The main manuscript contains four propositions, three theorems, two corollaries, and four appendix lemmas.

The first option checks the sources, results and file hashes. The second regenerates the 3,072 aligned original paths, the partial-observation study, independent innovation checks and four numeric tables. The third also regenerates the figures, typesets both documents and compares extracted PDF text. Python 3.12, NumPy, SciPy, pdfLaTeX, BibTeX, TikZ, standalone, newtx and Poppler were used. The earlier study uses the versions in `evidence/requirements.txt`. No external service is needed.

The earlier 6,144- and 24,576-path cohorts are reported from fixed records. The separate 3,072-path cohort uses previously committed seeds and cutoffs. Its 73,728 path means are checked against `evidence/tables/new_paths.npz`. The representative trajectory in the supplement was selected for its large error reduction. The main time plot uses the complete cohort. The new regional study uses the fixed design in `design.json`, including the same plant and sensors for all four admission policies. Detection and estimation share measurements. The separate regional innovation check uses four blocks of 128 paths in each of three conditions.

File names stored in the original records retain F, U and T. Printed labels are W4, U4 and U3. The code uses `figure.tex` sources and the supplied network diagram. The supplemental variance, missing-report, and early tracking controls remain historical comparisons. For the previous publication and its full original analysis see Git commit `7feb966e730b62dbfe60d2c60ebed69b1b52eaf1`.
