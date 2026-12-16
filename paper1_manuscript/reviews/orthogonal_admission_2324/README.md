# Reproducing version 2.3.24

The standalone archive contains the LaTeX project in `candidate/`, the manuscript, supplement and Section 2 PDFs, the design examples, source tables and the review guide. In the repository the same paper sources are in `paper1_manuscript/` and the review scripts are in `reviews/orthogonal_admission_2324/`.

From the archive root run

```console
python -B revision24/run.py --check
python -B revision24/run.py --rebuild
```

In the repository, from `paper1_manuscript/`, replace `revision24/` with `reviews/orthogonal_admission_2324/`. The first command checks the publication hashes, source references, state counts, all ten transition rows in the 65-degree example, the numerical illustrations and the four main tables. It uses Python 3.10 or later. If pdftotext is installed it also checks the rendered text. It also checks the regional and link observability ranks by rational elimination. The second command uses NumPy and SciPy to verify the window covariance and whitening, the fixed-set MSE identity and all twelve gain matrices. It then regenerates the revised figures with TikZ, typesets the article, supplement and separate Section 2, and verifies equation and citation numbering. It requires pdfLaTeX, BibTeX, standalone, newtx and Poppler. The local build used MiKTeX. The Elsevier class and numeric style are bundled.

The input directories contain selected archived results from 2.3.20 and 2.3.21. Version 2.3.24 introduces no new Monte Carlo cohort. The matched comparison uses 6,144 affected paths. The history comparison uses 24,576 paths per waveform. The aligned curves and energy comparison use a distinct set of 3,072 paths. The last column of Table 4 uses only the third component on clean paths. For reconstruction of the original trajectories, version 2.3.21 is available at Git commit 23af9c1777a504fcd82285a25813069dd2f9ea4a. The included checks verify the published data and do not constitute an independent proof of the continuous optimum.
