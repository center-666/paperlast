# Paper 1 LaTeX project

## Version 2.3.24

- [Manuscript](main_2_3_24.pdf), [supplement](supplement_2_3_24.pdf) and [two-page Section 2](P1_2_3_24_Section_2.pdf)
- [Section 2 source](sections/02_problem_and_detectability.tex), [Chinese guide](reviews/orthogonal_admission_2324/guide_ZH.md), [theory checks](reviews/orthogonal_admission_2324/section2_checks_ZH.md) and [reviewer cross-reference](reviews/orthogonal_admission_2324/reviewers_ZH.md)
- [Verification guide](reviews/orthogonal_admission_2324/README.md) and [notation](reviews/orthogonal_admission_2324/notation.md)

Section 2 develops the passive parity test and compares its response with the estimation error for a fixed neighbor set. Section 3 introduces the encoder, the matched scan and the two receiver decisions. Section 4 analyzes data-dependent selection.

The article includes the same Section 2 file that produces the reading copy. Compile `sections/02_problem_and_detectability.tex` twice with pdfLaTeX for the separate version. Run `python -B reviews/orthogonal_admission_2324/run.py --check` from this directory to verify the tables and ranks, or use `--rebuild` to check covariance, whitening, error moments and gains and regenerate all three documents.

## Version 2.3.23

- [Manuscript](main_2_3_23.pdf) and [supplement](supplement_2_3_23.pdf)
- [Guide to the first two sections](reviews/orthogonal_admission_2323/guide_ZH.md), [observability analysis](reviews/orthogonal_admission_2323/observability_ZH.md) and [reviewer cross-reference](reviews/orthogonal_admission_2323/reviewers_ZH.md)
- [Verification guide](reviews/orthogonal_admission_2323/README.md) and [notation](reviews/orthogonal_admission_2323/notation.md)

Node 1 needs its neighbor to observe one state component. Section 1 asks when a report that passes the detector can be used in the update. Section 2 defines the regional observation, the adversary's information and the parity test on each link. Section 5.3 returns to the example.

Earlier Section 1–5 sources are in `reviews/orthogonal_admission_2323/previous_source/`. From this directory, run `python -B reviews/orthogonal_admission_2323/run.py --check` to check the tabulated results and exact ranks. Use `--rebuild` to recompute the gains and rebuild the figures and both PDFs.

## Version 2.3.22

- [English manuscript](main_2_3_22.pdf) and [supplement](supplement_2_3_22.pdf)
- [Chinese review and ten-minute presentation](REVIEW_2_3_22_ZH.md), [revision notes](REVISION_2_3_22_ZH.md) and [reviewer cross-reference](REVIEWER_CROSSWALK_2_3_22_ZH.md)
- [Verification guide](reviews/orthogonal_admission_2322/README.md) and [notation](reviews/orthogonal_admission_2322/notation.md)

Section 2 introduces the two receiver decisions. Figure 2 compares the same three successors from two starting angles. Section 4 distinguishes the rank test from the prescribed energy limit. The studies use the frozen observations from earlier versions.

From this directory, run `python -B reviews/orthogonal_admission_2322/run.py --check` to verify the examples and main tables or `--rebuild` to regenerate the revised figures and both PDFs. Archived 2.3.22 sections are in `reviews/orthogonal_admission_2322/previous_source/`.

## Version 2.3.21

- [English manuscript](main_2_3_21.pdf) and [supplement](supplement_2_3_21.pdf)
- [Chinese review notes](REVIEW_2_3_21_ZH.md) and [reviewer cross-reference](REVIEWER_CROSSWALK_2_3_21_ZH.md)
- [Reproduction guide](reviews/orthogonal_admission_2321/README.md) and [notation](reviews/orthogonal_admission_2321/notation.md)

The paper selects orthogonal switching matrices, derives a finite-window detection bound and uses the observed key history to decide which measurements enter a distributed estimator. Figure 5 aligns 3,072 trajectories at attack onset. Table 4 uses a separate three-node experiment with incomplete local observations.

Run `python -B reviews/orthogonal_admission_2321/run.py --check` from this directory. Use `--recompute` for the path replay and partial-observation study or `--rebuild` to include figures and both PDFs. Version 2.3.21 uses the earlier files in `reviews/orthogonal_admission_2321/previous_source/`.

## Version 2.3.20

- [Manuscript](main_2_3_20.pdf) and [supplement](supplement_2_3_20.pdf)
- [Numerical inputs, experiments and reproducibility instructions](reviews/orthogonal_admission_2320/README.md)
- [Chinese review notes](REVIEW_2_3_20_ZH.md) and [reviewer cross-reference](REVIEWER_CROSSWALK_2_3_20_ZH.md)

The previous sources are preserved in `reviews/orthogonal_admission_2320/previous_source/`. From this directory run `python -B reviews/orthogonal_admission_2320/run.py --check` to verify the frozen release. Use `--recompute` to regenerate the numerical tables or `--rebuild` to include figure and paper builds. The analysis uses the original 50-node observations and two new, separately seeded experiments. Previous versioned PDFs remain available.

## Earlier experiments and versions

This is an isolated Elsevier elsarticle preprint project, following the class and front-matter format used in the earlier multiplicative-watermark submission.

The original-results generator reads only the locked attack and health CSV/JSON under `confirm_split42/`. It checks the input lock and source hashes, then writes the tables and figures for the no-repeat, independent, and no-opposite comparison.

The weighted-policy confirmation is a separate 6,144-path batch with its own calibration and validation paths. `scripts/generate_weighted_policy_results.py` reads that confirmation archive and the frozen true-onset geometry table to produce separate confirmation and mechanism tables and the entropy-loss plot. It verifies the protocol, archive, geometry, and analysis-source hashes. The two generators preserve their distinct sample counts and do not pool pathwise results.

The official Elsevier elsarticle class sources and elsarticle-num bibliography style are included under `vendor/elsarticle` with the upstream LPPL notice and archive hash. The build script adds that directory to TeX and BibTeX lookup paths for the build process.

On Windows, run `powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1` to compile. Run `uv run --python 3.15 --with matplotlib==3.10.8 python -B scripts/generate_results.py` for the original comparison displays. Run `uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with matplotlib==3.10.8 python -B scripts/generate_weighted_policy_results.py` for the separate weighted-policy displays. The weighted-policy generator requires the adjacent `paperlast-receiver-aware-schedule` checkout containing the hashed confirmation archive. The local latexmk wrapper currently requires Perl, so the verified build route uses pdflatex directly.
