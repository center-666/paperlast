# Paper 1 LaTeX project

## Version 2.3.20

- [Manuscript](main_2_3_20.pdf) and [supplement](supplement_2_3_20.pdf)
- [Numerical inputs, experiments and reproducibility instructions](reviews/orthogonal_admission_2320/README.md)
- [Chinese review notes](REVIEW_2_3_20_ZH.md) and [reviewer cross-reference](REVIEWER_CROSSWALK_2_3_20_ZH.md)

The current sources are `main.tex` and `supplement.tex`. From this directory run `python -B reviews/orthogonal_admission_2320/run.py --check` to verify the frozen release. Use `--recompute` to regenerate the numerical tables or `--rebuild` to include figure and paper builds. The analysis uses the original 50-node observations and two new, separately seeded experiments. Previous versioned PDFs remain available.

## Earlier experiments and versions

This is an isolated Elsevier elsarticle preprint project, following the class and front-matter format used in the earlier multiplicative-watermark submission.

The original-results generator reads only the locked attack and health CSV/JSON under `confirm_split42/`. It checks the input lock and source hashes, then writes the tables and figures for the no-repeat, independent, and no-opposite comparison.

The weighted-policy confirmation is a separate 6,144-path batch with its own calibration and validation paths. `scripts/generate_weighted_policy_results.py` reads that confirmation archive and the frozen true-onset geometry table to produce separate confirmation and mechanism tables and the entropy-loss plot. It verifies the protocol, archive, geometry, and analysis-source hashes. The two generators preserve their distinct sample counts and do not pool pathwise results.

The official Elsevier elsarticle class sources and elsarticle-num bibliography style are included under `vendor/elsarticle` with the upstream LPPL notice and archive hash. The build script adds that directory to TeX and BibTeX lookup paths for the build process.

On Windows, run `powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1` to compile. Run `uv run --python 3.15 --with matplotlib==3.10.8 python -B scripts/generate_results.py` for the original comparison displays. Run `uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with matplotlib==3.10.8 python -B scripts/generate_weighted_policy_results.py` for the separate weighted-policy displays. The weighted-policy generator requires the adjacent `paperlast-receiver-aware-schedule` checkout containing the hashed confirmation archive. The local latexmk wrapper currently requires Perl, so the verified build route uses pdflatex directly.
