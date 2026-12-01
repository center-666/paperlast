# Paper 1 LaTeX project

This is an isolated Elsevier elsarticle preprint project, following the class and front-matter format used in the earlier multiplicative-watermark submission. Section files contain headings and placeholders for the lead author.

The results-generation script reads only the locked split42 CSV/JSON under `confirm_split42/`. It verifies the split42 execution and summary receipts, the exact lock hash, and the SHA-256 values of the source result CSVs. It writes LaTeX table fragments, a cumulative-detection data CSV, a PDF/PNG figure, and a source-hash manifest. It validates that the input lock identifies namespace 42 before writing outputs.

The official Elsevier elsarticle class sources and elsarticle-num bibliography style are included under vendor/elsarticle with the upstream LPPL notice and archive hash. The build script adds that directory to TeX and BibTeX lookup paths for the build process. On Windows, run `powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1` to compile. Run `uv run --python 3.15 --with matplotlib==3.10.8 python -B scripts/generate_results.py` to regenerate the experimental tables and figure. The local latexmk wrapper currently requires Perl, so the verified route uses pdflatex directly.
