# Four-state design with an elementary proof

This revision keeps the four-state theorem self-contained in the main text. The general small-angle construction is retained in Supplementary Section S9, together with its scope and proof. Section 2 and the numerical observations are unchanged.

The files `P1_2_3_26_Section_3_EN.pdf` and `P1_2_3_26_Section_3_ZH.pdf` are parallel reading copies. The Chinese copy translates the revised third section, including its proof and orientation analysis. It is intended for reading and does not replace the English submission manuscript.

Run the following commands from this directory with Python, NumPy, pdfLaTeX, XeLaTeX, BibTeX and Poppler available. The Chinese reading copy uses Times New Roman and Microsoft YaHei, which are available on the Windows build machine. Other systems can substitute installed fonts in its preamble.

```powershell
python verify.py
python build.py
```

The verification checks the determinant identity, the explicit singular matrices, all twelve axial transitions, all ten rows of the boundary construction, the elementary lower bound for opposite-semicircle transitions, and a finite grid of switching graphs. The grid check supports the proof and does not certify the continuum by enumeration. No new Monte Carlo cohort is introduced.

The source archive preserves this directory structure. After extraction, enter `reviews/orthogonal_admission_2326/` and run the same commands. The archive includes the unchanged second-section PDF and the LaTeX dependencies for rebuilding the full article and supplement. `REVIEW_ZH.md` records mathematical scope and compilation diagnostics.
