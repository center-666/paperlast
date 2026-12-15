"""Typeset the scientific figures with plot data bundled alongside the paper."""
import os,subprocess,tempfile,shutil,csv,json,math,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
G=R/'candidate'/'figures'
def read(f):
    with (R/f).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def compile_one(name):
    with tempfile.TemporaryDirectory(prefix="p1_fig_") as tmp:
        tmp=Path(tmp)
        shutil.copyfile(G/(name+'.tex'),tmp/(name+'.tex'))
        cmd=['pdflatex','-interaction=nonstopmode','-no-shell-escape','-halt-on-error',name+'.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        env=os.environ.copy();env['SOURCE_DATE_EPOCH']='1797364800'
        z=subprocess.run(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if z.returncode!=0:raise RuntimeError(z.stdout.decode('utf8','replace')[-1300:])
        shutil.copyfile(tmp/(name+'.pdf'),G/(name+'.pdf'))
        print(name, (G/(name+'.pdf')).stat().st_size)
        (R/'preview').mkdir(exist_ok=True)
        if shutil.which('pdftoppm'):
            subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','1100',str(G/(name+'.pdf')),str(R/'preview'/name)],check=True,stderr=subprocess.PIPE)
def newfigures():
    head=r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{amsmath,newtxtext,newtxmath}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{173449}
\definecolor{sea}{HTML}{006D68}
\definecolor{rust}{HTML}{AB4223}
\definecolor{slate}{HTML}{566B87}
\begin{document}
\begin{tikzpicture}[text=ink,font=\small]
"""
    foot=r"""\end{tikzpicture}
\end{document}
"""
    tab=read("tables/curve.csv")
    assert len(tab)==181
    keys=['gamma_raw','min_white2','min_word3']
    labels=[r'Raw gain $\Gamma$',r'Two-packet $B_2$',r'Three-packet $B_3$']
    styles=['rust,thick','slate,thick,dashed','sea,thick']
    rows=[head,r"""\begin{scope}[x=.20cm,y=1.02cm]
\foreach \y in {-2,-1,0,1}{
 \draw[ink!15] (0,\y)--(45,\y);
 \node[left] at (0,\y){$\y$};}
\foreach \x in {0,10,20,30,40,45}{
 \draw[ink!60] (\x,-2.95)--(\x,-3.03) node[below,ink]{\x};}
\draw[ink!60] (0,1.10)--(0,-2.95)--(45,-2.95);
\node[rotate=90] at (-5,-.92){Change from the axial set (\%)};
\node at (22.5,-3.70){Common rotation $\phi$ (degrees)};
\draw[ink,densely dotted,line width=.85pt] (0,0)--(45,0);
\node[right,font=\small] at (45.3,0){$\Phi_{\rm U},\Phi_{\rm F}$\quad $0.00\%$};
"""]
    for col,label,style in zip(keys,labels,styles):
        pts=[(float(x['angle_deg']),(float(x[col])/float(tab[0][col])-1)*100) for x in tab]
        y=pts[-1][1]
        rows+=[r"\draw["+style+"] plot coordinates {"+"".join("(%.3f,%.6f)"%(a,b) for a,b in pts)+"};",
             r'\fill['+style.split(',')[0]+'] (45,%.6f) circle(2pt);'%y,
             r'\node[right,'+style.split(',')[0]+'] at (45.3,%.6f){'%y+label+r'\quad $%+.2f\%%$};'%y]
    rows+=[r'\end{scope}',foot]
    (G/'orientation.tex').write_text('\n'.join(rows),encoding="utf8")
    data={x['arm']:x for x in read("tables/same_alarm.csv")}
    order=['T','Q0','A10','U','P42','F']
    labels=['Three states','No opposites','Fixed 0.10','Uniform','Fixed 0.42','Weighted']
    rows=[head,r"""\node[anchor=west,font=\small\bfseries] at (-2.5,5.12){(a) Alternating-sign MSE};
\node[anchor=west,font=\small\bfseries] at (9.0,5.12){(b) Healthy MSE increase};
\draw[rust,thick,fill=white] (0,4.52) circle(2.5pt);
\node[right] at (.14,4.52){Alarm only};
\fill[sea] (3.02,4.44) rectangle (3.18,4.60);
\node[right] at (3.22,4.52){With history check};
\foreach \tick in {0,0.2,0.4,0.6}{
  \draw[ink!15] ({12*\tick},.3)--({12*\tick},4.14);
  \node[below] at ({12*\tick},.28){\tick};}
\foreach \tick in {0,0.01,0.02,0.03,0.04,0.05}{
  \draw[ink!15] ({9.1+102*\tick},.3)--({9.1+102*\tick},4.14);
  \node[below,font=\footnotesize] at ({9.1+102*\tick},.28){\tick};}
\draw[ink!55] (0,.3)--(7.6,.3);
\draw[ink!55] (9.1,.3)--(14.2,.3);
\node at (3.75,-.50){Mean over 60 affected samples};
\node at (11.65,-.50){Relative increase (\%)};
\node[anchor=west,font=\footnotesize] at (9,4.52){Paired 95\% intervals};
"""]
    for i,(key,label) in enumerate(zip(order,labels)):
        a=data[key];y=.66+.64*i
        l,r=[12*float(a[b]) for b in ("alternating","alternating_original")]
        u,v,c=[9.1+102*float(a[b]) for b in ("nominal_lo_pct","nominal_hi_pct","nominal_pct")]
        rows+=[r"\node[left] at (-.15,%.3f){%s};"%(y,label),
               r"\draw[ink!50,thick] (%.6f,%.3f)--(%.6f,%.3f);"%(l,y,r,y),
               r"\draw[rust,thick,fill=white] (%.6f,%.3f) circle(2.5pt);"%(r,y),
               r"\fill[sea] (%.6f,%.3f) rectangle (%.6f,%.3f);"%(l-.055,y-.055,l+.055,y+.055),
               r"\draw[ink,line width=.7pt,|-|] (%.7f,%.3f)--(%.7f,%.3f);"%(u,y,v,y),
               r"\fill[sea] (%.7f,%.3f) circle(1.65pt);"%(c,y)]
    (G/'history.tex').write_text('\n'.join(rows+[foot]),encoding="utf8")
if __name__=='__main__':
    newfigures()
    for name in ('receiver','selection','orientation','history'):compile_one(name)
