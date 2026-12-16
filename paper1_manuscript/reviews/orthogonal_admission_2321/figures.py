"""Typeset the scientific figures with plot data bundled alongside the paper."""
import os,subprocess,tempfile,shutil,csv,json,math,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent.parent
G=R/'candidate'/'figures'
def read(f):
    with (R/f).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def compile_one(name):
    with tempfile.TemporaryDirectory(prefix="p1_fig_") as tmp:
        tmp=Path(tmp)
        shutil.copyfile(G/(name+'.tex'),tmp/(name+'.tex'))
        cmd=['pdflatex','-interaction=nonstopmode','-no-shell-escape','-halt-on-error',name+'.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        env=os.environ.copy();env['SOURCE_DATE_EPOCH']='1797388200'
        z=subprocess.run(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if z.returncode!=0:raise RuntimeError(z.stdout.decode('utf8','replace')[-1300:])
        shutil.copyfile(tmp/(name+'.pdf'),G/(name+'.pdf'))
        print(name, (G/(name+'.pdf')).stat().st_size)
        (R/'preview').mkdir(exist_ok=True)
        if shutil.which('pdftoppm'):
            subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','1100',str(G/(name+'.pdf')),str(R/'preview'/name)],check=True,stderr=subprocess.PIPE)

from math import log10
front=r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{amsmath,newtxtext,newtxmath}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{16354C}
\definecolor{sea}{HTML}{006A66}
\definecolor{rust}{HTML}{AF4121}
\definecolor{slate}{HTML}{536E95}
\begin{document}
\begin{tikzpicture}[font=\small,text=ink, line cap=round, line join=round]
"""
tail=r"""\end{tikzpicture}
\end{document}"""
def draw(name,content):
    (G/(name+'.tex')).write_text(front+content+'\n'+tail+'\n',encoding='utf8',newline='\n')
def points(pairs):
    return ' '.join('(%.5f,%.5f)'%(x,y) for x,y in pairs)
def times(name,case=False):
    data=read('revision21/results/'+('illustrative' if case else 'mean')+'_trace.csv')
    assert len(data)==92 and float(data[-1]['relative'])==79
    q=['']
    for j in range(2):
        offset=10.0*j
        low,high=((-1,6) if case else (0,6)) if not j else ((-2,2) if case else (-1,2))
        # Pad limits for a very small sample and align all curves on log axes.
        fields=['score'] if not j else ['ungated','alarm','history']
        lo=min(log10(float(r[k])) for r in data for k in fields)
        hi=max(log10(float(r[k])) for r in data for k in fields)
        low=min(low,math.floor(lo));high=max(high,math.ceil(hi))
        y=lambda z:4.4*(log10(z)-low)/(high-low)
        x=lambda t:(t+12)*8.14/91
        q.extend([r'\begin{scope}[shift={(%.2f,0)}]'%offset,
            r'\fill[slate!8] (%.4f,0) rectangle (%.4f,4.4);'%(x(-.5),x(59.5)),
            r'\node[anchor=west,font=\small\bfseries] at (-.95,5.43) {%s};'%(
            r'(a) Test score on link $1\to0$' if j==0 else r'(b) Estimation error at node 0')])
        for ex in range(low,high+1):
            y0=y(10**ex)
            q.append(r'\draw[ink!16,line width=.35pt] (0,%.4f)--(8.14,%.4f);'%(y0,y0))
            q.append(r'\node[left,font=\footnotesize] at (-.06,%.4f) {$10^{%d}$};'%(y0,ex))
        for t in [-10,0,15,30,45,60,75]:
            q.append(r'\draw[ink!65] (%.4f,0)--(%.4f,-.09) node[below,font=\footnotesize] {$%d$};'%(x(t),x(t),t))
        for t in [-.5,59.5]:
            q.append(r'\draw[slate!70,densely dotted] (%.4f,0)--(%.4f,4.4);'%(x(t),x(t)))
        q.append(r'\draw[ink!60] (0,4.4)--(0,0)--(8.14,0);')
        q.append(r'\node at (4.07,-.77){Samples from onset, $k-k_a$};')
        if j==0:
            q.append(r'\draw[rust,dashed,line width=.85pt] (0,%.4f)--(8.14,%.4f);'%((y(float(data[0]["threshold"])),)*2))
            legend=[(0,'ink','Score' if case else 'Mean score'),(2.94,'rust,dashed',r'Threshold $\tau$'),(5.64,'slate!25,line width=6pt','Attack')]
        else:
            legend=[(0,'slate,dashed','Ungated'),(2.42,'rust','Alarm only'),(5.34,'sea','History')]
        for a,style,label in legend:
            q.append(r'\draw[line width=1.1pt,%s] (%.2f,4.91)--(%.2f,4.91) node[right,ink,font=\footnotesize]{%s};'%(style,a,a+.54,label))
        for k in fields:
            style=dict(score='ink',ungated='slate,dashed',alarm='rust',history='sea')[k]
            pts=[(x(int(r['relative'])),y(float(r[k]))) for r in data]
            q.append(r'\draw[%s,line width=.95pt] plot coordinates {%s};'%(style,points(pts)))
        if case:
            for row in data:
                if float(row['extra']):
                    tx=x(int(row['relative']));val=y(float(row['score' if j==0 else 'history']))
                    q.append(r'\draw[sea,fill=white,line width=.8pt] (%.4f,%.4f) circle(1.7pt);'%(tx,val))
        q.append(r'\end{scope}')
    draw(name,'\n'.join(q))
def phase():
    tab=read('evidence/tables/curve.csv')
    assert len(tab)==181
    q=[r"""\begin{scope}[x=.164cm,y=1.04cm]
\foreach \y in {-2,-1,0,1}{
 \draw[ink!15] (0,\y)--(45,\y);
 \node[left] at (0,\y){$\y$};}
\foreach \x in {0,10,20,30,40,45}{
 \draw[ink!60] (\x,-2.95)--(\x,-3.03) node[below,ink]{\x};}
\draw[ink!60] (0,1.10)--(0,-2.95)--(45,-2.95);
\node[rotate=90] at (-6,-.92){Change from axial set (\%)};
\node at (22.5,-3.74){Common rotation $\phi$ (degrees)};
\draw[ink,dotted,line width=1pt] (0,0)--(45,0);
\node[right] at (45.7,0){$\Phi(p)$\quad $0.00\%$};
"""]
    for field,label,style in [('gamma_raw',r'\Gamma','rust'),('min_white2',r'\underline{\lambda}_2','slate,dashed'),('min_word3',r'\underline{\lambda}_3','sea')]:
        pts=[(float(x['angle_deg']),100*(float(x[field])/float(tab[0][field])-1)) for x in tab]
        dy=pts[-1][1];color=style.split(',')[0]
        q.append(r'\draw[%s,line width=1pt] plot coordinates {%s};'%(style,points(pts)))
        q.append(r'\fill[%s] (45,%.6f) circle (1.8pt);'%(color,dy))
        q.append(r'\node[right,text=%s] at (45.7,%.6f){$%s$\quad $%+.2f\%%$};'%(color,dy,label,dy))
    draw('orientation','\n'.join(q)+r'\end{scope}')
if __name__=='__main__':
    times('temporal');times('example',True);phase()
    for name in ['receiver','selection','orientation','temporal','example']:compile_one(name)
