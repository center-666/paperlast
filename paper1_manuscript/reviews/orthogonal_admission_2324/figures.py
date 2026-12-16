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
        env=os.environ.copy();env['SOURCE_DATE_EPOCH']='1797390000'
        z=subprocess.run(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if z.returncode!=0:raise RuntimeError(z.stdout.decode('utf8','replace')[-1300:])
        shutil.copyfile(tmp/(name+'.pdf'),G/(name+'.pdf'))
        print(name, (G/(name+'.pdf')).stat().st_size)
        (R/'preview').mkdir(exist_ok=True)
        if shutil.which('pdftoppm'):
            subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','1100',str(G/(name+'.pdf')),str(R/'preview'/name)],check=True,stderr=subprocess.PIPE)


if __name__=='__main__':
    for name in ('receiver','selection','orientation'):
        compile_one(name)
