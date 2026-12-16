"""Compile the one-page Chinese design guide (XeLaTeX on Windows)."""
from pathlib import Path
import subprocess,tempfile,os,shutil
def build(folder,target):
    with tempfile.TemporaryDirectory(prefix='zhguide_') as tmp:
        work=Path(tmp)
        shutil.copyfile(folder/'guide_ZH.tex',work/'guide_ZH.tex')
        cmd=['xelatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','guide_ZH.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        for _ in range(2):
            proc=subprocess.run(cmd,cwd=work,env=dict(os.environ,SOURCE_DATE_EPOCH='1797388200'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if proc.returncode:
                print(proc.stdout.decode('utf8','replace')[-900:])
                raise RuntimeError('Guide build')
        log=(work/'guide_ZH.log').read_text(encoding='utf8',errors='replace')
        for tag in ('Overfull','Missing character','undefined references'):assert tag not in log,tag
        buf=subprocess.check_output(['pdftotext','-layout',str(work/'guide_ZH.pdf'),'-'],stderr=subprocess.PIPE)
        assert buf.count(b'\f')==1 and len(buf)>650
        shutil.copyfile(work/'guide_ZH.pdf',target)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    build(root,root.parent/'P1_2_3_25_Guide_ZH.pdf')
