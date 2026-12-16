"""Run the archived 2.3.23 checks against that release's article and figures."""
from pathlib import Path
import shutil, subprocess, sys, tempfile
HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]
ARCHIVE=HERE/'previous_source'
if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='paper2323_') as name:
        target=Path(name)
        for f in ('main_2_3_23.pdf','supplement_2_3_23.pdf'):
            shutil.copyfile(PAPER/f,target/f)
        for f in ('main.tex','supplement.tex','refs.bib'):
            source=ARCHIVE/f if (ARCHIVE/f).exists() else PAPER/f
            (target/'candidate').mkdir(exist_ok=True)
            shutil.copyfile(source,target/'candidate'/f)
        for d in ('vendor','sections','figures','tables'):
            dst=target/'candidate'/d
            shutil.copytree(PAPER/d,dst,ignore=shutil.ignore_patterns('*.log','*.aux','*.out','*.blg','*.spl'))
            if (ARCHIVE/d).is_dir():shutil.copytree(ARCHIVE/d,dst,dirs_exist_ok=True)
        shutil.copytree(HERE,target/'revision23',ignore=shutil.ignore_patterns('previous_source','__pycache__'))
        shutil.copyfile(ARCHIVE/'run.py',target/'revision23/run.py')
        for group in ('orthogonal_admission_2320','orthogonal_admission_2321'):
            shutil.copytree(HERE.parent/group,target/group,ignore=shutil.ignore_patterns('previous_source','__pycache__'))
        subprocess.run([sys.executable,'-X','utf8','-B','revision23/run.py',*sys.argv[1:]],cwd=target,check=True)
