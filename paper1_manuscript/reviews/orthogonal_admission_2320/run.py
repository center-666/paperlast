"""Offline reproducibility entry. No access to the original workstation or to a network is needed."""
from pathlib import Path
import csv,sys,argparse,hashlib,json,math,subprocess,tempfile,shutil,os
R=Path(__file__).resolve().parent
def check_files():
    index=R/'SHA256SUMS.txt'
    if not index.exists():return
    rows=index.read_text(encoding='utf8').splitlines()
    for row in rows:
        h,k=row.split('  ',1)
        path=(R/k).resolve()
        assert path.is_relative_to(R),k
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h,k
    print(f'SHA-256 verified for {len(rows)} files.',flush=True)
def execute(tmp,script):
    env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[k]='1'
    res=subprocess.run([sys.executable,'-X','utf8','-B',script],cwd=tmp,env=env,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
    if res.returncode:
        print(res.stdout[-1900:])
        raise RuntimeError(script)
    print('PASS',script,flush=True)
    return res.stdout
def similar(x,y,place):
    if isinstance(x,dict):
        assert x.keys()==y.keys(),place
        for z in x:similar(x[z],y[z],place+'.'+z)
    elif isinstance(x,list):
        assert len(x)==len(y),place
        for k,v in enumerate(x):similar(v,y[k],place+'.'+str(k))
    else:
        if x==y:return
        try:
            u,v=float(x),float(y)
        except (TypeError,ValueError):
            raise ValueError((place,x,y))
        assert math.isclose(u,v,rel_tol=2e-9,abs_tol=2e-10),(place,u,v)
def compare(left,right):
    if left.read_bytes()==right.read_bytes():return
    if left.suffix=='.csv':
        def f(z):
            with z.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
        similar(f(left),f(right),left.name)
    elif left.suffix=='.json':
        similar(json.loads(left.read_bytes()),json.loads(right.read_bytes()),left.name)
    elif left.suffix=='.npz':
        import numpy as np
        with np.load(left) as a,np.load(right) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-12)
    elif left.suffix=='.tex':
        assert left.read_text(encoding='utf8').strip()==right.read_text(encoding='utf8').strip(),left.name
    else:raise AssertionError(left.name)
def repeat(compile_paper=False):
    seq=['input/geometry.py','input/independent.py','orientation.py','verify_independent.py','extensions.py',
        'history_effect.py','reuse.py','replay.py','link_check.py','terminal.py','experiment_2320.py','sensitivity.py','robust_check.py','make_tables.py']
    with tempfile.TemporaryDirectory(prefix='p1_2320_') as scratch:
        T=Path(scratch)
        for path in ('input','candidate'):
            shutil.copytree(R/path,T/path,ignore=shutil.ignore_patterns('__pycache__','*.log','*.aux','*.blg','*.bbl','*.out','*.spl','tables_geom'))
        for v in set(seq+['admission.py','quality.py','make_figures.py','compile.py']):
            if '/' not in v:shutil.copyfile(R/v,T/v)
        (T/'tables').mkdir(exist_ok=True)
        for n in seq:
            log=execute(T,n)
            if n in ('input/geometry.py','input/independent.py'):
                print('  '+' | '.join(z.strip() for z in log.splitlines() if 'exact designs' in z or 'deletion tests' in z),flush=True)
        for n in ('frontier.csv','examples.json'):compare(T/'input/tables'/n,R/'input'/n)
        for fn,n in [('constructions.csv',325),('drop.csv',174),('grid.csv',141)]:
            with (T/'input/tables'/fn).open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==n,fn
        count=0
        for p in (T/'tables').iterdir():
            if p.suffix not in ('.csv','.npz','.json'):continue
            compare(p,R/'tables'/p.name)
            count+=1
        assert count>=28
        for n in ('by_link','by_cell','states','transients','energy','energy_all','variance'):
            compare(T/'candidate/tables'/(n+'.tex'),R/'candidate/tables'/(n+'.tex'))
        print(f'{count} regenerated data files, 7 tables and exact geometry checks agree.',flush=True)
        if compile_paper:
            execute(T,'make_figures.py')
            execute(T,'compile.py')
        else:
            shutil.copyfile(R/'tables/build.json',T/'tables/build.json')
            for n in ('main','supplement'):shutil.copyfile(R/(n+'_2_3_20.pdf'),T/(n+'_2_3_20.pdf'))
        execute(T,'quality.py')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use ordinary Python with assertions enabled.')
    a=argparse.ArgumentParser(description=__doc__)
    g=a.add_mutually_exclusive_group()
    for k in ('check','recompute','rebuild'):g.add_argument('--'+k,action='store_true')
    args=a.parse_args()
    check_files()
    if not (R/'candidate').is_dir():
        # Repository layout uses the shared paper root. Build an isolated package tree.
        paper=R.parents[1]
        with tempfile.TemporaryDirectory(prefix='paper2320_') as folder:
            copy=Path(folder)
            for d in ('input','tables'):shutil.copytree(R/d,copy/d)
            for path in R.glob('*.py'):shutil.copyfile(path,copy/path.name)
            for name in ('main_2_3_20.pdf','supplement_2_3_20.pdf'):shutil.copyfile(paper/name,copy/name)
            draft=copy/'candidate';draft.mkdir()
            previous=R/'previous_source'
            for name in ('main.tex','refs.bib','supplement.tex'):shutil.copyfile(previous/name,draft/name)
            for d in ('vendor','sections','figures','tables'):
                shutil.copytree((previous if d=='sections' else paper)/d,draft/d,ignore=shutil.ignore_patterns('*.log','*.aux','*.out','*.blg','*.spl'))
            for f in (previous/'figures').iterdir():shutil.copyfile(f,draft/'figures'/f.name)
            subprocess.run([sys.executable,'-X','utf8','-B','run.py',*sys.argv[1:]],cwd=copy,check=True)
        sys.exit(0)
    from quality import check
    print(json.dumps(check(),ensure_ascii=False),flush=True)
    if args.recompute or args.rebuild:repeat(args.rebuild)
