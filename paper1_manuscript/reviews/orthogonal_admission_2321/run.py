"""Reproduce the 2.3.21 paper tables, aligned trajectory figure and partial-observation control."""
import csv, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
PACKAGED=(HERE.parent/'candidate').is_dir()
P=HERE.parent/'candidate' if PACKAGED else HERE.parents[1]
PDF=HERE.parent if PACKAGED else P
OLD=HERE.parent/'evidence' if PACKAGED else HERE.parent/'orthogonal_admission_2320'
R=HERE/'results'
def sha(q):
    b=q.read_bytes()
    if q.suffix in ('.py','.tex','.bib','.md','.txt'):b=b.replace(b'\r\n',b'\n')
    return hashlib.sha256(b).hexdigest()
def read(q):return q.read_text(encoding='utf-8-sig')
def rows(q):
    with q.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check():
    manifest=PDF/'SHA256SUMS.txt'
    if PACKAGED and manifest.exists():
        for line in read(manifest).splitlines():
            sig,k=line.split('  ',1)
            q=(PDF/k).resolve()
            assert q.is_relative_to(PDF.resolve()) and hashlib.sha256(q.read_bytes()).hexdigest()==sig,k
    for k,v in json.loads(read(HERE/'checksums.json')).items():
        base={'paper':P,'pdf':PDF,'old':OLD,'analysis':HERE}
        d,n=k.split('/',1)
        assert sha(base[d]/n)==v,k
    raw=read(P/'main.tex')
    content='\n'.join(read(P/(n+'.tex')) for n in re.findall(r'\\input\{(sections/[^}]+)\}',raw))
    sup=read(P/'supplement.tex')
    for x in (content,sup):
        labels=re.findall(r'\\label\{([^}]+)\}',x)
        refs=set(re.findall(r'\\(?:eq)?ref\{([^}]+)\}',x))
        assert len(labels)==len(set(labels)) and not refs-set(labels),refs-set(labels)
        for name in re.findall(r'\\inputrows\s+(\S+)',x):assert (P/name).is_file(),name
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',x):assert (P/'figures'/name).is_file(),name
    for typ,n in [('theorem',3),('proposition',4),('corollary',2),('lemma',4)]:
        assert content.count('\\begin{'+typ+'}')==n,typ
    assert content.split(r'\section{Numerical studies}')[1].split(r'\section{Conclusion}')[0].count(r'\subsection')==3
    abstract=read(P/'sections/00_abstract.tex').split(r'\end{abstract}')[0]
    assert 180<=len(abstract.split())<=222 and not re.search(r'[0-9$]',abstract)
    for q in [r'\delta_k^{ij}',r'\tilde y_{ji,k}',r'\hat x_k^i',r'B_{i,k}',r'\mathcal B_j',r'W_s',r'\Sigma_s',r'Z_s',r'E_{\rm last}',r'A_0',r'F_{i,\mathcal N}',r'B_{uv}',r'\bar p']:
        assert q not in content and q not in sup,q
    assert content.count(r'\begin{table')==4 and content.count(r'\includegraphics')==5
    assert 'lu2022sparse' not in raw+content and 'lu2023dynamic' not in raw+content
    cited=set(x for m in re.findall(r'\\cite\{([^}]+)\}',content+read(P/'tables/matched21.tex')) for x in m.split(','))
    available=set(re.findall(r'@\w+\{([^,]+),',read(P/'refs.bib')))
    assert cited<=available,cited-available
    trace=json.loads(read(R/'traces.json'))
    assert trace['deviation']<1e-8 and trace['path_means_checked']==73728
    metrics=rows(R/'regional.csv')
    assert len(metrics)==3 and len(rows(R/'regional_modes.csv'))==12
    assert max(float(v['norm']) for v in rows(R/'regional_modes.csv'))<.997
    assert json.loads(read(R/'regional_check.json'))['largest_error']<1e-10
    assert all(float(v['lo'])<=float(v['paired'])<=float(v['hi']) for v in metrics)
    data=rows(R/'mean_trace.csv')
    assert len(data)==92 and [int(row['relative']) for row in data]==list(range(-12,80))
    last=next(v for v in data if v['relative']=='59')
    assert [round(float(last[k]),2) for k in ('ungated','alarm','history')]==[69.69,4.56,.30]
    if shutil.which('pdftotext'):
        for name,expected in [('main',11),('supplement',8)]:
            out=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(PDF/(name+'_2_3_21.pdf')),'-'],stderr=subprocess.PIPE).decode('utf8')
            pages=out.split('\f')[:-1]
            assert len(pages)==expected and min(len(x.split()) for x in pages)>180,name
            assert '??' not in out
            if name=='main':
                assert all(k in out for k in ['0.616036','0.109557','0.92365','0.93386','0.91355','0.89101','82.22','0.0462'])
                assert out.index('Table 4:')<out.index('Appendix A. Proof')
    print('Checked manuscript, supplement, labels, frozen evidence and release hashes.',flush=True)
def execute(tmp,name):
    print('Running',name,flush=True)
    args=[sys.executable,'-X','utf8','-B',name]
    subprocess.run(args,check=True,cwd=tmp)
def compare(q1,q2):
    if q1.read_bytes()==q2.read_bytes():return
    import numpy as np
    if q1.suffix=='.npz':
        with np.load(q1) as a,np.load(q2) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:np.testing.assert_allclose(a[k],b[k],rtol=1e-9,atol=1e-10)
    elif q1.suffix in ('.json','.csv'):
        def same(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:same(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for u,v in zip(a,b):same(u,v)
            elif a!=b:assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10),(a,b)
        get=rows if q1.suffix=='.csv' else lambda x:json.loads(read(x))
        same(get(q1),get(q2))
    else:assert read(q1).strip()==read(q2).strip(),q1
def repeat(rebuild):
    with tempfile.TemporaryDirectory(prefix='p1review_') as nd:
        tmp=Path(nd);paper=tmp/'candidate';data=tmp/'revision21'
        for d in ('figures','tables','sections','vendor'):
            shutil.copytree(P/d,paper/d,ignore=shutil.ignore_patterns('*.log','*.aux','*.out','*.blg','*.spl','__pycache__'))
        for f in ('main.tex','supplement.tex','refs.bib'):shutil.copy2(P/f,paper/f)
        shutil.copytree(OLD,tmp/'evidence',ignore=shutil.ignore_patterns('*.log','*.aux','__pycache__','previous_source'))
        shutil.copytree(HERE,data,ignore=shutil.ignore_patterns('results','__pycache__'))
        for f in ('paths.py','regional.py','regional_check.py','print_tables.py'):
            execute(tmp,'revision21/'+f)
        for q in R.iterdir():
            if q.suffix in ['.csv','.json','.npz']:compare(q,data/'results'/q.name)
        for f in ('regional21','matched21','history21','comparison21'):
            compare(P/'tables'/(f+'.tex'),paper/'tables'/(f+'.tex'))
        if rebuild:
            shutil.copy2(HERE/'compile.py',tmp/'compile.py')
            execute(tmp,'revision21/figures.py')
            execute(tmp,'compile.py')
            for doc in ('main','supplement'):
                name=doc+'_2_3_21.pdf'
                def body(p):return subprocess.check_output(['pdftotext','-layout',str(p),'-'],stderr=subprocess.PIPE).split()
                assert body(tmp/name)==body(PDF/name),name
        print('All regenerated traces, tables and secondary results agree.',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without Python optimization flags.')
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    for k in ['check','recompute','rebuild']:flags.add_argument('--'+k,action='store_true')
    args=parser.parse_args()
    check()
    if args.rebuild or args.recompute:repeat(args.rebuild)
