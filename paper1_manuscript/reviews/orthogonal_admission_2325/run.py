"""Verify the reader examples and table denominators against archived observations. No new simulations."""
from pathlib import Path
from itertools import combinations
from math import cos,sin,radians,sqrt,isclose,floor
import re,csv,json,hashlib,sys,subprocess,shutil,tempfile,argparse
HERE=Path(__file__).resolve().parent
STAND=(HERE.parent/'candidate').is_dir()
DOC=HERE.parent/'candidate' if STAND else HERE.parents[1]
BASE=HERE.parent if STAND else DOC
A=HERE.parent/'orthogonal_admission_2320'
B=HERE.parent/'orthogonal_admission_2321'
def read(p):return p.read_text(encoding='utf-8-sig')
def load(p):return json.loads(read(p))
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(n):
    lines=read(DOC/'tables'/(n+'.tex')).splitlines()
    return [[s.strip() for s in line.rstrip()[:-2].split('&')] for line in lines if line.rstrip().endswith('\\\\') and '&' in line]
def sha(p):
    b=p.read_bytes()
    if p.suffix in ('.tex','.bib','.py','.md','.txt'):b=b.replace(b'\r\n',b'\n')
    return hashlib.sha256(b).hexdigest()
def compare(value,printed):
    x=printed.strip().strip('$')
    if x.startswith('<'):
        assert 0<=float(value)<float(x[1:])
        return
    scale=10**(-len(x.partition('.')[2]))
    assert abs(float(value)-float(x))<=.500001*scale+1.e-11,(value,x)
def angle(x,y):
    return abs((x-y+180)%360-180)
import regional_ranks, design_checks

def check():
    design_checks.check()
    ranks=regional_ranks.check()
    print("Verified observability ranks at lengths 1, 2 and 4.",ranks["ranks"],flush=True)
    if STAND and (BASE/'SHA256SUMS.txt').exists():
        for line in read(BASE/'SHA256SUMS.txt').splitlines():
            digest,k=line.split('  ',1);file=(BASE/k).resolve()
            assert file.is_relative_to(BASE.resolve()) and hashlib.sha256(file.read_bytes()).hexdigest()==digest,k
    for k,h in load(HERE/'checksums.json').items():
        a,b=k.split('/',1);path={'src':DOC,'out':BASE,'data20':A,'data21':B,'scripts':HERE}[a]/b
        assert sha(path)==h,k
    source=read(DOC/'main.tex')
    sections=[read(DOC/(x+'.tex')) for x in re.findall(r'\\input\{(sections/[^}]+)\}',source)]
    assert len(sections)==8
    main='\n'.join(sections);sup=read(DOC/'supplement.tex')
    for tex in (main,sup):
        labels=re.findall(r'\\label\{([^}]+)\}',tex)
        refs=set(re.findall(r'\\(?:eq)?ref\{([^}]+)\}',tex))
        assert len(labels)==len(set(labels)) and refs<=set(labels),refs-set(labels)
        for x in re.findall(r'\\inputrows\s+(\S+)',tex):assert (DOC/x).is_file(),x
        for x in re.findall(r'\\includegraphics(?:\[[^]]+\])?\{([^}]+)\}',tex):assert (DOC/'figures'/x).is_file(),x
    cites={k for m in re.findall(r'\\cite\{([^}]+)\}',main+read(DOC/'tables/matched21.tex')) for k in m.split(',')}
    bib=set(re.findall(r'@\w+\{([^,]+),',read(DOC/'refs.bib')))
    assert cites<=bib,cites-bib
    for kind,n in [('theorem',3),('proposition',4),('corollary',2),('lemma',0),('proof',8)]:
        assert main.count('\\begin{'+kind+'}')==main.count('\\end{'+kind+'}')==n,(kind,main.count('\\begin{'+kind+'}'))
    assert [x.count(r'\subsection{') for x in sections[2:6]]==[5,6,4,3]
    seq=['eq:estimator','eq:passive','eq:decode','ass:output','eq:template','eq:score','prop:rank','eq:separation','eq:axial','eq:admission','eq:information']
    order=[main.index(r'\label{'+s+'}') for s in seq]
    assert order==sorted(order)
    assert r'\WatermarkDesignAppendix' in sections[7] and sections[7].count(r'\appendix')==1
    assert r'\label{eq:score}' not in sections[4]
    assert r'output form' in sections[4]
    assert r'\label{eq:wm_general}' in sections[3]
    assert r'\inputrows tables/states.tex' in sections[5]
    assert main.index(r'\label{sec:budget}')<main.index(r'\label{eq:budget}')<main.index(r'\label{sec:experiments}')
    assert 'The scalar estimate in the first part' not in main
    assert '0.6160' in sections[0] and '0.1096' in sections[6]
    assert r'\theta_{\rm off}' in main and r'\vartheta' not in main
    assert 'Section 4.4' in sup
    formulation=sections[2]
    ids=re.findall(r'\\label\{([^}]+)\}',formulation)
    ordered=['eq:'+s for s in 'sys_model measurement predict estimator aggregate window parity_cov parity whiten z passive attack shifted_window passive_equality passive_probability passive_error passive_mse'.split()]
    assert [k for k in ids if k.startswith('eq:')]==ordered
    assert [k for k in ids if k.startswith('ass:')]==['ass:system','ass:sync','ass:indep']
    assert r'\label{eq:score}' in sections[3] and r'\label{eq:admission}' in sections[3]
    assert r'\eqref{eq:passive_error}' in sections[4]
    assert r'\mathcal N_i^{\rm a}' not in main and r'\widehat H_' not in main
    assert r'\label{eq:score}' not in formulation
    assert r'\label{eq:passive}' not in sections[3]
    assert len(re.findall(r'\\bibitem\[\d+\]',formulation))==5
    assert formulation.count(r'\emph{Problem ')==3
    graph=load(A/'input/examples.json')['K10s65']
    assert len(graph)==10
    gains={}
    for u,row in graph.items():
        x=int(u);ys=list(map(int,row));assert len(set(ys))==3 and u not in row
        assert min(angle(a,b) for a,b in combinations(ys,2))>=65
        assert all(str(y) in graph and sin(radians(x))*sin(radians(y))<1e-12 for y in ys)
        offsets=[angle(x+180,y) for y in ys]
        gain=cos(radians(max(offsets)/2))
        assert isclose(gain,min(abs(sin(radians((y-x)/2))) for y in ys),abs_tol=1e-12)
        gains[x]=gain
        if x in [65,50]:
            assert ys==[180,245,310]
            assert offsets==({65:[65,0,65],50:[50,15,80]}[x])
    assert round(gains[65],5)==.84339 and round(min(gains.values()),5)==.76604 and abs(gains[50]-min(gains.values()))<1e-12
    for row in table('states'):
        psi=float(row[0].split('^')[0].strip('$'));n=floor(180/psi);pitch=180/n
        w=min(pitch,(2*n*psi-180)/(n-1))
        compare(cos(radians(psi/2)),row[1]);compare(cos(radians(w/2)),row[2])
        assert int(row[3])==(2*n if psi>=(1-1/(2*n))*pitch else 6*n-2)
    assert 4*67.5-180==90 and 2*70+(2*70-90)==190
    assert isclose(sqrt(16)/(.5/sqrt(2)),8*sqrt(2)) and (15+1)/(.5**2)==64
    f={x['method']:x for x in rows(A/'input/main13_DETECTION.csv')}
    g=rows(A/'input/main13_FUSION.csv')
    for row,s in zip(table('matched21'),g,strict=True):
        key=s['method']
        if key in f:
            item=f[key]
            assert [int(item[h]) for h in ('calibration_trials','validation_trials','attack_trials')]==[8192,8192,6144]
            for col,x in zip(('far','zero','minus45','plus45','overall'),row[1:6],strict=True):compare(float(item[col])*100,x)
        else:assert row[1:6]==['--']*5
        compare(s['attack_mean'],row[6]);compare(s['recovery'],row[7])
    hist={x['arm']:x for x in rows(A/'tables/same_alarm.csv')}
    r={x['arm']:x for x in rows(A/'tables/history_comparison.csv') if x['wave']=='alternating'}
    for arm,row in zip(('F','P42','U','A10','Q0','T'),table('history21'),strict=True):
        x=hist[arm]
        compare(float(x['matched_d3'])*100,row[1]);compare(float(x['alternating_d3'])*100,row[2])
        for col,v in zip(('matched_original','matched','alternating_original','alternating'),row[3:7],strict=True):compare(x[col],v)
        compare(r[arm]['alarm_only_p99'],row[7]);compare(x['alternating_p99'],row[8]);compare(x['nominal_pct'],row[9])
        assert int(r[arm]['n'])==24576
    assert all(int(x['n'])==32768 for x in rows(A/'input/confirmation_health.csv'))
    assert round(100*(1-float(hist['F']['alternating'])/float(hist['F']['alternating_original'])),2)==82.22
    assert [round(100*float(x),2) for x in (f['Weighted']['overall'],hist['F']['matched_d3'])]==[85.98,85.58]
    trace=load(B/'results/traces.json');assert trace['path_n']==3072 and trace['receiver']==0
    final=next(x for x in rows(B/'results/mean_trace.csv') if int(x['relative'])==59)
    assert [round(float(final[x]),2) for x in ('ungated','alarm','history')]==[69.69,4.56,.30]
    regional=rows(B/'results/regional.csv')
    assert all(int(x['paths'])==4096 for x in regional)
    for row,policy in zip(table('regional21'),('always','exclude','alarm','history'),strict=True):
        for item,rate in zip(regional,row[1:4],strict=True):compare(item[policy],rate)
        compare(regional[0][policy+'_component3'],row[4])
    assert max(float(x['norm']) for x in rows(B/'results/regional_modes.csv'))<.997
    budget=rows(B/'results/matched_comparison.csv')
    for row,item in zip(table('comparison21'),budget,strict=True):
        for ref,n in zip(('matched_d3','matched_first3','alternating_d3','alternating_first3','alternating_last30','alternating_mse','alternating_p99','cost'),row[2:],strict=True):compare(item[ref],n)
    if shutil.which('pdftotext'):
        for tag in ['main','supplement']:
            name=tag+'_2_3_25.pdf'
            txt=subprocess.check_output(['pdftotext','-layout',str(BASE/name),'-'],stderr=subprocess.PIPE).decode('utf8','replace')
            assert '??' not in txt and all(len(v.split())>120 for v in txt.split('\f')[:-1])
    print('Verified ten-state rows, state-count examples, energy limits, all main tables and independent trajectory cohorts.',flush=True)
def rebuild():
    with tempfile.TemporaryDirectory(prefix='article2325_') as td:
        temp=Path(td);draft=temp/'candidate';scripts=temp/'revision25'
        scripts.mkdir();draft.mkdir()
        for n in ('main.tex','supplement.tex','refs.bib'):shutil.copy2(DOC/n,draft/n)
        for folder in ('sections','vendor','figures','tables'):
            shutil.copytree(DOC/folder,draft/folder,ignore=shutil.ignore_patterns('*.log','*.aux','*.blg','*.out','*.spl','__pycache__'))
        shutil.copyfile(HERE/'reading.py',temp/'reading.py')
        for n in ('figures.py','compile.py'):
            script=scripts/n if n=='figures.py' else temp/n
            shutil.copyfile(HERE/n,script)
            subprocess.run([sys.executable,'-B',str(script)],cwd=temp,check=True)
        for name in ('main_2_3_25.pdf','supplement_2_3_25.pdf','P1_2_3_25_Section_2.pdf','P1_2_3_25_Section_3.pdf','P1_2_3_25_Sections_2_3.pdf'):
            def content(q):return subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(q),'-'],stderr=subprocess.PIPE).split()
            assert content(temp/name)==content(BASE/name),name
    print('Rebuilt all revised figures and matched all five English PDFs.',flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without optimization.')
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--rebuild',action='store_true')
    args=parser.parse_args()
    check()
    if args.rebuild:
        import check_moments
        check_moments.check()
        design_checks.matrix()
        regional_ranks.verify_gains()
        rebuild()
