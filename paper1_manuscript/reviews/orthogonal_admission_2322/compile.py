"""Build 2.3.22 from the isolated LaTeX tree, never in the baseline directory."""
import shutil,sys,os,subprocess,re,json,tempfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT/'candidate'
(ROOT/'tables').mkdir(exist_ok=True)
def build(name,tag):
    with tempfile.TemporaryDirectory(prefix='p1latex_') as dir:
        cwd=Path(dir)/'src'
        shutil.copytree(P,cwd,ignore=shutil.ignore_patterns('*.log','*.aux','*.bbl','*.blg','*.out','*.spl'))
        env=os.environ.copy()
        for key in ('TEXINPUTS','BSTINPUTS'):
            env[key]=str(cwd/'vendor/elsarticle')+os.pathsep+env.get(key,'')
        env['SOURCE_DATE_EPOCH']='1797388200'
        def call(cmd):
            proc=subprocess.run(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if proc.returncode!=0:
                print(proc.stdout.decode('utf8','replace')[-2350:]);raise RuntimeError(cmd)
        cmd=['pdflatex','-interaction=nonstopmode','-file-line-error','-halt-on-error','-no-shell-escape',name+'.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        call(cmd)
        if name=="main":call(['bibtex',name])
        for _ in range(3 if name=='main' else 2):call(cmd)
        log=(cwd/(name+'.log')).read_text(encoding='utf8',errors='replace')
        out=ROOT/(tag+'.pdf')
        shutil.copyfile(cwd/(name+'.pdf'),out)
        for ext in (['.aux','.log','.blg','.bbl'] if name=='main' else ['.aux','.log']):
            shutil.copyfile(cwd/(name+ext),ROOT/'tables'/(tag+ext))
        report=[s.strip() for s in log.splitlines() if any(x in s for x in ['Overfull','Underfull','undefined','multiply defined','Missing character','LaTeX Warning:','Output written','Package hyperref Warning:'])]
        print(tag,*report,sep='\n')
        if name=='main':
            b=(cwd/'main.blg').read_text(encoding='utf8',errors='replace')
            print([s for s in b.splitlines() if 'Warning' in s or 'error' in s])
        assert not re.search(r'undefined references|undefined citations|multiply defined|Missing character|Overfull',log),report
        text=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(out),'-'],stderr=subprocess.PIPE).decode('utf8')
        print('Page count',text.count('\f'),'references resolved',('??' not in text))
        assert '??' not in text
        return dict(pages=text.count('\f'),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),diagnostics=report)
if __name__=="__main__":
    result={}
    for name,tag in [('main','main_2_3_22'),('supplement','supplement_2_3_22')]:
        if len(sys.argv)==1 or name in sys.argv[1:]:
            result[tag]=build(name,tag)
    if len(result)==2:(ROOT/'tables/build.json').write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
