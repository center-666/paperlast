"""Build Section 2 independently, with no dependency on the rest of the article."""
from pathlib import Path
import os,subprocess,shutil,re,tempfile
def reading(source,output):
    with tempfile.TemporaryDirectory(prefix='sec2_') as root:
        folder=Path(root)
        # Retain the job name of the unchanged Section 2.
        stem='P1_2_3_24_Section_2'
        shutil.copyfile(source,folder/(stem+'.tex'))
        cmd=['pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape',stem+'.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        env=dict(os.environ,SOURCE_DATE_EPOCH='1797388200')
        for _ in range(3):
            r=subprocess.run(cmd,cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if r.returncode:
                print(r.stdout.decode('utf8','replace')[-1650:])
                raise RuntimeError('Error compiling Section 2')
        log=(folder/(stem+'.log')).read_text(encoding='utf8',errors='replace')
        warnings=[v for v in log.splitlines() if re.search(r'Warning|Underfull|Overfull|Missing character|undefined|multiply defined|Output written',v)]
        print('Standalone',warnings)
        assert not re.search(r'Overfull|undefined references|undefined citations|multiply defined|Missing character',log)
        pdf=folder/(stem+'.pdf')
        s=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(pdf),'-'],stderr=subprocess.PIPE)
        assert b'??' not in s and b'References for Section 2' in s and b'Problem 3' in s
        shutil.copyfile(pdf,output)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    reading(root/'candidate/sections/02_problem_and_detectability.tex',root/'P1_2_3_25_Section_2.pdf')

def textpages(pdf):
    txt=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(pdf),'-'],stderr=subprocess.PIPE)
    assert b'??' not in txt
    return [p.split() for p in txt.split(b'\f')[:-1]]

def section3(source,output,folder=None,first=1):
    with tempfile.TemporaryDirectory(prefix='p1s3_') as tmp:
        work=Path(tmp)
        stem='P1_2_3_25_Section_3'
        body=source.read_text(encoding='utf-8-sig')
        if first!=1:
            body=body.replace(r'\begin{document}',r'\begin{document}\setcounter{page}{'+str(first)+'}',1)
        (work/(stem+'.tex')).write_text(body,encoding='utf-8')
        cmd=['pdflatex','-interaction=nonstopmode','-file-line-error','-halt-on-error','-no-shell-escape',stem+'.tex']
        if os.name=='nt':cmd.insert(1,'--disable-installer')
        for _ in range(2):
            q=subprocess.run(cmd,cwd=work,env=dict(os.environ,SOURCE_DATE_EPOCH='1797388200'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if q.returncode:
                print(q.stdout.decode('utf8','replace')[-1900:])
                raise RuntimeError('Section 3 build')
        log=(work/(stem+'.log')).read_text(encoding='utf8',errors='replace')
        print([s for s in log.splitlines() if re.search(r'Overfull|Underfull|Warning|Missing character|Output written|undefined',s)])
        assert not re.search(r'Overfull|undefined references|undefined citations|multiply defined|Missing character',log)
        pages=textpages(work/(stem+'.pdf'))
        assert len(pages)==3 and b'(18)' in pages[0] and b'(29)' in pages[1] and b'(A.5)' in pages[2]
        if folder:
            for e in ('.log','.aux'):shutil.copyfile(work/(stem+e),folder/(stem+e))
        shutil.copyfile(work/(stem+'.pdf'),output)

def combined(source,second,third,out):
    with tempfile.TemporaryDirectory(prefix='combined_') as d:
        tmp=Path(d)/'s3.pdf'
        section3(source,tmp,first=3)
        subprocess.run(['pdfunite',str(second),str(tmp),str(out)],check=True,stderr=subprocess.PIPE)
    pair=textpages(out)
    assert len(pair)==5 and pair[:2]==textpages(second)
    assert [p[:-1] for p in pair[2:]]==[p[:-1] for p in textpages(third)]
    assert [p[-1] for p in pair]==[str(i).encode() for i in range(1,6)]
    print('Combined reading copy matches both inputs, pages 1 through 5.')
