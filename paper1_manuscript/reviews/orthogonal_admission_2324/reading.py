"""Build Section 2 independently, with no dependency on the rest of the article."""
from pathlib import Path
import os,subprocess,shutil,re,tempfile
def reading(source,output):
    with tempfile.TemporaryDirectory(prefix='sec2_') as root:
        folder=Path(root)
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
    reading(root/'candidate/sections/02_problem_and_detectability.tex',root/'P1_2_3_24_Section_2.pdf')
