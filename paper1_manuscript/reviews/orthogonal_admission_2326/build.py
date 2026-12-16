"""Build the English manuscript, supplement and parallel Section 3 copies."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
DOC = ROOT.parents[1]


def run(command, cwd, env):
    result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout.decode('utf-8', 'replace')[-4500:])
    return result.stdout


def compile_tex(work, stem, engine, env, bibliography=False):
    command = [engine]
    if os.name == 'nt':
        command.append('--disable-installer')
    command += ['-interaction=nonstopmode', '-file-line-error', '-halt-on-error',
                '-no-shell-escape', stem + '.tex']
    run(command, work, env)
    if bibliography:
        run(['bibtex', stem], work, env)
    for _ in range(3 if bibliography else 2):
        run(command, work, env)
    log = (work / (stem + '.log')).read_text(encoding='utf-8', errors='replace')
    (ROOT / (stem + '.build.log')).write_text(log, encoding='utf-8')
    warnings = [line.strip() for line in log.splitlines()
                if re.search('Overfull|Underfull|Warning|Missing character|Output written', line)]
    if re.search(r'Overfull \\hbox|undefined references|undefined citations|multiply defined|Missing character', log):
        raise RuntimeError('\n'.join(warnings))
    return warnings


def inspect(pdf, warnings):
    raw = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(pdf), '-'],
                                  stderr=subprocess.PIPE)
    text = raw.decode('utf-8')
    assert '??' not in text, pdf
    return dict(pages=text.count('\f'), bytes=pdf.stat().st_size,
                sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(), diagnostics=warnings)


def build():
    result = {}
    with tempfile.TemporaryDirectory(prefix='p1_2326_') as name:
        work = Path(name)
        for folder in ('sections', 'tables', 'figures', 'vendor'):
            shutil.copytree(DOC / folder, work / folder)
        for file in ('main.tex', 'supplement.tex', 'refs.bib'):
            shutil.copyfile(DOC / file, work / file)
        env = os.environ.copy()
        env['SOURCE_DATE_EPOCH'] = '1797206400'
        for key in ('TEXINPUTS', 'BSTINPUTS'):
            env[key] = str(work / 'vendor/elsarticle') + os.pathsep + env.get(key, '')
        shutil.copyfile(ROOT / 'four_state_exclusion.tex', work / 'four_state_exclusion.tex')
        compile_tex(work, 'four_state_exclusion', 'pdflatex', env)
        shutil.copyfile(work / 'four_state_exclusion.pdf', work / 'figures/four_state_exclusion.pdf')
        shutil.copyfile(work / 'four_state_exclusion.pdf', DOC / 'figures/four_state_exclusion.pdf')
        for stem in ('main', 'supplement'):
            warnings = compile_tex(work, stem, 'pdflatex', env, bibliography=stem == 'main')
            target = DOC / (('main' if stem == 'main' else 'supplement') + '_2_3_26.pdf')
            shutil.copyfile(work / (stem + '.pdf'), target)
            result[target.name] = inspect(target, warnings)
            (ROOT / (target.stem + '.build.log')).write_text('\n'.join(warnings) + '\n', encoding='utf-8')
            if stem == 'main':
                aux = (work / 'main.aux').read_text(encoding='utf-8')
                labels = dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}', aux))
                assert labels['eq:decode'] == '18'
                assert labels['eq:mean_energy'] == '28'
                assert labels['eq:admission'] == '29'
                assert labels['eq:information'] == '30'
                assert labels['thm:minimax_margin'] == '1'
                assert labels['prop:orientation'] == '2'
                citations = dict(re.findall(r'\\bibcite\{([^}]+)\}\{\{(\d+)\}', aux))
                source3 = (DOC / 'sections/03_scheduling_optimality.tex').read_text(encoding='utf-8')
                for key, number in re.findall(r'\\@namedef\{b@([^}]+)\}\{(\d+)\}', source3):
                    assert citations[key] == number, (key, number, citations.get(key))
                result['key_equation_numbers'] = {k: labels[k] for k in (
                    'eq:decode', 'eq:mean_energy', 'eq:admission', 'eq:information')}
        for lang, engine in (('EN', 'pdflatex'), ('ZH', 'xelatex')):
            stem = 'P1_2_3_26_Section_3_' + lang
            if lang == 'EN':
                source = (DOC / 'sections/03_scheduling_optimality.tex').read_text(encoding='utf-8')
                (work / (stem + '.tex')).write_text(source, encoding='utf-8')
                shutil.copyfile(work / (stem + '.tex'), ROOT / (stem + '.tex'))
            else:
                shutil.copyfile(ROOT / (stem + '.tex'), work / (stem + '.tex'))
            warnings = compile_tex(work, stem, engine, env)
            target = ROOT / (stem + '.pdf')
            shutil.copyfile(work / (stem + '.pdf'), target)
            result[target.name] = inspect(target, warnings)
        # A combined reading copy preserves the unchanged second section.
        section2 = DOC / 'P1_2_3_25_Section_2.pdf'
        if section2.exists():
            target = ROOT / 'P1_2_3_26_Sections_2_3_EN.pdf'
            continued = 'section3_continued'
            source = (ROOT / 'P1_2_3_26_Section_3_EN.tex').read_text(encoding='utf-8')
            source = source.replace(r'\begin{document}',
                                    r'\begin{document}\setcounter{page}{3}', 1)
            (work / (continued + '.tex')).write_text(source, encoding='utf-8')
            compile_tex(work, continued, 'pdflatex', env)
            run(['pdfunite', str(section2), str(work / (continued + '.pdf')), str(target)], work, env)
            raw = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(target), '-'],
                                          stderr=subprocess.PIPE).decode('utf-8')
            numbers = [page.split()[-1] for page in raw.split('\f') if page.strip()]
            assert numbers == [str(k) for k in range(1, 6)], numbers
            result[target.name] = inspect(target, [])
    (ROOT / 'build_report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


def package():
    output = ROOT / 'P1_2_3_26_source.zip'
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for folder in ('sections', 'tables', 'figures', 'vendor'):
            for path in (DOC / folder).rglob('*'):
                if path.is_file():
                    archive.write(path, path.relative_to(DOC).as_posix())
        for file in ('main.tex', 'supplement.tex', 'refs.bib', 'P1_2_3_25_Section_2.pdf'):
            archive.write(DOC / file, file)
        for path in ROOT.iterdir():
            if path.is_file() and path.suffix in ('.py', '.tex', '.md', '.json'):
                archive.write(path, path.relative_to(DOC).as_posix())
        for path in (ROOT / 'P1_2_3_26_Section_3_EN.pdf', ROOT / 'P1_2_3_26_Section_3_ZH.pdf',
                     DOC / 'main_2_3_26.pdf', DOC / 'supplement_2_3_26.pdf'):
            archive.write(path, 'reading/' + path.name)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
    print('Source archive', output, output.stat().st_size)


if __name__ == '__main__':
    build()
    package()
