"""Check values printed in the paper against the frozen inputs and recomputed tables."""
import re, csv, json, hashlib, shutil, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
src=root/'candidate'; D=root/'tables'; I=root/'input'
def read(p):return p.read_text(encoding='utf-8-sig')
def load(p):return json.loads(read(p))
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v,s):
    s=s.strip().strip('$')
    assert abs(float(s)-float(v)) <= 0.500001*10**(-len(s.split('.')[-1]))+1.e-11,(v,s)
def tab(name):
    lines=read(src/'tables'/(name+'.tex')).splitlines()
    a=[x.strip() for x in lines if x.strip().endswith('\\\\') and '&' in x]
    return [[s.strip() for s in x[:-2].split('&')] for x in a]
def paper(source,expected_fig,expected_tables):
    tex=read(src/(source+'.tex'))
    used=set()
    def sub(m):
        name=m.group(1)
        if not name.endswith('.tex'):name+='.tex'
        used.add(name)
        return read(src/name)
    for _ in range(3):
        tex=re.sub(r'\\input\{([^}]+)\}',sub,tex)
    for x in re.findall(r'\\inputrows\s+(\S+)',tex):assert (src/x).exists()
    labels=re.findall(r'\\label\{([^}]+)\}',tex)
    assert len(set(labels))==len(labels)
    refs=set(re.findall(r'\\(?:eq)?ref\{([^}]+)\}',tex))
    assert refs.issubset(set(labels)),refs-set(labels)
    keys=set(k for t in re.findall(r'\\cite\{([^}]+)\}',tex) for k in t.split(','))
    bib=set(re.findall(r'@\w+\{([^,]+),',read(src/'refs.bib')))
    assert keys.issubset(bib),keys-bib
    figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',tex)
    assert len(figures)==expected_fig
    for f in figures:assert (src/'figures'/f).is_file()
    assert tex.count(r'\begin{table')==expected_tables
    if source=='main':
        assert tex.count(r'\begin{theorem}')==3 and tex.count(r'\begin{proposition}')==3
        assert tex.count(r'\begin{lemma}')==0 and tex.count(r'\begin{corollary}')==1
        assert all(x in tex for x in [r'\label{eq:last_rank}',r'\ker W_s=\operatorname{im}H_{0,s}',r'\varphi_{ij,k}=b_{ij,k}h_{ij,k}',r'\pi_{\max}',r'K_{\min}',r'\label{eq:one_step}'])
        assert '3+2\\sqrt2' in tex and '67.5' in tex and 'C6' not in tex
        assert r'\ker V\subseteq\ker T' in tex and r'(\tau+1)/\kappa_{ij}^2' in tex
        assert 'Appendix~\\ref{app:proof}' not in tex
    else:assert 'C6 had a larger' in tex
    build=load(D/'build.json')[source+'_2_3_20']
    pdf=root/(source+'_2_3_20.pdf')
    assert pdf.stat().st_size>100000 and pdf.read_bytes().startswith(b'%PDF')
    assert digest(pdf)==build['sha256']
    assert not any(re.search(r'Overfull|Underfull|multiply defined|undefined|Missing character|Warning',v) for v in build['diagnostics'])
    if shutil.which('pdftotext'):
        text=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(pdf),'-'],stderr=subprocess.PIPE).decode('utf8')
        pages=text.split('\f')[:-1]
        assert len(pages)==build['pages'] and min(len(x.strip()) for x in pages)>1100
        assert '??' not in text and 'Appendix Appendix' not in text and 'implementation..' not in text
        if source=='main':
            assert all(k in text for k in ['0.616036','0.109557','81.23','84.06','0.46038','67.5','0.30115'])
            assert text.index('Table 6:') < text.index('Appendix A. Proof')
    return dict(pages=build['pages'],tables=expected_tables,figures=len(figures),labels=len(labels),references=len(keys))
def check():
    for name,sha in load(I/'plot_inputs.json').items():assert digest(I/name)==sha
    A=load(I/'source_receipt.json')
    assert A['commit'].startswith('30a68072')
    assert A['review_source']['n']==29
    for x,v in A['files'].items():
        if (I/Path(x).name).exists():assert digest(I/Path(x).name)==v
    audit=load(D/'audit.json');chk=load(D/'independent.json')
    assert audit['sv_pairs']==13032 and audit['raw_formula_error']<2e-14 and audit['mean_entry_drift']<1e-14
    assert len(rows(I/'frontier.csv'))==141 and len(rows(D/'certificate.csv'))==96
    assert sum(int(x['rank_fail']) for x in rows(D/'certificate.csv'))==12
    assert abs(chk['kappa_all']-.02780012699)<3e-11 and chk['mask_rho_all']<.097
    assert max(max(i.values()) for i in chk['differences'])<1e-13
    assert load(D/'phase_lengths.json')['cases']==98400
    assert load(D/'replay.json')['first_alarm_comparisons']==576
    a=rows(I/'main13_DETECTION.csv')
    d=tab('unified_detection')[-9:];assert len(d)==len(a)==9
    for srcrow,t in zip(a,d):
        for k,s in zip(['threshold','far','zero','minus45','plus45','overall'],t[1:],strict=True):unit(float(srcrow[k])*(1 if k=='threshold' else 100),s)
    v=rows(I/'main13_FUSION.csv');args=tab('unified_fusion')[-11:];assert len(args)==len(v)==11
    for r,l in zip(v,args):
        for k,s in zip(['k52','attack_mean','attack_max','recovery'],l[1:],strict=True):unit(float(r[k]),s)
    for s,r in zip(tab('orientation')[-4:],(0,60,90,180)):
        u=rows(D/'curve.csv')[r]
        for k,m in zip(('phiU','phiF','gamma_raw','min_white2','min_word3'),s[1:],strict=True):unit(u[k],m)
    y={v['arm']:v for v in rows(D/'same_alarm.csv')}
    for arm,t in zip(('F','U','P42','A10','Q0','T'),tab('independent')[-6:],strict=True):
        r=y[arm]
        unit(float(r['far'])*100,t[1])
        if arm in ('F','U','P42'):unit(r['nominal_pct'],t[2])
        for k,z in zip(['matched_original','matched','alternating_original','alternating'],t[3:7],strict=True):unit(r[k],z)
        if arm in ('F','U','P42'):
            h=next(j for j in rows(D/'history_comparison.csv') if j['arm']==arm and j['wave']=='alternating')
            for key,num in zip(('difference','lo','hi'),re.findall(r'-?[0-9]+\.\d+',t[-1]),strict=True):unit(h[key],num)
    for r,t in zip(rows(D/'link_information.csv'),tab('by_link'),strict=True):
        unit(r['c'],t[1])
        for k,j in [('U_matched',3),('U_alternate',4),('F_matched',6),('F_alternate',7)]:unit(float(r[k])*100,t[j])
        unit(r['k_match'],t[-2]);unit(r['k_alt'],t[-1])
    supp=read(src/'supplement.tex')
    for r in rows(D/'link_information.csv'):
        tag=r['edge'].replace('->',r'\to')
        assert any(tag in l and all(format(float(r[x]),'.3f') in l for x in ('scalar','matrix_bound','window')) for l in supp.splitlines()),tag
    assert len(tab('states'))==8 and len(tab('transients'))==6 and len(tab('by_cell'))==6
    assert float(rows(I/'confirmation_primary.csv')[0]['lower'])>0
    assert len(tab('energy_all'))==21 and len(tab('energy'))==6 and len(tab('variance'))==4
    assert digest(I/'design_v1.json')=='2d27ec45a4685234e9ed2689396673edb13b62ef0d0b6151ad6e334a8c709ea0'
    more=load(D/'additional_checks.json')
    assert more['isotropic_joint_fail']==12 and more['missed_by_turn']==8
    assert more['joint_and_separate_error']<1e-10 and more['position_error']<1e-10
    assert load(D/'terminal.json')['terminal_cases']==168
    contrast=load(D/'new_primary.json')
    assert contrast['N']==3072 and contrast['worse']==172 and max(contrast['by_scene'])<0
    assert abs(more['primary_difference']-contrast['mean'])<1e-13
    assert abs(more['primary_relative_reduction']-.09563492)<1e-7
    for data,row in zip((z for z in rows(D/'new_paths.csv') if z['gate']!='joint_rank'),tab('energy_all'),strict=True):
        assert data['schedule']==row[0]
        for name,v in zip(('cost_pct','matched','alternating','mixture','alternating_99'),row[3:8],strict=True):
            unit(data[name],v)
        assert int(data['alternating_extra'])==int(row[8])
    for data,row in zip(rows(D/'variance.csv'),tab('variance'),strict=True):
        assert int(data['variance'])==int(row[0])
        for name,v in zip(('threshold','far','early_clean_rmse','early_event_rmse','gap','detection','mse60'),row[1:],strict=True):
            unit(float(data[name])*(100 if name in ('far','detection') else 1),v)
    return dict(main=paper('main',5,6),supplement=paper('supplement',0,8),study_A=6144,study_B=24576,calibration=32768,
                validation=32768,new_healthy=4096,new_affected=3072,variance_affected=768,checks='passed',version='2.3.20',baseline=A['commit'])
if __name__=='__main__':
    result=check()
    print(json.dumps(result,ensure_ascii=False))
