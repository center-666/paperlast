"""Generate numeric rows directly from the two experiments, preserving their distinct denominators."""
from pathlib import Path
import csv,io,json
from math import radians,cos
import numpy as np
root=Path(__file__).resolve().parent
inp=root/'input';D=root/'tables'; out=root/'candidate/tables'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rows(name, lines):
    (out/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,line))+r'\\' for line in lines)+'\n',encoding='utf8')
def fmt(x,n=3):return f'{float(x):.{n}f}'
def main():
    out.mkdir(exist_ok=True,parents=True)
    front=read(inp/'frontier.csv')
    rows('states',[(r'$'+f'{s:g}'+r'^\circ$',fmt(cos(radians(s/2)),5),fmt(r['gamma'],5),r['min_states'],'Yes' if int(r['min_states'])==4 else 'No') for r in front if (s:=float(r['s_deg'])) in (45,48,55,60,65,67.5,70,90)])
    tabs=read(D/'link_information.csv');ps=read(D/'link_power.csv')
    l=[]
    for tag in tabs:
        e=tag['edge']
        s=[r'$'+e.replace('->',r'\to ')+r'$',fmt(tag['c'],4)]
        for k in ['U','F']:
            x=[r for r in ps if r['study']=='B' and r['schedule']==k and r['edge']==e]
            assert len(x)==3
            s.append(fmt(100*np.mean([float(r['third_lower']) for r in x]),2))
            s.append(fmt(100*float(tag[k+'_matched']),2))
            s.append(fmt(100*float(tag[k+'_alternate']),2))
        l.append(s+[fmt(tag['k_match'],4),fmt(tag['k_alt'],4)])
    rows('by_link',l)
    x=read(D/'history_cells.csv')
    l=[]
    for i in range(6):
        z=[r for r in x if int(r['scene'])==i and r['wave']=='alternating']
        item=[r'$'+z[0]['direction']+r'^\circ$',z[0]['onset']]
        for k in ['U','F']:
            r=next(r for r in z if r['arm']==k)
            item+=[fmt(r['alarm_only'],5),fmt(r['with_history'],5),fmt(r['difference'],5),r['extra']]
        l.append(item)
    rows('by_cell',l)
    y=read(inp/'confirmation_metrics.csv')
    l=[]
    for k,lab in [('F','F'),('U','U'),('P42',r'$p=0.42$'),('A10','A10'),('Q0','Q0'),('T','T')]:
        plus,minus=[r for r in y if r['arm']==k]
        assert plus['wave']=='matched' and minus['wave']=='alternating'
        l.append([lab,fmt(100*float(plus['hit3']),2),fmt(100*float(minus['hit3']),2),
                  minus['total_trigger'],plus['total_extra'],minus['total_extra']]+[fmt(minus[k],4) for k in ('early3','last30','after20','admitted_sq_per_edge_tick')])
    rows('transients',l)
    trials=read(D/'new_paths.csv')
    decisions=read(D/'admission_design.csv')
    missing=lambda arm,gate:[int(x['excluded']) for x in decisions if x['arm']==arm and x['rule']==gate]
    def tag(arm,gate):
        name={'rank':'Rank','turn':'Seven changes','alarm':'Alarm only','joint_rank':'Joint rank'}
        return name.get(gate,'$'+gate[1:]+'$')
    brief=[];detailed=[]
    for r in trials:
        k=r['schedule'];q=r['gate']
        if q=='joint_rank':continue
        drop=missing(k,q)
        drop=str(min(drop)) if min(drop)==max(drop) else str(min(drop))+'--'+str(max(drop))
        v=[k,tag(k,q),drop,fmt(r['cost_pct'],4)]
        v.extend([fmt(r[s],5) for s in ['matched','alternating','mixture']])
        detailed.append(v+[fmt(r['alternating_99'],4),int(r['alternating_extra'])])
        if (k=='F' and q in ('rank','turn','E1000','E3000','E10000')) or (k=='A10' and q=='alarm'):
            brief.append([k,tag(k,q),drop,fmt(r['cost_pct'],4),fmt(r['alternating'],5)])
    rows('energy',brief);rows('energy_all',detailed)
    rows('variance',[[r['variance'],fmt(r['threshold'],4),fmt(100*float(r['far']),2),fmt(r['early_clean_rmse'],5),
       fmt(r['early_event_rmse'],5),fmt(r['gap'],5),fmt(100*float(r['detection']),2),fmt(r['mse60'],5)] for r in read(D/'variance.csv')])
    print('Main and supplementary numeric rows generated.')
if __name__=='__main__':main()
