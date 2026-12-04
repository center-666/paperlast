"""Produce paired comparisons without accessing source trajectories or model code."""
from pathlib import Path
import csv,json
import numpy as np
P=Path(__file__).resolve().parent

def save(name,rows):
    with (P/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def bootstrap(x,q=False):
    s,n,k=x.shape; rng=np.random.default_rng(2026120454); result=[]
    for _ in range(200):
        ix=rng.integers(n,size=(100,s,n))
        y=x[np.arange(s)[None,:,None],ix].reshape(100,s*n,k)
        result.append(np.quantile(y,.99,axis=1) if q else y.mean(1))
    return np.concatenate(result)

def bounds(y):
    return np.quantile(y,[.025,.975],axis=0).T

def compare(x,labels,pairs,q=False):
    v=np.quantile(x,.99,axis=(0,1)) if q else x.mean((0,1))
    boot=bootstrap(x,q); rows=[]
    for a,b in pairs:
        low,hi=bounds(boot[:,a]-boot[:,b])
        rel_low,rel_hi=bounds(100*(boot[:,a]/boot[:,b]-1))
        rows.append(dict(policy=labels[a],reference=labels[b],value=v[a],base=v[b],
                         diff=v[a]-v[b],low=low,hi=hi,relative_pct=100*(v[a]/v[b]-1),
                         rel_low=rel_low,rel_hi=rel_hi))
    return rows

def main():
    with np.load(P/"evaluation_paths.npz") as f: d={k:f[k] for k in f.files}
    lock=json.loads((P/"selection.json").read_bytes()); rule=lock["rule"]; c=float(rule.split("_")[1])/100 if rule.startswith("hard_") else .50
    names=d["r2"].tolist(); a=names.index("A1");z=names.index("zero_one"); b=names.index(rule)
    pairs=[(i,0) for i in range(len(names))]+[(a,z),(z,names.index("hard_50")),(a,b),(names.index("linear"),b)]
    rows=[]
    for lab,x in [("four_step_MSE",d["j2_1"]),("healthy_node0",d["h2"][None,:,:,0]),("healthy_all50",d["h2"][None,:,:,1])]:
        rows.extend(dict(metric=lab,**r) for r in compare(x,names,pairs))
    save("table1_receivers.csv",rows)
    tail=[]
    for label,arr in [("attacked_true_MSE",d["j2_1"]),("healthy_node0_MSE",d["h2"][None,:,:,0]),("healthy_all50_MSE",d["h2"][None,:,:,1])]:
        tail.extend(dict(metric=label,**r) for r in compare(arr,names,pairs,True))
    save("table1_tail.csv",tail)
    second=[]; effects=[]; zones=[]; health=[]; transfer=[]
    for arm,name in enumerate(("IID","uniform","weighted")):
        policies=d[f"r{arm}_1"].tolist()
        ids=[policies.index("A0"),policies.index(rule)]
        j=d[f"j{arm}_1"][...,ids]; effects.append(j[...,0]-j[...,1])
        ci=bounds(bootstrap((j[...,0]-j[...,1])[...,None]))[0]
        h=d[f"h{arm}"]; flags=d[f"alarm{arm}"]; sc=d[f"z{arm}_1"]
        second.append(dict(sender=name,J_A0=j[...,0].mean(),J_rule=j[...,1].mean(),G=effects[-1].mean(),
             G_low=ci[0],G_hi=ci[1],threshold=d["cutoffs"][arm],health_alarm_hits=flags.sum(),healthy_n=flags.size,
             early3=(sc[:,:,:3]>1).any(2).mean()))
        for k,label in enumerate(("node0","all50")):
            row=compare(h[None,:,:,k],policies,[(ids[1],ids[0])])[0]
            health.append(dict(sender=name,metric=label,**row))
        for low in sorted(set([.5,c])):
            for t in range(3):
                r=sc[:,:,t]; lo=int((r<low).sum()); hi=int((r>1).sum()); gray=r.size-lo-hi
                zones.append(dict(sender=name,protection_fraction=low,packet=t+1,all_packets=r.size,
                    low=lo,gray=gray,alarm=hi,low_frac=lo/r.size,gray_frac=gray/r.size,alarm_frac=hi/r.size,
                    unalarmed=lo+gray,gray_given_unalarmed=gray/(lo+gray)))
    save("table2_sender_receiver.csv",second);save("healthy_by_sender.csv",health);save("score_regions.csv",zones)
    e=np.stack(effects,axis=-1); boot=bootstrap(e);means=e.mean((0,1))
    did=[]
    for k in (0,1):
        ci=bounds(boot[:,2]-boot[:,k])
        did.append(dict(comparison="weighted minus "+["IID","uniform"][k],difference=means[2]-means[k],low=ci[0],hi=ci[1]))
    save("table2_interaction.csv",did)
    for mult in (.5,1,2):
        tag=f"2_{mult:g}"; labels=d["r"+tag].tolist()
        ix=[labels.index("A0"),labels.index(rule)]; j=d["j"+tag][...,ix];sc=d["z"+tag]
        avg=compare(j,["A0",rule],[(1,0)])[0];pq=compare(j,["A0",rule],[(1,0)],True)[0];pc=bounds(bootstrap(j,True))
        # Report common threshold and new protection-band denominators for the complete first four steps.
        gray=((sc>=c)&(sc<=1));old=((sc>=.5)&(sc<=1))
        transfer.append(dict(multiplier_vs_half=mult,paths=768,J_A0=avg["base"],J_rule=avg["value"],
                      difference=avg["diff"],low=avg["low"],hi=avg["hi"],relative=avg["relative_pct"],rel_low=avg["rel_low"],rel_hi=avg["rel_hi"],
                      P99_A0=pq["base"],P99_A0_low=pc[0,0],P99_A0_hi=pc[0,1],
                      P99_rule=pq["value"],P99_rule_low=pc[1,0],P99_rule_hi=pc[1,1],
                      P99_difference=pq["diff"],P99_diff_low=pq["low"],P99_diff_hi=pq["hi"],
                      P99_rel=pq["relative_pct"],P99_rel_low=pq["rel_low"],P99_rel_hi=pq["rel_hi"],
                      four_packet_gray_frac=gray.mean(),four_packet_original_gray_frac=old.mean(),
                      first_three_gray_frac=gray[:,:,:3].mean(),first_three_original_gray_frac=old[:,:,:3].mean(),
                      first_three_per_edge_alarm=(sc[:,:,:3]>1).any(2).mean()))
    save("table3_transfer.csv",transfer)
    print("Numerical readback")
    for r in rows:
        if r["policy"] in ("zero_one","A1",rule,"hard_50","linear") and r["reference"] in ("A0","zero_one",rule):
            print(r["metric"],r["policy"],r["reference"],*[round(r[k],7) for k in ["value","relative_pct","rel_low","rel_hi"]])
    for row in second+did+transfer:print(row)
if __name__=="__main__":main()

