"""Matched cached-score branch deletion. No training, no test selection.
Counts are score branches, not internal BiMC dagger heads. Full feature
pipeline is unchanged; structural simplification is a separate experiment.
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
import numpy as np

DATASETS={"miniimagenet":"MiniImagenet","cifar100":"CIFAR100","cub200":"CUB200"}
EXPECTED={"MiniImagenet":(60,5,9),"CIFAR100":(60,5,9),"CUB200":(100,10,11)}
PRIMARY="D2_full"

def standard(s):
    s=np.asarray(s,dtype=np.float32)
    return (s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-6)

def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def margin(s):
    if s.shape[1]<2: return np.zeros((len(s),1),dtype=s.dtype)
    v=np.partition(s,-2,axis=1)[:,-2:]
    return (v[:,1]-v[:,0])[:,None]

def take(s,p): return s[np.arange(len(s)),p]

def candidates(r,e,B,ab=.75,an=.25):
    b=((1-ab)*r[:,:B]+ab*e[:,:B]).argmax(1)
    n=None if B==r.shape[1] else ((1-an)*r[:,B:]+an*e[:,B:]).argmax(1)+B
    return b,n

def grouped(r,e,B,ab=.75,an=.25,ax=.25):
    b,n=candidates(r,e,B,ab,an)
    if n is None: return b
    m=(1-ax)*(take(r,b)-take(r,n))+ax*(take(e,b)-take(e,n))
    return np.where(m>=0,b,n)

def interpolate(o,a,z,B,w):
    b,n=candidates(o,(1-w)*a+w*z,B,.75,0.)
    if n is None: return b
    s=(1-.25*w)*o+.25*w*z
    n=s[:,B:].argmax(1)+B
    return np.where(take(s,b)>=take(s,n),b,n)

def preserve(r,e,B):
    p=grouped(r,e,B,.75,0.,0.)
    # Preserve reference's novel winner even in exact ties.
    q=r.argmax(1)
    p=np.where(q>=B,q,p)
    return p

def predict(scores,B):
    o,a,z,c,d=[standard(scores[k]) for k in ("original","z1","z8","bimc","dagger")]
    R=.5*(o+d); w=sig(margin(z)-margin(a)); E=(1-w)*a+w*z
    p={"D2_full":grouped(R,E,B),"D1_full_fixed":grouped(R,.5*(a+z),B)}
    # Matched deletion: preserve the same group weights and only remove scores.
    for name,r in (("C1",o),("core",c),("dagger",d),("dual",R),("C1core",.5*(o+c))):
        for en,e in (("Z1",a),("Z8",z),("both",E)):
            p[name+"_"+en+"_group"]=grouped(r,e,B)
            if name in ("C1","core","dagger") and en!="both":
                p[name+"_"+en+"_equal"]=(.5*r+.5*e).argmax(1)
                p[name+"_"+en+"_preserve"]=preserve(r,e,B)
    for name,s in (("C1",o),("core",c),("dagger",d),("Z1",a),("Z8",z)):
        p[name+"_only"]=s.argmax(1)
    p["Z8"]=p["C1_Z8_group"]
    p["identity_C1_D4"]=p["C1_only"]
    p["baseline_bimc_dagger"]=p["dagger_only"]
    p["Z1_preserve"]=p["C1_Z1_preserve"]
    return p

def branch_info(name):
    if name.startswith(("D1_","D2_")): return (4,2,True)
    if name=="Z8": return (2,1,False)
    if name=="identity_C1_D4": return (1,0,False)
    if name=="baseline_bimc_dagger": return (1,0,True)
    if name=="Z1_preserve": return (2,1,False)
    a=name.split("_")
    if a[-1]=="only": return (1,int(a[0] in ("Z1","Z8")),a[0]=="dagger")
    return ( (2 if a[0] in ("dual","C1core") else 1)+(2 if a[1]=="both" else 1),
        2 if a[1]=="both" else 1, a[0] in ("dual","dagger"))

def write(path,rows):
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def pct(a): return float(100*np.mean(a)) if len(a) else float("nan")

def row(name,p,y,B,s,r):
    old=y<B; nov=~old; ok=p==y
    b=pct(ok[old]); n=pct(ok[nov])
    h=2*b*n/(b+n) if b+n>0 else (0. if b+n==0 else float("nan"))
    return dict(experiment=name,session=s,repeat=r,all_acc=pct(ok),base_acc=b,
                incremental_acc=n,harmonic_acc=h,novel_to_base_pct=pct(p[nov]<B),
                base_to_novel_pct=pct(p[old]>=B))

def aggregate(rows):
    out=[]
    for name in sorted({r["experiment"] for r in rows}):
        part=[r for r in rows if r["experiment"]==name]
        per=[]
        for repeat in sorted({r["repeat"] for r in part}):
            a=sorted((r for r in part if r["repeat"]==repeat),key=lambda x:x["session"])
            v={"A_avg":np.mean([r["all_acc"] for r in a]),"A_base":a[0]["all_acc"],
               "Final_acc":a[-1]["all_acc"],"A_navg":np.mean([r["all_acc"] for r in a[1:]])}
            v["PD"]=v["A_base"]-v["Final_acc"]
            for k in ("base_acc","incremental_acc","harmonic_acc","novel_to_base_pct","base_to_novel_pct"):
                v[k]=np.mean([r[k] for r in a[1:]])
            per.append(v)
        d={"experiment":name,"repeats":len(per)}
        for k in per[0]:
            a=[v[k] for v in per]
            d[k]=float(np.mean(a)); d[k+"_std"]=float(np.std(a,ddof=1)) if len(a)>1 else float("nan")
        out.append(d)
    return sorted(out,key=lambda d:-d["A_avg"])

def locate(root,ds,seed):
    B,way,ns=EXPECTED[ds]
    required={(s,r) for s in range(ns) for r in range(3)}
    candidates=[]
    for p in (root/ds).rglob("fusion_protocol.json"):
        if not p.parent.name.startswith("seed_%d_"%seed): continue
        have={}
        for f in p.parent.glob("scores_s*_r*.npz"):
            m=re.fullmatch(r"scores_s(\d+)_r(\d+)\.npz",f.name)
            if m: have[tuple(map(int,m.groups()))]=f
        if required.issubset(have): candidates.append((p.parent,have))
    if not candidates: raise FileNotFoundError("No complete seed %d score run in %s"%(seed,root/ds))
    return sorted(candidates,key=lambda v:str(v[0]))[-1]

def run(root,ds,seed,out):
    B,way,ns=EXPECTED[ds]; source,files=locate(root,ds,seed)
    dest=out/ds; dest.mkdir(parents=True,exist_ok=False)
    rows=[]; trans=[]; checks=[]
    for (s,r),f in sorted(files.items()):
        if r>=3 or s>=ns: continue
        with np.load(f,allow_pickle=False) as a:
            y=a["y"].astype(np.int64).reshape(-1)
            if int(a["base"])!=B: raise ValueError("Base class mismatch "+str(f))
            scores={k:a[k] for k in ("original","z1","z8","bimc","dagger")}
        C=B+way*s
        if not len(y) or y.min()<0 or y.max()>=C: raise ValueError("Label range "+str(f))
        if any(v.shape!=(len(y),C) or not np.isfinite(v).all() for v in scores.values()):
            raise ValueError("Invalid score shape/value "+str(f))
        # The prediction function receives no true labels.
        p=predict(scores,B)
        saved=source/("pred_s%02d_r%d.npz"%(s,r))
        if saved.exists():
            with np.load(saved,allow_pickle=False) as a:
                if not np.array_equal(y,a["y"]): raise ValueError("Saved prediction order mismatch")
                names=list(a["names"]); pp=a["pred"]
                for name,old in (("Z1_preserve","Z1_expert_e10_preserve"),("Z8","Z8_Z2_joint_e10_dict_group"),
                                 ("identity_C1_D4","identity_C1_D4"),("baseline_bimc_dagger","baseline_bimc_dagger")):
                    if old in names:
                        checks.append({"session":s,"repeat":r,"method":name,"mismatch":int(np.sum(p[name]!=pp[:,names.index(old)]))})
        for name,v in p.items():
            rows.append(row(name,v,y,B,s,r))
            for ref in ("Z8","baseline_bimc_dagger",PRIMARY):
                for group,m in (("base",y<B),("novel",y>=B)):
                    if not m.any(): continue
                    fixed=int(np.sum(m&(p[ref]!=y)&(v==y)))
                    broken=int(np.sum(m&(p[ref]==y)&(v!=y)))
                    trans.append(dict(experiment=name,reference=ref,session=s,repeat=r,group=group,
                                      fixed=fixed,broken=broken,net=fixed-broken))
        if SAVE_PREDICTIONS:
            np.savez_compressed(dest/("pred_s%02d_r%d.npz"%(s,r)),y=y.astype(np.int16),
                                names=np.array(list(p)),pred=np.stack(list(p.values()),1).astype(np.int16))
    agg=aggregate(rows)
    for v in agg:
        n,k,d=branch_info(v["experiment"]); v.update(score_branches=n,adapters=k,includes_dagger=d)
    ref=next(v for v in agg if v["experiment"]==PRIMARY)
    for v in agg: v["delta_vs_D2"]=v["A_avg"]-ref["A_avg"]
    write(dest/"accuracy.csv",rows); write(dest/"summary_across_repeats.csv",agg)
    write(dest/"fusion_transitions.csv",trans); write(dest/"endpoint_checks.csv",checks)
    mismatch=sum(x["mismatch"] for x in checks)
    (dest/"protocol.json").write_text(json.dumps({"source":str(source),"seed":seed,"primary":PRIMARY,
        "protocol":"exploratory only; fixed candidates; no selection or fitting from test labels",
        "repeats":3,"expected_sessions":ns,"endpoint_mismatches":mismatch,
        "support_reliability":False,"counts":"score branches, not internal dagger heads"},indent=2))
    if mismatch: print("WARNING: endpoint mismatch count",mismatch,"inspect endpoint_checks.csv")
    print(ds,"source",source,flush=True)
    for a in agg[:5]: print(a["experiment"],"Avg %.4f Base %.4f Novel %.4f"%(a["A_avg"],a["base_acc"],a["incremental_acc"]),flush=True)
    return [dict(dataset=ds,**a) for a in agg]

def self_test():
    rng=np.random.default_rng(12)
    for B in (4,8):
        x={k:rng.normal(size=(128,8)).astype(np.float32) for k in ("original","z1","z8","bimc","dagger")}
        p=predict(x,B)
        o,z=standard(x["original"]),standard(x["z8"])
        assert np.array_equal(p["Z8"],grouped(o,z,B))
        assert all(v.shape==(128,) and np.all((v>=0)&(v<8)) for v in p.values())
        q=predict({**x,"z1":x["z1"]*0,"dagger":x["dagger"]*0},B)
        assert np.array_equal(p["C1_Z8_group"],q["C1_Z8_group"])
        assert all(branch_info(n)[0]>=1 for n in p)
    print("Branch-deletion self-test passed")

SAVE_PREDICTIONS=False

def main():
    global SAVE_PREDICTIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="output/solution_z_fusion")
    p.add_argument("--output",default="output/solution_z_slim_scores")
    p.add_argument("--dataset",choices=["all",*DATASETS],default="all")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--save_predictions",action="store_true")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    SAVE_PREDICTIONS=args.save_predictions
    if args.self_test: self_test(); return
    clock=time.time(); out=Path(args.output)/datetime.now().strftime("seed_"+str(args.seed)+"_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False); rows=[]
    for ds in DATASETS.values() if args.dataset=="all" else (DATASETS[args.dataset],):
        rows.extend(run(Path(args.root),ds,args.seed,out))
    write(out/"all_datasets.csv",rows)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

if __name__=="__main__":
    main()
