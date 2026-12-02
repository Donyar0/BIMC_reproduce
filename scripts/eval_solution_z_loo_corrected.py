"""Offline matched LOO fusion corrections. No model training, no query-label
selection, no historical images. Arrival LOO cannot be refreshed from saved
means: stage-aware shrinkage and query pair margins are proxies only.
All arms fixed across datasets; exploratory, not independent validation.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_solution_z_adaptive_fusion import (
    DATASETS,EXPECTED,standard,sig,margin,take,grouped,row,aggregate,write
)
PRIMARY="R3_consistent_t2"
TEMPS=(1/3,1.,2.,4.)

def reliability(scores,B,rel,way):
    o,a,z,d=[standard(scores[k]) for k in ("original","z1","z8","dagger")]
    C=o.shape[1]
    if rel.shape!=(C,4,4) or not np.isfinite(rel).all():
        raise ValueError("Invalid LOO tensor; expected C x 4 branches x 4 metrics")
    # Stored branch order identity, Z1, Z8, dagger. Metric order
    # all-rival margin, base-rival margin, novel-rival margin, accuracy.
    R=.5*(o+d); q=margin(z)-margin(a); w=sig(q); E=(1-w)*a+w*z
    d2=grouped(R,E,B); z8=grouped(o,z,B); dp=d.argmax(1)
    p={"D1":grouped(R,.5*(a+z),B),"D2":d2,"Z8":z8,
       "BiMC_dagger":dp,"P_Z8":np.where(z8>=B,z8,d2),
       "P_dagger":np.where(dp>=B,dp,d2)}
    def delta(i,j,k): return np.clip(rel[:,i,k]-rel[:,j,k],-3,3)
    def mix(t,metric=2,age=False,query=True):
        # Neutral base reliability. Age attenuation does not pretend to
        # recover unseen historical support margins against future classes.
        decay=np.ones(C,np.float32)
        if age and C>B:
            now=(C-B)//way
            arrival=1+np.arange(C-B)//way
            decay[B:]=1/np.sqrt(1+now-arrival)
        v=sig(t*decay*delta(3,0,metric))[None,:]
        u=sig((q if query else 0)+t*decay*delta(2,1,metric)[None,:])
        return (1-v)*o+v*d,(1-u)*a+u*z
    def decide(rn,en,t,consistent=False,cross=False,age=False):
        if C==B: return d2
        b=(.25*R[:,:B]+.75*E[:,:B]).argmax(1)
        n=(.75*rn[:,B:]+.25*en[:,B:]).argmax(1)+B
        if consistent:
            # Same candidate-specific scores for ranking AND comparison.
            mr=take(R,b)-take(rn,n); me=take(E,b)-take(en,n)
        else:
            mr=take(R,b)-take(R,n); me=take(E,b)-take(E,n)
        gain=.5*(rel[:,1,1]+rel[:,2,1]-rel[:,0,1]-rel[:,3,1])
        strength=np.clip(gain[n],-3,3)
        if age:
            strength=strength/np.sqrt(1+(C-B)//way-(1+(n-B)//way))
        ax=.5*sig(t*strength) if cross else .25
        return np.where((1-ax)*mr+ax*me>=0,b,n)
    r,e=mix(1/3)
    p["L5"]=decide(r,e,1/3,cross=True)
    p["L7"]=np.where(z8>=B,z8,p["L5"])
    p["L8"]=np.where(dp>=B,dp,p["L5"])
    for t in TEMPS:
        tag="third" if t==1/3 else "%g"%t
        rn,en=mix(t)
        p["R1_enhanced_t"+tag]=decide(R,en,t)
        p["R2_reference_t"+tag]=decide(rn,E,t)
        p["R3_consistent_t"+tag]=decide(rn,en,t,True,True)
    rn,en=mix(2.,age=True)
    p["R4_age_shrink"]=decide(rn,en,2.,True,True,True)
    rn,en=mix(2.,metric=0)
    p["R4_all_margin"]=decide(rn,en,2.,True,True)
    rn,en=mix(2.,query=False)
    p["R4_support_only"]=decide(rn,en,2.,True,True)
    # Matched full-strength fusion using the same candidate scores but
    # no additional cross reliability; isolates candidate consistency.
    rn,en=mix(2.)
    p["R3_no_cross_gate"]=decide(rn,en,2.,True,False)
    # Pair-local decision: choose between the actual D2 and L7 candidates.
    # LOO reliability is applied only to the novel candidate of a
    # base/novel disagreement; no test labels used.
    safe=p["L7"]; proposal=d2
    novel=np.where(safe>=B,safe,proposal)
    pair=(safe>=B)&(proposal<B)
    # Positive margin favors D2. Compute on fixed standardized sources.
    diffs=np.stack([take(s,proposal)-take(s,safe) for s in (o,a,z,d)],1)
    avg=diffs.mean(1)
    vote=(diffs>0).sum(1)
    # Novel candidate's relative enhanced/reference LOO base-rival margin.
    # Index is valid even for agreement or base-only cases.
    gain=.5*(rel[novel,1,1]+rel[novel,2,1]-rel[novel,0,1]-rel[novel,3,1])
    adj=avg-.25*np.clip(gain,-3,3)
    for cap in (0.,.25,.5):
        p["R6_selective_%g"%cap]=np.where(pair & ~((vote>=3)&(adj>cap)),safe,proposal)
    # Strict protection is separate from soft release (which can break
    # correct novel predictions); guard both Z8 and dagger independently.
    best=p[PRIMARY]
    p["R5_Z8_strict"]=np.where(z8>=B,z8,best)
    p["R5_dagger_strict"]=np.where(dp>=B,dp,best)
    assert np.array_equal(p["R5_Z8_strict"][z8>=B],z8[z8>=B])
    assert np.array_equal(p["R5_dagger_strict"][dp>=B],dp[dp>=B])
    return p

def locate(root,ds,seed,repeats):
    ns=EXPECTED[ds][2]
    required={(s,r) for s in range(ns) for r in range(repeats)}
    runs=[]
    for f in (root/ds).rglob("loo_protocol.json"):
        if not f.parent.name.startswith("seed_%d_"%seed): continue
        files={}
        for x in f.parent.glob("scores_s*_r*.npz"):
            m=re.fullmatch(r"scores_s(\d+)_r(\d+)\.npz",x.name)
            if m: files[tuple(map(int,m.groups()))]=x
        if required.issubset(files): runs.append((f.parent,files))
    if not runs: raise FileNotFoundError("No complete LOO score run under "+str(root/ds))
    return sorted(runs,key=lambda x:str(x[0]))[-1]

def run(args,ds,out):
    B,way,ns=EXPECTED[ds]; source,files=locate(Path(args.root),ds,args.seed,args.repeats)
    dest=out/ds; dest.mkdir()
    rows=[]; trans=[]; checks=[]; diagnostic=[]
    for s in range(ns):
        for r in range(args.repeats):
            with np.load(files[s,r],allow_pickle=False) as f:
                y=f["y"].astype(np.int64).reshape(-1); rel=f["loo"]
                if int(f["base"])!=B: raise ValueError("Base mismatch")
                scores={k:f[k] for k in ("original","z1","z8","dagger")}
            C=B+way*s
            if not len(y) or y.min()<0 or y.max()>=C: raise ValueError("Invalid labels")
            if any(v.shape!=(len(y),C) or not np.isfinite(v).all() for v in scores.values()):
                raise ValueError("Invalid score matrix")
            p=reliability(scores,B,rel,way)
            saved=source/("pred_s%02d_r%d.npz"%(s,r))
            if saved.exists():
                with np.load(saved,allow_pickle=False) as f:
                    if not np.array_equal(y,f["y"]): raise ValueError("Prediction order mismatch")
                    names=list(f["names"])
                    for n,ref in (("D2","D2_dual_dynamic"),("L5","L5_joint_cross"),("L7","L7_guard_Z8"),("L8","L8_guard_dagger"),("Z8","Z8")):
                        if ref in names:
                            checks.append(dict(session=s,repeat=r,method=n,mismatch=int((p[n]!=f["pred"][:,names.index(ref)]).sum())))
            # Diagnostic only: correlate arrival reliability with class
            # test accuracy differences; never feeds back into predictions.
            for cls in range(B,C):
                mask=y==cls
                if not mask.any(): continue
                for k,branch in enumerate(("original","z1","z8","dagger")):
                    diagnostic.append(dict(session=s,repeat=r,class_id=cls,branch=branch,
                       loo_margin=float(rel[cls,k,0]),loo_base_margin=float(rel[cls,k,1]),
                       loo_novel_margin=float(rel[cls,k,2]),loo_acc=float(rel[cls,k,3]),
                       test_acc=float((scores[branch][mask].argmax(1)==cls).mean())))
            for n,v in p.items():
                rows.append(row(n,v,y,B,s,r))
                for ref in ("D2","Z8","BiMC_dagger","L7"):
                    for g,m in (("base",y<B),("novel",y>=B)):
                        if not m.any(): continue
                        fixed=int((m&(p[ref]!=y)&(v==y)).sum())
                        broken=int((m&(p[ref]==y)&(v!=y)).sum())
                        trans.append(dict(experiment=n,reference=ref,session=s,repeat=r,group=g,fixed=fixed,broken=broken,net=fixed-broken))
            if args.save_predictions:
                np.savez_compressed(dest/("pred_s%02d_r%d.npz"%(s,r)),y=y.astype(np.int16),
                    names=np.array(list(p)),pred=np.stack(list(p.values()),1).astype(np.int16))
    agg=aggregate(rows)
    write(dest/"accuracy.csv",rows); write(dest/"summary_across_repeats.csv",agg)
    write(dest/"transitions.csv",trans); write(dest/"endpoint_checks.csv",checks)
    write(dest/"loo_test_diagnostics.csv",diagnostic)
    mismatch=sum(x["mismatch"] for x in checks)
    (dest/"protocol.json").write_text(json.dumps(dict(source=str(source),seed=args.seed,
        primary=PRIMARY,endpoint_mismatches=mismatch,temperatures=TEMPS,
        protocol="fixed exploratory arms; no fitting or selection from test labels",
        age="attenuation only, not refreshed historical LOO"),indent=2))
    if mismatch: print("WARNING: endpoint mismatches",mismatch,flush=True)
    print(ds,source,flush=True)
    for x in agg[:8]:
        print(x["experiment"],"Avg %.4f Base %.4f Novel %.4f H %.4f"%(x["A_avg"],x["base_acc"],x["incremental_acc"],x["harmonic_acc"]),flush=True)
    return [dict(dataset=ds,**x) for x in agg]

def self_test():
    rng=np.random.default_rng(77)
    for B,C in ((6,6),(6,8),(6,10)):
        x={k:rng.normal(size=(128,C)).astype(np.float32) for k in ("original","z1","z8","dagger")}
        rel=np.zeros((C,4,4),np.float32)
        p=reliability(x,B,rel,2)
        for n in ("L5",PRIMARY,"R3_no_cross_gate","R4_age_shrink"):
            assert np.array_equal(p[n],p["D2"]),n
        rel[B:]=rng.normal(size=(C-B,4,4))
        p=reliability(x,B,rel,2)
        assert all(v.shape==(128,) and np.all((v>=0)&(v<C)) for v in p.values())
        assert np.array_equal(p["R5_Z8_strict"][p["Z8"]>=B],p["Z8"][p["Z8"]>=B])
    print("LOO corrected fusion synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="output/solution_z_loo_fusion")
    p.add_argument("--output",default="output/solution_z_loo_corrected")
    p.add_argument("--dataset",choices=["all",*DATASETS],default="all")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--save_predictions",action="store_true"); p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.repeats<1: p.error("repeats must be positive")
    start=time.time()
    out=Path(args.output)/datetime.now().strftime("seed_"+str(args.seed)+"_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True); rows=[]
    for ds in DATASETS.values() if args.dataset=="all" else (DATASETS[args.dataset],):
        rows.extend(run(args,ds,out))
    write(out/"all_datasets.csv",rows)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-start}))
    print("Results:",out,flush=True)

if __name__=="__main__": main()
