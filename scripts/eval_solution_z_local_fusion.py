"""Local rival-aware fusion on cached Z/LOO scores.
New arms use NO LOO; LOO variants are matched controls only.
Every prediction is query-local; no test fitting, no new training.
Bias curves and oracle coverage are retrospective diagnostics, not selectors.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_solution_z_adaptive_fusion import (
    DATASETS,EXPECTED,standard,sig,margin,take,grouped,row,aggregate,write
)
from scripts.eval_solution_z_loo_corrected import reliability,locate
PRIMARY="P3_pair_all"
BIAS=(-.75,-.5,-.25,-.125,0.,.125,.25,.5,.75)
CONTROL_NAMES=("D1","D2","Z8","BiMC_dagger","P_Z8","P_dagger","L7","R3_no_cross_gate")

def top(s,k):
    k=min(k,s.shape[1])
    # Stable tie handling: first class in index order.
    return np.argsort(-s,axis=1,kind="stable")[:,:k]

def pool(branches,anchor,k):
    # Union of top-k candidates from each source and baseline ranking.
    ix=np.concatenate([top(s,k) for s in (*branches,anchor)],axis=1)
    dup=(ix[:,:,None]==ix[:,None,:]) & np.tril(np.ones((ix.shape[1],ix.shape[1]),bool),-1)
    valid=~dup.any(2)
    return ix,valid

def pair_fuse(mo,md,ma,mz,ab,kind):
    """Antisymmetric local pair margins. Weights depend on absolute
    pair evidence, not on which class is listed first. No calibrated
    probability interpretation. ab = enhanced-space prior weight."""
    if kind=="fixed":
        return (1-ab)*.5*(mo+md)+ab*.5*(ma+mz)
    if kind=="magnitude":
        # Soft preference for the more decisive branch within each family.
        wr=sig(np.abs(md)-np.abs(mo))
        we=sig(np.abs(mz)-np.abs(ma))
        mr=(1-wr)*mo+wr*md
        me=(1-we)*ma+we*mz
        return (1-ab)*mr+ab*me
    if kind=="consensus":
        mr=.5*(mo+md); me=.5*(ma+mz)
        # If a family's members disagree, reduce its relative weight.
        rr=np.where(mo*md>=0,1.,.5)
        re=np.where(ma*mz>=0,1.,.5)
        w=ab*re/((1-ab)*rr+ab*re)
        return (1-w)*mr+w*me
    if kind=="bounded":
        mr=.5*(mo+md); me=.5*(ma+mz)
        # Bounded odd correction: preserve antisymmetry.
        return mr+np.clip(ab*(me-mr),-.5,.5)
    raise ValueError(kind)

def local_winner(branches,anchor,ab,k=3,kind="magnitude"):
    ix,valid=pool(branches,anchor,k)
    v=[np.take_along_axis(s,ix,axis=1) for s in branches]
    ms=[s[:,:,None]-s[:,None,:] for s in v]
    if kind=="rank":
        # Borda via pairwise signed votes (ties count zero).
        m=pair_fuse(*(np.sign(x) for x in ms),ab,"fixed")
    else:
        m=pair_fuse(*ms,ab,kind)
    value=(m*valid[:,None,:]).sum(2)/np.maximum(valid.sum(1,keepdims=True)-1,1)
    value=np.where(valid,value,-np.inf)
    return ix[np.arange(len(ix)),value.argmax(1)]

def local_predict(scores,B,rel,way):
    o,a,z,d=[standard(scores[k]) for k in ("original","z1","z8","dagger")]
    C=o.shape[1]
    R=.5*(o+d); w=sig(margin(z)-margin(a)); E=(1-w)*a+w*z
    bs=.25*R+.75*E; ns=.75*R+.25*E
    b=bs[:,:B].argmax(1)
    controls=reliability(scores,B,rel,way)
    p={k:controls[k] for k in CONTROL_NAMES}
    new_names=["P1_cross_magnitude","P1_cross_consensus","P1_cross_bounded",
               "P2_local_fixed","P2_local_magnitude","P2_local_consensus","P2_local_rank",
               "P3_pair_all","P3_pair_consensus","P3_pair_rank","P3_pair_top2",
               "P4_novel_local","P4_base_local","P5_Z8_strict","P5_dagger_strict",
               "P6_core_only"]
    if B==C:
        # Keep every new variant identical to D2 in session 0,
        # isolating incremental decision quality.
        p.update({k:b.copy() for k in new_names})
        p.update({"bias_%g"%x:b.copy() for x in BIAS})
        return p, None
    n=ns[:,B:].argmax(1)+B
    def old_cross(b,n): return take(ns,b)-take(ns,n)
    def cross(b,n,kind):
        ms=[take(s,b)-take(s,n) for s in (o,d,a,z)]
        return pair_fuse(*ms,.25,kind)
    def choose(b,n,m): return np.where(m>=0,b,n)
    m=old_cross(b,n)
    for x in BIAS:
        # Positive bias favors novel classes; candidates unchanged.
        p["bias_%g"%x]=choose(b,n,m-x)
    for kind in ("magnitude","consensus","bounded"):
        p["P1_cross_"+kind]=choose(b,n,cross(b,n,kind))
    def local_candidates(kind,k=3,branches=(o,d,a,z)):
        bb=local_winner(tuple(s[:,:B] for s in branches),bs[:,:B],.75,k,kind)
        nn=local_winner(tuple(s[:,B:] for s in branches),ns[:,B:],.25,k,kind)+B
        return bb,nn
    cache={}
    for kind in ("fixed","magnitude","consensus","rank"):
        bb,nn=local_candidates(kind); cache[kind]=(bb,nn)
        p["P2_local_"+kind]=choose(bb,nn,old_cross(bb,nn))
    bb,nn=cache["magnitude"]
    p["P3_pair_all"]=choose(bb,nn,cross(bb,nn,"magnitude"))
    p["P4_novel_local"]=choose(b,nn,old_cross(b,nn))
    p["P4_base_local"]=choose(bb,n,old_cross(bb,n))
    bb,nn=cache["consensus"]
    p["P3_pair_consensus"]=choose(bb,nn,cross(bb,nn,"consensus"))
    bb,nn=cache["rank"]
    p["P3_pair_rank"]=choose(bb,nn,cross(bb,nn,"consensus"))
    bb,nn=local_candidates("magnitude",2)
    p["P3_pair_top2"]=choose(bb,nn,cross(bb,nn,"magnitude"))
    anchor=p["Z8"]; dp=p["BiMC_dagger"]; prop=p[PRIMARY]
    p["P5_Z8_strict"]=np.where(anchor>=B,anchor,prop)
    p["P5_dagger_strict"]=np.where(dp>=B,dp,prop)
    # Core-only ablation: replace dagger with actual BiMC core scores,
    # and rebuild BOTH candidate anchors and pair decisions.
    c=standard(scores["bimc"]); rc=.5*(o+c)
    bc=.25*rc+.75*E; nc=.75*rc+.25*E
    bb=local_winner((o[:,:B],c[:,:B],a[:,:B],z[:,:B]),bc[:,:B],.75,3)
    nn=local_winner((o[:,B:],c[:,B:],a[:,B:],z[:,B:]),nc[:,B:],.25,3)+B
    p["P6_core_only"]=choose(bb,nn,pair_fuse(*(take(s,bb)-take(s,nn) for s in (o,c,a,z)),.25,"magnitude"))
    assert np.array_equal(p["bias_0"],p["D2"])
    assert np.array_equal(p["P5_Z8_strict"][anchor>=B],anchor[anchor>=B])
    assert np.array_equal(p["P5_dagger_strict"][dp>=B],dp[dp>=B])
    return p,(b,n,m)

def bias_diagnostics(agg):
    # Diagnostic comparison to a predeclared global bias sweep.
    # Interpolate along the NOVEL accuracy curve, then compare base acc.
    # No fitted offset is used for any reported classifier prediction.
    curve=sorted([r for r in agg if r["experiment"].startswith("bias_")],
                 key=lambda r:r["incremental_acc"])
    out=[]
    for r in agg:
        if not (r["experiment"].startswith("P") or r["experiment"]=="R3_no_cross_gate"): continue
        x=r["incremental_acc"]
        nearest=min(curve,key=lambda v:abs(v["incremental_acc"]-x))
        v=next(((u,v) for u,v in zip(curve,curve[1:])
                if u["incremental_acc"]<=x<=v["incremental_acc"]),None)
        base_match=avg_match=float("nan")
        if v is not None:
            u,v=v; den=v["incremental_acc"]-u["incremental_acc"]
            w=(x-u["incremental_acc"])/den if den>1e-9 else 0.
            base_match=(1-w)*u["base_acc"]+w*v["base_acc"]
            avg_match=(1-w)*u["A_avg"]+w*v["A_avg"]
        out.append(dict(experiment=r["experiment"],novel_acc=x,base_acc=r["base_acc"],
            nearest_bias=nearest["experiment"],nearest_novel_acc=nearest["incremental_acc"],
            interpolated_bias_base_acc=base_match,base_gain_at_matched_novel=r["base_acc"]-base_match,
            interpolated_bias_avg=avg_match,avg_gain_at_matched_novel=r["A_avg"]-avg_match,
            diagnostic_only=True))
    return out

def run(args,ds,out):
    B,way,ns=EXPECTED[ds]; source,files=locate(Path(args.root),ds,args.seed,args.repeats)
    dest=out/ds; dest.mkdir()
    rows=[]; trans=[]; checks=[]; diagnostic=[]
    for s in range(ns):
        for r in range(args.repeats):
            with np.load(files[s,r],allow_pickle=False) as f:
                y=f["y"].astype(np.int64).reshape(-1); rel=f["loo"]
                if int(f["base"])!=B: raise ValueError("Base mismatch")
                scores={k:f[k] for k in ("original","z1","z8","dagger","bimc")}
            C=B+way*s
            if not len(y) or y.min()<0 or y.max()>=C: raise ValueError("Invalid labels")
            if any(v.shape!=(len(y),C) or not np.isfinite(v).all() for v in scores.values()):
                raise ValueError("Invalid score matrix")
            p,pair=local_predict(scores,B,rel,way)
            saved=source/("pred_s%02d_r%d.npz"%(s,r))
            if saved.exists():
                with np.load(saved,allow_pickle=False) as f:
                    if not np.array_equal(y,f["y"]): raise ValueError("Prediction order mismatch")
                    names=list(f["names"])
                    for n,ref in (("D2","D2_dual_dynamic"),("L7","L7_guard_Z8"),("Z8","Z8")):
                        if ref in names:
                            checks.append(dict(session=s,repeat=r,method=n,mismatch=int((p[n]!=f["pred"][:,names.index(ref)]).sum())))
            # Retrospective pair diagnostics; targets never enter local_predict.
            if pair is not None:
                b,n,m=pair
                for name in (PRIMARY,"P1_cross_magnitude","P2_local_rank","R3_no_cross_gate"):
                    v=p[name]; ref=p["D2"]
                    for group,mask in (("base",y<B),("novel",y>=B)):
                        disagreement=mask&(v!=ref)
                        diagnostic.append(dict(session=s,repeat=r,method=name,group=group,
                            disagree=int(disagreement.sum()),
                            fixed=int((disagreement&(ref!=y)&(v==y)).sum()),
                            broken=int((disagreement&(ref==y)&(v!=y)).sum()),
                            oracle_correct=int((mask&((ref==y)|(v==y))).sum()),
                            total=int(mask.sum())))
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
    write(dest/"pair_diagnostics.csv",diagnostic)
    write(dest/"matched_bias_diagnostics.csv",bias_diagnostics(agg))
    mismatch=sum(x["mismatch"] for x in checks)
    (dest/"protocol.json").write_text(json.dumps(dict(source=str(source),seed=args.seed,
        primary=PRIMARY,endpoint_mismatches=mismatch,bias_offsets=BIAS,
        protocol="fixed exploratory arms; no fitting or selection from test labels",
        loo="LOO used only for matched historical controls; all new local arms score-only",
        matched_bias="retrospective interpolation, not a deployed prediction"),indent=2))
    if mismatch: print("WARNING: endpoint mismatches",mismatch,flush=True)
    print(ds,source,flush=True)
    for x in agg[:8]:
        print(x["experiment"],"Avg %.4f Base %.4f Novel %.4f H %.4f"%(x["A_avg"],x["base_acc"],x["incremental_acc"],x["harmonic_acc"]),flush=True)
    return [dict(dataset=ds,**x) for x in agg]

def self_test():
    rng=np.random.default_rng(17)
    for B,C in ((6,6),(6,8),(6,10)):
        x={k:rng.normal(size=(128,C)).astype(np.float32) for k in ("original","z1","z8","dagger","bimc")}
        rel=np.zeros((C,4,4),np.float32)
        p,_=local_predict(x,B,rel,2)
        assert all(v.shape==(128,) and np.all((v>=0)&(v<C)) for v in p.values())
        assert np.array_equal(p["bias_0"],p["D2"])
        if C>B:
            q=x["original"]
            assert np.array_equal(local_winner((q,q,q,q),q,.75,3,"fixed"),q.argmax(1))
            v=[rng.normal(size=100).astype(np.float32) for _ in range(4)]
            for kind in ("fixed","magnitude","consensus","bounded"):
                assert np.allclose(pair_fuse(*v,.25,kind),-pair_fuse(*[-s for s in v],.25,kind))
            rel[B:]=rng.normal(size=(C-B,4,4))
            p2,_=local_predict(x,B,rel,2)
            for k in p:
                if k not in CONTROL_NAMES: assert np.array_equal(p[k],p2[k]),k
    print("Local pair fusion synthetic checks passed")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="output/solution_z_loo_fusion")
    p.add_argument("--output",default="output/solution_z_local_fusion")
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
