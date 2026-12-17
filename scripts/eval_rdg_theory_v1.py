"""RDG theory comparison. Frozen features; no test-driven fitting.
PAC: full-space fixed-variance Gaussian posterior, two valid priors.
DET: uniform moment concentration, relative squared-risk upper bound.
All banks use linear scores (NO post-solve normalization).
Historical raw sufficient statistics are retained; adjusted banks are rebuilt.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from eval_geometry_motivation_v2 import (DATASETS, unit, csv_save, class_orders,
    validate_cache, load_real, synthetic, Scorer)

def stats(x):
    x=np.asarray(x,dtype=np.float64)
    return x.mean(0), x.T@x/len(x)

def directions(q,i,k):
    # Unit tangent directions; select neighbors without test information.
    sims=q@q[i]; sims[i]=-np.inf
    idx=np.argsort(-sims,kind="stable")[:min(k,len(q)-1)]
    d=q[idx]-((q[idx]@q[i])[:,None]*q[i])
    norms=np.linalg.norm(d,axis=1)
    return (d/np.maximum(norms[:,None],1e-12)).T,idx

def build(mu,T,old,k,tau):
    C,d=T.shape
    # Old visual means are raw sufficient statistics. New anchor uses no new support.
    R=mu.copy()
    jac=[np.zeros((d,d)) for _ in range(C)]
    if old:
        for i in range(old,C):
            logits=T[:old]@T[i]/tau
            a=np.exp(logits-logits.max()); a/=a.sum()
            R[i]=a@mu[:old]
            # derivative w.r.t. own new text; historical text keys are frozen
            jac[i]=((mu[:old]-R[i]).T*a)@T[:old]@(np.eye(d)-np.outer(T[i],T[i]))/tau
    V0=unit(R)
    return V0,R,jac

def eps(n,delta):
    return (1+np.sqrt(2*np.log(2/delta)))*np.sqrt(np.sum(1/np.asarray(n)))/len(n)

def risk(W,M,U):
    return float(np.sum(W*(W@M))-2*np.sum(W*U)+1)

def make_blocks(V,T,R,B,M,U,args,bn,bo):
    C,d=T.shape; rho=args.rho; sv=args.sigma_v; st=args.sigma_t
    blocks=[]
    for i in range(C):
        Dv,iv=directions(V,i,args.neighbors); Dt,it=directions(T,i,args.neighbors)
        kv,kt=Dv.shape[1],Dt.shape[1]
        L=np.column_stack((rho*Dv,(1-rho)*Dt))
        w0=rho*V[i]+(1-rho)*T[i]
        Fn=np.block([[Dv/sv,-B[i]@Dt/sv],
                     [np.zeros((d,kv)),Dt/st]])
        en=np.r_[(V[i]-R[i])/sv,np.zeros(d)]
        Fo=np.block([[Dv/sv,np.zeros((d,kt))],
                     [np.zeros((d,kv)),Dt/st]])
        eo=np.r_[(V[i]-T[i])/sv,np.zeros(d)]
        # 2 * squared risk upper proxy (same scale in both variants)
        Hd=4*L.T@M@L; gd=4*L.T@(M@w0-U[i])
        H=Hd+bn*(Fn.T@Fn)+bo*(Fo.T@Fo)+args.ridge*np.eye(kv+kt)
        g=gd+bn*Fn.T@en+bo*Fo.T@eo
        blocks.append(dict(H=H,g=g,L=L,Dv=Dv,Dt=Dt,iv=iv,it=it,kv=kv,kt=kt,
                           Fn=Fn,Fo=Fo,en=en,eo=eo))
    return blocks

def solve(blocks,V,T,gamma=0.,mode="joint"):
    vv=V.copy(); tt=T.copy(); al=[]
    for i,b in enumerate(blocks):
        H=b["H"]+gamma*b["L"].T@b["L"]; g=b["g"]; k=b["kv"]
        if mode=="independent":
            H=H.copy(); H[:k,k:]=0; H[k:,:k]=0
        ids=(np.arange(k) if mode=="visual" else np.arange(k,len(g))
             if mode=="text" else np.arange(len(g)))
        a=np.zeros(len(g)); a[ids]=np.linalg.solve(H[np.ix_(ids,ids)],-g[ids])
        vv[i]+=b["Dv"]@a[:k]; tt[i]+=b["Dt"]@a[k:]; al.append(a)
    return vv,tt,al

def kl_terms(v,t,T,R,B,args):
    sv,st=args.sigma_v,args.sigma_t
    dt=t-T
    # Q independent Gaussian with covariance identical to conditional prior variances.
    kn=0.5*np.sum(dt**2)/st**2
    kn+=0.5*sum(np.sum((v[i]-R[i]-B[i]@dt[i])**2)/sv**2+
                st**2*np.sum(B[i]**2)/sv**2 for i in range(len(t)))
    ko=.5*np.sum((v-T)**2)/sv**2+.5*np.sum(dt**2)/st**2
    return float(kn),float(ko)

def metrics(sc,y,old,W):
    pred=sc(W).argmax(1)
    C=len(W); cnt=np.bincount(y,minlength=C)
    acc=np.bincount(y,weights=(pred==y),minlength=C)/cnt
    return dict(acc=float(acc.mean()),old_acc=float(acc[:old].mean()),
                new_acc=float(acc[old:].mean()),
                novel_to_old=float(np.mean(pred[y>=old]<old)),
                old_to_novel=float(np.mean(pred[y<old]>=old)))

def evaluate_dataset(ds,cache,ends,base_shot,args,out):
    tr,ty,te,y,text=validate_cache(cache,ends)
    Cmax=ends[-1]; rows=[]; geom=[]; audits=[]
    for seed in args.seeds:
      orders=class_orders(ty,Cmax,seed)
      for shot in args.shots:
        supports=[ix if i<ends[0] and base_shot==-1 else
                  ix[:base_shot if i<ends[0] else shot] for i,ix in enumerate(orders)]
        if any(len(ix)==0 for ix in supports): raise ValueError("empty support")
        # Precompute only class-local statistics; a session reads seen classes only.
        moments=[stats(tr[ix]) for ix in supports]
        counts=np.array([len(ix) for ix in supports])
        for s,C in enumerate(ends[1:],1):
          old=ends[s-1]; mu=np.stack([m[0] for m in moments[:C]])
          M=np.mean([m[1] for m in moments[:C]],axis=0); U=mu/C
          Mn=np.mean([m[1] for m in moments[old:C]],axis=0)
          Mo=np.mean([m[1] for m in moments[:old]],axis=0)
          T=text[:C]; V,R,B=build(mu,T,old,args.neighbors,args.tau)
          W0=args.rho*V+(1-args.rho)*T
          Wraw=args.rho*unit(mu)+(1-args.rho)*T
          # Predeclared group lambdas: fixed by class counts, never by test results.
          delta=args.delta/(len(ends)-1)
          ne=lambda n:len(n)**2/np.sum(1/n)
          nn,no=ne(counts[old:C]),ne(counts[:old])
          ln,lo=np.sqrt(8*nn),np.sqrt(8*no)
          pn,po=(C-old)/C,old/C
          bn,bo=pn/ln,po/lo
          # Shared priors: identical coefficients for PAC and DET comparison;
          # DET uses them as structural regularizers, not as a PAC claim.
          blocks=make_blocks(V,T,R,B,M,U,args,bn,bo)
          # Deterministic relative squared-risk bound: group union already in eps.
          e=eps(counts[:C],delta)
          xi=e*(np.linalg.norm(W0,2)+1)
          # Objective scale is 2*loss: penalty 2e||dw||^2+4xi||dw||.
          # Young upper bound => Hessian coefficient 4e+4xi/r.
          gamma=4*e+4*xi/args.radius
          banks={"raw_fusion":(unit(mu),T,None),
                 "prior_anchor":(V,T,None),
                 "text_only":(T,T,None)}
          # Empirical-only control: keep numerical ridge but no structure priors.
          emp=make_blocks(V,T,R,B,M,U,args,0.,0.)
          banks["empirical_joint"]=solve(emp,V,T)
          for method,mode,gam in [("pac_joint","joint",0.),("pac_visual","visual",0.),
                                  ("pac_text","text",0.),("pac_independent","independent",0.),
                                  ("det_joint","joint",gamma),("det_visual","visual",gamma),
                                  ("det_text","text",gamma),("det_independent","independent",gamma)]:
              banks[method]=solve(blocks,V,T,gam,mode)
          # Independent labelled evaluation only. No fitting below this line.
          mask=y<C; yy=y[mask]; zz=te[mask]; sc=Scorer(zz,args.device,args.eval_batch)
          em=[stats(zz[yy==i]) for i in range(C)]
          Mt=np.mean([m[1] for m in em],axis=0); Ut=np.stack([m[0] for m in em])/C
          refpred=sc(W0).argmax(1)
          baseL=risk(W0,M,U); baseLt=risk(W0,Mt,Ut)
          for method,(v,t,aa) in banks.items():
            W=args.rho*v+(1-args.rho)*t
            dw=np.linalg.norm(W-W0)
            trainL=risk(W,M,U); testL=risk(W,Mt,Ut)
            rel=trainL-baseL+e*dw**2+2*xi*dw
            kn,ko=kl_terms(v,t,T,R,B,args)
            # Fixed covariance posterior: expected square-loss adds C*(rho^2 sv^2+
            # (1-rho)^2 st^2)*trace(M); all samples have norm 1.
            noise=C*(args.rho**2*args.sigma_v**2+(1-args.rho)**2*args.sigma_t**2)
            # Two-prior PAC Gibbs risk bound; old prior is data-independent text.
            # The ridge only affects chosen mean; it is not part of the certificate.
            pac=2*(trainL+noise)+bn*(kn+np.log(2/delta))+bo*(ko+np.log(2/delta))+pn*ln/(8*nn)+po*lo/(8*no)
            pred=sc(W).argmax(1); correct=pred==yy; refcorrect=refpred==yy
            row=dict(dataset=ds,seed=seed,shot=shot,session=s,seen=C,method=method,
                **metrics(sc,yy,old,W),emp_square=trainL,test_square=testL,
                empirical_delta=trainL-baseL,test_delta=testL-baseLt,
                det_relative_upper=rel,det_absolute_upper=2*(trainL+e*np.linalg.norm(W)**2+2*e*np.linalg.norm(W)),
                pac_gibbs_upper=pac,pac_mean_upper=2*pac,kl_new=kn,kl_old=ko,
                epsilon=e,gamma=gamma,delta=delta,weight_change=dw,
                repair=float(np.mean(correct&~refcorrect)),damage=float(np.mean(~correct&refcorrect)))
            rows.append(row)
            if aa is not None:
                vu,tu=unit(v),unit(t)
                for i,b in enumerate(blocks):
                    # Same pair for both modalities: nearest historical text, or
                    # another historical class for old focal class.
                    sim=T[:old]@T[i]
                    if i<old: sim[i]=-np.inf
                    j=int(np.argmax(sim))
                    dv=float(V[i]@V[j]-vu[i]@vu[j])
                    dt=float(T[i]@T[j]-tu[i]@tu[j])
                    geom.append(dict(dataset=ds,seed=seed,shot=shot,session=s,method=method,
                      class_id=i,reference=j,is_new=int(i>=old),visual_distance_delta=dv,
                      text_distance_delta=dt,opposite=int(dv*dt< -1e-10),
                      visual_move=float(np.linalg.norm(v[i]-V[i])),
                      text_move=float(np.linalg.norm(t[i]-T[i])),
                      visual_coeff_norm=float(np.linalg.norm(aa[i][:b["kv"]])),
                      text_coeff_norm=float(np.linalg.norm(aa[i][b["kv"]:])),
                      coupling_norm=float(np.linalg.norm(b["H"][:b["kv"],b["kv"]:]))))
          print(ds,seed,shot,s, " ".join(f"{r['method']}={100*r['acc']:.2f}" for r in rows[-len(banks):] if r["method"] in ("raw_fusion","pac_joint","det_joint")),flush=True)
    csv_save(out/"sessions.csv",rows); csv_save(out/"geometry.csv",geom)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0"); p.add_argument("--data-root",default=None)
    p.add_argument("--backbone",default="ViT-B/16"); p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4); p.add_argument("--eval-batch",type=int,default=2048)
    p.add_argument("--cache-dir",default="output/clip_failure_cache"); p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[1]); p.add_argument("--shots",type=int,nargs="+",default=[1,5,10])
    p.add_argument("--rho",type=float,default=.5); p.add_argument("--tau",type=float,default=.05)
    p.add_argument("--neighbors",type=int,default=8); p.add_argument("--sigma-v",type=float,default=.1)
    p.add_argument("--sigma-t",type=float,default=.1); p.add_argument("--ridge",type=float,default=1e-6)
    p.add_argument("--delta",type=float,default=.05); p.add_argument("--radius",type=float,default=1.)
    p.add_argument("--output",default="output/rdg_theory_v1"); p.add_argument("--self-test",action="store_true")
    args=p.parse_args(); args.seed=args.seeds[0]
    if args.self_test: args.device="cpu"
    if not (0<args.rho<1 and 0<args.delta<1 and min(args.neighbors,args.sigma_v,args.sigma_t,args.tau,args.ridge,args.radius,*args.shots)>0): p.error("invalid settings")
    out=Path(args.output)/datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    (out/"metadata.json").write_text(json.dumps(dict(args=vars(args),
      note="No test tuning. PAC and DET bounds may be vacuous; values are not clipped. Bounds are per prespecified support protocol/seed, not simultaneous across datasets or seeds. DET certifies square risk change, not 0-1 improvement. Prior keys fixed; all seen class banks recomputed from raw historical statistics. Base session not optimized or included. Support seeds are diagnostic resampling, not independent datasets. Independent block control ignores off-diagonal curvature at common initialization."),indent=2))
    rows=[]
    for ds in (("synthetic",) if args.self_test else DATASETS if args.dataset=="all" else (args.dataset,)):
        cache,ends,bs=synthetic(args) if args.self_test else load_real(ds,args)
        dest=out/ds; dest.mkdir()
        rows+=evaluate_dataset(ds,cache,ends,bs,args,dest)
    csv_save(out/"all_sessions.csv",rows)
    summary=[]
    for ds in sorted(set(r["dataset"] for r in rows)):
      for shot in args.shots:
        for method in sorted(set(r["method"] for r in rows)):
          rr=[r for r in rows if (r["dataset"],r["shot"],r["method"])==(ds,shot,method)]
          if not rr: continue
          final=[r for r in rr if r["session"]==max(q["session"] for q in rr)]
          summary.append(dict(dataset=ds,shot=shot,method=method,incremental_avg=float(np.mean([r["acc"] for r in rr])),
            final_acc=float(np.mean([r["acc"] for r in final])),
            mean_test_delta=float(np.mean([r["test_delta"] for r in rr])),
            mean_det_relative_upper=float(np.mean([r["det_relative_upper"] for r in rr])),
            mean_pac_mean_upper=float(np.mean([r["pac_mean_upper"] for r in rr]))))
    csv_save(out/"summary.csv",summary); print("Results:",out,flush=True)

if __name__=="__main__": main()
