"""RDG V2: controlled risk-proxy and geometry tests, no test-set selection.

Uses the same frozen cache and FSCIL class order as V1.  All scores are linear;
no renormalization after solving.  Only training sufficient statistics enter
fitting.  The local margin proxy is a bound on directed pair error (not a
multiclass certificate).  Its convex squared-hinge mean + variance objective
is solved numerically; square/center are quadratic.  All arms are reported.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from eval_geometry_motivation_v2 import (DATASETS, unit, csv_save, class_orders,
    validate_cache, load_real, synthetic, Scorer)
from eval_rdg_theory_v1 import stats, directions, build, eps, kl_terms

def ne(n):
    n=np.asarray(n,dtype=float)
    return len(n)**2/np.sum(1/n)

def sqrisk(W,M,U,center=False):
    if center:
        W=W-W.mean(0)
        const=1-1/len(W)
    else:
        const=1.
    return float(np.sum(W*(W@M))-2*np.sum(W*U)+const)

def graph(W,T,old,k):
    C=len(T); a=unit(W)@unit(W).T; b=T@T.T
    np.fill_diagonal(a,-np.inf); np.fill_diagonal(b,-np.inf)
    edges=[]
    for i in range(C):
        js=set(np.argsort(-a[i],kind="stable")[:min(k,C-1)])
        js.update(np.argsort(-b[i],kind="stable")[:min(k,C-1)])
        if i>=old and old: js.add(int(np.argmax(a[i,:old])))
        for j in sorted(js): edges.append((i,int(j),1/(C*len(js))))
    return edges

def coo_blocks(entries,p,k):
    rows=[]; cols=[]; vals=[]
    for ids,H in entries:
        rows.extend(np.repeat(ids,len(ids))); cols.extend(np.tile(ids,len(ids)))
        vals.extend(H.ravel())
    return sparse.coo_matrix((vals,(rows,cols)),shape=(p,p)).tocsr()

class Geometry:
    def __init__(self,V,T,R,B,args,bn,bo):
        self.V,self.T=V,T; self.rho=args.rho
        self.C,self.d=T.shape
        self.k=min(args.neighbors,self.C-1); self.q=2*self.k; self.p=self.C*self.q
        self.Dv=[]; self.Dt=[]; self.L=[]; hs=[]; gs=[]
        for i in range(self.C):
            dv,_=directions(V,i,self.k); dt,_=directions(T,i,self.k)
            L=np.column_stack((args.rho*dv,(1-args.rho)*dt))
            Fn=np.block([[dv/args.sigma_v,-B[i]@dt/args.sigma_v],
                         [np.zeros_like(dv),dt/args.sigma_t]])
            Fo=np.block([[dv/args.sigma_v,np.zeros_like(dt)],
                         [np.zeros_like(dv),dt/args.sigma_t]])
            en=np.r_[(V[i]-R[i])/args.sigma_v,np.zeros(self.d)]
            eo=np.r_[(V[i]-T[i])/args.sigma_v,np.zeros(self.d)]
            hs.append(bn*Fn.T@Fn+bo*Fo.T@Fo+args.ridge*np.eye(self.q))
            gs.append(bn*Fn.T@en+bo*Fo.T@eo)
            self.Dv.append(dv); self.Dt.append(dt); self.L.append(L)
        self.Dv=np.stack(self.Dv); self.Dt=np.stack(self.Dt); self.L=np.stack(self.L)
        self.P=sparse.block_diag(hs,format="csr"); self.g=np.concatenate(gs)
        self.W0=args.rho*V+(1-args.rho)*T
        self.G=sparse.block_diag([L.T@L for L in self.L],format="csr")
        self.F=self.L.transpose(1,0,2).reshape(self.d,self.p)
        self.visual=np.arange(self.p).reshape(self.C,self.q)[:,:self.k].ravel()
        self.text=np.arange(self.p).reshape(self.C,self.q)[:,self.k:].ravel()
    def banks(self,x):
        a=x.reshape(self.C,self.q)
        v=self.V+np.einsum("cdk,ck->cd",self.Dv,a[:,:self.k])
        t=self.T+np.einsum("cdk,ck->cd",self.Dt,a[:,self.k:])
        return v,t,self.rho*v+(1-self.rho)*t
    def delta(self,x):
        return np.einsum("cdk,ck->cd",self.L,x.reshape(self.C,self.q))

class Square:
    def __init__(self,G,M,U,center,e,radius):
        self.G,self.center,self.e=G,center,e
        C=G.C; W0=G.W0-G.W0.mean(0) if center else G.W0
        self.H=sparse.block_diag([4*L.T@M@L for L in G.L],format="csr")
        self.g=4*np.einsum("cdk,cd->ck",G.L,W0@M-U).ravel()
        # Center target as well; U's column sum is not generally zero.
        if center:
            self.g+=4*np.einsum("cdk,d->ck",G.L,U.mean(0)).ravel()
        self.MF=M@G.F if center else None
        self.xi=e*(np.linalg.norm(W0,2)+1)
        self.gamma=4*e+4*self.xi/radius
        self.trace=float(self.H.diagonal().sum()-(4/C*np.sum(G.F*self.MF) if center else 0))
        self.pen_trace=self.gamma*(1-1/C if center else 1)*float(G.G.diagonal().sum())
        self.scale=1.
    def empirical(self,x):
        h=self.H@x
        if self.center: h-=4/self.G.C*(self.G.F.T@(self.MF@x))
        return .5*x@h+self.g@x,h+self.g
    def penalty(self,x,kind):
        if kind=="none": return 0.,np.zeros_like(x)
        if kind=="iso":
            a=self.pen_trace/self.G.p
            return .5*a*(x@x),a*x
        h=self.gamma*(self.G.G@x)
        if self.center: h-=self.gamma/self.G.C*(self.G.F.T@(self.G.F@x))
        return .5*x@h,h
    def exact_bound(self,x):
        dw=self.G.delta(x)
        if self.center: dw-=dw.mean(0)
        a=np.linalg.norm(dw)
        f,_=self.empirical(x)
        return f/2+self.e*a*a+2*self.xi*a

class Margin:
    """psi_i,j(W) = [target - mu_i^T(w_i-w_j)]_+^2 + Var_i(m).
    For target>0: target^2 P(m<=0) <= E[(target-m)_+^2] <= psi.
    Relative concentration controls population psi, not 0-1 improvement.
    """
    def __init__(self,G,mu,M,counts,edges,delta,target,radius,reftrace):
        self.G,self.edges,self.target=G,edges,target
        p,q,C=G.p,G.q,G.C
        E=len(edges); self.i=np.array([i for i,j,w in edges]); self.j=np.array([j for i,j,w in edges])
        self.weights=np.array([w for i,j,w in edges])
        self.d0=G.W0[self.i]-G.W0[self.j]
        self.m0=np.sum(mu[self.i]*self.d0,axis=1)
        # Union over all class means and second moments for this stage.
        ec=np.minimum(2.,(1+np.sqrt(2*np.log(2*C/delta)))/np.sqrt(counts))
        ecov=np.minimum(1.,3*ec)
        norm0=np.linalg.norm(self.d0,axis=1)
        self.qa=2*ec[self.i]+ecov[self.i]
        self.qb=2*ec[self.i]*(target+2*norm0)+2*ecov[self.i]*norm0
        rows=[]; cols=[]; vals=[]; vh=[]; ph=[]; vg=np.zeros(p)
        self.var0=0.
        # Cache per-class covariance projection against all incident competitor
        # directions. No historical image or feature replay is required.
        for i in range(C):
            ii=np.flatnonzero(self.i==i)
            js=self.j[ii]
            cov=M[i]-np.outer(mu[i],mu[i]); cov=(cov+cov.T)/2
            wide=np.column_stack([G.L[i]]+[G.L[j] for j in js])
            cw=cov@wide
            for a,e in enumerate(ii):
                j=self.j[e]; w=self.weights[e]
                ids=np.r_[np.arange(i*q,(i+1)*q),np.arange(j*q,(j+1)*q)]
                D=np.column_stack((G.L[i],-G.L[j]))
                CD=np.column_stack((cw[:,:q],-cw[:,(a+1)*q:(a+2)*q]))
                d0=self.d0[e]
                m=mu[i]@D
                rows.extend([e]*len(ids)); cols.extend(ids); vals.extend(m)
                vh.append((ids,2*w*(D.T@CD)))
                vg[ids]+=2*w*(CD.T@d0)
                self.var0+=w*float(d0@cov@d0)
                ph.append((ids,2*w*(self.qa[e]+self.qb[e]/(2*radius))*(D.T@D)))
        self.A=sparse.coo_matrix((vals,(rows,cols)),shape=(E,p)).tocsr()
        self.H=coo_blocks(vh,p,q); self.g=vg
        self.P=coo_blocks(ph,p,q)
        # Prespecified scale aligns the maximal empirical curvature trace
        # with centered square, rather than tuning the loss on test accuracy.
        trace=float(self.H.diagonal().sum()+2*np.sum(self.weights*np.asarray(self.A.power(2).sum(1)).ravel()))
        self.scale=reftrace/max(trace,1e-12)
        self.pen_trace=self.scale*float(self.P.diagonal().sum())
        self.hinge0=float(self.weights@np.maximum(target-self.m0,0)**2)
    def empirical(self,x):
        h=self.H@x
        r=np.maximum(self.target-self.m0-self.A@x,0)
        f=.5*x@h+self.g@x+self.weights@(r*r)-self.hinge0
        g=h+self.g-2*(self.A.T@(self.weights*r))
        return self.scale*f,self.scale*g
    def penalty(self,x,kind):
        if kind=="none": return 0.,np.zeros_like(x)
        if kind=="iso": h=self.pen_trace/self.G.p*x
        else: h=self.scale*(self.P@x)
        return .5*x@h,h
    def exact_bound(self,x):
        dw=self.G.delta(x); a=np.linalg.norm(dw[self.i]-dw[self.j],axis=1)
        f,_=self.empirical(x)
        return f/self.scale+self.weights@(self.qa*a*a+self.qb*a)

def solve(G,obj,kind,mode,args,prior=True):
    # Full objective has cross-class coupling for centered and margin risks.
    # Independent means each modality solves its own restricted problem from
    # the same anchor, then the two updates are combined without coordination.
    def run(ids):
        def fun(a):
            x=np.zeros(G.p); x[ids]=a
            f,g=obj.empirical(x); v,h=obj.penalty(x,kind)
            if prior: px=G.P@x; v+=.5*x@px+G.g@x; h=h+px+G.g
            else: v+=.5*args.ridge*(x@x); h=h+args.ridge*x
            return float(f+v),(g+h)[ids]
        res=minimize(fun,np.zeros(len(ids)),jac=True,method="L-BFGS-B",
                     options=dict(maxiter=args.maxiter,ftol=1e-12,gtol=1e-7,maxcor=20))
        x=np.zeros(G.p); x[ids]=res.x
        return x,bool(res.success),int(res.nit),float(np.linalg.norm(res.jac,np.inf))
    if mode=="independent":
        a,sa,ia,ga=run(G.visual); b,sb,ib,gb=run(G.text)
        return a+b,sa and sb,ia+ib,max(ga,gb)
    return run(G.visual if mode=="visual" else G.text if mode=="text" else np.arange(G.p))

def eval_predictions(scores,y,old,ref,edges,base):
    C=scores.shape[1]; pred=scores.argmax(1); correct=pred==y
    cnt=np.bincount(y,minlength=C)
    macro=lambda v: np.bincount(y,weights=np.asarray(v,float),minlength=C)/cnt
    ac=macro(correct); rc=ref==y
    bad=scores.copy(); bad[np.arange(len(y)),y]=-np.inf; rival=bad.argmax(1)
    margin=scores[np.arange(len(y)),y]-bad[np.arange(len(y)),rival]
    allowed=np.zeros((C,C),dtype=bool)
    for i,j,w in edges: allowed[i,j]=True
    pair=[]; hinge=[]
    for i in range(C):
        ss=scores[y==i]; js=np.flatnonzero(allowed[i])
        d=ss[:,i,None]-ss[:,js]
        pair.append(np.mean(d<=0)); hinge.append(np.mean(np.maximum(.1-d,0)**2))
    return dict(acc=float(ac.mean()),base_acc=float(ac[:base].mean()),
      incremental_acc=float(ac[base:].mean()) if C>base else float("nan"),
      old_acc=float(ac[:old].mean()),new_acc=float(ac[old:].mean()),
      novel_to_old=float(macro((y>=old)&(pred<old))[old:].mean()),
      old_to_novel=float(macro((y<old)&(pred>=old))[:old].mean()),
      repair=float(macro(correct&~rc).mean()),damage=float(macro(~correct&rc).mean()),
      margin_mean=float(macro(margin).mean()),margin_p10=float(np.quantile(margin,.1)),
      local_pair_error=float(np.mean(pair)),local_hinge_at_point1=float(np.mean(hinge)),
      rival_graph_coverage=float(macro(allowed[y,rival]).mean()))

def proxy(W,mu,M,edges,target):
    # vectorize per source to avoid repeatedly multiplying dense matrices
    ans=0.
    for i in range(len(W)):
        rr=[(j,w) for a,j,w in edges if a==i]
        js=np.array([j for j,w in rr]); weights=np.array([w for j,w in rr])
        d=W[i]-W[js]; m=d@mu[i]
        cov=M[i]-np.outer(mu[i],mu[i])
        ans+=weights@(np.maximum(target-m,0)**2+np.sum(d*(d@cov),axis=1))
    return float(ans)

def experiment(ds,cache,ends,base_shot,args,out):
    tr,ty,te,y,text=validate_cache(cache,ends); base=ends[0]; total=ends[-1]
    rows=[]; geo=[]; archive={}
    for seed in args.seeds:
      orders=class_orders(ty,total,seed)
      for shot in args.shots:
        supports=[ix if i<base and base_shot==-1 else ix[:base_shot if i<base else shot] for i,ix in enumerate(orders)]
        if any(len(ix)!=(shot if i>=base else len(ix)) or len(ix)==0 for i,ix in enumerate(supports)):
            raise ValueError("insufficient support")
        counts=np.array([len(ix) for ix in supports])
        for i,ix in enumerate(supports): archive[f"seed{seed}_shot{shot}_class{i}"]=ix
        # Simulate arrival: retain class means and second moments only.
        moments=[]; last=0
        for s,C in enumerate(ends):
          for i in range(last,C): moments.append(stats(tr[supports[i]]))
          last=C
          if s==0: continue
          old=ends[s-1]; mu=np.stack([a[0] for a in moments]); M=np.stack([a[1] for a in moments])
          T=text[:C]; raw=unit(mu); Vprior,R,B=build(mu,T,old,args.neighbors,args.tau)
          Wraw=args.rho*raw+(1-args.rho)*T; edges=graph(Wraw,T,old,args.rivals)
          # Preserve V1 structural priors and confidence weighting across arms.
          delta=args.delta/(len(ends)-1)
          nn,no=ne(counts[old:C]),ne(counts[:old])
          pn,po=(C-old)/C,old/C
          bn,bo=pn/np.sqrt(8*nn),po/np.sqrt(8*no)
          meanM=M.mean(0); U=mu/C; e=eps(counts[:C],delta/2)
          candidates=[("raw_fusion","raw","anchor",raw,T,Wraw,None,None,None)]
          for anchor,V in [("raw",raw),("transfer",Vprior)]:
            G=Geometry(V,T,R,B,args,bn,bo)
            sq=Square(G,meanM,U,False,e,args.radius)
            ce=Square(G,meanM,U,True,e,args.radius)
            ma=Margin(G,mu,M,counts[:C],edges,delta/2,args.target,args.radius,ce.trace)
            if anchor=="transfer":
                candidates.append(("prior_anchor",anchor,"anchor",V,T,G.W0,None,None,None))
            for name,obj in [("square",sq),("center",ce),("margin",ma)]:
                for kind in ("none","det","iso"):
                    # Full factorial on raw anchor; transfer anchor is a
                    # controlled repeat for the key risk/uncertainty choices.
                    if anchor=="transfer" and kind=="iso": continue
                    x,ok,it,gn=solve(G,obj,kind,"joint",args)
                    v,t,W=G.banks(x)
                    candidates.append((f"{anchor}_{name}_{kind}",anchor,name,v,t,W,G,x,
                                       dict(obj=obj,kind=kind,converged=ok,iters=it,grad_inf=gn)))
                    if kind=="none": x0=x.copy()
                    if kind=="det":
                        # Match actual centered classifier displacement, using
                        # training-only solutions. No labels from evaluation.
                        def length(a):
                            dw=G.delta(a); dw-=dw.mean(0)
                            return np.linalg.norm(dw)
                        factor=min(1.,length(x)/max(length(x0),1e-15))
                        xm=x0*factor; v,t,W=G.banks(xm)
                        candidates.append((f"{anchor}_{name}_matched",anchor,name,v,t,W,G,xm,
                            dict(obj=obj,kind="matched",converged=True,iters=0,grad_inf=float("nan"))))
                if anchor=="raw" and name in ("center","margin"):
                    for mode in ("visual","text","independent"):
                        x,ok,it,gn=solve(G,obj,"det",mode,args)
                        v,t,W=G.banks(x)
                        candidates.append((f"raw_{name}_det_{mode}",anchor,name,v,t,W,G,x,
                           dict(obj=obj,kind="det",converged=ok,iters=it,grad_inf=gn)))
            if anchor=="raw":
                x,ok,it,gn=solve(G,ma,"none","joint",args,prior=False)
                v,t,W=G.banks(x)
                candidates.append(("raw_margin_no_prior",anchor,"margin",v,t,W,G,x,
                   dict(obj=ma,kind="none",converged=ok,iters=it,grad_inf=gn)))
          # All fitting above. Evaluation labels never enter a decision.
          mask=y<C; yy=y[mask]; zz=te[mask]
          sc=Scorer(zz,args.device,args.eval_batch); ref=sc(Wraw).argmax(1)
          # Compute held-out risks directly from scores. This equals the
          # second-moment formula but avoids repeated dense test covariances.
          byclass=[np.flatnonzero(yy==i) for i in range(C)]
          rivals=[np.array([j for a,j,w in edges if a==i]) for i in range(C)]
          def test_risks(scores):
              sq=[]; ce=[]; ma=[]
              for i,ix in enumerate(byclass):
                  x=np.asarray(scores[ix],dtype=np.float64)
                  residual=x.copy(); residual[:,i]-=1
                  sq.append(np.mean(np.sum(residual**2,axis=1)))
                  residual-=residual.mean(1,keepdims=True)
                  ce.append(np.mean(np.sum(residual**2,axis=1)))
                  margins=x[:,i,None]-x[:,rivals[i]]
                  ma.append(np.mean(np.maximum(args.target-margins.mean(0),0)**2+margins.var(0)))
              return np.array([np.mean(sq),np.mean(ce),np.mean(ma)])
          rawtest=test_risks(sc(Wraw))[1]
          anchor_test={"raw":test_risks(sc(Wraw)),
                       "transfer":test_risks(sc(args.rho*Vprior+(1-args.rho)*T))}

          for method,anchor,typ,v,t,W,G,x,info in candidates:
            W0=W if G is None else G.W0
            dw=W-W0; dc=dw-dw.mean(0)
            sr=sqrisk(W,meanM,U); cr=sqrisk(W,meanM,U,True)
            scores=sc(W)
            testvals=test_risks(scores)
            strue,ctrue=testvals[:2]
            idx={"square":0,"center":1,"margin":2,"anchor":1}[typ]
            test_delta=float(testvals[idx]-anchor_test[anchor][idx]) if G is not None else 0.
            bound=info["obj"].exact_bound(x) if info is not None else 0.
            emp_delta=(info["obj"].empirical(x)[0]/(info["obj"].scale*(1 if typ=="margin" else 2))
                       if info is not None else 0.)
            kn,ko=kl_terms(v,t,T,R,B,args)
            variance=args.rho**2*args.sigma_v**2+(1-args.rho)**2*args.sigma_t**2
            penalty=bn*(kn+np.log(2/delta))+bo*(ko+np.log(2/delta))+pn*np.sqrt(8*nn)/(8*nn)+po*np.sqrt(8*no)/(8*no)
            pac_raw=2*(sr+C*variance)+penalty
            pac_center=2*(cr+(C-1)*variance)+penalty
            # The mean-classifier transfer factor 2 is valid for the symmetric
            # Gaussian score perturbations; unclipped bounds reveal vacuity.
            met=eval_predictions(scores,yy,old,ref,edges,base)
            rows.append(dict(dataset=ds,seed=seed,shot=shot,session=s,seen=C,method=method,
              anchor=anchor,objective=typ,**met,train_square=sr,test_square=strue,
              train_center=cr,test_center=ctrue,center_vs_raw=ctrue-rawtest,
              objective_train_delta=emp_delta,objective_test_delta=test_delta,
              relative_proxy_upper=bound,cert_negative=int(bound<0),
              observed_proxy_violation=int(test_delta>bound+1e-8),
              pac_raw_gibbs_upper=pac_raw,pac_center_gibbs_upper=pac_center,
              pac_mean_center_upper=2*pac_center,
              det_center_abs_upper=2*(cr+e*np.linalg.norm(W-W.mean(0))**2+2*e*np.linalg.norm(W-W.mean(0))),
              move=float(np.linalg.norm(dw)),center_move=float(np.linalg.norm(dc)),
              common_move=float(np.sqrt(C)*np.linalg.norm(dw.mean(0))),
              scale=info["obj"].scale if info else 1.,converged=info["converged"] if info else True,
              iters=info["iters"] if info else 0,grad_inf=info["grad_inf"] if info else 0.))
            if G is not None:
              vu,tu=unit(v),unit(t)
              for i in range(C):
                # Average over the identical directed rivals for this class;
                # retain counts and both direction signs, not millions of dicts.
                js=rivals[i]
                dv=G.V[js]@G.V[i]-vu[js]@vu[i]
                dt=T[js]@T[i]-tu[js]@tu[i]
                geo.append(dict(dataset=ds,seed=seed,shot=shot,session=s,method=method,
                  class_id=i,is_new=int(i>=old),weight=1/C,n_pairs=len(js),
                  visual_distance_delta=float(dv.mean()),text_distance_delta=float(dt.mean()),
                  visual_attract=float(np.mean(dv< -1e-5)),text_attract=float(np.mean(dt< -1e-5)),
                  visual_repel=float(np.mean(dv>1e-5)),text_repel=float(np.mean(dt>1e-5)),
                  opposite=float(np.mean((dv*dt<0)&(np.minimum(abs(dv),abs(dt))>1e-5))),
                  visual_move=float(np.linalg.norm(v[i]-G.V[i])),
                  text_move=float(np.linalg.norm(t[i]-T[i]))))
          print(ds,seed,shot,s," ".join(f"{r['method']}={100*r['acc']:.2f}" for r in rows[-len(candidates):]
            if r["method"] in ("raw_fusion","raw_square_det","raw_center_det","raw_margin_det","transfer_margin_det")),flush=True)
          csv_save(out/"sessions.csv",rows)
        np.savez_compressed(out/"support_indices.npz",**archive)
    csv_save(out/"geometry.csv",geo)
    return rows,geo

def selfcheck():
    rng=np.random.default_rng(8); C,d=4,7
    V=unit(rng.normal(size=(C,d))); T=unit(rng.normal(size=(C,d)))
    z=unit(rng.normal(size=(C,10,d))); mu=z.mean(1); M=np.einsum("cnd,cne->cde",z,z)/10
    a=argparse.Namespace(neighbors=2,rho=.5,sigma_v=.1,sigma_t=.1,ridge=1e-6)
    G=Geometry(V,T,mu,[np.zeros((d,d))]*C,a,.01,.01)
    edges=graph(G.W0,T,2,2)
    sq=Square(G,M.mean(0),mu/C,True,.1,.1)
    ma=Margin(G,mu,M,np.full(C,10),edges,.05,.1,.1,sq.trace)
    x=rng.normal(size=G.p)*.03; v,t,W=G.banks(x)
    np.testing.assert_allclose(sq.empirical(x)[0],2*(sqrisk(W,M.mean(0),mu/C,True)-sqrisk(G.W0,M.mean(0),mu/C,True)),atol=1e-9)
    np.testing.assert_allclose(ma.empirical(x)[0]/ma.scale,proxy(W,mu,M,edges,.1)-proxy(G.W0,mu,M,edges,.1),atol=1e-9)
    for obj in (sq,ma):
      for fn in (obj.empirical,lambda u:obj.penalty(u,"det")):
        f,g=fn(x); v=rng.normal(size=len(x)); h=1e-6
        np.testing.assert_allclose((fn(x+h*v)[0]-fn(x-h*v)[0])/(2*h),g@v,rtol=1e-5,atol=1e-7)
    np.testing.assert_allclose(sqrisk(W,M.mean(0),mu/C,True),sqrisk(W+rng.normal(size=d),M.mean(0),mu/C,True),atol=1e-9)
    print("Objective, analytic gradient and shift-invariance checks passed.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0"); p.add_argument("--data-root",default=None)
    p.add_argument("--backbone",default="ViT-B/16"); p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4); p.add_argument("--eval-batch",type=int,default=2048)
    p.add_argument("--cache-dir",default="output/clip_failure_cache"); p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[1]); p.add_argument("--shots",type=int,nargs="+",default=[1,5,10])
    p.add_argument("--rho",type=float,default=.5); p.add_argument("--tau",type=float,default=.05)
    p.add_argument("--neighbors",type=int,default=8); p.add_argument("--rivals",type=int,default=8)
    p.add_argument("--sigma-v",type=float,default=.1); p.add_argument("--sigma-t",type=float,default=.1)
    p.add_argument("--ridge",type=float,default=1e-6); p.add_argument("--delta",type=float,default=.05)
    p.add_argument("--radius",type=float,default=.1); p.add_argument("--target",type=float,default=.1)
    p.add_argument("--maxiter",type=int,default=350)
    p.add_argument("--output",default="output/rdg_theory_v2"); p.add_argument("--self-test",action="store_true")
    args=p.parse_args(); args.seed=args.seeds[0]
    if not (0<args.rho<1 and 0<args.delta<1 and min(args.neighbors,args.rivals,args.sigma_v,args.sigma_t,args.ridge,args.radius,args.target,args.tau,args.maxiter,*args.shots)>0): p.error("invalid settings")
    if args.self_test: args.device="cpu"; selfcheck()
    out=Path(args.output)/datetime.now().strftime("%Y%m%d_%H%M%S_%f"); out.mkdir(parents=True)
    (out/"metadata.json").write_text(json.dumps(dict(args=vars(args),notes=[
      "Square and center: exact quadratic objectives; L-BFGS used for all arms to avoid solver confound; hinge mean + variance is convex piecewise quadratic.",
      "The margin proxy bounds weighted local pair errors, not all-class 0-1 risk. Graph built from raw support and text, fixed across methods. Target .1 predetermined; curvature trace scaling is training-only.",
      "DET relative bounds refer to population surrogate changes; test estimates can exceed a population bound by sampling noise. No claim of 0-1 improvement. Confidence is per protocol/seed, with stage union, not across datasets or proxy families.",
      "PAC raw/center bounds certify Gibbs risk using V1 priors, then factor 2 for mean classifier; not all parameter-space PAC-Bayes variants. Unclipped to expose vacuity.",
      "Raw/transfer anchors share the same structural prior centers R,T; dictionaries differ by anchor. Independent = two separate restricted solves combined. Iso matches penalty Hessian trace in coefficient coordinates; matched rescales unregularized update to DET centered movement when feasible.",
      "Persistent class second moments O(C*d^2), not V1 aggregate O(d^2); only train sufficient statistics used for past classes. No test tuning, no base optimization. Linear scores without post-solve normalization.",
      "All test metrics diagnostic; seed1 initial run not independent replication."
    ]),indent=2),encoding="utf-8")
    rows=[]; geo=[]
    for ds in (("synthetic",) if args.self_test else DATASETS if args.dataset=="all" else (args.dataset,)):
        cache,ends,bs=synthetic(args) if args.self_test else load_real(ds,args)
        dest=out/ds; dest.mkdir()
        r,g=experiment(ds,cache,ends,bs,args,dest); rows+=r; geo+=g
    csv_save(out/"all_sessions.csv",rows)
    summary=[]; gs=[]
    for ds in sorted(set(r["dataset"] for r in rows)):
      for shot in args.shots:
        for method in sorted(set(r["method"] for r in rows)):
          rr=[r for r in rows if (r["dataset"],r["shot"],r["method"])==(ds,shot,method)]
          if not rr: continue
          final=[r for r in rr if r["session"]==max(q["session"] for q in rr)]
          keys=("acc","old_acc","new_acc","novel_to_old","old_to_novel","repair","damage","margin_mean","local_pair_error","objective_train_delta","objective_test_delta","relative_proxy_upper","cert_negative","center_move","common_move","converged","pac_mean_center_upper")
          summary.append(dict(dataset=ds,shot=shot,method=method,final_acc=float(np.mean([r["acc"] for r in final])),
            **{k:float(np.mean([r[k] for r in rr])) for k in keys}))
          gg=[r for r in geo if (r["dataset"],r["shot"],r["method"])==(ds,shot,method) and r["is_new"]]
          if gg:
            w=np.array([r["weight"] for r in gg]); w/=w.sum()
            gs.append(dict(dataset=ds,shot=shot,method=method,
                visual_attract=float(w@np.array([r["visual_attract"] for r in gg])),
                text_attract=float(w@np.array([r["text_attract"] for r in gg])),
                opposite=float(w@np.array([r["opposite"] for r in gg]))))
    csv_save(out/"summary.csv",summary); csv_save(out/"geometry_summary.csv",gs)
    print("Results:",out,flush=True)
if __name__=="__main__": main()
