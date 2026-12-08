"""M1-V2 + M2-V1: exact reference coding and protected relative rotation.
All arms share the same E2 text adaptation and real FSCIL support schedule.
D is stored as rows (K,d). M2 never changes the reference encoder or codes.
E0 direct E2; E1 dual identity; E2 evidence identity; E3 dual rotation;
E4 evidence rotation; E5 shuffled-null rotation; E6 E4 base-only rotation.
REF_K2_FUSED is a reference only. No simulated increments or old-image replay.
"""
import argparse,hashlib,json,sys,time,subprocess,csv,math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval_m1_v1 import (unit,fixed,means,split_ids,text_for,read_knowledge,
    Explicit,fit,compose,encode_words,select_words,unique_words,load_atoms,canon,get_asset,digest)

METHODS=("E0","E1","E2","E3","E4","E5","E6","REF_K2_FUSED")

def load_cache(cache,tag,ids,labels):
    key=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
    path=cache/(tag+"_"+key+".npz")
    if not path.exists():
        raise FileNotFoundError("Missing exact K5 cache: "+str(path))
    with np.load(path,allow_pickle=False) as f:
        g,c,y=f["g"],f["c"],f["y"]
        if not np.array_equal(f["ids"],ids) or not np.array_equal(y,np.asarray(labels)[ids]):
            raise ValueError("K5 cache identity mismatch")
    if g.ndim!=2 or c.shape!=(len(g),49,g.shape[-1]):
        raise ValueError("K5 contribution shape mismatch")
    return g,c,y

@torch.no_grad()
def contribution_cov(g,c,args):
    # Equal image weighting of local contribution energy, real base support only.
    C=torch.zeros((g.shape[1],g.shape[1]),device=args.device)
    for start in range(0,len(g),args.train_batch):
        q=torch.as_tensor(c[start:start+args.train_batch],device=args.device,dtype=torch.float32)
        q=q/q.square().sum((1,2),keepdim=True).sqrt().clamp_min(1e-12)
        q=q.flatten(0,1)
        C+=q.T@q
    return C/len(g)

@torch.no_grad()
def build_reference(model,ds,names,t,desc,g,c,args,out):
    vocab=Path(args.vocab) if args.vocab else get_asset(Path(args.attribute_cache),"vocab/laion.txt")
    words=unique_words([x.strip() for x in vocab.read_text(encoding="utf-8").splitlines() if x.strip()][-args.generic_pool:])
    llm,_,prov=load_atoms(ds,list(names),Path(args.llm_vocab))
    keys=set(map(canon,words))
    llm=[w for w in unique_words(llm) if canon(w) not in keys]
    vg=encode_words(model,words,args);vl=encode_words(model,llm,args)
    diff=desc-t[:,None]
    valid=diff.norm(dim=-1)>1e-6
    attr=unit(diff[valid])
    attr_names=[f"base_attr_delta:{names[i]}:{j}" for i,j in valid.nonzero().cpu().tolist()]
    supplement=torch.cat([vl,attr])
    C=contribution_cov(g,c,args)
    # Equal weighting of visual contribution energy and textual attribute direction energy.
    C=.5*C+.5*(attr.T@attr)/max(1,len(attr))
    def relevance(v):return (v@C*v).sum(-1).clamp_min(0)
    a=select_words(vg,relevance(vg),args.atoms-args.rotate_atoms,threshold=args.dedup)
    h=select_words(supplement,relevance(supplement),args.rotate_atoms,vg[a],args.dedup)
    D=torch.cat([vg[a],supplement[h]])
    names_h=llm+attr_names
    info=dict(anchor_words=[words[i] for i in a],rotate_words=[names_h[i] for i in h],
        generic_sha256=digest(vocab),llm_sha256=digest(args.llm_vocab),llm_provenance=prov,
        selected_attribute_deltas=sum(i>=len(llm) for i in h),
        note="Computational source partition, not shared/private modality partition. V2 LLM prior not independently future-blind. Selection uses only real base support and base texts.")
    (out/"dictionary.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    return D

@torch.no_grad()
def complete_reference(D,rotate_atoms,ratio):
    # Add only weak right-singular directions as fixed numerical anchors.
    # Original semantic directions are untouched; last rotate_atoms stay last.
    _,s,Vh=torch.linalg.svd(D.double(),full_matrices=False)
    if len(s)!=D.shape[1] or not torch.isfinite(s).all():
        raise ValueError("Invalid reference spectrum")
    target=ratio*max(float(s[0]),1.)
    if target>1:raise ValueError("Completion target exceeds unit anchor strength")
    weak=s<target
    extra=Vh[weak].to(D.dtype)
    cut=len(D)-rotate_atoms
    full=torch.cat([D[:cut],extra,D[cut:]],0)
    semantic=torch.cat([torch.arange(cut,device=D.device),
        torch.arange(cut+len(extra),len(full),device=D.device)])
    s2=torch.linalg.svdvals(full.double())
    info=dict(added=len(extra),old_min=float(s[-1]),old_max=float(s[0]),
        old_ratio=float(s[-1]/s[0]),new_min=float(s2[-1]),new_max=float(s2[0]),
        new_ratio=float(s2[-1]/s2[0]),target_ratio=ratio)
    if info["new_ratio"]<ratio*(1-1e-5):
        raise RuntimeError("Reference completion failed: "+str(info))
    return full,semantic,info

class Reference:
    def __init__(self,D,args,semantic_indices=None):
        self.D=D;self.temp=args.evidence_temp
        self.semantic_indices=torch.arange(len(D),device=D.device) if semantic_indices is None else semantic_indices
        self.semantic_D=D[self.semantic_indices]
        # D rows: L=(D^T)^dagger transposed, z@L@D=z.
        U,s,Vh=torch.linalg.svd(D.double(),full_matrices=False)
        if len(s)!=D.shape[1] or float(s[-1]/s[0])<args.min_sv_ratio:
            raise ValueError("Reference not sufficiently full-rank: "+str(s[-1].item()))
        self.L=((Vh.T/s)@U.T).float()
        err=float((self.L@D-torch.eye(D.shape[1],device=D.device)).abs().max())
        if err>1e-4:raise ValueError("Dual identity error: "+str(err))
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,821]))
        self.perm=torch.arange(len(D),device=D.device)
        self.perm[self.semantic_indices]=self.semantic_indices[torch.as_tensor(rng.permutation(len(self.semantic_indices)),device=D.device)]
        self.info=dict(sigma_min=float(s[-1]),sigma_max=float(s[0]),condition=float(s[0]/s[-1]),identity_error=err)
    def p(self,q):
        shape=q.shape[:-1]
        x=q.reshape(-1,q.shape[-1])
        # Numerical completion anchors do not receive semantic evidence or shuffle.
        proj=x@self.semantic_D.T
        sim=proj.abs()/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        p=x.new_zeros(len(x),len(self.D))
        p[:,self.semantic_indices]=torch.softmax(sim/self.temp,dim=-1)*proj
        return p.reshape(*shape,len(self.D))
    def null(self,p):
        return p-(p@self.D)@self.L
    def pair(self,z,p):
        dual=z@self.L
        n=self.null(p)
        ns=self.null(p[...,self.perm])
        # Matched per-contribution null norm, not arbitrary extra response amplitude.
        ns=ns*(n.norm(dim=-1,keepdim=True)/ns.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        return {"dual":dual,"evidence":dual+n,"shuffle":dual+ns}
    def codes(self,z):
        return self.pair(z,self.p(z))

@torch.no_grad()
def visual_codes(g,c,ref,args):
    banks={k:[] for k in ("dual","evidence","shuffle")};vs=[];raws=[]
    for start in range(0,len(g),args.train_batch):
        v=torch.as_tensor(g[start:start+args.train_batch],device=args.device,dtype=torch.float32)
        q=torch.as_tensor(c[start:start+args.train_batch],device=args.device,dtype=torch.float32)
        total=q.sum(1)
        k=(args.k5_radius/total.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
        z=v+k*total
        norm=z.norm(dim=-1,keepdim=True)
        # Each contribution is encoded separately. Aggregate the linear and null parts
        # before the common K5 normalization; avoid storing N x 49 x K codes.
        vg=ref.codes(v)
        vp=ref.p(q)
        n=ref.null(vp)
        # Project shuffled evidence and match its norm separately for every patch.
        ns=ref.null(vp[...,ref.perm])
        ns=ns*(n.norm(dim=-1,keepdim=True)/ns.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        vd=(total@ref.L)
        local={"dual":vd,"evidence":vd+n.sum(1),"shuffle":vd+ns.sum(1)}
        for name in banks:banks[name].append((vg[name]+k*local[name])/norm)
        vs.append(z/norm);raws.append(v)
    return torch.cat(raws),torch.cat(vs),{k:torch.cat(v) for k,v in banks.items()}

def exact_check(z,codes,D):
    errors={k:float((v@D-z).abs().max()) for k,v in codes.items()}
    if max(errors.values())>2e-4:raise RuntimeError("Exact response check failed: "+str(errors))
    return errors

@torch.no_grad()
def text_codes(t,desc,w,ref,radius):
    diff=desc-t[:,None]
    delta=(diff*w[:,:,None]).sum(1)
    b0=ref.codes(t);H=ref.codes(diff)
    z=None;out={}
    for name in b0:
        dh=(H[name]*w[:,:,None]).sum(1)
        z,b=compose(t,delta,radius,b0[name],dh)
        out[name]=b
    return z,out

def protected_basis(D,b,old,mu,t,rank,cut):
    # D row convention: old text t_o=b_o@D, moving-group contribution h_o.
    # A rotation in their orthogonal complement fixes both.
    oldb=b[:old].double();Dd=D.double()
    if old:
        protect=torch.cat([oldb@Dd,oldb[:,cut:]@Dd[cut:]],0)
        _,s,vh=torch.linalg.svd(protect,full_matrices=False)
        P=vh[s>s[0]*1e-7].T
    else:P=Dd.new_zeros(D.shape[1],0)
    candidates=torch.cat([mu,t],0).double().T
    candidates=candidates-P@(P.T@candidates)
    U,s,_=torch.linalg.svd(candidates,full_matrices=False)
    q=U[:,s>max(1e-6,float(s[0])*1e-6)][:,:rank]
    # Reproject for numerical safety, retain orthonormal columns.
    if q.shape[1]:
        q=q-P@(P.T@q)
        q=torch.linalg.qr(q,mode="reduced")[0]
    return q.float(),P.shape[1]

def cayley(w,rank,budget):
    ix=torch.triu_indices(rank,rank,1,device=w.device)
    a=w.new_zeros(rank,rank);a[ix[0],ix[1]]=w
    a=a-a.T
    a=a*(budget/a.norm().clamp_min(1e-12)).clamp(max=1)
    I=torch.eye(rank,device=w.device,dtype=w.dtype)
    R=torch.linalg.solve(I-a/2,I+a/2)
    return R,a

def rotation_delta(h,Q,R):
    return ((h@Q)@(R-torch.eye(len(R),device=R.device,dtype=R.dtype)))@Q.T

def apply_rotation(D,cut,Q,R):
    return torch.cat([D[:cut],D[cut:]+rotation_delta(D[cut:],Q,R)],0)

def old_margin(raw,t,n):
    if n==0:return raw.new_zeros(0)
    scores=raw@unit(t).T
    idx=torch.arange(n,device=raw.device)
    true=scores[idx,idx]
    rivals=scores.scatter(1,idx[:,None],-float("inf")).amax(1)
    return true-rivals

def fit_geometry(D,D0,a,b,labels,history,lo,mu,t,args,session,name):
    """Only current support and old class mean responses enter the objective.
    Each update preserves old raw numerator / old-only ordering (up to FP error).
    Historical mean margin is a proxy, not a population guarantee.
    """
    cut=len(D)-args.rotate_atoms
    Q,protect_rank=protected_basis(D,b,lo,mu,t,args.geo_rank,cut)
    rank=Q.shape[1]
    diag=dict(method=name,session=session,protected_rank=protect_rank,rotation_rank=rank)
    if rank<2:
        diag.update(accepted=False,reason="no feasible plane",objective_before=None,objective_after=None)
        return D,diag
    x=a@D;h=a[:,cut:]@D[cut:]
    tb=b@D;th=b[:,cut:]@D[cut:]
    oldx=None if history is None else history@D
    oldh=None if history is None else history[:,cut:]@D[cut:]
    margin0=old_margin(oldx,tb,lo) if lo else None
    w=nn.Parameter(D.new_zeros(rank*(rank-1)//2))
    opt=torch.optim.Adam([w],lr=args.geo_lr)
    best=D;bestval=float("inf");before=None;best_details={}
    budget=args.geo_base_budget if session==0 else args.geo_inc_budget
    I=torch.eye(rank,device=D.device)
    # Precompute low rank projections once for cheap optimization.
    hx=h@Q;ht=th@Q;ho=None if oldh is None else oldh@Q
    for step in range(args.geo_steps+1):
        R,A=cayley(w,rank,budget)
        dx=(hx@(R-I))@Q.T;dt=(ht@(R-I))@Q.T
        text=tb+dt
        scores=unit(x+dx)@unit(text).T
        ce=F.cross_entropy(args.scale*scores,labels)
        prior=args.geo_prior*A.square().sum()/(2*len(a))
        if lo:
            # Relative to identity update with the SAME newly adapted text bank.
            new_margin=old_margin(oldx+(ho@(R-I))@Q.T,text,lo)
            damage=(margin0-new_margin).relu()
            guard=(args.scale*damage).square().mean()
        else:guard=ce.new_zeros(())
        loss=ce+prior+args.geo_history*guard
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite geometry objective")
        with torch.no_grad():
            candidate=apply_rotation(D,cut,Q,R)
            # Bound cumulative displacement relative to original semantic directions.
            minimum=float((candidate[cut:]*D0[cut:]).sum(-1).min())
            val=float(loss)
            if step==0:before=val
            if minimum>=math.cos(args.geo_total_angle)-1e-6 and val<bestval:
                best=candidate.detach().clone();bestval=val
                best_details=dict(ce=float(ce),prior=float(prior),history=float(guard),step=step,
                    min_anchor_cos=minimum,skew_norm=float(A.norm()))
        if step==args.geo_steps:break
        opt.zero_grad();loss.backward();opt.step()
    if not bestval<before-1e-7:
        best=D;bestval=before
    with torch.no_grad():
        if lo:
            oldt=b[:lo]@D;newt=b[:lo]@best
            oldpart=b[:lo,cut:]@D[cut:];newpart=b[:lo,cut:]@best[cut:]
            old_text_error=float((oldt-newt).abs().max())
            old_part_error=float((oldpart-newpart).abs().max())
            # Direct verification on the available current inputs, not old images.
            raw_error=float(((a@D)@oldt.T-(a@best)@newt.T).abs().max())
        else:old_text_error=old_part_error=raw_error=0.
        unit_error=float((best.norm(dim=-1)-1).abs().max())
        within_error=float((best[cut:]@best[cut:].T-D[cut:]@D[cut:].T).abs().max())
        if max(unit_error,within_error,old_text_error,old_part_error,raw_error)>3e-4:
            raise RuntimeError("Protected rotation invariant failure "+str([unit_error,within_error,old_text_error,old_part_error,raw_error]))
        cross=D[:cut]@(best[cut:]-D[cut:]).T
        # Numerator attribution: identical coefficients -> delta is bridge-only.
        checka=a[:min(len(a),128)]
        dot_delta=(checka@best)@(b@best).T-(checka@D)@(b@D).T
        bridge=checka[:,:cut]@cross@b[:,cut:].T+checka[:,cut:]@cross.T@b[:,:cut].T
        bridge_error=float((bridge-dot_delta).abs().max())
        if bridge_error>3e-4:raise RuntimeError("Bridge identity failed")
        diag.update(best_details)
        diag.update(accepted=bestval<before-1e-7,objective_before=before,objective_after=bestval,
            old_text_error=old_text_error,old_part_error=old_part_error,old_raw_score_error=raw_error,
            unit_error=unit_error,within_gram_error=within_error,
            cross_gram_delta=float(cross.norm()),bridge_identity_error=bridge_error,
            bridge_abs_mean=float(bridge.abs().mean()),rotation_displacement=float((best-D).norm(dim=-1).mean()))
    print("GEOMETRY",name,session,diag,flush=True)
    return best,diag

def fit_shared_m1(net,x,y,old,t,args,session):
    # Explicit adapter for eval_m1_v1.fit. All M12 arms share the E2
    # objective, with history penalty disabled; M2 owns history protection.
    fit_args=argparse.Namespace(scale=args.scale,prior=args.prior,lr=args.lr,
        base_steps=args.base_steps,inc_steps=args.inc_steps,
        history_weight=0.0,history_eps=0.0,prompt_lr=args.lr)
    return fit(net,x,y,old,t,None,None,False,fit_args,session,"E2_SHARED")

def append(bank,key,value):
    bank[key]=value.detach() if key not in bank else torch.cat([bank[key],value.detach()])

def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    expected=[100]+[10]*10 if ds=="cub200" else [60]+[5]*8
    if [len(t) for t in dm.class_index_in_task]!=expected or not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("Unexpected FSCIL schedule")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                r=csv.reader(f);next(r);return list(dict.fromkeys(x[1] for x in r))
        if order("train")!=order("test"):raise ValueError("MiniImageNet order mismatch")
    knowledge,khash=read_knowledge(Path(args.knowledge_root)/(ds+".json"),dm.class_names)
    indices=split_ids(dm,cfg,args)
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+"_k5_last_contrib_sum2_v1")
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    try:git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path.cwd(),stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,script_sha256=digest(__file__),knowledge_sha256=khash,complete=False,
        note="Shared E2 M1 fitted under D0 for all arms, not joint feedback training; tests independent M2 contribution. Source LLM vocabulary and class descriptions not independently future-blind. Old support retained only as class mean responses. Query arrays are evaluation-only. No simulated increments. Geometry guard uses mean response raw-score margin proxy.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    bank={};b={};history={};geom={};qbank={k:[] for k in ("v","dual","evidence","shuffle")}
    qy=[];qid=[];rows=[];training=[];geometry=[];checks=[];preds={}
    mapcode={"E3":"dual","E4":"evidence","E5":"shuffle","E6":"evidence"}
    start=time.monotonic()
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        ids=np.concatenate([indices[f"support_{i}"] for i in range(lo,end)])
        g,c,y=load_cache(cache,f"support_s{session}",ids,dm.train_targets)
        t,desc=text_for(model,dm,knowledge,lo,end,args)
        if session==0:
            D0=build_reference(model,ds,dm.class_names[:base],t,desc,g,c,args,out)
            D0,semantic,completion=complete_reference(D0,args.rotate_atoms,args.completion_ratio)
            print("REFERENCE COMPLETION",completion,flush=True)
            ref=Reference(D0,args,semantic)
            print("REFERENCE",ref.info,flush=True)
            meta["reference"]=ref.info
            meta["completion"]=completion
            dictionary=json.loads((out/"dictionary.json").read_text())
            dictionary["numerical_completion"]=completion
            dictionary["semantic_row_indices"]=semantic.cpu().tolist()
            dictionary["note"]+=" Numerical completion anchors are fixed, nonsemantic, excluded from initial evidence allocation and shuffle."
            (out/"dictionary.json").write_text(json.dumps(dictionary,indent=2,ensure_ascii=False))
            torch.save(dict(D0=D0.cpu(),L=ref.L.cpu(),permutation=ref.perm.cpu(),
                semantic_indices=semantic.cpu()),out/"reference.pt")
            (out/"metadata.json").write_text(json.dumps(meta,indent=2))
            if args.preflight:
                _,vv,aa=visual_codes(g[:16],c[:16],ref,args)
                errs=exact_check(vv,aa,D0)
                pp,bb=text_codes(t,desc,t.new_zeros(desc.shape[:2]),ref,args.response_radius)
                terr=exact_check(pp,bb,D0)
                meta.update(preflight_pass=True,preflight_visual_errors=errs,preflight_text_errors=terr)
                (out/"metadata.json").write_text(json.dumps(meta,indent=2))
                print("PASS REAL REFERENCE PREFLIGHT",ds,errs,terr,flush=True)
                return []
            geom={k:D0.clone() for k in mapcode}
        _,v,a=visual_codes(g,c,ref,args)
        del g,c
        checks.append(dict(session=session,kind="support_exact",**exact_check(v,a,D0),
            evidence_null_mean=float((a["evidence"]-a["dual"]).norm(dim=-1).mean()),
            shuffle_null_mean=float((a["shuffle"]-a["dual"]).norm(dim=-1).mean())))
        yy=torch.as_tensor(y,device=args.device,dtype=torch.long)
        mu=means(v,yy-lo,end-lo)
        # Same E2 M1 fit and parameters as V1, once per actual session.
        net=Explicit(t,desc-t[:,None],args.response_radius)
        p,_,ls,_,_=fit_shared_m1(net,v,yy,bank.get("E0"),t,args,session)
        w=net.w.detach()
        torch.save(w.cpu(),out/f"m1_weights_s{session}.pt")
        del net
        p2,newb=text_codes(t,desc,w,ref,args.response_radius)
        torch.testing.assert_close(p,p2,atol=2e-6,rtol=2e-6)
        checks.append(dict(session=session,kind="text_exact",**exact_check(p,newb,D0)))
        append(bank,"E0",p)
        append(bank,"REF_K2_FUSED",unit(fixed(t,desc,args.k5_radius)+unit(mu)))
        for k in newb:append(b,k,newb[k])
        training.extend(ls)
        for m,k in mapcode.items():
            if m=="E6":continue
            geom[m],dg=fit_geometry(geom[m],D0,a[k],b[k],yy,history.get(k),lo,mu,p,args,session,m)
            geometry.append(dg)
        if session==0:geom["E6"]=geom["E4"].clone()
        for k in a:append(history,k,means(a[k],yy-lo,end-lo))
        # Only means and text codes survive. Evaluation bank is never used above.
        del a,v,yy
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{i}"] for i in range(lo,end)])
            labels=dm.train_targets
        else:
            labels=np.asarray(dm.test_targets);ids=np.flatnonzero((labels>=lo)&(labels<end))
        g,c,y=load_cache(cache,f"{args.split}_query_s{session}",ids,labels)
        _,v,a=visual_codes(g,c,ref,args);del g,c
        checks.append(dict(session=session,kind="query_exact",**exact_check(v,a,D0)))
        qbank["v"].append(v.cpu())
        for k in a:qbank[k].append(a[k].cpu())
        del a,v
        qy.append(y);qid.append(ids)
        yall=torch.as_tensor(np.concatenate(qy),device=args.device,dtype=torch.long)
        with torch.no_grad():
            q=torch.cat(qbank["v"]).to(args.device)
            scores=q@bank["E0"].T
            reference_pred=scores.argmax(1)
            for m in METHODS:
                if m=="E0":s=scores
                elif m=="REF_K2_FUSED":s=q@bank[m].T
                else:
                    k=("dual" if m=="E1" else "evidence") if m in ("E1","E2") else mapcode[m]
                    D=D0 if m in ("E1","E2") else geom[m]
                    ac=torch.cat(qbank[k]).to(args.device)
                    s=unit(ac@D)@unit(b[k]@D).T
                    del ac
                    if m in ("E1","E2"):
                        err=float((s-scores).abs().max())
                        agree=float((s.argmax(1)==reference_pred).float().mean()*100)
                        checks.append(dict(session=session,kind=m+"_identity",score_error=err,agreement=agree))
                        if err>3e-4:raise RuntimeError("M1 identity score mismatch")
                row,pred=metrics(s,yall,base,lo,m,session)
                rows.append(row);preds[f"{m}_s{session}"]=pred.cpu().numpy()
            preds[f"y_s{session}"]=yall.cpu().numpy();preds[f"index_s{session}"]=np.concatenate(qid)
        del q,s,scores
        print(ds,session,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==session},flush=True)
        write_csv(out/"session.csv",rows);write_csv(out/"training.csv",training)
        write_csv(out/"geometry.csv",geometry);write_csv(out/"checks.csv",checks)
        torch.save(dict(D={k:v.cpu() for k,v in geom.items()},text_codes={k:v.cpu() for k,v in b.items()},
            historical_mean_codes={k:v.cpu() for k,v in history.items()},text={k:v.cpu() for k,v in bank.items()}),out/f"session_{session}.pt")
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r["method"]==m];last=rr[-1]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,
            avg=float(np.mean([r["acc"] for r in rr])),final=last["acc"],final_base=last["base_acc"],
            final_novel=last["novel_acc"],final_novel_within=last["novel_within"],
            final_novel_to_base=last["novel_to_base_pct"],final_base_to_novel=last["base_to_novel_pct"],
            session_acc=json.dumps([r["acc"] for r in rr])))
    write_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",**preds);np.savez_compressed(out/"indices.npz",**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True)
    return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(71)
    args=SimpleNamespace(evidence_temp=.1,min_sv_ratio=1e-4,seed=1,train_batch=8,device="cpu",k5_radius=.25,
        rotate_atoms=12,geo_rank=4,geo_lr=.02,geo_steps=8,geo_base_budget=.25,geo_inc_budget=.12,
        geo_total_angle=.35,geo_prior=20.,geo_history=1.,scale=20.,
        prior=20.,lr=.03,base_steps=3,inc_steps=3,response_radius=.5)
    D=unit(torch.randn(32,12))
    bad=torch.randn(1024,512);bad[:,-3:]*=1e-5;bad=unit(bad)
    good,sem,ci=complete_reference(bad,256,.01)
    rr=Reference(good,args,sem)
    assert ci["added"]>=3 and ci["new_ratio"]>=.01*(1-1e-5)
    torch.testing.assert_close(good[sem],bad)
    torch.testing.assert_close(good[-256:],bad[-256:])
    probe=unit(torch.randn(16,512))
    exact_check(probe,rr.codes(probe),good)
    print("PASS ill-conditioned 1024x512 reference completion",ci,flush=True)
    ref=Reference(D,args)
    x=unit(torch.randn(20,12));t=unit(torch.randn(4,12));desc=unit(torch.randn(4,6,12))
    g=x.numpy();c=(torch.randn(20,49,12)*.01).numpy()
    _,v,a=visual_codes(g,c,ref,args)
    exact_check(v,a,D)
    # Exercise the same shared M1 training interface used by run(), rather
    # than testing only algebra with random weights.
    labels=torch.arange(4).repeat_interleave(5)
    net=Explicit(t,desc-t[:,None],args.response_radius)
    m1p,_,m1log,_,_=fit_shared_m1(net,v,labels,None,t,args,0)
    p,b=text_codes(t,desc,net.w.detach(),ref,args.response_radius)
    torch.testing.assert_close(p,m1p,atol=2e-6,rtol=2e-6)
    exact_check(p,b,D)
    assert all(row["history"]==0.0 for row in m1log)
    # API contract with a nonempty old classifier bank; synthetic tensors
    # only, not simulated incremental training or a benchmark.
    net2=Explicit(t[2:],desc[2:]-t[2:,None],args.response_radius)
    p2,_,ls2,_,_=fit_shared_m1(net2,v[10:],labels[10:],p[:2],t[2:],args,1)
    assert torch.isfinite(p2).all() and all(row["history"]==0.0 for row in ls2)
    print("PASS shared M1 fit interface, E2 objective and historical bank",flush=True)
    for k in a:
        Q,rank=protected_basis(D,b[k],2,v[:2],p[2:],4,len(D)-args.rotate_atoms)
        R,_=cayley(torch.full((Q.shape[1]*(Q.shape[1]-1)//2,),.07),Q.shape[1],.2)
        D1=apply_rotation(D,len(D)-args.rotate_atoms,Q,R)
        torch.testing.assert_close(b[k][:2]@D,b[k][:2]@D1,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close((a[k]@D)@(b[k][:2]@D).T,(a[k]@D1)@(b[k][:2]@D1).T,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(D1.norm(dim=-1),torch.ones(len(D)),atol=2e-5,rtol=2e-5)
    # Numeric optimization smoke test, not simulated incremental training or a benchmark.
    _,dg=fit_geometry(D,D,a["evidence"],b["evidence"],torch.arange(4).repeat_interleave(5),
        None,0,v[:4],p,args,0,"self_test")
    assert dg["objective_after"]<=dg["objective_before"]+1e-7
    # Exercise the actual nonempty-history geometry objective too.
    history=means(a["evidence"][:10],labels[:10],2)
    _,dg2=fit_geometry(D,D,a["evidence"][10:],b["evidence"],labels[10:],
        history,2,v[10:12],p[2:],args,1,"self_test_history")
    if dg2["objective_before"] is not None:
        assert dg2["objective_after"]<=dg2["objective_before"]+1e-7
    print("PASS: exact coding, K5 and text composition, unit atoms, old raw score invariance, geometry optimization")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--train-batch",type=int,default=64);p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--cache-dir",default="output/k5_cache");p.add_argument("--output",default="output/m12_v1")
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--dictionary-cache",default="output/m1_dictionary_cache")
    p.add_argument("--vocab");p.add_argument("--llm-vocab",default=str(ROOT/"description"/"fscil_llm_visual_atoms_v2.json"))
    p.add_argument("--generic-pool",type=int,default=10000);p.add_argument("--atoms",type=int,default=1024)
    p.add_argument("--rotate-atoms",type=int,default=256);p.add_argument("--dedup",type=float,default=.98)
    p.add_argument("--min-sv-ratio",type=float,default=1e-4);p.add_argument("--evidence-temp",type=float,default=.1)
    p.add_argument("--k5-radius",type=float,default=.25);p.add_argument("--response-radius",type=float,default=.5)
    p.add_argument("--scale",type=float,default=20.);p.add_argument("--prior",type=float,default=20.)
    p.add_argument("--lr",type=float,default=.03);p.add_argument("--base-steps",type=int,default=80);p.add_argument("--inc-steps",type=int,default=60)
    p.add_argument("--geo-rank",type=int,default=12);p.add_argument("--geo-steps",type=int,default=60)
    p.add_argument("--geo-lr",type=float,default=.02);p.add_argument("--geo-base-budget",type=float,default=.25)
    p.add_argument("--geo-inc-budget",type=float,default=.12);p.add_argument("--geo-total-angle",type=float,default=.35)
    p.add_argument("--geo-prior",type=float,default=20.);p.add_argument("--geo-history",type=float,default=1.)
    p.add_argument("--completion-ratio",type=float,default=.01)
    p.add_argument("--preflight",action="store_true",help="Check actual base dictionary and exact codes only; no training or query evaluation")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.dataset=="all" and args.data_root:p.error("Single dataset required for data-root")
    if not (512<args.atoms<=args.generic_pool and 0<args.rotate_atoms<args.atoms and args.geo_rank>=2
            and 0<args.dedup<1 and min(args.evidence_temp,args.min_sv_ratio,args.geo_steps,args.geo_lr,args.geo_base_budget,
            args.geo_inc_budget,args.geo_total_angle,args.batch,args.train_batch,args.lr,args.scale,args.base_steps,args.inc_steps)>0
            and args.prior>=0 and args.geo_prior>=0 and args.geo_history>=0):
        p.error("Invalid settings")
    if not (args.min_sv_ratio<=args.completion_ratio<=.02):p.error("Invalid completion ratio")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(args.seed)
        results=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:results.extend(run(ds,args))
        if not args.preflight:
            write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",results)
        else:print("PASS all requested real-reference preflights",flush=True)
