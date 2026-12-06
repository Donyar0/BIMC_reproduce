"""M1 V4: concept-level evidence via directional class agreement.
D0 original; D1 direct image-text; D2 exact V3 C3;
D3 local concept tangent; D4 direct text tangent;
D5 learned visual tangent; D6 learned visual+text tangent.
Original SpLiCE and fixed base LOO M2. All base banks unchanged.
No pseudo tasks, replay, ensemble, test fitting or M3.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb
from eval_splice_fscil_m2_base import fit_base, base_means
from eval_splice_fscil_fixed_dict import load_descriptions, descriptions_for, desc_features

VARIANTS=('D0','D1','D2','D3','D4','D5','D6')
CONCEPT_NAMES=('visual_tangent','radial_projection','log_relative_mass','text_tangent')
CONCEPT_GATE=.25
VIS_NAMES=('reconstruction_cos','log_nnz','log_l1','concentration')
TEXT_NAMES=('raw_centered_text_cos','reconstructed_text_cos')
RIDGE=.1
UNIFORM_MIX=.5
SCORE_CAP=3.

@torch.inference_mode()
def signals(a,x,D,t):
    # a: reconstruction-normalized coefficients, x: unit centered image,
    # t: unit centered class text; all features are available at novel arrival.
    p=F.normalize(a@D,dim=1)
    l1=a.sum(1)
    nnz=(a>0).sum(1).float()
    concentration=a.square().sum(1)/l1.square().clamp_min(1e-12)
    v=torch.stack([(p*x).sum(1),torch.log1p(nnz),torch.log1p(l1),concentration],1)
    tx=torch.stack([(x*t).sum(1),(p*t).sum(1)],1)
    return torch.cat([v,tx],1),p

def loo_consistency(p):
    if len(p)<2:raise ValueError('Need at least two images per class')
    other=p.sum(0,keepdim=True)-p
    return (p*F.normalize(other,dim=1)).sum(1)

@torch.inference_mode()
def fit_reliability(A,groups,x,D,t,dev):
    # Each real class contributes equally; no synthetic tasks or shot subsampling.
    # Center predictors and target within class to learn relative sample quality.
    X=[];Y=[];weights=[]
    for c,ix in enumerate(groups):
        a=dense(A,ix,dev)
        f,p=signals(a,x[ix],D,t[c])
        # A zero representation cannot define a cosine. Exclude only from
        # reliability fitting (ordinary baseline still includes its zero vector).
        valid=(p.norm(dim=1)>1e-12)
        p=p[valid];f=f[valid]
        if len(p)<2:continue
        y=loo_consistency(p)
        valid=(p.sum(0,keepdim=True)-p).norm(dim=1)>1e-12
        f=f[valid];y=y[valid]
        if len(y)<2:continue
        X.append(f-f.mean(0));Y.append(y-y.mean())
        weights.append(torch.full((len(y),),1./len(y),device=dev))
    if not X:raise ValueError('No valid base LOO targets')
    X=torch.cat(X).double();Y=torch.cat(Y).double()
    wt=torch.cat(weights).double();wt=wt/wt.sum()
    scale=(wt[:,None]*X.square()).sum(0).sqrt().clamp_min(1e-6)
    ys=(wt*Y.square()).sum().sqrt().clamp_min(1e-6)
    xx=X/scale;yy=Y/ys
    models={};logs=[]
    for name,k in [('visual',len(VIS_NAMES)),('visual_text',len(VIS_NAMES)+len(TEXT_NAMES))]:
        z=xx[:,:k]
        gram=z.T@(wt[:,None]*z)
        beta=torch.linalg.solve(gram+RIDGE*torch.eye(k,device=dev,dtype=z.dtype),z.T@(wt*yy))
        pred=z@beta
        mse=(wt*(pred-yy).square()).sum()
        models[name]=beta.float()
        logs.append(dict(model=name,n_samples=len(Y),n_classes=len(weights),
            train_relative_r2=float(1-mse/(wt*yy.square()).sum().clamp_min(1e-12)),
            target_within_std=float(ys),ridge=RIDGE))
    return models,scale.float(),ys.float(),logs

def relative_weights(score):
    z=(score-score.mean()).clamp(-SCORE_CAP,SCORE_CAP)
    return UNIFORM_MIX/len(z)+(1-UNIFORM_MIX)*torch.softmax(z,dim=0)

@torch.inference_mode()
def estimate(a,x,D,t,models,scale,ys):
    f,p=signals(a,x,D,t)
    z=(f-f.mean(0))/scale
    local=loo_consistency(p)/ys
    vis=z[:,:len(VIS_NAMES)]@models['visual']
    vt=z@models['visual_text']
    scores={'C0':torch.zeros_like(local),'C1':local,'C2':vis,'C3':vt,'C4':.5*(local+vt)}
    ww={k:relative_weights(v) for k,v in scores.items()}
    # Protect all supports with at least half the uniform mass.
    if any(not torch.isfinite(v).all() for v in ww.values()):raise ValueError('Nonfinite weights')
    return ww,f,scores

def tangent(p,q,D):
    # derivative of cos(p+epsilon*d_k,q) at epsilon=0, ||p||=||q||=1.
    return (q-(p*q).sum(1,keepdim=True)*p)@D.T

def center_mass(f,mass):
    return f-(f*mass).sum(1,keepdim=True)

def concept_features(a,x,D,t,p):
    mass=a/a.sum(1,keepdim=True).clamp_min(1e-12)
    tt=t.expand_as(p)
    fields=[tangent(p,x,D),p@D.T,torch.log1p(mass*len(D)),tangent(p,tt,D)]
    return torch.stack([center_mass(f,mass) for f in fields],dim=-1),mass

@torch.inference_mode()
def class_moments(A,ix,x,D,t,dev):
    # Each image contributes total mass one; each real class equal weight.
    # Chunk over real samples. No synthetic support subsets or fake tasks.
    p=torch.as_tensor(np.asarray(A[ix]@D.cpu().numpy()),device=dev,dtype=torch.float32)
    p=F.normalize(p,dim=1)
    other=p.sum(0,keepdim=True)-p
    valid=(p.norm(dim=1)>1e-12)&(other.norm(dim=1)>1e-12)
    q=F.normalize(other,dim=1)
    k=len(CONCEPT_NAMES)+1
    gram=torch.zeros(k,k,dtype=torch.float64,device=dev)
    n=int(valid.sum())
    if n<2:return None,0,0
    occurrences=0
    for sl in np.array_split(np.arange(len(ix)),max(1,(len(ix)+127)//128)):
        keep=valid[sl].cpu().numpy()
        sl=sl[keep]
        if not len(sl):continue
        a=dense(A,ix[sl],dev)
        f,mass=concept_features(a,x[ix[sl]],D,t,p[sl])
        target=center_mass(tangent(p[sl],q[sl],D),mass)
        pos=a>0
        z=torch.cat([f,target.unsqueeze(-1)],-1)[pos].double()
        weights=mass[pos].double()
        gram+=z.T@(weights[:,None]*z)
        occurrences+=int(pos.sum())
    return gram/n,n,occurrences

def solve_concept(gram,k):
    scale=gram.diag().clamp_min(1e-12).sqrt()
    std=scale[:k];ys=scale[-1]
    cov=gram[:k,:k]/(std[:,None]*std[None,:])
    cross=gram[:k,-1]/(std*ys)
    beta=torch.linalg.solve(cov+RIDGE*torch.eye(k,device=gram.device,dtype=gram.dtype),cross)
    raw=beta*ys/std
    return beta,raw,scale

def error_moments(gram,raw):
    k=len(raw)
    return (gram[-1,-1]-2*(raw@gram[:k,-1])+raw@gram[:k,:k]@raw).clamp_min(0)

@torch.inference_mode()
def fit_concept(A,groups,x,D,t,dev):
    moments=[];nimg=0;nnz=0
    for c,ix in enumerate(groups):
        g,n,z=class_moments(A,ix,x,D,t[c],dev)
        if g is not None:moments.append(g);nimg+=n;nnz+=z
    if len(moments)<2:raise ValueError('Too few base classes for concept reliability')
    all_g=torch.stack(moments);total=all_g.sum(0);mean=all_g.mean(0)
    models={};logs=[]
    for name,k in [('visual',3),('visual_text',4)]:
        beta,raw,scale=solve_concept(mean,k)
        train=error_moments(mean,raw)
        # Leave-one-real-base-class-out regression validation, not an incremental
        # episode: no supports subsampled, no classifiers or tasks constructed.
        err=0.
        for held in all_g:
            _,rr,_=solve_concept((total-held)/(len(moments)-1),k)
            err+=float(error_moments(held,rr))
        denom=float(total[-1,-1])
        logs.append(dict(model=name,n_classes=len(moments),n_images=nimg,
            positive_occurrences=nnz,train_r2=float(1-train/mean[-1,-1].clamp_min(1e-12)),
            heldout_base_class_r2=1-err/max(denom,1e-12),target_rms=float(scale[-1]),ridge=RIDGE))
        models[name]=beta.float()
    return models,scale[:-1].float(),scale[-1].float(),logs

def concept_gate(a,score):
    # Center bounded modulation under the original coefficient mass.
    # Hence exact L1 preservation (up to rounding), support unchanged,
    # and the final multiplicative gate itself is in [0.5,1.5].
    mass=a/a.sum(1,keepdim=True).clamp_min(1e-12)
    h=torch.tanh(score)
    gate=1+CONCEPT_GATE*center_mass(h,mass)
    b=a*gate
    if not torch.isfinite(b).all():raise ValueError('Nonfinite concept gate')
    return b,gate

@torch.inference_mode()
def variants(a,x,D,t,models,scale,ys,cm,cs,cy):
    f,p=signals(a,x,D,t)
    z=(f-f.mean(0))/scale
    # No fitted score for direct text arm; standardize by existing base
    # within-class feature RMS so the V3 softmax scale is comparable.
    scores={'D1':z[:,5],'D2':z@models['visual_text']}
    out={tag:relative_weights(v)@a for tag,v in scores.items()}
    q=F.normalize(p.sum(0,keepdim=True)-p,dim=1)
    cf,mass=concept_features(a,x,D,t,p)
    cscores={'D3':center_mass(tangent(p,q,D),mass)/cy,
             'D4':cf[:,:,3]/cs[3],
             'D5':(cf[:,:,:3]/cs[:3])@cm['visual'],
             'D6':(cf/cs)@cm['visual_text']}
    gates={}
    for tag,score in cscores.items():
        b,gate=concept_gate(a,score)
        out[tag]=b.mean(0);gates[tag]=gate
    return out,scores,gates

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL protocol')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    z=features(dm,cfg,args);ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature label mismatch')
    picked=support_indices(dm,args.seed)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));del z
    fp=fingerprint(dm,cfg)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    cache=Path(args.formal_cache)/dataset
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
              complete=False,task_classes=[t.tolist() for t in tasks],
              support_counts=[len(ix) for ix in picked],class_names=list(dm.class_names),
              ridge=RIDGE,uniform_mix=UNIFORM_MIX,score_cap=SCORE_CAP,
              concept_gate=CONCEPT_GATE,
              note='D0 original sample coefficient mean; D1 direct reconstructed-text similarity standardized by base feature RMS, no fitted regression; D2 exact V3 C3. D3 local LOO tangent, D4 direct text tangent standardized by base RMS, D5 visual-only ridge, D6 visual+text ridge. Target is directional derivative of cosine to other real same-class samples at unit reconstructed feature. Regress on observed positive concept occurrences, coefficient-mass weighted and centered per image; equally weighted real base classes. Base class holdout is regression validation only, no artificial tasks or shot subsets. Gate positive and L1 preserving per image, no unseen concepts injected. All base prototypes unchanged; only novel supports adjusted. M2 fitted once on original base means and shared. No official test fitting, replay, pseudo incremental training or M3.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    table=load_descriptions(cfg.DATASET.GPT_PATH)
    names=list(dm.class_names)
    from models.bimc import load_clip_to_cpu
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    textroot=Path(args.text_cache)/dataset
    def text_prior(ids):
        desc=desc_features(model,descriptions_for([names[c] for c in ids],table),args,textroot)
        T=torch.as_tensor(unit(desc-mt),device=dev,dtype=torch.float32)
        return T

    # All shared fitting completes before scoring official test images.
    A,zero,db=get_coeff(unit(raw[:cuts[base]]-mi),D,args,cache,'base',fp)
    r0=text_prior(tasks[0])
    base_x=torch.as_tensor(unit(raw[:cuts[base]]-mi),device=dev,dtype=torch.float32)
    models,scale,ys,rel_logs=fit_reliability(A,groups[:base],base_x,Dt,r0,dev)
    cm,cs,cy,concept_logs=fit_concept(A,groups[:base],base_x,Dt,r0,dev)
    del base_x
    w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
    write_csv(out/'training.csv',logs)
    write_csv(out/'reliability_training.csv',rel_logs)
    write_csv(out/'concept_training.csv',concept_logs)
    np.savez_compressed(out/'base_parameters.npz',w=w.cpu().numpy(),
        visual_beta=models['visual'].cpu().numpy(),visual_text_beta=models['visual_text'].cpu().numpy(),
        scale=scale.cpu().numpy(),target_scale=ys.cpu().numpy(),
        feature_names=np.asarray(VIS_NAMES+TEXT_NAMES),words=np.asarray(words),
        concept_visual_beta=cm['visual'].cpu().numpy(),concept_visual_text_beta=cm['visual_text'].cpu().numpy(),
        concept_scale=cs.cpu().numpy(),concept_target_scale=cy.cpu().numpy(),
        concept_feature_names=np.asarray(CONCEPT_NAMES))
    print(dataset,'reliability fit',rel_logs,concept_logs,flush=True)
    weights={'E2':torch.ones_like(w),'M2':w}
    methods=[a+'_'+m for a in VARIANTS for m in weights]
    # Test only used for inference and reporting.
    Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
         for m,ww in weights.items()}
    del Q
    banks={};coef_banks={};rows=[];cohorts=[];preds={};proto_rows=[]
    acc={m:[] for m in methods};diags={'base':db,'test':dq};sample_rows=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        centered=unit(raw[i0:i1]-mi)
        local=[groups[c]-i0 for c in ids]
        if t==0:At=A;r=r0
        else:
            At,zz,dd=get_coeff(centered,D,args,cache,f'session{t}',fp)
            diags[f'session{t}']=dd
            r=text_prior(ids)
        b=base_means(At,local,dev)
        u=torch.as_tensor(unit(np.stack([centered[ix].mean(0) for ix in local])),
                          device=dev,dtype=torch.float32)
        bs={'D0':b}
        if t==0:
            bs={tag:b for tag in VARIANTS}
        else:
            by={tag:[] for tag in VARIANTS[1:]}
            for j,ix0 in enumerate(local):
                a=dense(At,ix0,dev)
                x=torch.as_tensor(centered[ix0],device=dev,dtype=torch.float32)
                vals,ss,gates=variants(a,x,Dt,r[j],models,scale,ys,cm,cs,cy)
                for tag,v in vals.items():by[tag].append(v)
                for tag,gate in gates.items():
                    for i in range(len(ix0)):
                        pos=a[i]>0
                        rr=gate[i,pos]
                        sample_rows.append(dict(method=tag,session=t,class_id=int(ids[j]),
                            train_index=int(picked[ids[j]][i]),n_positive=int(pos.sum()),
                            mean_gate=float(rr.mean()) if len(rr) else None,
                            min_gate=float(rr.min()) if len(rr) else None,
                            max_gate=float(rr.max()) if len(rr) else None,
                            mean_abs_change=float((rr-1).abs().mean()) if len(rr) else None,
                            mass_weighted_abs_change=float((a[i]*(gate[i]-1).abs()).sum()/a[i].sum().clamp_min(1e-12))))
            bs.update({tag:torch.stack(vals) for tag,vals in by.items()})
        for tag,bb in bs.items():
            if not torch.equal(bb>0,b>0):raise ValueError('Concept support changed')
            coef_banks[tag]=torch.cat([coef_banks[tag],bb.cpu()]) if t else bb.cpu()
            recon=emb(bb,Dt,weights['E2'],strict=True)
            original=emb(b,Dt,weights['E2'],strict=True)
            nnz=(bb>0).sum(1).cpu().numpy()
            cos=(recon*u).sum(1).cpu().numpy()
            change=(recon*original).sum(1).cpu().numpy()
            for j,c in enumerate(ids):
                proto_rows.append(dict(method=tag,session=t,class_id=int(c),n_support=len(local[j]),
                    nnz=int(nnz[j]),visual_mean_cos=float(cos[j]),cos_to_D0=float(change[j])))
        if sample_rows:write_csv(out/'concept_gate_diagnostics.csv',sample_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];prev=int(ends[t-1]) if t else 0
        scores={}
        for tag,bb in bs.items():
            for m,ww in weights.items():
                name=tag+'_'+m
                p=emb(bb,Dt,ww,strict=True)
                banks[name]=torch.cat([banks[name],p]) if t else p
                scores[name]=(qfeat[m][ix]@banks[name].T).cpu().numpy()
        for name,s in scores.items():
            pr=s.argmax(1);ok=pr==yy;ar=np.arange(len(yy))
            baseline=scores['D0_'+name.split('_')[-1]].argmax(1)==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()))
            preds[f'{name}_s{t}']=pr.astype(np.int16)
            for group,mask in [('all',np.ones(len(yy),bool)),('base',yy<base),('novel',yy>=base),('current',yy>=prev),('previous',yy<prev)]:
                if mask.any():rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                    rescue_pct=float(100*(ok&~baseline)[mask].mean()),harm_pct=float(100*(~ok&baseline)[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'prototype_diagnostics.csv',proto_rows)
        if t==0:del A
        del At
    summary=[dict(dataset=dataset,seed=args.seed,method=m,final=acc[m][-1],avg=float(np.mean(acc[m])),
                  session_acc=json.dumps(acc[m])) for m in methods]
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    np.savez_compressed(out/'concept_banks.npz',**{k:v.numpy() for k,v in coef_banks.items()})
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                reliability_training=rel_logs,concept_training=concept_logs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    dev=torch.device('cpu');torch.manual_seed(11)
    rng=np.random.default_rng(11)
    D=torch.from_numpy(unit(rng.normal(size=(16,8)).astype(np.float32)))
    a=torch.rand(12,16);a[a<.5]=0
    a=a/(a@D).norm(dim=1,keepdim=True)
    p=F.normalize(a@D,dim=1)
    x=F.normalize(p+.1*torch.randn(12,8),dim=1)
    t=F.normalize(torch.randn(2,8),dim=1)
    A=sp.csr_matrix(a.numpy());groups=[np.arange(6),np.arange(6,12)]
    q=F.normalize(p[:6].sum(0,keepdim=True)-p[:6],dim=1)
    h=tangent(p[:6],q,D)
    eps=.001
    fd=((F.normalize(p[:6]+eps*D[2],dim=1)*q).sum(1)-
        (F.normalize(p[:6]-eps*D[2],dim=1)*q).sum(1))/(2*eps)
    torch.testing.assert_close(h[:,2],fd,atol=2e-4,rtol=1e-3)
    models,scale,ys,_=fit_reliability(A,groups,x,D,t,dev)
    cm,cs,cy,logs=fit_concept(A,groups,x,D,t,dev)
    vals,ss,gates=variants(a[:5],x[:5],D,t[0],models,scale,ys,cm,cs,cy)
    assert set(vals)==set(VARIANTS[1:])
    for tag,b in vals.items():
        assert torch.equal(b>0,a[:5].sum(0)>0)
    for tag,gate in gates.items():
        assert (gate>=.5-1e-6).all() and (gate<=1.5+1e-6).all()
        torch.testing.assert_close((a[:5]*gate).sum(1),a[:5].sum(1),atol=1e-5,rtol=1e-5)
    expected=relative_weights(ss['D2'])@a[:5]
    torch.testing.assert_close(vals['D2'],expected)
    print('M1 V4 tangent finite difference / ridge / base class validation / gate mass and support / C3 control: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--formal-cache',default='output/splice_fscil_cache')
    p.add_argument('--text-cache',default='output/splice_task_text_cache')
    p.add_argument('--output',default='output/splice_fscil_m1_concept')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
