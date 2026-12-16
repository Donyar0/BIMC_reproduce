"""S0-S4: progressive text-subspace FSCIL evaluation, with base-only tuning.
Run from repo root. Full test sets; at session s only seen-class text and
selected support statistics enter each classifier. No novel validation labels.
The optional sample-normalized K0 reference retains seen support embeddings
and is not a prototype-only method. Optional no-ensemble BiMC is a cached
algebraic reimplementation of its fused-prototype prediction.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,write_csv,DATASETS,PROMPT
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

EPS=1e-12
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),EPS)
def avg(x):
    return float(np.mean(x)) if np.size(x) else float('nan')
def acc(x):
    return 100*avg(x)
def atomic(path,rows):
    if rows:
        tmp=path.with_suffix('.tmp.csv');write_csv(tmp,rows);tmp.replace(path)
def span(t):
    _,s,vt=np.linalg.svd(t,full_matrices=False)
    r=int(np.sum(s>s[0]*1e-6)) if len(s) and s[0]>EPS else 0
    return vt[:r].T.copy(),s[:r]
def projection(z,U):
    return (z@U)@U.T
def components(z,U):
    p=projection(z,U);return p,z-p
def pair_margin(s,y,k):
    i=np.arange(len(y));return s[i,y]-s[i,k]
def strongest(s,y):
    s=s.copy();s[np.arange(len(y)),y]=-np.inf;return s.argmax(1)
def label_check(dm,ds):
    if ds=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert order('train')==order('test'),'miniImageNet label mapping mismatch'

def readouts(q,v,t,base,score,random_basis,extra=None):
    """All inputs row-normalized. Metric transforms applied to query and means.
    S0-S4 use no novel image beyond the class mean. All text bases seen-only.
    """
    U,s=span(t);U0,_=span(t[:base]);Ud,_=span(t-t.mean(0))
    qp,qr=components(q,U);vp,vr=components(v,U)
    tv=score(q,t);vv=score(q,v)
    results={'text':tv,'visual':vv,'plain_fusion':(vv+tv)/2}
    def add(name,z,b):
        z=norm(z);b=norm(b);sv=score(z,b)
        results[name+'_visual']=sv
        results[name+'_fusion']=(sv+tv)/2
    add('S0_text_span',qp,vp)
    # Separate score and normalization effects: raw projected dot product.
    raw=score(qp,vp)
    results['S0_raw_visual']=raw;results['S0_raw_fusion']=(raw+tv)/2
    # Isolate query normalization (changes visual/text relative scale) from
    # class-specific projected prototype normalization (can change ranking).
    for name,z,b in [('C4_query_norm',norm(qp),vp),('C5_proto_norm',qp,norm(vp))]:
        ss=score(z,b);results[name+'_visual']=ss;results[name+'_fusion']=(ss+tv)/2
    add('C0_random_span',q@random_basis[:,:U.shape[1]],v@random_basis[:,:U.shape[1]])
    Uv,_=span(v)
    add('C1_visual_span',q@Uv,v@Uv)
    add('C2_text_complement',qr,vr)
    # S1 removes common text direction by span of centered class text differences.
    add('S1_difference_span',q@Ud,v@Ud)
    # lambda is FEATURE amplitude, so residual dot-product weight is lambda^2.
    for lam in (.1,.25,.5,.75):
        add(f'S2_soft_{lam:g}',qp+lam*qr,vp+lam*vr)
    # S3 regularized text Gram spectrum: attenuate weak directions instead of
    # hard-equalizing every nonzero singular value. No novel labels.
    e=s*s
    for tau in (.01,.1,1.):
        w=np.sqrt(e/(e+tau*max(e.mean(),EPS)))
        add(f'S3_ridge_{tau:g}',(q@U)*w,(v@U)*w)
    # S4: base span plus newly accessible directions. Base subspace is frozen.
    q0=projection(q,U0);v0=projection(v,U0)
    add('S4_frozen_base_span',q0,v0)
    for rho in (.25,.5):
        add(f'S4_expand_{rho:g}',q0+rho*(qp-q0),v0+rho*(vp-v0))
    # C3 preserves the global prototype space but uses only projection to
    # decide the visual part. K0-specific per-sample normalization reference.
    if extra is not None:
        b=extra(U)
        sv=score(norm(q@U),b)
        results['C3_K0_sample_norm_visual']=sv
        results['C3_K0_sample_norm_fusion']=(sv+tv)/2
    return results,(U,U0,Ud,qp,qr,vp,vr)

def choose_base(x,y,t,B,a,score,R):
    # Only base classes. Pseudo old/new split, 5 support for pseudo novel,
    # disjoint base query split. Full seen-class vocabulary in pseudo task
    # consists exclusively of base classes. Tune once before incremental stages.
    records=[];all_score={}
    for fold in range(3):
        rng=np.random.default_rng(a.seed+510+fold)
        order=rng.permutation(B);nold=max(2,2*B//3);old=order[:nold]
        proto=[];query=[];labels=[]
        for c,orig in enumerate(order):
            ids=rng.permutation(np.flatnonzero(y==orig))
            nv=min(20,max(2,len(ids)//5),len(ids)-5)
            if nv<1:raise RuntimeError('insufficient base samples for pseudo task')
            hold=ids[:nv];sup=ids[nv:] if c<nold else ids[nv:nv+5]
            proto.append(x[sup].mean(0));query.append(x[hold]);labels.extend([c]*len(hold))
        q=np.concatenate(query);yy=np.asarray(labels);v=norm(np.stack(proto))
        scores,_=readouts(q,v,t[order],nold,score,R)
        for name,s in scores.items():
            if not name.endswith('_fusion'):continue
            ok=s.argmax(1)==yy;ba=avg(ok[yy<nold]);na=avg(ok[yy>=nold]);h=2*ba*na/max(ba+na,EPS)
            records.append(dict(fold=fold,method=name,acc=acc(ok),base_acc=100*ba,novel_acc=100*na,harmonic=100*h))
            all_score.setdefault(name,[]).append(h)
    # Preselect each family, then a single overall S0-S4 candidate; report
    # fixed-grid results as exploratory, never pick test-best method.
    family={}
    for prefix in ('S0_','S1_','S2_','S3_','S4_'):
        names=[k for k in all_score if k.startswith(prefix)]
        family[prefix[:2]]=max(names,key=lambda k:avg(all_score[k]))
    family['best']=max(family.values(),key=lambda k:avg(all_score[k]))
    return family,records

def bimc_settings(cfg,a):
    # Never silently assume undocumented BiMC hyperparameters.
    if a.skip_bimc:return None,'disabled by flag'
    if a.bimc_cfg:
        paths=[Path(a.bimc_cfg)]
    else:
        paths=sorted(Path('configs/trainers').rglob('*.yaml'))+sorted(Path('configs/trainers').rglob('*.yml'))
    matches=[]
    for p in paths:
        if not p.is_file():continue
        cc=cfg.clone()
        try:cc.merge_from_file(str(p))
        except Exception:continue
        z=cc.TRAINER.BiMC
        if cc.MODEL.BACKBONE.NAME!=a.backbone or z.USING_ENSEMBLE:continue
        if not z.VISION_CALIBRATION or not z.TEXT_CALIBRATION or not 0<=z.LAMBDA_I<=1 or not 0<=z.LAMBDA_T<=1 or z.TAU<=0:continue
        if any(cc.MODULAR[m]!='original' for m in ('M1','M2','M3')):continue
        matches.append((p,cc))
    if not matches:
        if a.bimc_cfg:raise ValueError('invalid no-ensemble BiMC config: '+a.bimc_cfg)
        return None,'no matching original no-ensemble trainer YAML; specify --bimc-cfg'
    signature=lambda cc:(cc.TRAINER.BiMC.LAMBDA_I,cc.TRAINER.BiMC.TAU,cc.TRAINER.BiMC.LAMBDA_T,cc.DATASET.BETA,cc.TRAINER.BiMC.PREC)
    if len({signature(cc) for _,cc in matches})>1:
        return None,'ambiguous original configs: '+', '.join(str(p) for p,_ in matches)+'; specify --bimc-cfg'
    return matches[0][1],str(matches[0][0])

@torch.inference_mode()
def encode_bimc_text(dm,cfg,a):
    # Match original BiMC key handling, prompt templates, normalization and
    # description average. Cached image features are FP32, as in K0.
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(a.device)
    obj=json.loads(Path(cfg.DATASET.GPT_PATH).read_text())
    obj={k.lower().replace('_',' '):v for k,v in obj.items()}
    def encode(strings):
        tokens=clip.tokenize(strings)
        z=torch.cat([F.normalize(model.encode_text(v.to(a.device)).float(),dim=-1).cpu() for v in tokens.split(a.batch)]).numpy()
        return norm(z.mean(0)[None])[0]
    tt=[];dd=[]
    for name in dm.class_names:
        tt.append(encode([p.format(name.replace('_',' ').replace('-',' ')) for p in dm.template]))
        dd.append(encode(obj[name.lower().replace('_',' ')]))
    del model
    return np.stack(tt),np.stack(dd)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);label_check(dm,ds)
    z=features(dm,cfg,a);x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    C,D=t.shape;B=len(dm.class_index_in_task[0]);ends=[int(task[-1])+1 for task in dm.class_index_in_task]
    assert np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(C))
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device)
    def score(q,v):
        return (torch.as_tensor(q,dtype=torch.float32,device=device)@torch.as_tensor(v,dtype=torch.float32,device=device).T).cpu().numpy()
    R=np.linalg.qr(np.random.default_rng(a.seed+511).normal(size=(D,D)))[0].astype(np.float32)
    chosen,cal=choose_base(x,ty,t[:B],B,a,score,R)
    atomic(out/'base_validation.csv',cal)
    print(ds,'base-only choices',chosen,flush=True)
    bcfg,binfo=bimc_settings(cfg,a)
    print(ds,'BiMC config:',binfo,flush=True)
    if bcfg is not None:bt,bd=encode_bimc_text(dm,bcfg,a)
    rows=[];class_rows=[];mechanism=[];transitions=[];selected=[];memory=[]
    for seed in range(a.seed,a.seed+a.repeats):
        # Legacy repo selection uses np.random.choice in class order.
        # Same draws for all methods; alternatively use K0 nested orders.
        if a.support_order=='repo':
            rng=np.random.RandomState(seed);orders=[]
            for c in range(C):
                ids=np.flatnonzero(ty==c);n=cfg.DATASET.NUM_BASE_SHOT if c<B else cfg.DATASET.NUM_INC_SHOT
                orders.append(ids if n==-1 or n>len(ids) else rng.choice(ids,n,replace=False))
        else:
            orders=sample_orders(ty,C,seed)
            orders=[j if c<B and cfg.DATASET.NUM_BASE_SHOT==-1 else j[:cfg.DATASET.NUM_BASE_SHOT if c<B else cfg.DATASET.NUM_INC_SHOT] for c,j in enumerate(orders)]
        if any(len(j)!=5 for j in orders[B:]):raise RuntimeError('expected 5 novel supports')
        old_v=[];old_cal=[];seen=[];previous={};prev_U=None;prev_end=0
        for session,end in enumerate(ends):
            # Each class arrives once. Save unnormalized mean only, so later
            # text subspace expansion can reproject without revisiting images.
            for c in range(prev_end,end):
                idx=orders[c];z0=x[idx]
                old_v.append(z0.mean(0));seen.append(idx)
                if bcfg is not None:
                    zc=norm(z0.mean(0,keepdims=True))[0]
                    if c>=B:
                        vb=norm(np.stack(old_v[:B]))
                        w=(zc@vb.T)*bcfg.TRAINER.BiMC.TAU;w=np.exp(w-w.max());w/=w.sum()
                        zc=norm(((1-bcfg.TRAINER.BiMC.LAMBDA_I)*zc+bcfg.TRAINER.BiMC.LAMBDA_I*norm((w@vb)[None])[0])[None])[0]
                    old_cal.append(zc)
            v=norm(np.stack(old_v));ts=t[:end]
            ids=np.flatnonzero(y<end);yy=y[ids];qq=q[ids]
            def sample_ref(U):
                # Explicit replay-memory reference, not used by S0-S4.
                return norm(np.stack([norm(x[j]@U).mean(0) for j in seen]))
            scores,parts=readouts(qq,v,ts,B,score,R,extra=sample_ref if a.k0_reference else None)
            U,U0,Ud,qp,qr,vp,vr=parts
            if bcfg is not None:
                beta=bcfg.DATASET.BETA;lam=bcfg.TRAINER.BiMC.LAMBDA_T
                vc=np.stack(old_cal);tc=(1-lam)*bt[:end]+lam*bd[:end]
                fused=norm(beta*tc+(1-beta)*vc)
                scores['BiMC_noensemble_cached']=score(qq,fused)
                # Keep text calibration intact; replace only the visual scoring
                # branch, compare against matched unfused-calibrated control.
                scores['BiMC_split_control']=beta*score(qq,tc)+(1-beta)*score(qq,vc)
                scores['BiMC_split_S0']=beta*score(qq,tc)+(1-beta)*score(norm(qq@U),norm(vc@U))
            for group,name in chosen.items():
                scores['base_selected_'+group]=scores[name]
            baseline=scores['plain_fusion'];base_pred=baseline.argmax(1);base_ok=base_pred==yy
            rival=strongest(baseline,yy)
            rawin=score(qp,vp);rawout=score(qr,vr)
            if not np.allclose(rawin+rawout,scores['visual'],atol=2e-5,rtol=1e-4):raise RuntimeError('projection decomposition mismatch')
            mi=pair_margin(rawin,yy,rival);mo=pair_margin(rawout,yy,rival);mt=pair_margin(scores['text'],yy,rival)
            # Mechanism: raw removal effects vs renormalization, plus support
            # dispersion measured at entry only, using no held-out novel labels.
            old=yy<prev_end
            vv=scores['visual'].argmax(1)==yy;pp=scores['S0_text_span_visual'].argmax(1)==yy
            raw_ok=rawin.argmax(1)==yy
            rv=pair_margin(scores['S0_text_span_visual'],yy,rival)
            # A second rival fixed by the raw visual classifier; raw removal
            # analysis should not rely solely on a fusion-selected rival.
            vrival=strongest(scores['visual'],yy)
            vin=pair_margin(rawin,yy,vrival);vout=pair_margin(rawout,yy,vrival)
            for c in range(end):
                m=yy==c
                pold=projection(v[c:c+1],prev_U) if prev_U is not None else np.zeros_like(v[c:c+1])
                new_component=projection(v[c:c+1],U)-pold
                mechanism.append(dict(seed=seed,session=session,class_id=c,cohort='base' if c<B else 'novel',n=int(m.sum()),
                    visual_acc=acc(vv[m]),projected_visual_acc=acc(pp[m]),raw_visual_acc=acc(raw_ok[m]),
                    raw_removal_rescue=acc(raw_ok[m&~vv]),raw_removal_harm=acc(~raw_ok[m&vv]),
                    norm_extra_rescue=acc(pp[m&~raw_ok]),norm_extra_harm=acc(~pp[m&raw_ok]),
                    visual_rival_in_margin=avg(vin[m]),visual_rival_out_margin=avg(vout[m]),
                    visual_rival_out_negative_on_errors=avg(vout[m&~vv]<0),
                    mean_in_margin=avg(mi[m]),mean_out_margin=avg(mo[m]),mean_text_margin=avg(mt[m]),
                    projected_margin=avg(rv[m]),out_negative_on_visual_errors=avg(mo[m&~vv]<0),
                    out_positive_on_projected_errors=avg(mo[m&~pp]>0),
                    query_in_energy=avg(np.sum(qp[m]**2,axis=1)),prototype_in_energy=float(np.sum(vp[c]**2)),
                    new_direction_energy=float(np.sum(new_component**2))))
            for name,s in scores.items():
                pred=s.argmax(1);ok=pred==yy
                ba=acc(ok[yy<B]);na=acc(ok[yy>=B]);h=2*ba*na/max(ba+na,EPS) if session else np.nan
                row=dict(seed=seed,session=session,classes=end,method=name,acc=acc(ok),base_acc=ba,novel_acc=na,harmonic=h,
                    novel_to_base=acc(pred[yy>=B]<B),base_to_novel=acc(pred[yy<B]>=B),
                    rescue=acc(ok[~base_ok]),harm=acc(~ok[base_ok]))
                if session and name in previous:
                    po=previous[name][ids[old]]==yy[old]
                    row.update(old_correct_to_wrong=acc(~ok[old][po]),old_wrong_to_correct=acc(ok[old][~po]))
                rows.append(row)
                for c in range(end):
                    m=yy==c
                    class_rows.append(dict(seed=seed,session=session,method=name,class_id=c,cohort='base' if c<B else 'novel',
                        n=int(m.sum()),acc=acc(ok[m]),gain=acc(ok[m])-acc(base_ok[m]),
                        rescue=acc(ok[m&~base_ok]),harm=acc(~ok[m&base_ok])))
                p=np.full(len(y),-1,np.int16);p[ids]=pred;previous[name]=p
            # Isolate classifier-space expansion while keeping current candidates
            # and query set fixed. No labels choose direction weights.
            if prev_U is not None:
                static=score(norm(qq@prev_U),norm(v@prev_U));dynamic=scores['S0_text_span_visual']
                s0=(static+scores['text'])/2;s1=scores['S0_text_span_fusion']
                p0=s0.argmax(1);p1=s1.argmax(1)
                for c in range(end):
                    m=yy==c
                    transitions.append(dict(seed=seed,session=session,class_id=c,cohort='old' if c<prev_end else 'new',
                        previous_span_acc=acc(p0[m]==c),expanded_span_acc=acc(p1[m]==c),
                        expansion_rescue=acc((p1==c)[m&(p0!=c)]),expansion_harm=acc((p1!=c)[m&(p0==c)])))
            memory.append(dict(seed=seed,session=session,classes=end,span_rank=U.shape[1],difference_rank=Ud.shape[1],
                prototype_bytes=int(v.nbytes),text_bytes=int(ts.nbytes),
                support_replay_reference_bytes=int(sum(len(j) for j in seen)*D*4) if a.k0_reference else 0))
            selected.append(dict(seed=seed,session=session,**chosen))
            print(ds,'seed',seed,'session',session,'baseline',round(acc(base_ok),2),'S0',round(acc(scores['S0_text_span_fusion'].argmax(1)==yy),2),
                'selected',round(acc(scores['base_selected_best'].argmax(1)==yy),2),flush=True)
            atomic(out/'sessions.csv',rows);atomic(out/'class_audit.csv',class_rows);atomic(out/'mechanism.csv',mechanism)
            atomic(out/'expansion.csv',transitions);atomic(out/'memory.csv',memory);atomic(out/'selected.csv',selected)
            prev_U=U;prev_end=end
        np.savez_compressed(out/f'support_ids_seed{seed}.npz',**{f'c{c}':j for c,j in enumerate(orders)})
    summary=[]
    for seed in range(a.seed,a.seed+a.repeats):
        for name in sorted(set(r['method'] for r in rows)):
            rr=[r for r in rows if r['seed']==seed and r['method']==name]
            if not rr:continue
            f=rr[-1]
            summary.append(dict(seed=seed,method=name,final=f['acc'],avg=avg([r['acc'] for r in rr]),
                final_base=f['base_acc'],final_novel=f['novel_acc'],final_harmonic=f['harmonic'],
                novel_to_base=f['novel_to_base'],base_to_novel=f['base_to_novel']))
    atomic(out/'summary.csv',summary)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),base_choices=chosen,bimc_config=binfo,
        config=cfg.dump(),class_names=list(dm.class_names),session_ends=ends,
        bimc_resolved_config=bcfg.dump() if bcfg is not None else None,
        notes=['Full test sets; only current/previous classes and selected supports used.',
        'Global feature cache precomputes all features offline, no future classes used in readout.',
        'S0-S4 only store full means and text prototypes; C3 is an explicit support-replay reference.',
        'Hyperparameter choices made exclusively on base pseudo-incremental train/holdout splits.',
        'Fixed grid is exploratory; base_selected_best is validation-selected.',
        'BiMC_noensemble_cached reproduces fused cosine algebra from source, not full runner; verify against original log.',
        'BiMC_split_S0 changes score normalization; compare with BiMC_split_control.',
        'No parameter forgetting; expansion measures competition changes.']),indent=2))
    print(ds,'S0-S4 complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--support-order',choices=('repo','nested'),default='repo')
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/semantic_subspace_fscil')
    p.add_argument('--bimc-cfg',default=None);p.add_argument('--skip-bimc',action='store_true')
    p.add_argument('--k0-reference',action='store_true')
    a=p.parse_args()
    if min(a.batch,a.repeats)<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
