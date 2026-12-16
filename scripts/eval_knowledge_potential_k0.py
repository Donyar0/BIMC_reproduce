"""K0: screen frozen CLIP knowledge with matched readouts, held-out base calibration.
Final seen-class set only; not a sequential adaptation method. Internal readouts
use capped supports (5 vs 20 novel; 20 base), not full-shot. No feature cache
except existing global CLIP cache. All score variants fixed before test.
"""
import argparse,csv,json,re,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,make_bank,write_csv,DATASETS
from scripts.eval_mentor_extended import groups_and_splits,load_image,summarize
from scripts.eval_local_conflict_mechanisms import crop_inputs,pool_tokens
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def mean(x):
    return float(np.mean(x)) if np.size(x) else float('nan')

@torch.inference_mode()
def readouts(model,inp,crop=False):
    v=model.visual;z=v.conv1(inp);n,d,h,w=z.shape
    z=z.flatten(2).transpose(1,2)
    z=torch.cat([v.class_embedding.view(1,1,-1).expand(n,1,-1),z],1)
    z=v.ln_pre(z+v.positional_embedding).transpose(0,1)
    out={};blocks=list(v.transformer.resblocks)
    for i,block in enumerate(blocks):
        last=i==len(blocks)-1;late=i>=len(blocks)-3
        if late:
            u=block.ln_1(z).transpose(0,1)
            att=block.attn;heads=att.num_heads;dh=d//heads
            q,k,val=F.linear(u,att.in_proj_weight,att.in_proj_bias).chunk(3,-1)
            def split(x):return x.reshape(n,-1,heads,dh).transpose(1,2)
            q,k,val=map(split,(q,k,val))
            weights=(q[:,:,:1]@k.transpose(-1,-2)/dh**.5).softmax(-1)
            ctx=(weights@val).squeeze(2)
            for j in range(heads):
                out[f'K2_L{i+1:02d}_H{j+1:02d}']=F.normalize(ctx[:,j],dim=-1)
            if last:
                # Value-only and value-value attention variants, not SCLIP reproduction.
                p=val[:,:,1:]
                vv=(F.normalize(p,dim=-1)@F.normalize(p,dim=-1).transpose(-1,-2)*10).softmax(-1)@p
                def grid(p):
                    p=p.transpose(1,2).reshape(n,h*w,d)
                    p=F.linear(p,att.out_proj.weight,None).reshape(n,h,w,d)
                    return pool_tokens(F.normalize(p,dim=-1))
                out['K3_value_regions']=grid(p);out['K3_vv_regions']=grid(vv)
        z=z+block.attention(block.ln_1(z))
        # Avoid retaining full MLP activation.
        delta=block.mlp(block.ln_2(z))
        if late:out[f'K1_L{i+1:02d}_MLP']=F.normalize(delta[0],dim=-1)
        z=z+delta
        out[f'K1_L{i+1:02d}_CLS']=F.normalize(z[0],dim=-1)
    raw=v.ln_post(z.transpose(0,1))
    if v.proj is not None:raw=raw@v.proj
    raw=F.normalize(raw.float(),dim=-1)
    out['global']=raw[:,0]
    out['K3_native_regions']=pool_tokens(raw[:,1:].reshape(n,h,w,-1))
    if crop:
        patch=int(v.conv1.kernel_size[0])
        out['K3_crop']=torch.stack([F.normalize(model.encode_image(p).float(),dim=-1) for p in crop_inputs(inp,patch)],1)
    return {k:x.float().cpu().numpy() for k,x in out.items()}

def extract(model,dm,data,ids,a,crop=False):
    chunks={}
    for start in range(0,len(ids),a.batch):
        inp=torch.stack([dm.test_transform(load_image(data[int(j)])) for j in ids[start:start+a.batch]]).to(a.device)
        for key,val in readouts(model,inp,crop).items():chunks.setdefault(key,[]).append(val)
        if start==0 or start//a.batch%50==0:print('encoded',min(start+a.batch,len(ids)),'/',len(ids),flush=True)
    return {k:np.concatenate(v) for k,v in chunks.items()}

def descriptions(dm,cfg,model,a):
    path=Path(cfg.DATASET.GPT_PATH)
    if not path.is_file():return None,None,0
    def key(s):return re.sub('[^a-z0-9]','',s.lower())
    obj=json.loads(path.read_text())
    lookup={key(k):v for k,v in obj.items()}
    strings=[];idx=[]
    for name in dm.class_names:
        d=lookup.get(key(name),[])
        if isinstance(d,str):d=[d]
        d=list(dict.fromkeys(v for v in d if isinstance(v,str) and v.strip()))[:a.desc_per_class] if isinstance(d,list) else []
        idx.append(np.arange(len(strings),len(strings)+len(d)));strings.extend(d)
    if not strings:return None,None,0
    with torch.inference_mode():
        tokens=clip.tokenize(strings,truncate=True)
        anchor=torch.cat([F.normalize(model.encode_text(z.to(a.device)).float(),dim=-1).cpu() for z in tokens.split(a.batch)]).numpy()
    return anchor,idx,sum(len(j)>0 for j in idx)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);z=features(dm,cfg,a)
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        def label_order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert label_order('train')==label_order('test')
    C,D=t.shape;B=len(dm.class_index_in_task[0]);rng=np.random.default_rng(a.seed+804)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device)
    def score(q,b):
        return (torch.as_tensor(q,dtype=torch.float32,device=device)@torch.as_tensor(b,dtype=torch.float32,device=device).T).cpu().numpy()
    rank,groups,rankmask=groups_and_splits(dm,x,ty,q,y,t,B,a,score)
    qi=np.concatenate([rng.choice(np.flatnonzero((y==c)&~rankmask),min(a.image_per_class,np.sum((y==c)&~rankmask)),replace=False) for c in range(C)])
    yy=y[qi];q0=q[qi];seeds=list(range(a.seed+3,a.seed+3+a.repeats))
    raw_orders={s:sample_orders(ty,C,s) for s in seeds}
    # Reserve BASE calibration before sampling supports, particularly for CUB.
    # Base support cap is at most 20; leave at least two independent queries/class.
    cal_parts=[]
    for c in range(B):
        ids=rng.permutation(np.flatnonzero(ty==c))
        n=min(20,max(2,len(ids)//5),len(ids)-1)
        if n<2:raise RuntimeError('insufficient base calibration')
        cal_parts.append(ids[:n])
    cal=np.concatenate(cal_parts)
    orders={s:[j[~np.isin(j,cal_parts[c])] if c<B else j for c,j in enumerate(raw_orders[s])] for s in seeds}
    union=np.unique(np.concatenate([j[:20] for s in seeds for j in orders[s]]))
    si=np.unique(np.r_[union,cal]);pos={int(j):i for i,j in enumerate(si)}
    ci=np.array([pos[int(j)] for j in cal]);cy=ty[cal]
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
    print(ds,'extract query',len(qi),'support/calibration',len(si),flush=True)
    Q=extract(model,dm,dm.test_data,qi,a,crop=True)
    X=extract(model,dm,dm.train_data,si,a,crop=False)
    for zz,ref in [(Q['global'],q0),(X['global'],x[si])]:
        if np.min((zz*ref).sum(1))<.999:raise RuntimeError('CLS cache mismatch')
    anchors,di,coverage=descriptions(dm,cfg,model,a)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    print(ds,'description coverage',coverage,'/',C,flush=True)
    rows=[];overall=[];manifest=[];orows=[];pair_rows=[]
    def add(exp,var,c,seed=0,**kw):
        rows.append(dict(experiment=exp,variant=var,class_id=int(c),group=groups.get(int(c),'base'),rank_acc=float(rank[c]),seed=seed,**kw))
    for seed in seeds:
        for shot in (5,20):
            picked=[j[:(20 if c<B else shot)] for c,j in enumerate(orders[seed])]
            pi=[np.array([pos[int(j)] for j in ids]) for ids in picked]
            b=norm(np.stack([x[j].mean(0) for j in picked]))
            real,_=make_bank(x,raw_orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
            # Actual full-base baseline and equal-count baseline.
            G=(score(q0,real)+score(q0,t))/2;M=(score(q0,b)+score(q0,t))/2
            MC=(score(x[cal],b)+score(x[cal],t))/2
            # Center logits per query; global scale calibrated on held-out BASE only.
            def center(s):return s-s.mean(1,keepdims=True)
            def scale(s):return max(float(np.sqrt(np.mean(center(s[:,:B])**2))),1e-6)
            gscale=scale(MC)
            correct=G.argmax(1)==yy;matched=M.argmax(1)==yy
            scores={};calacc={};family={};union_ok={};fixed={}
            def record(name,ss,cc,fam):
                if ss.shape!=(len(yy),C) or cc.shape!=(len(cy),C) or not np.isfinite(ss).all() or not np.isfinite(cc).all():raise ValueError(name)
                sc=scale(cc);calacc[name]=mean(cc[:,:B].argmax(1)==cy)
                family[name]=fam;scores[name]=ss
                for variant,v in [('alone',ss),('plus_global',(center(ss)/sc+center(G)/gscale)/2),('plus_matched',(center(ss)/sc+center(M)/gscale)/2)]:
                    p=v.argmax(1);ok=p==yy
                    for c in range(C):
                        m=yy==c;bad=m&~correct;good=m&correct
                        add('K0',f'{shot}_{name}_{variant}',c,seed,n=int(m.sum()),acc=mean(ok[m]),baseline=mean(correct[m]),
                            matched_baseline=mean(matched[m]),rescue=mean(ok[bad]),harm=mean(~ok[good]))
                    overall.append(dict(seed=seed,shot=shot,knowledge=name,family=fam,variant=variant,
                        acc=mean(ok),base_acc=mean(ok[yy<B]),novel_acc=mean(ok[yy>=B]),rescue=mean(ok[~correct]),harm=mean(~ok[correct]),
                        base_cal_acc=calacc[name],scale=sc))
                    if variant=='alone':
                        union_ok[fam]=union_ok.get(fam,np.zeros(len(yy),bool))|ok
                        # Save compact class-pair predictions/margins for subsequent N2.
                        # Rivals determined by matched train prototype, not test labels.
                        for c in range(C):
                            mask=yy==c
                            for k in fixed['neighbors'][c]:
                                marg=ss[mask,c]-ss[mask,k]
                                pair_rows.append(dict(seed=seed,shot=shot,knowledge=name,class_id=c,rival=int(k),
                                    pair_margin=mean(marg),scaled_pair_margin=mean(marg)/sc,pair_acc=mean(marg>0)))
                manifest.append(dict(seed=seed,shot=shot,knowledge=name,family=fam,base_cal_acc=calacc[name],scale=sc))
            sim=b@b.T;np.fill_diagonal(sim,-np.inf);fixed['rival']=sim.argmax(1);fixed['neighbors']=np.argsort(sim,axis=1)[:,-min(10,C-1):]
            record('global_visual',score(q0,b),score(x[cal],b),'global')
            record('global_text',score(q0,t),score(x[cal],t),'global')
            record('global_matched_fusion',M,MC,'global')
            # K1/K2: each internal representation is evaluated with its own prototypes.
            for key in sorted(X):
                if not key.startswith(('K1','K2')):continue
                v=X[key];bank=norm(np.stack([v[j].mean(0) for j in pi]))
                record(key,score(Q[key],bank),score(v[ci],bank),key[:2])
            # K3: same four windows for support/query, same max/top2 rule.
            def local_score(qr,bank):
                r=score(qr,bank.reshape(-1,bank.shape[-1])).reshape(len(qr),qr.shape[1],C,bank.shape[1]).max(-1)
                return np.sort(r,axis=1)[:,-2:,:].mean(1)
            for key in ('K3_native_regions','K3_value_regions','K3_vv_regions'):
                v=X[key];bank=norm(np.stack([v[j].mean(0) for j in pi]))
                record(key,local_score(Q[key],bank),local_score(v[ci],bank),'K3')
                # Same feature, simple mean pooling control.
                record(key+'_mean',score(norm(Q[key].mean(1)),norm(bank.mean(1))),
                    score(norm(v[ci].mean(1)),norm(bank.mean(1))),'K3')
            # crop query vs global bank; calibration crop not extracted, so calibrate
            # this score on actual base crop images separately below (once per dataset).
            if 'crop_cal' not in Q:
                with torch.inference_mode():
                    # Use a separate model only once, to keep main extraction simple.
                    mdl=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
                    acc=[]
                    for start in range(0,len(cal),a.batch):
                        inp=torch.stack([dm.test_transform(load_image(dm.train_data[int(j)])) for j in cal[start:start+a.batch]]).to(device)
                        acc.append(torch.stack([F.normalize(mdl.encode_image(v).float(),dim=-1) for v in crop_inputs(inp,int(mdl.visual.conv1.kernel_size[0]))],1).cpu().numpy())
                    Q['crop_cal']=np.concatenate(acc);del mdl
            def top2(r):return np.sort(r,axis=1)[:,-2:,:].mean(1)
            record('K3_crop',top2(score(Q['K3_crop'],b)),top2(score(Q['crop_cal'],b)),'K3')
            # K4: text description anchor response codes, NOT sparse reconstruction/SpLiCE.
            if anchors is not None:
                desc=norm(np.stack([anchors[j].mean(0) if len(j) else t[c] for c,j in enumerate(di)]))
                record('K4_description_mean',score(q0,desc),score(x[cal],desc),'K4')
                def codes(z,sparse):
                    r=score(z,anchors)
                    if sparse:
                        k=min(16,r.shape[1]);idx=np.argpartition(r,-k,axis=1)[:,-k:]
                        v=np.zeros_like(r);np.put_along_axis(v,idx,np.maximum(np.take_along_axis(r,idx,axis=1),0),axis=1);r=v
                    return norm(r)
                for sparse in (False,True):
                    u=codes(x[si],sparse);bank=norm(np.stack([u[j].mean(0) for j in pi]))
                    record('K4_anchor_'+('top16' if sparse else 'dense'),score(codes(q0,sparse),bank),score(u[ci],bank),'K4')
            # K5: span of final seen text prototypes; rank-matched random control.
            _,sv,vt=np.linalg.svd(t,full_matrices=False)
            rr=int(np.sum(sv>sv[0]*1e-5));U=vt[:rr].T
            rand=np.linalg.qr(np.random.default_rng(seed+99).normal(size=(D,rr)))[0].astype(np.float32)
            for lab,P in [('text',U),('random',rand)]:
                for part in ('in','out'):
                    def transform(z):
                        p=z@P@P.T
                        return norm(p if part=='in' else z-p)
                    u=transform(x[si]);bank=norm(np.stack([u[j].mean(0) for j in pi]))
                    record('K5_'+lab+'_'+part,score(transform(q0),bank),score(u[ci],bank),'K5')
            # K6: pooled within-class variance estimated from base capped support only.
            residual=np.concatenate([x[picked[c]]-x[picked[c]].mean(0) for c in range(B)])
            var=(residual**2).mean(0);var=np.maximum(var,.1*var.mean())
            def whiten(z):return norm(z/np.sqrt(var))
            u=whiten(x[si]);bank=norm(np.stack([u[j].mean(0) for j in pi]))
            record('K6_diagonal_whiten',score(whiten(q0),bank),score(u[ci],bank),'K6')
            # Shrinkage ZCA on within-class covariance, full dimension, base only.
            eig,Ucov=np.linalg.eigh(residual.T@residual/max(len(residual)-B,1))
            eig=np.maximum(eig,0);floor=max(.2*float(eig.mean()),1e-8)
            def zca(z):return norm((z@Ucov/np.sqrt(eig+floor))@Ucov.T)
            u=zca(x[si]);bank=norm(np.stack([u[j].mean(0) for j in pi]))
            record('K6_shrinkage_zca',score(zca(q0),bank),score(u[ci],bank),'K6')
            # Class-conditional diagonal Gaussian, shrunk toward base covariance.
            mu=np.stack([x[j].mean(0) for j in picked])
            cv=np.stack([(x[j]-mu[c]).var(0) if len(j)>1 else var for c,j in enumerate(picked)])
            nv=np.array([len(j) for j in picked],dtype=np.float32)[:,None]
            cv=(nv*cv+20*var)/(nv+20);cv=np.maximum(cv,.1*var.mean())
            def diag_scores(z):
                # Expanded quadratic avoids N x C x D memory.
                return -.5*(score(z*z,1/cv)-2*score(z,mu/cv)+np.sum(mu*mu/cv+np.log(cv),axis=1))
            record('K6_shrunk_class_diag',diag_scores(q0),diag_scores(x[cal]),'K6')
            # K7: relation readouts to seen text / visual anchors; random same count.
            # The relation coordinates are functions of global features, not new info.
            ranchor=norm(np.random.default_rng(seed+991).normal(size=(C,D)).astype(np.float32))
            for lab,an in [('text',t),('visual',b),('joint',np.concatenate([t,b])),('random',ranchor),('random2',np.concatenate([ranchor,norm(np.random.default_rng(seed+992).normal(size=(C,D)).astype(np.float32))]))]:
                mu=score(x[np.concatenate(picked[:B])],an).mean(0)
                def relation(z):return norm(score(z,an)-mu)
                u=relation(x[si]);bank=norm(np.stack([u[j].mean(0) for j in pi]))
                record('K7_'+lab,score(relation(q0),bank),score(u[ci],bank),'K7')
            # Calibrate selection exclusively on held-out BASE labels; oracle is
            # union of correct answers, explicitly not a classifier.
            for fam in sorted(union_ok):
                names=[k for k in scores if family[k]==fam]
                best=max(names,key=lambda k:calacc[k])
                p=scores[best].argmax(1);ok=p==yy
                top_names=sorted(names,key=lambda k:calacc[k],reverse=True)[:3]
                top_ok=np.logical_or.reduce([scores[k].argmax(1)==yy for k in top_names])
                for c in range(C):
                    m=yy==c;bad=m&~correct;good=m&correct
                    add('K0_select',f'{shot}_{fam}',c,seed,n=int(m.sum()),acc=mean(ok[m]),
                        rescue=mean(ok[bad]),harm=mean(~ok[good]),oracle_rescue=mean(union_ok[fam][bad]),
                        oracle_acc=mean((union_ok[fam]|correct)[m]),top3_oracle_rescue=mean(top_ok[bad]))
                orows.append(dict(seed=seed,shot=shot,family=fam,selected_on_base=best,cal_acc=calacc[best],
                    family_count=len(names),oracle_rescue=mean(union_ok[fam][~correct]),oracle_union_acc=mean((union_ok[fam]|correct)),
                    top3_names=';'.join(top_names),top3_oracle_rescue=mean(top_ok[~correct])))
            allok=np.logical_or.reduce(list(union_ok.values()))
            for c in range(C):
                m=yy==c;bad=m&~correct
                add('K0_oracle',str(shot),c,seed,n=int(m.sum()),oracle_rescue=mean(allok[bad]),oracle_union_acc=mean((allok|correct)[m]),baseline=mean(correct[m]))
            overall.append(dict(seed=seed,shot=shot,knowledge='actual_FSCIL',family='baseline',variant='alone',
                acc=mean(correct),base_acc=mean(correct[yy<B]),novel_acc=mean(correct[yy>=B]),rescue=0.,harm=0.))
            # Save predictions only, compact enough to inspect overlaps later.
            np.savez_compressed(out/f'pred_seed{seed}_shot{shot}.npz',query_ids=qi,labels=yy,
                names=np.array(['actual_FSCIL']+list(scores)),pred=np.stack([G.argmax(1)]+[s.argmax(1) for s in scores.values()]).astype(np.int16))
            if a.save_scores:
                np.savez_compressed(out/f'scores_seed{seed}_shot{shot}.npz',query_ids=qi,labels=yy,
                    names=np.array(['actual_FSCIL']+list(scores)),scores=np.stack([G]+list(scores.values())).astype(np.float16))
            print(ds,'seed',seed,'shot',shot,'complete',flush=True)
            # Checkpoint results at each shot to avoid loss from disk exhaustion.
            write_csv(out/'class_audit.csv',rows);write_csv(out/'overall.csv',overall)
            write_csv(out/'knowledge_manifest.csv',manifest);write_csv(out/'oracle.csv',orows);write_csv(out/'pair_audit.csv',pair_rows)
    # Full-shot global visual/fusion reference only, no matching full internal extraction.
    full,_=make_bank(x,raw_orders[seeds[0]],B,cfg.DATASET.NUM_BASE_SHOT,-1)
    for name,s in [('visual',score(q0,full)),('fusion',(score(q0,full)+score(q0,t))/2)]:
        ok=s.argmax(1)==yy
        for c in range(C):add('K0_full_global',name,c,n=int(np.sum(yy==c)),acc=mean(ok[yy==c]))
    write_csv(out/'class_audit.csv',rows);summarize(rows,out)
    write_csv(out/'groups.csv',[dict(class_id=int(c),class_name=dm.class_names[c],group=groups[c],rank_acc=float(rank[c])) for c in range(B,C)])
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),query_ids=qi.tolist(),calibration_train_ids=cal.tolist(),rank_indices=np.flatnonzero(rankmask).tolist(),
        description_coverage=coverage,notes=['K0 final seen classes only; not an incremental algorithm.',
        'Internal features use up to 20 base and 5/20 novel supports; actual FSCIL full-base baseline also reported.',
        'Full-shot global reference only; not full-shot internal features.',
        'Base calibration is disjoint from capped supports; full-base actual baseline includes these base samples in its prototype.',
        'Head output before output projection; matched visual prototypes, not semantic head decomposition.',
        'Value-value attention and sparse response anchors are exploratory proxies, not exact SCLIP or SpLiCE.',
        'Description anchors are external text knowledge encoded by CLIP.',
        'Oracle union uses labels; family size affects upper bound.']),indent=2))
    print(ds,'K0 complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=24);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--image-per-class',type=int,default=20);p.add_argument('--desc-per-class',type=int,default=8)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/knowledge_potential_k0');p.add_argument('--save-scores',action='store_true')
    a=p.parse_args()
    if min(a.batch,a.repeats,a.image_per_class,a.desc_per_class)<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
