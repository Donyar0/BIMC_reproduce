"""M1-M3 mechanism audit: local evidence, cross-modal conflict, shot/expansion.
Run from repo root. Offline diagnosis, not a proposed FSCIL algorithm.
No large local feature caches written. All class labels used for oracle diagnosis
are excluded from candidate-blind classifiers. Fixed rivals use full train only.
"""
import argparse,csv,json,re,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,make_bank,write_csv,DATASETS
from scripts.eval_mentor_extended import groups_and_splits,load_image,summarize
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def rivals(s,y):
    z=s.copy();z[np.arange(len(y)),y]=-np.inf
    return z.argmax(1)

def windows(h,w):
    # Four equal-size overlapping 60% windows, shared by native token pooling/crops.
    hh=max(1,int(round(h*.6)));ww=max(1,int(round(w*.6)))
    return [(i,j,i+hh,j+ww) for i in (0,h-hh) for j in (0,w-ww)]

def pool_tokens(p):
    # p: batch x grid x grid x embedding. Unit tokens, then pool and normalize.
    return F.normalize(torch.stack([p[:,i:k,j:l].mean((1,2)) for i,j,k,l in windows(p.shape[1],p.shape[2])],1),dim=-1)

@torch.inference_mode()
def native(model,inp):
    v=model.visual
    z=v.conv1(inp)
    n,d,h,w=z.shape
    z=z.flatten(2).transpose(1,2)
    z=torch.cat([v.class_embedding.to(z.dtype).view(1,1,-1).expand(n,1,-1),z],1)
    z=v.ln_pre(z+v.positional_embedding.to(z.dtype))
    z=v.transformer(z.transpose(0,1)).transpose(0,1)
    z=v.ln_post(z)
    if v.proj is not None:z=z@v.proj
    z=F.normalize(z.float(),dim=-1)
    return z[:,0],pool_tokens(z[:,1:].reshape(n,h,w,-1))

def crop_inputs(inp,patch):
    # Match exact token-window extent. Bilinear resizing in normalized input.
    h,w=inp.shape[-2:]
    return [F.interpolate(inp[:,:,i*patch:k*patch,j*patch:l*patch],size=(h,w),mode='bilinear',align_corners=False)
            for i,j,k,l in windows(h//patch,w//patch)]

def row_scores(regions,bank,device):
    a=torch.as_tensor(regions,dtype=torch.float32,device=device)
    b=torch.as_tensor(bank,dtype=torch.float32,device=device)
    return (a@b.T).cpu().numpy()

def support_scores(regions,bank,device):
    # Equal four local prototypes/class. No query label used.
    a=torch.as_tensor(regions,dtype=torch.float32,device=device)
    b=torch.as_tensor(bank,dtype=torch.float32,device=device)
    return (a@b.flatten(0,1).T).reshape(len(a),a.shape[1],len(b),b.shape[1]).amax(-1).cpu().numpy()

def aggregate(s,kind):
    if kind=='mean':return s.mean(1)
    if kind=='top2':return np.sort(s,axis=1)[:,-2:,:].mean(1)
    if kind=='max':return s.max(1)
    raise ValueError(kind)

def pair_values(s,y,k):
    # s: N x P x C or N x C
    n=np.arange(len(y))
    if s.ndim==3:return s[n,:,y]-s[n,:,k]
    return s[n,y]-s[n,k]

def safe_mean(x):
    return float(np.mean(x)) if len(x) else float('nan')

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);cache=features(dm,cfg,a)
    x,ty,q,y,t=[cache[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert order('train')==order('test'),'miniImageNet mapping mismatch'
    B=len(dm.class_index_in_task[0]);C,D=t.shape;novel=np.arange(B,C)
    device=torch.device(a.device);rng=np.random.default_rng(a.seed+2027)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    rank,groups,rankmask=groups_and_splits(dm,x,ty,q,y,t,B,a,lambda z,b:row_scores(z,b,device))
    ids=np.concatenate([rng.choice(np.flatnonzero((y==c)&~rankmask),min(a.image_per_class,np.sum((y==c)&~rankmask)),replace=False) for c in range(C)])
    yy=y[ids];qq=q[ids];N=len(ids);ii=np.arange(N)
    full=norm(np.stack([x[ty==c].mean(0) for c in range(C)]))
    nearest=full@full.T;np.fill_diagonal(nearest,-np.inf);fixed=nearest.argmax(1)[yy]
    seeds=list(range(a.seed+3,a.seed+3+a.repeats))
    orders={s:sample_orders(ty,C,s) for s in seeds}
    ref,_=make_bank(x,orders[seeds[0]],B,cfg.DATASET.NUM_BASE_SHOT,5)
    T=row_scores(qq,t,device);reference_rival=rivals((T+row_scores(qq,ref,device))/2,yy)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
    patch=int(model.visual.conv1.kernel_size[0])
    def inputs(data,idx):
        return torch.stack([dm.test_transform(load_image(data[int(i)])) for i in idx]).to(device)
    # Keep only 4 pooled token regions, not the 196-token tensor, in RAM.
    # Also use re-encoded image crops to test independent local information.
    qr=[];qc=[];qd=[]
    with torch.inference_mode():
        for start in range(0,N,a.batch):
            ids0=ids[start:start+a.batch];inp=inputs(dm.test_data,ids0)
            cls,p=native(model,inp)
            if np.min((cls.cpu().numpy()*q[ids0]).sum(1))<.999:raise RuntimeError('CLS cache mismatch')
            qr.append(p.cpu().numpy())
            crops=crop_inputs(inp,patch)
            qc.append(torch.stack([F.normalize(model.encode_image(v).float(),dim=-1) for v in crops],1).cpu().numpy())
            # Resolution control: downsample entire image to the crop size, then resize.
            h,w=inp.shape[-2:];i,j,k,l=windows(h//patch,w//patch)[0]
            lo=F.interpolate(inp,size=((k-i)*patch,(l-j)*patch),mode='bilinear',align_corners=False)
            lo=F.interpolate(lo,size=(h,w),mode='bilinear',align_corners=False)
            qd.append(F.normalize(model.encode_image(lo).float(),dim=-1).cpu().numpy())
    qr=np.concatenate(qr);qc=np.concatenate(qc);qd=np.concatenate(qd)
    print(ds,'query local features done',len(ids),flush=True)
    # Local support bank: cap reference at 20/class/seed. Base local bank fixed at
    # 20/class within seed, separate from full base global prototype.
    # Extract union only once. Never use these 20-shot reference banks at 5-shot.
    support_idx=np.unique(np.concatenate([idx[:30] for s in seeds for idx in orders[s]]))
    support_chunks=[]
    with torch.inference_mode():
        for start in range(0,len(support_idx),a.batch):
            sid=support_idx[start:start+a.batch];cls,p=native(model,inputs(dm.train_data,sid))
            if np.min((cls.cpu().numpy()*x[sid]).sum(1))<.999:raise RuntimeError('support cache mismatch')
            support_chunks.append(p.cpu().numpy())
    support=np.concatenate(support_chunks);del support_chunks
    loc={int(j):i for i,j in enumerate(support_idx)}
    print(ds,'support local features done',len(support_idx),flush=True)
    rows=[];sample_rows=[]
    def add(exp,var,c,seed=0,**kw):
        rows.append(dict(experiment=exp,variant=var,class_id=int(c),group=groups.get(int(c),'base'),rank_acc=float(rank[c]),seed=seed,**kw))
    def evaluate(exp,var,s,base,seed):
        pred=s.argmax(1);ok=pred==yy;old=base.argmax(1)==yy
        for c in range(C):
            m=yy==c;wrong=m&~old;correct=m&old
            add(exp,var,c,seed,n=int(m.sum()),acc=safe_mean(ok[m]),baseline=safe_mean(old[m]),
                rescue=safe_mean(ok[wrong]),harm=safe_mean(~ok[correct]))
    # Candidate expansion, fixed random novel ordering per source class.
    # Include all base classes, source, and fixed order of other novel classes.
    subsets={}
    for c in novel:
        for rep in range(3):
            perm=rng.permutation(novel[novel!=c])
            for k in sorted(set([0,min(5,len(perm)),min(10,len(perm)),min(20,len(perm)),len(perm)])):
                subsets[c,rep,k]=np.r_[np.arange(B),c,perm[:k]]
    R_t=row_scores(qr,t,device);C_t=row_scores(qc,t,device)
    # Text diagnostic: same number of descriptions, random versus support-selected.
    # No full-shot novel information used for description selection.
    desc_path=Path(cfg.DATASET.GPT_PATH);desc_features={};desc_status='missing file'
    if desc_path.is_file():
        raw=json.loads(desc_path.read_text())
        def key(s):return re.sub(r'[^a-z0-9]','',s.lower())
        lookup={key(k):v for k,v in raw.items()}
        with torch.inference_mode():
            for c,name in enumerate(dm.class_names):
                d=lookup.get(key(name),[])
                if isinstance(d,str):d=[d]
                if not isinstance(d,list):d=[]
                d=[v for v in d if isinstance(v,str) and v.strip()]
                if not d:continue
                tokens=clip.tokenize(d,truncate=True)
                desc_features[c]=torch.cat([F.normalize(model.encode_text(v.to(device)).float(),dim=-1).cpu() for v in tokens.split(a.batch)]).numpy()
        desc_status=f'{len(desc_features)}/{C} classes with descriptions; uncovered classes use name'
    print(ds,'description coverage',desc_status,flush=True)
    for seed in seeds:
        for shot in (1,5,10,20,-1):
            b,_=make_bank(x,orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
            V=row_scores(qq,b,device);G=(V+T)/2
            R_v=row_scores(qr,b,device);C_v=row_scores(qc,b,device)
            glob_ok=G.argmax(1)==yy
            if shot in (5,-1) and desc_features:
                # Train rival chosen only from current bank; -1 is offline full-shot control.
                sim=b@b.T;np.fill_diagonal(sim,-np.inf);kr=sim.argmax(1)
                br=[];bs=[]
                for c in range(C):
                    d=desc_features.get(c)
                    if d is None:br.append(t[c]);bs.append(t[c]);continue
                    n=min(3,len(d));rr=np.random.default_rng(np.random.SeedSequence([seed,c,903])).choice(len(d),n,replace=False)
                    ss=np.argsort(d@(b[c]-b[kr[c]]))[-n:]
                    br.append(norm(d[rr].mean(0)[None])[0]);bs.append(norm(d[ss].mean(0)[None])[0])
                for name,bt in [('name',t),('random_desc',np.stack(br)),('rival_desc',np.stack(bs))]:
                    st=row_scores(qq,bt,device);rt=row_scores(qr,bt,device)
                    evaluate('M2',f'{name}_global_{shot}',(V+st)/2,G,seed)
                    evaluate('M2',f'{name}_region_{shot}',aggregate((R_v+rt)/2,'top2'),G,seed)
                    for c in range(C):
                        mask=yy==c;vm=pair_values(R_v,yy,fixed)[mask];tm=pair_values(rt,yy,fixed)[mask]
                        add('M2',f'{name}_fixed_conflict_{shot}',c,seed,n=int(mask.sum()),covered=int(c in desc_features),
                            region_conflict=safe_mean(vm*tm<0),text_margin=safe_mean(tm))
            for typ,lv,lt in [('native',R_v,R_t),('crop',C_v,C_t)]:
                L=(lv+lt)/2
                for mode in ('mean','top2','max'):
                    S=aggregate(L,mode)
                    evaluate('M1',f'{typ}_{mode}_{shot}',S,G,seed)
                    evaluate('M1',f'{typ}_{mode}_plus_global_{shot}',(S+G)/2,G,seed)
                # Oracle any single region correctly classifies ALL candidates.
                # Upper bound for selection among these four fixed regions only.
                region_ok=L.argmax(2)==yy[:,None]
                for c in range(C):
                    mask=yy==c;wrong=mask&~glob_ok
                    add('M1',f'{typ}_oracle_{shot}',c,seed,n=int(mask.sum()),any_region_correct=safe_mean(region_ok[mask].any(1)),
                        oracle_rescue=safe_mean(region_ok[wrong].any(1)),global_acc=safe_mean(glob_ok[mask]),
                        mean_region_acc=safe_mean(region_ok[mask].mean(1)))
                # M2: same image, same region, identical rival across all shot counts.
                for kind,k in [('fixed_train',fixed),('ref5_rival',reference_rival)]:
                    vm=pair_values(lv,yy,k);tm=pair_values(lt,yy,k)
                    gm=pair_values(G,yy,k);gvm=pair_values(V,yy,k);gtm=pair_values(T,yy,k)
                    vn=np.linalg.norm(b[yy]-b[k],axis=1);tn=np.linalg.norm(t[yy]-t[k],axis=1)
                    va=vm/np.maximum(vn[:,None],1e-12);ta=tm/np.maximum(tn[:,None],1e-12)
                    equal_dir=(va+ta)/2
                    aligned=(va*ta>0);conf=(va*ta<0)
                    good=(vm+tm)>0
                    for c in range(C):
                        mask=yy==c;bad=mask&(gm<=0);single=mask&((gvm>0)^(gtm>0))
                        add('M2',f'{typ}_{kind}_{shot}',c,seed,n=int(mask.sum()),
                            sign_conflict=safe_mean(conf[mask].mean(1)),
                            visual_positive=safe_mean((vm[mask]>0).mean(1)),text_positive=safe_mean((tm[mask]>0).mean(1)),
                            both_positive=safe_mean(((vm[mask]>0)&(tm[mask]>0)).mean(1)),
                            visual_only=safe_mean(((vm[mask]>0)&(tm[mask]<0)).mean(1)),
                            text_only=safe_mean(((vm[mask]<0)&(tm[mask]>0)).mean(1)),
                            any_region_pair_rescue=safe_mean(good[bad].any(1)),
                            equal_direction_norm_pair_acc=safe_mean(equal_dir[mask]>0),
                            original_region_pair_acc=safe_mean(good[mask]),
                            global_pair_conflict=safe_mean((gvm[mask]*gtm[mask])<0),
                            global_pair_harm=safe_mean(gm[single]<=0),
                            visual_direction_norm=safe_mean(vn[mask]),text_direction_norm=safe_mean(tn[mask]),
                            local_visual_margin=safe_mean(vm[mask]),local_text_margin=safe_mean(tm[mask]))
                    if typ=='native' and kind=='fixed_train':
                        for j in range(N):
                            sample_rows.append(dict(test_index=int(ids[j]),class_id=int(yy[j]),rival=int(k[j]),seed=seed,shot=shot,
                                global_visual=float(gvm[j]),global_text=float(gtm[j]),global_fusion=float(gm[j]),
                                region_visual=' '.join(f'{v:.6g}' for v in vm[j]),region_text=' '.join(f'{v:.6g}' for v in tm[j]),
                                region_sign_conflict=float(conf[j].mean()),global_correct=int(glob_ok[j])))
            # M1 control: entire image at matched lower resolution.
            evaluate('M1',f'whole_lowres_{shot}',(row_scores(qd,b,device)+row_scores(qd,t,device))/2,G,seed)
            # Local support geometry: 1/5/10/20-shot only. Same base local policy.
            if shot!=-1:
                local_bank=np.stack([norm(support[[loc[int(j)] for j in orders[seed][c][:(20 if c<B else shot)]]].mean(0)) for c in range(C)])
                ls=support_scores(qr,local_bank,device)
                evaluate('M1',f'local_support_top2_{shot}',aggregate((ls+R_t)/2,'top2'),G,seed)
                # M3 matched local reference directions (20 shots, nested). 
                local_ref=np.stack([norm(support[[loc[int(j)] for j in orders[seed][c][:20]]].mean(0)) for c in range(C)])
                lvm=pair_values(ls,yy,fixed);ltm=pair_values(R_t,yy,fixed)
                for c in novel:
                    held=orders[seed][c][20:30];mask=yy==c
                    held_ref=norm(support[[loc[int(j)] for j in held]].mean(0)) if len(held) else None
                    add('M3',f'local_support_{shot}',c,seed,region_retention=float((local_bank[c]*local_ref[c]).sum(1).mean()),
                        independent_region_retention=float((local_bank[c]*held_ref).sum(1).mean()) if held_ref is not None else np.nan,
                        reference_count=len(held),local_support_conflict=safe_mean(lvm[mask]*ltm[mask]<0))
            # M3: same candidates across shot; track strongest rival and conflict
            # selection separately from fixed-pair conflict in M2.
            for (c,rep,num),sub in subsets.items():
                mask=yy==c;g=G[mask][:,sub];pred=sub[g.argmax(1)]
                tmp=g.copy();tmp[:,np.flatnonzero(sub==c)[0]]=-np.inf
                k=sub[tmp.argmax(1)]
                m_v=V[mask,c]-V[mask,k];m_t=T[mask,c]-T[mask,k]
                add('M3',f'{shot}_extra{num}',c,seed,n=int(mask.sum()),
                    acc=safe_mean(pred==c),loss_to_full=safe_mean(pred==c)-safe_mean(glob_ok[mask]),
                    selected_pair_conflict=safe_mean(m_v*m_t<0),
                    selected_pair_margin=safe_mean((m_v+m_t)/2))
            print(ds,'seed',seed,'shot',shot,'done',flush=True)
    # M2 intervention: select strongest visual-positive/text-negative region
    # against the fixed rival. Compare masking the same area chosen at random.
    # Selection uses true label; diagnostic only, not inference.
    V0=row_scores(qq,ref,device);RV=row_scores(qr,ref,device)
    mv=pair_values(RV,yy,fixed);mt=pair_values(R_t,yy,fixed)
    elig=(mv>0)&(mt<0)
    chosen=np.where(elig,mv-mt,-np.inf).argmax(1)
    selected=np.flatnonzero(elig.any(1))
    interventions=[]
    with torch.inference_mode():
        for start in range(0,len(selected),a.batch):
            jj=selected[start:start+a.batch];inp=inputs(dm.test_data,ids[jj])
            h,w=inp.shape[-2:];ww=windows(h//patch,w//patch)
            random_region=np.array([rng.choice([p for p in range(4) if p!=chosen[j]]) for j in jj])
            variants=[inp]
            for idxs in (chosen[jj],random_region):
                z=inp.clone()
                for n,r in enumerate(idxs):
                    i,j,k,l=ww[r];z[n,:,i*patch:k*patch,j*patch:l*patch]=0
                variants.append(z)
            for n,var in enumerate(variants):
                z=F.normalize(model.encode_image(var).float(),dim=-1).cpu().numpy()
                v=row_scores(z,ref,device);tt=row_scores(z,t,device)
                vv=pair_values(v,yy[jj],fixed[jj]);tv=pair_values(tt,yy[jj],fixed[jj])
                if n==0:basev=vv;baset=tv
                for l,j in enumerate(jj):
                    interventions.append(dict(test_index=int(ids[j]),class_id=int(yy[j]),rival=int(fixed[j]),variant=('original','conflict_drop','random_drop')[n],
                        selected_region=int(chosen[j]),random_region=int(random_region[l]),
                        visual_change=float(vv[l]-basev[l]),text_change=float(tv[l]-baset[l]),
                        fusion_acc=int(((v[l]+tt[l])/2).argmax()==yy[j])))
    for c in range(C):
        for var in ('original','conflict_drop','random_drop'):
            rr=[r for r in interventions if r['class_id']==c and r['variant']==var]
            if rr:add('M2','mask_'+var,c,seeds[0],n=len(rr),visual_change=safe_mean([r['visual_change'] for r in rr]),
                      text_change=safe_mean([r['text_change'] for r in rr]),fusion_acc=safe_mean([r['fusion_acc'] for r in rr]))
    write_csv(out/'class_audit.csv',rows);summarize(rows,out)
    write_csv(out/'fixed_pair_samples.csv',sample_rows);write_csv(out/'region_interventions.csv',interventions)
    write_csv(out/'groups.csv',[dict(class_id=int(c),class_name=dm.class_names[c],group=groups[c],rank_acc=float(rank[c])) for c in novel])
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),query_ids=ids.tolist(),rank_indices=np.flatnonzero(rankmask).tolist(),fixed_rivals=fixed.tolist(),
        reference_rivals=reference_rival.tolist(),notes=['Native token regions are contextualized, not independent semantic attributes.',
        'Crop features use full CLIP encoder; whole lowres is a resolution control, not perfect magnification match.',
        'Oracle region selection and pair norm balancing use labels; diagnostic only.',
        'Local support reference capped at 20 per class; independent reference uses next up to 10 samples; base local uses 20 per class.',
        'Description selection uses current visual prototype rival, count-matched random control; full-shot is oracle. '+desc_status,
        'Full global reference and fixed nearest rivals are offline train oracles.',
        'Masking large overlapping regions has distribution-shift artifacts.',
        'Static candidate expansion is not parameter forgetting.']),indent=2))
    print(ds,'M1-M3 complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=24);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--image-per-class',type=int,default=20)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/local_conflict_mechanisms')
    a=p.parse_args()
    if min(a.batch,a.repeats,a.image_per_class)<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
