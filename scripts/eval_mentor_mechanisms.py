"""Eight mechanism audits for frozen-CLIP FSCIL. Offline diagnostics only.
Run at repository root. All method choices are fixed or calibrated on base TRAIN.
Novel full-shot banks, labels and CUB boxes are diagnostic oracles, never deployed.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config, features, unit, sample_orders, make_bank, write_csv, DATASETS
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def norm(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def rivals(s,y):
    m=s[np.arange(len(y)),y,None]-s
    m[np.arange(len(y)),y]=np.inf
    return m,m.argmin(1)

def group_summary(rows,out):
    result=[]
    for field in sorted(set(r['experiment'] for r in rows)):
        subset=[r for r in rows if r['experiment']==field and r.get('group') in ('hard','easy','middle')]
        for variant in sorted(set(r['variant'] for r in subset)):
            sub=[r for r in subset if r['variant']==variant]
            # aggregate repeated support draws within class before group means
            for metric in sorted(set(k for r in sub for k in r)-{'experiment','variant','seed','class_id','group','n','rank_acc'}):
                by={}
                for r in sub:
                    v=r.get(metric)
                    if isinstance(v,(float,int,np.number)) and np.isfinite(v):
                        by.setdefault(r['class_id'],[]).append(float(v))
                cls={r['class_id']:r for r in sub}
                if not by:continue
                h=[np.mean(v) for c,v in by.items() if cls[c]['group']=='hard']
                e=[np.mean(v) for c,v in by.items() if cls[c]['group']=='easy']
                if not h or not e:continue
                ids=list(by)
                rho=spearmanr([np.mean(by[c]) for c in ids],[cls[c]['rank_acc'] for c in ids]).statistic if len(ids)>3 else np.nan
                result.append(dict(experiment=field,variant=variant,metric=metric,hard=float(np.mean(h)),easy=float(np.mean(e)),n_hard=len(h),n_easy=len(e),rho_rank=float(rho)))
    write_csv(out/'comparison.csv',result)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);z=features(dm,cfg,a)
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    C=len(t); B=len(dm.class_index_in_task[0]); D=t.shape[1]; novel=np.arange(B,C)
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert order('train')==order('test'),'miniImageNet label order mismatch'
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed); device=torch.device(a.device)
    def score(q,b):
        return (torch.from_numpy(q.astype(np.float32)).to(device)@torch.from_numpy(b.astype(np.float32)).to(device).T).cpu().numpy()
    full=norm(np.stack([x[ty==c].mean(0) for c in range(C)]))
    T=score(q,t)
    # Disjoint test halves: rank on first half with seeds 1..3; audit other half with new seeds.
    rankmask=np.zeros(len(y),bool)
    for c in range(C):
        ids=rng.permutation(np.flatnonzero(y==c));rankmask[ids[:len(ids)//2]]=True
    valmask=~rankmask
    rank=np.zeros(C)
    for seed in range(a.seed,a.seed+3):
        b,_=make_bank(x,sample_orders(ty,C,seed),B,cfg.DATASET.NUM_BASE_SHOT,5)
        ok=((score(q,b)+T)/2).argmax(1)==y
        rank+=np.array([ok[(y==c)&rankmask].mean() for c in range(C)])/3
    ordered=novel[np.argsort(rank[novel],kind='stable')];n=len(novel)//4
    groups={int(c):('hard' if c in ordered[:n] else 'easy' if c in ordered[-n:] else 'middle') for c in novel}
    rows=[]
    def add(e,v,c,seed=0,**kw):
        rows.append(dict(experiment=e,variant=v,class_id=int(c),group=groups[int(c)],rank_acc=float(rank[c]),seed=seed,**kw))
    def evaluate(e,v,s,seed=0,mask=valmask):
        pred=s.argmax(1)
        for c in novel:
            ii=(y==c)&mask
            if ii.any():add(e,v,c,seed,n=int(ii.sum()),acc=float((pred[ii]==c).mean()))
    # E2: equal sample counts; held-out one- vs two-center distortion.
    N=min(24,min(np.sum(ty==c) for c in novel));N=N//2*2
    for c in novel:
        for rep in range(a.cluster_repeats):
            ix=np.random.default_rng(np.random.SeedSequence([a.seed,c,rep,91])).choice(np.flatnonzero(ty==c),N,replace=False)
            tr,va=x[ix[:N//2]],x[ix[N//2:]]
            one=tr.mean(0); km=KMeans(n_clusters=2,n_init=10,random_state=a.seed+rep).fit(tr)
            dist=((va[:,None]-km.cluster_centers_[None])**2).sum(-1)
            d1=((va-one)**2).sum(1).mean();d2=dist.min(1).mean()
            labels=dist.argmin(1); dsrt=np.sort(dist,axis=1)
            add('E2','heldout_2center',c,rep,one_dist=float(d1),two_dist=float(d2),
                gain=float((d1-d2)/max(d1,1e-12)),center_gap=float(np.linalg.norm(km.cluster_centers_[0]-km.cluster_centers_[1])),
                assignment_gap=float(np.mean((dsrt[:,1]-dsrt[:,0])/np.maximum(dsrt[:,1],1e-12))),
                minority_fraction=float(min(np.mean(labels==0),np.mean(labels==1))))
    # E4: fit a single global alpha using pseudo-5shot base TRAIN, disjoint queries.
    # No novel or test labels used to select the scale.
    alphas=np.linspace(0,1,11); base_losses=np.zeros(len(alphas))
    for seed in range(a.seed,a.seed+3):
        order=sample_orders(ty,C,seed+1000)
        bb=norm(np.stack([x[i[:5]].mean(0) for i in order[:B]]))
        ii=np.concatenate([i[5:] for i in order[:B]])
        sv=score(x[ii],bb);st=score(x[ii],t[:B])
        for j,alpha in enumerate(alphas):
            base_losses[j]+=np.mean(((1-alpha)*sv+alpha*st).argmax(1)!=ty[ii])
    alpha=float(alphas[np.argmin(base_losses)])
    # E8: same competitor sets across shots and seeds (base + true class + random novel subset).
    subsets={}
    for c in novel:
        other=novel[novel!=c]
        for rep in range(5):
            perm=rng.permutation(other)
            for k in (0,5,10,20,len(other)):
                if k<=len(other):subsets[c,rep,k]=np.r_[np.arange(B),c,perm[:k]]
    qv=q[valmask];yv=y[valmask];tv=T[valmask];ar=np.arange(len(yv))
    random_dir=norm(rng.normal(size=qv.shape).astype(np.float32))
    for seed in range(a.seed+3,a.seed+3+a.repeats):
        order=sample_orders(ty,C,seed)
        for shot in (1,5,10,20,-1):
            b,_=make_bank(x,order,B,cfg.DATASET.NUM_BASE_SHOT,shot)
            sv=score(qv,b);f=(sv+tv)/2;w=(b+t)/2
            m,k=rivals(f,yv); true_margin=m[ar,k]
            vw=b[yv]-b[k];tw=t[yv]-t[k]
            alignment=(norm(vw)*norm(tw)).sum(1)
            vm=sv[ar,yv]-sv[ar,k];tm=tv[ar,yv]-tv[ar,k]
            vc=sv.argmax(1)==yv;tc=tv.argmax(1)==yv;fc=f.argmax(1)==yv
            wn=np.linalg.norm(w,axis=1)**2
            pairnorm=np.sqrt(np.maximum(wn[:,None]+wn[None,:]-2*w@w.T,1e-12))
            dd=m/pairnorm[yv];distance=dd.min(1);nearest=dd.argmin(1)
            direct=norm(w[nearest]-w[yv])
            scaled=((1-alpha)*sv+alpha*tv).argmax(1)==yv
            # Score perturbations with identical L2 norm; no need to renormalize q.
            # q is unit length and all classifiers linear in q.
            flips={}
            if shot in (5,-1):
                for eps in (.01,.025,.05,.1):
                    for mode,delta in [('random',random_dir),('boundary',direct)]:
                        pp=(f+eps*score(delta,w)).argmax(1)==yv
                        flips[eps,mode]=pp
            for c in novel:
                ii=yv==c;good=ii&fc;conf=ii&(vc^tc)
                vv=np.where(vc,vm,tm);nn=np.where(vc,-tm,-vm)
                valid=conf&(vv>0)&(nn>0)
                # Pair selection is posthoc on test scores; fixed-rival control below.
                fixed=int(np.argsort(full@full[c])[-2])
                fixed_a=float(norm((b[c]-b[fixed])[None])[0]@norm((t[c]-t[fixed])[None])[0])
                add('E1',str(shot),c,seed,n=int(ii.sum()),acc=float(fc[ii].mean()),
                    signed_distance=float(distance[ii].mean()),correct_distance=float(distance[good].mean()) if good.any() else np.nan)
                add('E4',str(shot),c,seed,n=int(conf.sum()),conditional_harm=float((~fc[conf]).mean()) if conf.any() else np.nan,
                    positive_margin=float(vv[valid].mean()) if valid.any() else np.nan,negative_margin=float(nn[valid].mean()) if valid.any() else np.nan,
                    calibrated_acc=float(scaled[ii].mean()),fixed_acc=float(fc[ii].mean()),
                    calibrated_harm=float((~scaled[conf]).mean()) if conf.any() else np.nan)
                add('E6',str(shot),c,seed,same_alignment=float(b[c]@t[c]),rival_alignment=float(alignment[ii].mean()),
                    fixed_train_rival_alignment=fixed_a,sign_conflict=float((vm[ii]*tm[ii]<0).mean()))
                for (eps,mode),pp in flips.items():
                    add('E7',f'{shot}_{mode}_{eps}',c,seed,n=int(good.sum()),flip_rate=float((~pp[good]).mean()) if good.any() else np.nan)
                for (cc,rep,kcount),sub in subsets.items():
                    if cc!=c:continue
                    acc=float((sub[f[ii][:,sub].argmax(1)]==c).mean())
                    add('E8',f'{shot}_extra{ kcount}',c,seed,acc=acc,loss_to_full=acc-float(fc[ii].mean()),subset_rep=rep)
            print(ds,'seed',seed,'shot',shot,flush=True)
    # E3: description replacements; local/nonlocal lexical candidates, not human-verified semantics.
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
    @torch.inference_mode()
    def enc_text(strings):
        tokens=clip.tokenize(strings,truncate=True)
        return torch.cat([torch.nn.functional.normalize(model.encode_text(p.to(device)).float(),dim=-1).cpu() for p in tokens.split(a.batch)]).numpy()
    names=[s.replace('_',' ').replace('-',' ') for s in dm.class_names]
    desc_path=Path(cfg.DATASET.GPT_PATH)
    status={'E1':'signed and correct-only distances','E2':'heldout 2-center proxy, not proof of true multimodality','E3':'description file missing','E4':'base-train calibrated global scalar','E5':'location masking proxy; CUB boxes if matched','E6':'same-class, posthoc and fixed train rival','E7':'equal norm feature interventions','E8':'static candidate expansion, not parameter forgetting'}
    if desc_path.is_file():
        desc=json.loads(desc_path.read_text())
        def key(s):return re.sub(r'[^a-z0-9]','',s.lower())
        lookup={key(k):v for k,v in desc.items()}
        local=re.compile(r'\b(beak|bill|wing|tail|feather|plumage|eye|head|neck|foot|feet|leg|ear|nose|mouth|fur|stripe|spot|wheel|handle|texture|pattern|fin|paw)\w*\b',re.I)
        nonvisual=re.compile(r'\b(habitat|diet|behavior|behaviour|breeds|migration|migratory|native|found in|lives in|feeds on|conservation|population|symbol)\b',re.I)
        bank={'all_desc':[], 'local_desc':[], 'nonlocal_desc':[], 'pair_desc':[]};counts=[]
        for c,name in enumerate(names):
            d=lookup.get(key(name),[])
            if isinstance(d,str):d=[d]
            if not isinstance(d,list):d=[]
            d=[v for v in d if isinstance(v,str) and v.strip() and not nonvisual.search(v)]
            # remove repeated class names in description content for lexical partition only
            mask=[bool(local.search(re.sub(re.escape(name),'',s,flags=re.I))) for s in d]
            E=enc_text(d) if d else np.empty((0,D),np.float32)
            k=int(np.argsort(full@full[c])[-2])
            for typ,idx in [('all_desc',np.arange(len(d))),('local_desc',np.flatnonzero(mask)),('nonlocal_desc',np.flatnonzero(~np.array(mask,dtype=bool)))]:
                bank[typ].append(norm(E[idx].mean(0)[None])[0] if len(idx) else t[c])
            # Fixed TRAIN rival, select description with highest relative visual support.
            if len(d):
                idx=np.argsort(E@(full[c]-full[k]))[-min(3,len(d)):]
                bank['pair_desc'].append(norm(E[idx].mean(0)[None])[0])
            else:bank['pair_desc'].append(t[c])
            counts.append(dict(class_id=c,all_count=len(d),local_count=int(sum(mask)),nonlocal_count=int(len(d)-sum(mask))))
        write_csv(out/'description_coverage.csv',counts)
        b5,_=make_bank(x,sample_orders(ty,C,a.seed+3),B,cfg.DATASET.NUM_BASE_SHOT,5)
        v5=score(q,b5)
        for typ,bb in [('name',t)]+[(k,np.stack(v)) for k,v in bank.items()]:
            s=score(q,bb);evaluate('E3',typ+'_text',s);evaluate('E3',typ+'_fusion',(s+v5)/2)
        status['E3']='lexical description subsets; missing subsets fall back to name, inspect coverage; train-rival selection uses full TRAIN oracle'
    # E5: image masking. For CUB use exact official bbox ID mapping if available.
    # For all datasets center and random same-size rectangles are location controls.
    boxmap={}
    root=Path(cfg.DATASET.ROOT)/'CUB_200_2011'
    if ds=='cub200' and (root/'bounding_boxes.txt').is_file() and (root/'images.txt').is_file():
        idpath={int(s.split(maxsplit=1)[0]):s.split(maxsplit=1)[1] for s in (root/'images.txt').read_text().splitlines()}
        for s in (root/'bounding_boxes.txt').read_text().splitlines():
            i,*v=s.split();boxmap[idpath[int(i)]]=tuple(map(float,v))
    @torch.inference_mode()
    def enc_images(images):
        inp=torch.stack([dm.test_transform(im) for im in images]).to(device)
        return torch.nn.functional.normalize(model.encode_image(inp).float(),dim=-1).cpu().numpy()
    b5,_=make_bank(x,sample_orders(ty,C,a.seed+3),B,cfg.DATASET.NUM_BASE_SHOT,5);w5=(b5+t)/2
    for c in novel:
        ids=rng.choice(np.flatnonzero((y==c)&valmask),min(a.image_per_class,np.sum((y==c)&valmask)),replace=False)
        buf={}; margins={}; baseok={}
        for i in ids:
            item=dm.test_data[i]
            if isinstance(item,(str,np.str_,Path)):
                with Image.open(str(item)) as im:im=im.convert('RGB')
            else:im=Image.fromarray(item).convert('RGB')
            arr=np.asarray(im).copy();H,W=arr.shape[:2]
            h=max(1,H//2);w=max(1,W//2);xx=(W-w)//2;yy=(H-h)//2
            rx=int(rng.integers(0,W-w+1));ry=int(rng.integers(0,H-h+1))
            def masked(x0,y0,x1,y1,keep):
                b=arr.copy();m=np.zeros((H,W),bool);m[y0:y1,x0:x1]=True
                b[~m if keep else m]=[123,117,104];return Image.fromarray(b)
            variants={'original':im,'center_drop':masked(xx,yy,xx+w,yy+h,False),'random_drop':masked(rx,ry,rx+w,ry+h,False)}
            rel=str(item).split('/images/',1)[-1]
            if rel in boxmap:
                bx,by,bw,bh=boxmap[rel];x0=max(0,min(W-1,int(bx)));y0=max(0,min(H-1,int(by)))
                x1=min(W,max(x0+1,int(np.ceil(bx+bw))));y1=min(H,max(y0+1,int(np.ceil(by+bh))))
                ww=x1-x0;hh=y1-y0;rx=int(rng.integers(0,W-ww+1));ry=int(rng.integers(0,H-hh+1))
                variants.update(bbox_keep=masked(x0,y0,x1,y1,True),bbox_drop=masked(x0,y0,x1,y1,False),
                                bbox_random_keep=masked(rx,ry,rx+ww,ry+hh,True),bbox_random_drop=masked(rx,ry,rx+ww,ry+hh,False))
            e=enc_images(list(variants.values()));s=score(e,w5);ok=s.argmax(1)==c
            mm=s[:,c,None]-s;mm[:,c]=np.inf;mm=mm.min(1)
            for j,k in enumerate(variants):
                buf.setdefault(k,[]).append(bool(ok[j]));margins.setdefault(k,[]).append(float(mm[j]-mm[0]));baseok.setdefault(k,[]).append(bool(ok[0]))
        for k,v in buf.items():
            v=np.array(v);o=np.array(baseok[k])
            add('E5',k,c,n=len(v),acc=float(v.mean()),margin_change=float(np.mean(margins[k])),
                harm=float((~v[o]).mean()) if o.any() else np.nan,rescue=float(v[~o].mean()) if (~o).any() else np.nan)
    if boxmap:status['E5']='CUB bbox masks and equal-area location controls if matched; bbox is not segmentation or causal background proof'
    write_csv(out/'class_audit.csv',rows);group_summary(rows,out)
    write_csv(out/'groups.csv',[dict(class_id=int(c),class_name=names[c],group=groups[c],rank_acc=float(rank[c])) for c in novel])
    (out/'metadata.json').write_text(json.dumps(dict(status=status,args=vars(a),base_alpha=alpha,base_alpha_grid=alphas.tolist(),base_losses=base_losses.tolist(),rank_indices=np.flatnonzero(rankmask).tolist(),audit_indices=np.flatnonzero(valmask).tolist()),indent=2))
    print(ds,'completed',status,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',default='ViT-B/16');p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--cluster-repeats',type=int,default=5)
    p.add_argument('--image-per-class',type=int,default=10);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true');p.add_argument('--output',default='output/mentor_mechanisms')
    a=p.parse_args()
    if a.repeats<1 or a.image_per_class<1 or a.cluster_repeats<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
