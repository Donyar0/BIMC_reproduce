"""E9-E14 extensions of eval_mentor_mechanisms.py.
Frozen CLIP for E9/E10/E11/E13/E14. E12 is an explicitly separate adapter experiment.
All novel full-train reference banks and annotated image interventions are offline oracles.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.cluster import KMeans
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config, features, sample_orders, make_bank, write_csv, DATASETS
from scripts.eval_mentor_mechanisms import norm
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def safe_mean(a):
    return float(np.mean(a)) if len(a) else float('nan')

def other_argmax(s,y):
    s=s.copy();s[np.arange(len(y)),y]=-np.inf
    return s.argmax(1)

def margin(s,y,k):
    i=np.arange(len(y));return s[i,y]-s[i,k]

def groups_and_splits(dm,x,ty,q,y,t,B,a,score):
    # Exact rank split/seed policy of E1-E8.
    rng=np.random.default_rng(a.seed);C=len(t)
    rankmask=np.zeros(len(y),bool)
    for c in range(C):
        ids=rng.permutation(np.flatnonzero(y==c))
        rankmask[ids[:len(ids)//2]]=True
    T=score(q,t);rank=np.zeros(C)
    for seed in range(a.seed,a.seed+3):
        b,_=make_bank(x,sample_orders(ty,C,seed),B,dm.cfg.DATASET.NUM_BASE_SHOT,5)
        ok=((score(q,b)+T)/2).argmax(1)==y
        rank+=np.array([ok[(y==c)&rankmask].mean() for c in range(C)])/3
    novel=np.arange(B,C);ordered=novel[np.argsort(rank[novel],kind='stable')];n=len(novel)//4
    group={int(c):('hard' if c in ordered[:n] else 'easy' if c in ordered[-n:] else 'middle') for c in novel}
    return rank,group,rankmask

def summarize(rows,out):
    result=[]
    variants=sorted(set((r['experiment'],r['variant']) for r in rows))
    for exp,var in variants:
        rr=[r for r in rows if r['experiment']==exp and r['variant']==var and r['group']!='base']
        if not rr:continue
        for key in sorted(set(k for r in rr for k in r)-{'experiment','variant','group','class_id','seed','rank_acc','n','session','test_index'}):
            by={}; groups={}; rank={}
            for r in rr:
                v=r.get(key)
                if isinstance(v,(int,float,np.number)) and np.isfinite(v):
                    c=r['class_id'];by.setdefault(c,[]).append(v);groups[c]=r['group'];rank[c]=r['rank_acc']
            by={c:np.mean(v) for c,v in by.items()}
            h=[v for c,v in by.items() if groups[c]=='hard'];e=[v for c,v in by.items() if groups[c]=='easy']
            if not h or not e:continue
            p=float(mannwhitneyu(h,e,alternative='two-sided').pvalue) if len(h)>1 and len(e)>1 else np.nan
            rho=float(spearmanr(list(by.values()),[rank[c] for c in by]).statistic) if len(by)>3 and np.std(list(by.values()))>0 and np.std([rank[c] for c in by])>0 else np.nan
            result.append(dict(experiment=exp,variant=var,metric=key,hard=safe_mean(h),easy=safe_mean(e),difference=safe_mean(h)-safe_mean(e),n_hard=len(h),n_easy=len(e),rho_rank=rho,p=p))
    tests=sorted([r for r in result if np.isfinite(r['p'])],key=lambda r:r['p']);last=1.
    for i in range(len(tests)-1,-1,-1):
        last=min(last,tests[i]['p']*len(tests)/(i+1));tests[i]['q_bh']=last
    write_csv(out/'comparison.csv',result)

def load_image(item):
    if isinstance(item,(str,np.str_,Path)):
        with Image.open(str(item)) as im:return im.convert('RGB')
    return Image.fromarray(item).convert('RGB')

def box_records(root):
    root=Path(root)/'CUB_200_2011'
    if not all((root/f).is_file() for f in ('images.txt','bounding_boxes.txt')):return {}
    paths={int(s.split(maxsplit=1)[0]):s.split(maxsplit=1)[1] for s in (root/'images.txt').read_text().splitlines()}
    return {paths[int(s.split()[0])]:tuple(map(float,s.split()[1:])) for s in (root/'bounding_boxes.txt').read_text().splitlines()}

def bbox(item,im,boxes):
    rel=str(item).split('/images/',1)[-1]
    if rel not in boxes:return None
    x,y,w,h=boxes[rel];W,H=im.size
    a=max(0,min(W-1,int(x)));b=max(0,min(H-1,int(y)))
    return a,b,min(W,max(a+1,int(np.ceil(x+w)))),min(H,max(b+1,int(np.ceil(y+h))))

def outside_crop(im,box):
    x0,y0,x1,y1=box;W,H=im.size
    rects=[(0,0,W,y0),(0,y1,W,H),(0,y0,x0,y1),(x1,y0,W,y1)]
    rect=max(rects,key=lambda r:(r[2]-r[0])*(r[3]-r[1]))
    if (rect[2]-rect[0])<4 or (rect[3]-rect[1])<4:return None
    return im.crop(rect)

class Adapter(nn.Module):
    def __init__(self,d,r):
        super().__init__();self.down=nn.Linear(d,r,bias=False);self.up=nn.Linear(r,d,bias=False)
        nn.init.normal_(self.down.weight,std=.02);nn.init.zeros_(self.up.weight)
    def forward(self,z):
        return F.normalize(z+self.up(self.down(z)),dim=-1)

def adapter_audit(dm,x,ty,q,y,t,B,rankmask,a,add,device):
    # Same fixed banks, same data/initialization/order, distinct loss choices.
    C,D=t.shape; X=torch.as_tensor(x,device=device); Q=torch.as_tensor(q,device=device)
    Y=torch.as_tensor(ty,device=device,dtype=torch.long);T=torch.as_tensor(t,device=device)
    audit=np.flatnonzero(~rankmask); qa=Q[audit];ya=y[audit]
    for seed in range(a.seed+3,a.seed+3+a.adapter_repeats):
        order=sample_orders(ty,C,seed);bank,picked=make_bank(x,order,B,dm.cfg.DATASET.NUM_BASE_SHOT,5)
        V=torch.as_tensor(bank,device=device)
        torch.manual_seed(seed);initial=Adapter(D,a.adapter_rank).state_dict()
        # Base training uses at most 32 samples/class. Banks are fixed; support loss includes
        # its own class bank. This is a controlled diagnostic, not a reproduction of a paper.
        base_ids=np.concatenate([idx[:32] for idx in order[:B]])
        for mode in ('joint','visual','text'):
            net=Adapter(D,a.adapter_rank).to(device);net.load_state_dict(initial)
            opt=torch.optim.AdamW(net.parameters(),lr=a.adapter_lr,weight_decay=0.)
            rng=np.random.default_rng(seed)
            def losses(ids,end):
                h=net(X[ids]);target=Y[ids]
                return F.cross_entropy(20*h@V[:end].T,target),F.cross_entropy(20*h@T[:end].T,target)
            def grad_stats(ids,end):
                lv,lt=losses(ids,end);params=tuple(net.parameters())
                gv=torch.cat([g.flatten() for g in torch.autograd.grad(lv,params,retain_graph=True)])
                gt=torch.cat([g.flatten() for g in torch.autograd.grad(lt,params)])
                nv=gv.norm();nt=gt.norm()
                return dict(grad_cos=float((gv@gt/(nv*nt).clamp_min(1e-12)).detach()),grad_visual_norm=float(nv),grad_text_norm=float(nt),
                    visual_loss=float(lv.detach()),text_loss=float(lt.detach()))
            for session,task in enumerate(dm.class_index_in_task):
                end=int(task[-1])+1
                ids=base_ids if session==0 else np.concatenate([picked[int(c)] for c in task])
                if session:
                    for c in task:
                        g=grad_stats(picked[int(c)],end)
                        add('E12',mode+'_entry',c,seed,session=session,**g)
                with torch.no_grad():
                    h=net(qa); pre=((h@V[:end].T+h@T[:end].T)/2).argmax(1).cpu().numpy()
                for ep in range(a.adapter_base_epochs if session==0 else a.adapter_inc_epochs):
                    for batch in np.array_split(rng.permutation(ids),max(1,int(np.ceil(len(ids)/64)))):
                        opt.zero_grad();lv,lt=losses(batch,end)
                        loss=(lv+lt)/2 if mode=='joint' else lv if mode=='visual' else lt
                        loss.backward();opt.step()
                if session:
                    for c in task:
                        g=grad_stats(picked[int(c)],end)
                        add('E12',mode+'_exit',c,seed,session=session,**g)
                with torch.no_grad():
                    h=net(qa);sv=h@V[:end].T;st=h@T[:end].T
                    v=sv.argmax(1).cpu().numpy();tt=st.argmax(1).cpu().numpy();f=((sv+st)/2).argmax(1).cpu().numpy()
                for c in range(end):
                    mask=ya==c
                    add('E12',mode+'_session'+str(session),c,seed,session=session,n=int(mask.sum()),
                        pre_acc=safe_mean(pre[mask]==c),acc=safe_mean(f[mask]==c),
                        visual_acc=safe_mean(v[mask]==c),text_acc=safe_mean(tt[mask]==c),
                        loss_of_pre_correct=safe_mean(f[mask&(pre==c)]!=c))
            print('E12',mode,'seed',seed,'done',flush=True)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);z=features(dm,cfg,a)
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        def csv_order(s):
            with open(Path(dm.root)/'miniimagenet'/'split'/(s+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert csv_order('train')==csv_order('test'),'miniImageNet label mapping mismatch'
    C,D=t.shape;B=len(dm.class_index_in_task[0]);novel=np.arange(B,C)
    rng=np.random.default_rng(a.seed+777);device=torch.device(a.device);out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    def score(q,b):
        return (torch.as_tensor(q,dtype=torch.float32,device=device)@torch.as_tensor(b,dtype=torch.float32,device=device).T).cpu().numpy()
    rank,groups,rankmask=groups_and_splits(dm,x,ty,q,y,t,B,a,score)
    audit=~rankmask;qv=q[audit];yv=y[audit];ids_a=np.flatnonzero(audit)
    rows=[];samples=[];pairs=[]
    def add(e,v,c,seed=0,**kw):
        rows.append(dict(experiment=e,variant=v,class_id=int(c),group=groups.get(int(c),'base'),rank_acc=float(rank[c]),seed=seed,**kw))
    status={e:'not requested' for e in ('E9','E10','E11','E12','E13','E14')}
    selected=set(a.experiments);full=norm(np.stack([x[ty==c].mean(0) for c in range(C)]))
    near=full@full.T;np.fill_diagonal(near,-np.inf);fixed=near.argmax(1)
    # E9: NC-inspired geometry, not evidence that CLIP training reaches neural collapse.
    if 'E9' in selected:
        for seed in range(a.seed+3,a.seed+3+a.repeats):
            for shot in (1,5,10,20,-1):
                b,_=make_bank(x,sample_orders(ty,C,seed),B,cfg.DATASET.NUM_BASE_SHOT,shot)
                for name,bank in [('visual',b),('text',t),('fusion',(b+t)/2)]:
                    # NC2 is a global property; row-wise deviation is a descriptive class metric.
                    centered=norm(bank-bank.mean(0));G=centered@centered.T
                    nn=G.copy();np.fill_diagonal(nn,-np.inf)
                    for c in range(C):
                        others=np.arange(C)!=c;off=G[c,others]
                        neigh=np.argsort(nn[c])[-min(8,C-1):]
                        mat=centered[np.r_[c,neigh]];s=np.linalg.svd(mat,compute_uv=False)**2
                        p=s/max(s.sum(),1e-12);p=p[p>0]
                        u=x[ty==c];dev=u-u.mean(0);trace=float(np.mean(np.sum(dev**2,axis=1)))
                        direction=norm((bank[c]-bank[fixed[c]])[None])[0]
                        along=float(np.mean((dev@direction)**2))
                        between=float(np.mean(np.sum((bank[c]-bank[others])**2,axis=1)))
                        add('E9',f'{name}_{shot}',c,seed,etf_row_rmse=float(np.sqrt(np.mean((off+1/(C-1))**2))),
                            centered_nearest=float(off.max()),local_effective_rank=float(np.exp(-(p*np.log(p)).sum())),
                            within_trace=trace,within_between_ratio=trace/max(between,1e-12),
                            rival_direction_variance=along,rival_variance_fraction=along/max(trace,1e-12),
                            directional_anisotropy=along/max(trace/D,1e-12))
        status['E9']='NC-inspired centered Gram and class covariance direction, full TRAIN fixed rivals; NC not claimed'
        print(ds,'E9 done',flush=True)
    # E13: hubness on audit queries, incoming false attraction vs outgoing victimhood.
    if 'E13' in selected:
        # Balanced, base-only reference queries not included in novel prototypes.
        refs=np.concatenate([rng.choice(np.flatnonzero(ty==c),min(64,np.sum(ty==c)),replace=False) for c in range(B)])
        for seed in range(a.seed+3,a.seed+3+a.repeats):
            for shot in (1,5,10,20,-1):
                b,_=make_bank(x,sample_orders(ty,C,seed),B,cfg.DATASET.NUM_BASE_SHOT,shot)
                for name,bank in [('visual',b),('text',t),('fusion',(b+t)/2)]:
                    S=score(qv,bank);R=score(x[refs],bank)
                    # Exclude each reference query's own class when estimating attraction bias.
                    R[np.arange(len(refs)),ty[refs]]=np.nan
                    bias=np.nanmean(R,axis=0)
                    for session,task in enumerate(dm.class_index_in_task):
                        end=int(task[-1])+1;mask=yv<end;yy=yv[mask];ss=S[mask,:end]
                        for variant,ss in [('raw',ss),('base_centered',ss-bias[:end])]:
                            pred=ss.argmax(1);false=pred!=yy
                            tmp=ss.copy();tmp[np.arange(len(yy)),yy]=-np.inf
                            top=np.argsort(tmp,axis=1)[:,-min(5,end-1):]
                            counts=np.bincount(pred[false],minlength=end);topcounts=np.bincount(top.ravel(),minlength=end)
                            for c in range(end):
                                own=yy==c;other=~own;wrong=own&false
                                add('E13',f'{name}_{shot}_s{session}_{variant}',c,seed,n=int(own.sum()),session=session,
                                    acc=safe_mean(pred[own]==c),false_incoming_rate=float(counts[c]/max(other.sum(),1)),
                                    incoming_from_novel=float(np.sum((pred==c)&false&(yy>=B))/max(np.sum(other&(yy>=B)),1)),
                                    incoming_from_base=float(np.sum((pred==c)&false&(yy<B))/max(np.sum(other&(yy<B)),1)),
                                    false_top5_incoming_rate=float(topcounts[c]/max(other.sum(),1)),base_ref_attraction=float(bias[c]),
                                    wrong_to_base=safe_mean(pred[wrong]<B) if c>=B else np.nan,
                                    mean_wrong_best=safe_mean(tmp[own].max(1)))
                            # Compact directed error edges (raw only); no test correction tuning.
                            if variant=='raw' and shot in (5,-1) and name in ('visual','text','fusion'):
                                cm=np.bincount(yy[false]*end+pred[false],minlength=end*end).reshape(end,end)
                                for c,k in zip(*np.nonzero(cm)):
                                    pairs.append(dict(seed=seed,shot=shot,session=session,modality=name,source=int(c),target=int(k),count=int(cm[c,k])))
        status['E13']='false incoming top1/top5; source-target edges; base-train mean subtraction diagnostic (novel and base own reference excluded where applicable)'
        print(ds,'E13 done',flush=True)
    if 'E12' in selected:
        adapter_audit(dm,x,ty,q,y,t,B,rankmask,a,add,device)
        status['E12']='separate trainable shared residual adapter, fixed banks, no replay; support used in own visual prototype; not cause of frozen baseline'
    if selected.intersection({'E10','E11','E14'}):
        model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
        @torch.inference_mode()
        def enc_text(strings):
            tok=clip.tokenize(strings,truncate=True)
            raw=torch.cat([model.encode_text(u.to(device)).float().cpu() for u in tok.split(a.batch)])
            return F.normalize(raw,dim=-1).numpy(),raw.norm(dim=-1).numpy()
        @torch.inference_mode()
        def enc_images(images):
            inp=torch.stack([dm.test_transform(im) for im in images]).to(device)
            return F.normalize(model.encode_image(inp).float(),dim=-1).cpu().numpy()
        names=[s.replace('_',' ').replace('-',' ') for s in dm.class_names]
        bank5,_=make_bank(x,sample_orders(ty,C,a.seed+3),B,cfg.DATASET.NUM_BASE_SHOT,5)
        vscore=score(qv,bank5);tscore=score(qv,t)
        if 'E11' in selected:
            # Domain cue vs matched generic wording, not a verified ambiguity measure.
            domain='bird' if ds=='cub200' else 'visual category'
            templates={'name':'a photo of a {}.','generic_context':'a photo of the thing called {}.',
                       'domain_context':'a photo of the '+domain+' called {}.','photo_context':'a clear photograph of a {}.'}
            # Exploratory aliases inspired by earlier diagnostics; not confirmatory or exhaustive.
            aliases={'geococcyx':'roadrunner','sayornis':'phoebe bird','artic tern':'arctic tern',
                     'whip poor will':'whip-poor-will','chuck will widow':"chuck-will's-widow"} if ds=='cub200' else {}
            if a.alias_json:
                obj=json.loads(Path(a.alias_json).read_text());aliases.update({k.lower():v for k,v in obj.get(ds,{}).items()})
            variants={key:[fmt.format(n) for n in names] for key,fmt in templates.items()}
            variants['alias']=[templates['name'].format(aliases.get(n.lower(),n)) for n in names]
            coverage=[]
            # Fit two clusters on a fixed equal-size train subset, measure distinct held-out
            # subcluster matching to text. This is a geometry proxy, not semantic labels.
            cluster_eval={}
            count=min(24,min(np.sum(ty==c) for c in range(C)))
            count=count//2*2
            for c in range(C):
                ix=np.random.default_rng(np.random.SeedSequence([a.seed,c,112])).choice(np.flatnonzero(ty==c),count,replace=False)
                tr,va=x[ix[:count//2]],x[ix[count//2:]]
                km=KMeans(n_clusters=2,n_init=10,random_state=a.seed).fit(tr)
                labs=km.predict(va)
                cluster_eval[c]=(va,labs)
            for key,strings in variants.items():
                bt,raw=enc_text(strings);s=score(qv,bt);f=(s+vscore)/2
                for c in range(C):
                    ii=yv==c;u=x[ty==c]
                    va,labs=cluster_eval[c];m=va@bt[c]
                    sub=[m[labs==j].mean() for j in (0,1) if np.sum(labs==j)>=2]
                    add('E11',key,c,n=int(ii.sum()),text_acc=safe_mean(s[ii].argmax(1)==c),fusion_acc=safe_mean(f[ii].argmax(1)==c),
                        text_raw_norm=float(raw[c]),prompt_drift=float(1-bt[c]@t[c]),
                        heldout_subcluster_gap=float(abs(sub[0]-sub[1])) if len(sub)==2 else np.nan,
                        train_match=float(np.mean(u@bt[c])),train_match_std=float(np.std(u@bt[c])),
                        fixed_rival_margin=float(np.mean(u@(bt[c]-bt[fixed[c]]))))
                    if key=='alias' and names[c].lower() in aliases:
                        add('E11','alias_changed_only',c,text_acc=safe_mean(s[ii].argmax(1)==c),
                            name_text_acc=safe_mean(tscore[ii].argmax(1)==c),fusion_acc=safe_mean(f[ii].argmax(1)==c),
                            name_fusion_acc=safe_mean(((tscore[ii]+vscore[ii])/2).argmax(1)==c))
                    coverage.append(dict(variant=key,class_id=c,class_name=names[c],prompt=strings[c]))
            write_csv(out/'prompt_manifest.csv',coverage)
            status['E11']='context and exploratory alias intervention; raw text norm; heldout train subcluster match gap (not proof of ambiguity or semantic truth)'
            print(ds,'E11 done',flush=True)
        # Choose same audit samples for E10/E14; deterministic and class balanced.
        chosen={c:rng.choice(np.flatnonzero((y==c)&audit),min(a.image_per_class,np.sum((y==c)&audit)),replace=False) for c in novel}
        if 'E10' in selected:
            boxes=box_records(cfg.DATASET.ROOT) if ds=='cub200' else {}
            if not boxes:
                status['E10']='skipped: no verified bbox annotation; prior E5 location masks are not background replacements'
            else:
                # Donor exterior patch cache. Only train images used as donors.
                donor_cache={}
                def donor(c):
                    if c not in donor_cache:
                        crops=[]
                        for idx in rng.permutation(np.flatnonzero(ty==c))[:20]:
                            im=load_image(dm.train_data[idx]);bb=bbox(dm.train_data[idx],im,boxes)
                            crop=outside_crop(im,bb) if bb else None
                            if crop is not None:crops.append(crop)
                            if len(crops)>=4:break
                        donor_cache[c]=crops
                    crops=donor_cache[c]
                    return crops[int(rng.integers(len(crops)))] if crops else None
                for c in novel:
                    for i in chosen[c]:
                        item=dm.test_data[i];im=load_image(item);bb=bbox(item,im,boxes)
                        if bb is None:continue
                        selfcrop=outside_crop(im,bb);rand=int(rng.choice([j for j in range(C) if j not in (c,fixed[c])]))
                        crops={'self_background':selfcrop,'same_class_background':donor(int(c)),
                               'rival_background':donor(int(fixed[c])),'random_background':donor(rand)}
                        variants={'original':im}
                        for key,crop in crops.items():
                            if crop is None:continue
                            bg=crop.resize(im.size,getattr(Image,'Resampling',Image).BICUBIC);bg.paste(im.crop(bb),(bb[0],bb[1]));variants[key]=bg
                        emb=enc_images(list(variants.values()))
                        for mod,bank in [('visual',bank5),('text',t),('fusion',(bank5+t)/2)]:
                            s=score(emb,bank);p=s.argmax(1);k=other_argmax(s[:1],np.array([c]))[0]
                            m=s[:,c]-s[:,k]
                            for j,key in enumerate(variants):
                                add('E10',mod+'_'+key,c,n=1,test_index=int(i),acc=float(p[j]==c),original_acc=float(p[0]==c),
                                    harm_if_original_correct=float(p[j]!=c) if p[0]==c else np.nan,
                                    margin_change=float(m[j]-m[0]),rival_score_change=float(s[j,k]-s[0,k]))
                status['E10']='CUB bbox exterior crop replacements, same/random/rival/self donor controls; bbox contains background and compositing artifacts'
            print(ds,'E10',status['E10'],flush=True)
        if 'E14' in selected:
            # Gradient x normalized input for class-pair MARGIN, not transformer attention.
            # Use actual ViT patch size and validate CLS against cached inference.
            patch=int(model.visual.conv1.kernel_size[0]);Wv=torch.as_tensor(bank5,device=device);Wt=torch.as_tensor(t,device=device)
            for c in novel:
                for i in chosen[c]:
                    im=load_image(dm.test_data[i]);inp=dm.test_transform(im).unsqueeze(0).to(device).requires_grad_(True)
                    raw=model.encode_image(inp).float();zz=F.normalize(raw,dim=-1)
                    if float((zz.detach().cpu().numpy()[0]@q[i]))<.999:raise RuntimeError('E14 cache image/feature mismatch')
                    sv=(zz@Wv.T)[0];st=(zz@Wt.T)[0];f=(sv+st)/2
                    rival=int(other_argmax(f.detach().cpu().numpy()[None],np.array([c]))[0])
                    for kind,k in [('actual_rival',rival),('fixed_train_rival',int(fixed[c]))]:
                        mv=sv[c]-sv[k];mt=st[c]-st[k]
                        gv=torch.autograd.grad(mv,inp,retain_graph=True)[0];gt=torch.autograd.grad(mt,inp,retain_graph=True)[0]
                        def patchmap(g):
                            a0=(g*inp).sum(1,keepdim=True)
                            return F.avg_pool2d(a0,patch,stride=patch).flatten().detach().cpu().numpy()
                        vmap=patchmap(gv);tmap=patchmap(gt);P=len(vmap);K=max(1,int(np.ceil(.1*P)))
                        vi=np.argsort(vmap)[-K:];ti=np.argsort(tmap)[-K:];ri=rng.choice(P,K,replace=False)
                        union=len(set(vi)|set(ti));inter=len(set(vi)&set(ti))
                        variants=[inp.detach()]
                        for select in (vi,ti,ri):
                            z0=inp.detach().clone();width=inp.shape[-1]//patch
                            for idx in select:
                                yy=int(idx)//width;xx=int(idx)%width
                                z0[:,:,yy*patch:(yy+1)*patch,xx*patch:(xx+1)*patch]=0
                            variants.append(z0)
                        with torch.no_grad():
                            ee=F.normalize(model.encode_image(torch.cat(variants)).float(),dim=-1)
                            vs=(ee@Wv.T).cpu().numpy();ts=(ee@Wt.T).cpu().numpy()
                        basef=(vs[0]+ts[0])/2;baseok=int(basef.argmax()==c)
                        add('E14',kind,c,n=1,test_index=int(i),top_patch_iou=float(inter/max(union,1)),
                            attribution_cos=float(vmap@tmap/max(np.linalg.norm(vmap)*np.linalg.norm(tmap),1e-12)),
                            image_raw_norm=float(raw.detach().norm()),opposite_patch_fraction=float(np.mean(vmap*tmap<0)),
                            original_acc=float(baseok))
                        for j,lab in enumerate(('original','visual_top_drop','text_top_drop','random_drop')):
                            vv=vs[j,c]-vs[j,k];tt=ts[j,c]-ts[j,k];fs=(vs[j]+ts[j])/2
                            add('E14',kind+'_'+lab,c,n=1,test_index=int(i),acc=float(fs.argmax()==c),
                                harm_if_original_correct=float(fs.argmax()!=c) if baseok else np.nan,
                                visual_margin_change=float(vv-(vs[0,c]-vs[0,k])),
                                text_margin_change=float(tt-(ts[0,c]-ts[0,k])))
                        samples.append(dict(test_index=int(i),class_id=int(c),rival=k,kind=kind,patch_size=patch,
                            visual_top=' '.join(map(str,vi)),text_top=' '.join(map(str,ti)),random_top=' '.join(map(str,ri))))
                    del inp,raw,zz,sv,st,f,gv,gt,mv,mt
            status['E14']='gradient x input on pairwise margin, actual/fixed rival; matched 10% patch deletion; not direct cross-attention'
            print(ds,'E14 done',flush=True)
    write_csv(out/'class_audit.csv',rows);summarize(rows,out)
    write_csv(out/'hub_edges.csv',pairs);write_csv(out/'patch_indices.csv',samples)
    write_csv(out/'groups.csv',[dict(class_id=int(c),class_name=dm.class_names[c],group=groups[c],rank_acc=float(rank[c])) for c in novel])
    (out/'metadata.json').write_text(json.dumps(dict(status=status,args=vars(a),rank_indices=np.flatnonzero(rankmask).tolist(),audit_indices=ids_a.tolist(),fixed_train_rivals=fixed.tolist()),indent=2))
    print(ds,status,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',default='ViT-B/16');p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--image-per-class',type=int,default=6)
    p.add_argument('--adapter-repeats',type=int,default=2);p.add_argument('--adapter-rank',type=int,default=16)
    p.add_argument('--adapter-lr',type=float,default=.001);p.add_argument('--adapter-base-epochs',type=int,default=5)
    p.add_argument('--adapter-inc-epochs',type=int,default=5);p.add_argument('--alias-json',default=None)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/mentor_extended');p.add_argument('--experiments',nargs='+',choices=('E9','E10','E11','E12','E13','E14'),default=['E9','E10','E11','E12','E13','E14'])
    a=p.parse_args()
    if a.dataset=='all' and a.data_root:p.error('--data-root requires a single dataset')
    if min(a.repeats,a.image_per_class,a.adapter_repeats,a.adapter_rank,a.adapter_base_epochs,a.adapter_inc_epochs)<1:p.error('positive counts required')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
