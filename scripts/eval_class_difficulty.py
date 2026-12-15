"""Offline class difficulty profiling. Run from repository root."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from PIL import Image, ImageFilter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,unit,sample_orders,make_bank,write_csv,DATASETS
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def run(ds,a):
    cfg=config(ds,a); dm=DatasetManager(cfg); z=features(dm,cfg,a)
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    C=len(t); B=len(dm.class_index_in_task[0]); rng=np.random.default_rng(a.seed)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    full=unit(np.stack([x[ty==c].mean(0) for c in range(C)]))
    device=torch.device(a.device); Q=torch.from_numpy(q).to(device)
    def score(b):return (Q@torch.from_numpy(b.astype(np.float32)).to(device).T).cpu().numpy()
    T=score(t); V=score(full)
    rows=[dict(class_id=c,class_name=dm.class_names[c],base=int(c<B)) for c in range(C)]
    def add(c,**kw):rows[c].update(kw)
    def acc(s,c):return float((s[y==c].argmax(1)==c).mean())
    for c in range(C):
        u=x[ty==c]; centered=u-u.mean(0)
        ev=np.linalg.svd(centered,compute_uv=False)**2
        p=ev/(ev.sum()+1e-12);p=p[p>0]
        add(c,variance=float(ev.sum()/len(u)),effective_rank=float(np.exp(-(p*np.log(p)).sum())),
            spectral_top1=float(p.max()),cohesion=float((u@full[c]).mean()),
            zero_acc=acc(T,c),full_visual_acc=acc(V,c),full_fusion_acc=acc((T+V)/2,c))
        for name,m in [('visual',full@full[c]),('text',t@t[c]),('cross',t@full[c])]:
            m=np.delete(m,c); s=np.sort(m)[::-1]
            add(c,**{name+'_nearest':float(s[0]),name+'_top5':float(s[:5].mean()),
                     name+'_density':float((m>s[0]-.02).mean())})
    history=[[] for _ in range(C)]
    for seed in range(a.seed,a.seed+a.repeats):
        order=sample_orders(ty,C,seed)
        for shot in (1,5,10,20,-1):
            b,_=make_bank(x,order,B,cfg.DATASET.NUM_BASE_SHOT,shot)
            S=score(b); F=(S+T)/2
            for c in range(B,C):
                mask=y==c; v=S[mask].argmax(1)==c; t_ok=T[mask].argmax(1)==c; f=F[mask].argmax(1)==c
                rival=F[mask].copy();rival[:,c]=-np.inf
                counts=np.bincount(rival.argmax(1),minlength=C); prob=counts[counts>0]/len(f)
                row=dict(seed=seed,shot=shot,class_id=c,acc=float(f.mean()),visual_acc=float(v.mean()),
                    proto_error=float(np.linalg.norm(b[c]-full[c])),coverage=float((x[ty==c]@b[c]).mean()),
                    complement=float((v^t_ok).mean()),fusion_harm=float(((v|t_ok)&~f).mean()),
                    fusion_rescue=float((~v&~t_ok&f).mean()),rival_entropy=float(-(prob*np.log(prob)).sum()),
                    rival_top1=float(prob.max()))
                # Fixed candidate count, random class order, base set held fixed.
                losses=[]
                for _ in range(5):
                    other=rng.permutation(np.delete(np.arange(B,C),c-B))
                    subset=np.r_[np.arange(B),c,other[:min(9,len(other))]]
                    early=(subset[F[mask][:,subset].argmax(1)]==c).mean()
                    losses.append(early-f.mean())
                row['expansion_loss']=float(np.mean(losses))
                history[c].append(row)
    write_csv(out/'support_trials.csv',[r for h in history for r in h])
    for c in range(B,C):
        h=history[c]; five=[r for r in h if r['shot']==5]
        split=len(five)//2
        add(c,group_acc=float(np.mean([r['acc'] for r in five[:split]])),
            validation_acc=float(np.mean([r['acc'] for r in five[split:]])),
            acc_std=float(np.std([r['acc'] for r in five])))
        for k in ('proto_error','coverage','complement','fusion_harm','fusion_rescue','rival_entropy','rival_top1','expansion_loss','visual_acc'):
            add(c,**{k:float(np.mean([r[k] for r in five[split:]]))})
        for shot in (1,5,10,20,-1):
            add(c,**{'acc_shot_'+str(shot):float(np.mean([r['acc'] for r in h if r['shot']==shot]))})
    # E3: prompt sensitivity, not a direct measure of semantic correctness.
    model=load_clip_to_cpu(cfg).float().eval().to(device)
    names=[n.replace('_',' ').replace('-',' ') for n in dm.class_names]
    prompts=['a photo of a {}.','a close-up photo of a {}.','an image of a {}.','a photo of the {}.']
    with torch.no_grad():
        banks=[]
        for p in prompts:
            tokens=clip.tokenize([p.format(n) for n in names])
            banks.append(torch.cat([torch.nn.functional.normalize(model.encode_text(b.to(device)),dim=-1).cpu() for b in tokens.split(a.batch)]).numpy())
    banks=np.stack(banks); scores=[score(b) for b in banks]
    for c in range(C):
        add(c,prompt_dispersion=float(1-np.linalg.norm(banks[:,c].mean(0))),
            prompt_acc_std=float(np.std([acc(s,c) for s in scores])),
            text_visual_agreement=float(t[c]@full[c]))
    del model
    # E6: observable image quality proxies, not object/occlusion labels.
    for c in range(C):
        idx=np.flatnonzero(ty==c); idx=rng.choice(idx,min(50,len(idx)),replace=False)
        vals=[]
        for i in idx:
            item=dm.train_data[i]
            im=Image.open(str(item)).convert('RGB') if isinstance(item,(str,np.str_,Path)) else Image.fromarray(item).convert('RGB')
            g=np.asarray(im.resize((128,128)).convert('L'),dtype=float)/255
            vals.append([g.std(),np.abs(np.diff(g,axis=0)).mean()+np.abs(np.diff(g,axis=1)).mean(),im.width*im.height])
        v=np.mean(vals,0);add(c,contrast=float(v[0]),edge_density=float(v[1]),image_pixels=float(v[2]))
    # E7 and object geometry: use CUB annotations if exact path mapping is available.
    status={'E1':'complete (spectral proxies; no multimodality test)','E2':'complete','E3':'partial: prompt sensitivity only','E4':'complete','E5':'complete','E6':'partial: image quality proxies','E7':'unavailable without matched annotations','E8':'complete: static candidate expansion only'}
    if ds=='cub200':
        candidates=list(Path(cfg.DATASET.ROOT).glob('**/attributes/image_attribute_labels.txt'))
        for ap in candidates:
            root=ap.parent.parent
            if not (root/'images.txt').exists():continue
            lookup={s.split(maxsplit=1)[1]:int(s.split()[0]) for s in (root/'images.txt').read_text().splitlines()}
            try: ids=np.array([lookup[str(p).split('/images/',1)[1]] for p in dm.train_data])
            except (KeyError,IndexError):continue
            ar=np.loadtxt(ap,usecols=(0,1,2,3),dtype=int)
            A=np.full((max(lookup.values())+1,312),np.nan)
            good=ar[:,3]>=3;A[ar[good,0],ar[good,1]-1]=ar[good,2]
            attrs=A[ids]; means=np.stack([np.nanmean(attrs[ty==c],0) for c in range(C)])
            for c in range(C):
                diff=np.nanmean(np.abs(means-means[c]),axis=1);diff[c]=np.inf;k=int(diff.argmin())
                d=np.abs(means[c]-means[k]); valid=np.isfinite(d)
                add(c,attribute_nearest_distance=float(diff[k]),attribute_stability=float(np.nanmean(np.abs(means[c]-.5)*2)),
                    distinctive_attribute_fraction=float((d[valid]>.5).mean()) if valid.any() else float('nan'))
            status['E7']='partial: training attribute uniqueness and stability; no local recognition intervention'
            break
    novel=rows[B:]; ranked=sorted(novel,key=lambda r:r['group_acc']); n=max(1,len(novel)//4)
    for r in novel:r['group']='hard' if r in ranked[:n] else 'easy' if r in ranked[-n:] else 'middle'
    summary=[]
    for key in sorted(set.intersection(*(set(r) for r in novel))):
        if key in ('class_id','base','group','class_name','group_acc'):continue
        try:
            v=np.array([float(r[key]) for r in novel]); target=np.array([r['validation_acc'] for r in novel])
        except (ValueError,TypeError):continue
        valid=np.isfinite(v)&np.isfinite(target)
        if valid.sum()<4:continue
        rho,p=spearmanr(v[valid],target[valid])
        summary.append(dict(metric=key,hard=float(np.nanmean([r[key] for r in ranked[:n]])),easy=float(np.nanmean([r[key] for r in ranked[-n:]])),rho=float(rho),p=float(p),n=int(valid.sum())))
    # Benjamini-Hochberg correction over finite tests.
    tests=sorted([r for r in summary if np.isfinite(r['p'])],key=lambda r:r['p']); adj=1.
    for i in range(len(tests)-1,-1,-1):
        adj=min(adj,tests[i]['p']*len(tests)/(i+1));tests[i]['q']=adj
    write_csv(out/'class_profiles.csv',rows);write_csv(out/'comparison.csv',summary)
    (out/'coverage.json').write_text(json.dumps(status,indent=2))
    print(ds,status,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',default='ViT-B/16');p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--repeats',type=int,default=10);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true');p.add_argument('--output',default='output/class_difficulty')
    a=p.parse_args()
    if a.repeats<4:p.error('At least four repeats required')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
