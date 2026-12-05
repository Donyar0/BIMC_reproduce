"""Fixed task dictionary (M1 front end), formal three-dataset FSCIL.
D0: original 10k SpLiCE; Dsize: suffix of same vocabulary, matched K;
Dtask: domain visual phrases + cleaned clauses from BASE descriptions only.
All atoms use same frozen CLIP encoder and fixed original text centering.
Class descriptions are reused from existing BiMC JSON, not regenerated here.
No future descriptions enter dictionary construction or shared fitting.
M2 uses ordinary full-base LOO training, never pseudo-incremental episodes.
M1 shrinkage (old V0) is a separate control, not a new reliability method.
"""
import argparse, hashlib, json, re, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb, fit_prior, complete_bank
from eval_splice_fscil_m2_base import fit_base, base_means

# Domain phrase inventory authored for this experiment; no future class names.
COMMON = """red|orange|yellow|green|blue|purple|pink|brown|black|white|gray|cream|golden|silver|dark color|pale color|bright color|two tone color|multicolored|round shape|oval shape|square shape|rectangular shape|triangular shape|cylindrical shape|spherical shape|flat shape|curved shape|elongated shape|tapered shape|irregular shape|symmetrical shape|asymmetrical shape|pointed tip|rounded tip|sharp edge|smooth edge|thick body|slender body|compact body|wide body|long body|short body|smooth surface|rough surface|shiny surface|matte surface|glossy surface|reflective surface|transparent surface|translucent surface|soft texture|hard texture|grainy texture|bumpy texture|fuzzy texture|ribbed texture|wrinkled texture|striped pattern|spotted pattern|speckled pattern|mottled pattern|solid color|patchy pattern|checkered pattern|dotted pattern|fine lines|dark markings|light markings|contrasting colors|small object|large object|thin layer|thick layer|long narrow structure|short broad structure"""
OBJECT = """metal surface|wood grain|plastic surface|glass surface|rubber surface|fabric texture|leather texture|stone texture|paper surface|ceramic surface|woven fibers|mesh pattern|metal frame|wooden frame|circular wheel|rubber tire|spokes|handlebar|door panel|window frame|flat roof|curved roof|long handle|short handle|hollow container|open top|closed lid|narrow neck|wide opening|flat base|raised base|hinged lid|sharp blade|pointed end|metal shaft|circular opening|rectangular opening|buttons|switches|knobs|cables|thin wires|flat screen|long legs|short legs|four legs|two legs|webbed feet|clawed feet|pointed ears|rounded ears|long ears|short ears|large eyes|small eyes|wide mouth|narrow muzzle|long snout|short snout|long tail|short tail|bushy tail|curled tail|striped fur|spotted fur|smooth fur|dense fur|coarse hair|soft fur|scaly skin|smooth skin|rough skin|feathered wings|long wings|short wings|thin antennae|segmented body|jointed legs|hard shell|soft body|pointed beak|curved beak|flat beak|broad fins|long fins|thin petals|broad petals|clustered petals|green leaves|broad leaves|needle like leaves|serrated leaves|smooth leaves|woody stem|thin stem|thick trunk|branching stems|round fruit|oval fruit|smooth peel|rough peel|segmented surface|visible seeds|layered structure|clustered structure|long neck|short neck|upright posture|horizontal posture|arched back|rounded back|muscular body|slender limbs|large paws|small paws|large head|small head|flat face|elongated face|dark eyes|light eyes|dark nose|white belly|dark back|light underside|dark upper surface"""
BIRD = """plumage|breast feathers|belly feathers|wing feathers|tail feathers|head feathers|crown feathers|back feathers|throat feathers|neck feathers|rump feathers|flank feathers|undertail coverts|wing coverts|primary feathers|secondary feathers|eye ring|eye stripe|eyebrow stripe|facial mask|cheek patch|wing bar|wing patch|tail band|neck collar|breast band|speckled breast|streaked breast|barred wings|striped wings|spotted wings|mottled back|streaked back|plain plumage|iridescent plumage|glossy plumage|dark cap|pale crown|raised crest|flat crown|long bill|short bill|thin bill|thick bill|conical bill|hooked bill|straight bill|curved bill|downcurved bill|upturned bill|pointed bill|broad bill|flat bill|dark bill tip|pale bill base|long tail|short tail|forked tail|rounded tail|square tail|notched tail|wedge shaped tail|pointed tail|long narrow wings|broad rounded wings|pointed wings|short wings|long neck|short neck|round head|large head|small head|slender body|stocky body|compact body|long legs|short legs|thin legs|thick legs|webbed feet|sharp talons|perching toes|upright posture|horizontal posture|curved neck|long wingspan|small wingspan"""
COLORS="black white gray brown chestnut reddish orange yellow olive green blue buff cream tan pink".split()
PARTS="crown throat breast belly back wings tail rump cheeks flanks bill legs feet".split()

def domain_words(dataset):
    items=(COMMON+'|'+(BIRD if dataset=='cub200' else OBJECT)).split('|')
    if dataset=='cub200':
        items += [f'{color} {part}' for color in COLORS for part in PARTS]
    return items

def canon(s):
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()

def load_descriptions(path):
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(obj,dict):raise ValueError('Expected class->description list')
    result={}
    for key,val in obj.items():
        k=canon(key)
        if k in result:raise ValueError('Ambiguous normalized description key '+k)
        if not isinstance(val,list) or not all(isinstance(s,str) for s in val):
            raise ValueError('Invalid descriptions for '+key)
        result[k]=[s.strip() for s in val if s.strip()]
    return result

def descriptions_for(names,table):
    out=[]
    for name in names:
        k=canon(name)
        if not table.get(k):raise ValueError('Missing class description: '+name)
        out.append(list(dict.fromkeys(table[k])))
    return out

def base_atoms(dataset,names,descriptions):
    # Deterministic phrase extraction from existing generated sentences.
    # Remove the class name and introductory boilerplate; retain visual clauses.
    # This is a lightweight heuristic, not a new LLM generation or visual validation.
    atoms=set(domain_words(dataset))
    sources={a:'domain' for a in atoms}
    bad=re.compile(r'\b(habitat|nest|migrate|migration|diet|feed|feeding|eating|breeding|species|endangered|threatened|lifestyle|behavior|behaviour|lifespan|years|inches|centimeters|kilograms|meters|feet in length|found in|known to|typically found|often seen|photo|pictured|identifying characteristics|identification characteristics|can be used|used for|designed to)\b')
    for name,ds in zip(names,descriptions):
        cls=canon(name)
        for sent in ds:
            s=sent.lower().replace('_',' ').replace('-',' ')
            s=re.sub(r'\b'+re.escape(cls)+r's?\b',' ',s)
            s=re.sub(r"^\s*(a|an|the)\s+","",s)
            s=re.sub(r'^\s*(which|that)?\s*(has|have|is|are|with|features|having|typically has|usually has)\s+','',s)
            for part in re.split(r'[,;:.]|\band\b|\bwith\b|\bfeaturing\b',s):
                p=canon(part)
                p=re.sub(r'^(a|an|the|its|it has|has|have|is|are|usually|typically|often)\s+','',p)
                if not 2<=len(p.split())<=10 or re.search(r'\d',p) or bad.search(p):continue
                if cls and re.search(r'\b'+re.escape(cls)+r'\b',p):continue
                if p not in sources:sources[p]='base_description'
                atoms.add(p)
    return sorted(atoms),sources

@torch.inference_mode()
def encode(model,texts,args):
    import models.clip.clip as clip
    chunks=[]
    for i in range(0,len(texts),args.batch):
        tok=clip.tokenize(texts[i:i+args.batch],truncate=True).to(args.device)
        chunks.append(F.normalize(model.encode_text(tok).float(),dim=1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)

def encode_cached(model,texts,args,root,tag):
    key=hashlib.sha256(json.dumps([texts,args.backbone,'fp32-v1'],ensure_ascii=False).encode()).hexdigest()[:24]
    p=root/(tag+'_'+key+'.npz')
    if p.exists():
        with np.load(p,allow_pickle=False) as z:r=z['features']
    else:
        r=encode(model,texts,args);root.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p,features=r)
    if r.shape!=(len(texts),512):raise ValueError('Text feature cache mismatch')
    return r

def desc_features(model,ds,args,root):
    flat=[s for d in ds for s in d];r=encode_cached(model,flat,args,root,'desc')
    cuts=np.r_[0,np.cumsum([len(d) for d in ds])]
    return unit(np.stack([r[cuts[i]:cuts[i+1]].mean(0) for i in range(len(ds))]))

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL split')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    z=features(dm,cfg,args);ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature labels mismatch')
    picked=support_indices(dm,args.seed)
    for c,ix in enumerate(picked):
        if not np.all(ty[ix]==c) or len(ix)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(i) for i in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));del z
    fp=fingerprint(dm,cfg)
    root=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True)
    np.savez_compressed(root/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    D0,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    table=load_descriptions(cfg.DATASET.GPT_PATH)
    # Only these base rows contribute to dictionary construction.
    names=list(dm.class_names)
    base_ds=descriptions_for(names[:base],table)
    atoms,sources=base_atoms(dataset,names[:base],base_ds)
    K=len(atoms)
    if not 2<=K<=len(words):raise ValueError(f'Task dictionary size {K} outside control range')
    from models.bimc import load_clip_to_cpu
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    tc=Path(args.text_cache)/dataset
    raw_atoms=encode_cached(model,atoms,args,tc,'atoms')
    Dtask=unit(raw_atoms-mt).astype(np.float32)
    # Match the exact vocabulary suffix convention of D0. Same centering.
    dictionaries={'D0':(D0,words),'Dsize':(D0[-K:].copy(),words[-K:]),'Dtask':(Dtask,atoms)}
    assert len(Dtask)==K
    (root/'task_atoms.json').write_text(json.dumps([{'phrase':a,'source':sources[a]} for a in atoms],indent=2))
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,class_names=names,task_classes=[t.tolist() for t in tasks],
        support_counts=[len(i) for i in picked],dictionary_sizes={k:len(v[0]) for k,v in dictionaries.items()},
        dictionary_sources={k:sum(s==k for s in sources.values()) for k in ('domain','base_description')},
        note='Task vocabulary is domain phrase inventory plus deterministic cleaned clauses from existing base descriptions; no new LLM call. No future descriptions or images used to build dictionaries. Shared fixed centering from original SpLiCE. Matched suffix is one size control, not exhaustive random control. E2/M2 visual-only isolate dictionary front end; M1M2 adds unchanged V0 shrinkage with per-session existing description mean as text prior. No official test fitting; M3 disabled.')
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    cache=Path(args.formal_cache)/dataset
    # Precompute only frozen per-class text vectors, each session separately.
    # Only session-0 vectors enter any shared fitting. Later rows used on arrival.
    # Physical precomputation does not change the session visibility rule.
    desc=[]
    for ids in tasks:desc.append(desc_features(model,descriptions_for([names[c] for c in ids],table),args,tc))
    del model
    if dev.type=='cuda':torch.cuda.empty_cache()
    dtext=np.concatenate(desc)
    rawbank=np.stack([unit(raw[groups[c]].mean(0,keepdims=True))[0] for c in range(C)])
    e0=test@rawbank.T;textscores=test@dtext.T
    rows=[];cohorts=[];summary=[];preds={};diags={};training=[]
    def record(name,t,s,ix):
        yy=y[ix];pr=s.argmax(1);ok=pr==yy
        ar=np.arange(len(yy));other=s.copy();other[ar,yy]=-np.inf
        margin=s[ar,yy]-other.max(1)
        prev=int(ends[t-1]) if t else 0
        for group,mask in [('all',np.ones(len(yy),bool)),('base',yy<base),('novel',yy>=base),('current',yy>=prev),('previous',yy<prev)]:
            if mask.any():rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
        for j in range(t+1):
            mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
            cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        preds[f'{name}_s{t}']=pr.astype(np.int16)
        return float(100*ok.mean())
    def finish(name,acc):
        row=dict(dataset=dataset,seed=args.seed,method=name,final=acc[-1],avg=float(np.mean(acc)),session_acc=json.dumps(acc))
        summary.append(row);print(row,flush=True)
    for name,s in [('E0',e0),('LLM_text_raw',textscores)]:
        finish(name,[record(name,t,s[y<end,:end],np.flatnonzero(y<end)) for t,end in enumerate(ends)])
    for tag,(D,vocab) in dictionaries.items():
        Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
        # Use exact same feature/solver cache key as V0 for D0.
        A,zero,db=get_coeff(unit(raw[:cuts[base]]-mi),D,args,cache,'base',fp)
        T0,tz0,td0=get_coeff(unit(desc[0]-mt),D,args,cache,'desc_base',fp)
        T=dense(T0,np.arange(base),dev)
        prior=fit_prior(A,groups[:base],T,dev,~tz0)
        w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
        training.extend(dict(dictionary=tag,**r) for r in logs)
        np.savez_compressed(root/(tag+'_weights.npz'),w=w.cpu().numpy(),D=D,words=np.asarray(vocab),
            offset=prior[0].cpu().numpy(),v=prior[1].cpu().numpy(),tau=prior[2].cpu().numpy())
        Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
        diags[tag]={'base':db,'desc_base':td0,'test':dq}
        weights={0:torch.ones(len(D),device=dev),1:w}
        qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
        # Zero reconstruction is recorded, not dropped; ties receive ordinary argmax.
        # Raw text baseline separately shows information lost in sparse projection.
        recon=np.asarray(Q@D)
        cos=(recon*unit(test-mi)).sum(1)
        diags[tag]['test_reconstruction_cos_mean']=float(cos.mean())
        bank={};acc={k:[] for k in ('E2','M2','M1M2','text_attr')}
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            if t==0:At=A;tt=T;valid=~tz0
            else:
                At,zz,dd=get_coeff(unit(raw[i0:i1]-mi),D,args,cache,f'session{t}',fp)
                Ts,tz,td=get_coeff(unit(desc[t]-mt),D,args,cache,f'desc_session{t}',fp)
                tt=dense(Ts,np.arange(len(ids)),dev);valid=~tz
                diags[tag][f'session{t}']=dd;diags[tag][f'desc_session{t}']=td
            local=[groups[c]-i0 for c in ids]
            b=base_means(At,local,dev)
            n=torch.as_tensor([len(ix) for ix in local],device=dev,dtype=torch.float32)[:,None]
            bt=complete_bank(b,tt,n,prior,torch.as_tensor(valid,device=dev),True)
            # M1 shrink remains a separate legacy control. No adaptation or fusion.
            ps={'E2':emb(b,Dt,weights[0],strict=True),'M2':emb(b,Dt,w,strict=True),
                'M1M2':emb(bt,Dt,w,strict=True),'text_attr':emb(tt,Dt,w)}
            end=int(ends[t]);ix=np.flatnonzero(y<end)
            for m,p in ps.items():
                bank[m]=torch.cat([bank[m],p]) if t else p
                s=(qfeat[0 if m=='E2' else 1][ix]@bank[m].T).cpu().numpy()
                acc[m].append(record(tag+'_'+m,t,s,ix))
            print(dataset,tag,'session',t,{k:round(v[-1],3) for k,v in acc.items()},flush=True)
            if t==0:del A
            del At
        for m,v in acc.items():finish(tag+'_'+m,v)
        write_csv(root/'summary.csv',summary);write_csv(root/'session.csv',rows)
        write_csv(root/'taskwise.csv',cohorts);write_csv(root/'training.csv',training)
        del Q,qfeat,bank,Dt,w
    np.savez_compressed(root/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',root,flush=True)
    return summary

def self_test():
    a,s=base_atoms('cub200',['example bird'],[['An example bird with a dark bill and a pale breast.','An example bird is known to migrate.']])
    assert 'dark bill' in a and 'pale breast' in a
    assert not any('example bird' in x or 'migrate' in x for x in a)
    assert len(a)==len(set(a))==len(s)
    print('Fixed base-only dictionary phrase construction: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_fixed_dict')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
