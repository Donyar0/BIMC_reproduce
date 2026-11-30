"""Controlled base-session training for class-level VGAP."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from models.vgap import image_tokens,ClassVGAP,GlobalVisualResidual
import models.clip.clip as tokenizer


def class_tokens(names,templates,device):
    if len(templates)!=1:
        raise ValueError('This experiment requires one prompt template')
    prompts=[templates[0].format(str(n).replace('_',' ').replace('-',' ')) for n in names]
    return tokenizer.tokenize(prompts).to(device)


@torch.no_grad()
def cache_support(clip,loader,ids,cap,seed,device,layers=(3,7,11)):
    """Cache only a reproducible subset of base support patches, on CPU.
    Dataset indices correspond to the original nonshuffled BiMC loader.
    """
    rng=torch.Generator().manual_seed(seed)
    labels=torch.as_tensor(loader.dataset.labels)
    indices=[]
    for c in ids:
        ix=torch.where(labels==int(c))[0]
        ix=ix[torch.randperm(len(ix),generator=rng)[:cap]]
        indices.extend(ix.tolist())
    if not layers:
            # No second image encoder pass for final-space adapters.
            # Same support indices as the patch-based variants.
        return {int(c):[(idx,[]) for idx in indices if int(labels[idx])==int(c)] for c in ids}
    subset=DataLoader(Subset(loader.dataset,indices),batch_size=min(32,loader.batch_size),
                      shuffle=False,num_workers=loader.num_workers,pin_memory=True)
    result={int(c):[] for c in ids}
    for b in subset:
        images=b['image'].to(device)
        z,p=image_tokens(clip,images,layers=layers)
        if not any(result.values()):
            ref=F.normalize(clip.encode_image(images).float(),dim=-1)
            if not torch.allclose(z,ref,atol=.002,rtol=.002):
                raise RuntimeError('VGAP patch extraction differs from native image encoder')
        for j,c in enumerate(b['label'].tolist()):
            result[c].append((int(b['idx'][j]),[x[j].half().cpu() for x in p]))
    return result


def prototypes(model,cache,classes,choices,device,cache_layers=(3,7,11)):
    if model.mode=='prompt':
        return None
    out=[[] for _ in model.layers]
    # Process class-by-class to avoid a huge GPU patch tensor.
    for c,ix in zip(classes,choices):
        patches=[torch.stack([cache[c][j][1][cache_layers.index(layer)] for j in ix]).to(device)
                 for layer in model.layers]
        for l,p in enumerate(model.pool_images(patches)):
            out[l].append(p.mean(0))
    return [torch.stack(p) for p in out]


def train_variant(clip,cache,z,y,tokens,anchors,args,mode,gamma,pseudo,seed,device,cache_layers=(3,7,11)):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+71)
    global_mode=mode in ('linear','mlp')
    if global_mode:
        model=GlobalVisualResidual(anchors.shape[-1],mode,gamma).to(device)
    else:
        model=ClassVGAP(clip,'mean' if mode=='lastmean' else mode,gamma,args.prototypes,
                        layers=(11,) if mode=='lastmean' else (3,7,11)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    z=z.float().cpu(); y=y.cpu()
    groups={c:torch.where(y==c)[0] for c in cache}
    classes=list(cache)
    history=[]
    for epoch in range(args.epochs):
        sums=[0.,0.,0.,0.]
        for step in range(args.iterations):
            cs=[classes[j] for j in torch.randperm(len(classes),generator=rng)[:args.way].tolist()]
            choices=[]; query=[]; labels=[]
            for j,c in enumerate(cs):
                n=args.shot if pseudo and j>=len(cs)//2 else args.rich_shot
                # Reserve the same maximum support set in every variant.
                # The pseudo-novel branch uses a subset; queries and class
                # order therefore match across ordinary/pseudo episodes.
                reserve=torch.randperm(len(cache[c]),generator=rng)[:max(args.rich_shot,args.shot)].tolist()
                choices.append(reserve[:n])
                used=torch.tensor([cache[c][k][0] for k in reserve])
                available=groups[c][~torch.isin(groups[c],used)]
                if len(available)<args.queries:
                    raise ValueError('Not enough disjoint training queries for class '+str(c))
                qi=available[torch.randperm(len(available),generator=rng)[:args.queries]]
                query.append(z[qi]); labels.extend([j]*len(qi))
            q=torch.cat(query).to(device)
            lab=torch.tensor(labels,device=device)
            if global_mode:
                v=global_centroids(cache,cs,choices,z,device)
                t=model(anchors[cs],v)
            else:
                p=prototypes(model,cache,cs,choices,device,cache_layers)
                t=model(clip,tokens[cs],p)
            logits=100*q@t.T
            ce=F.cross_entropy(logits,lab)
            sar=F.mse_loss(t,anchors[cs])
            loss=ce+args.sar*sar
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for i,val in enumerate([loss,ce,sar,(logits.argmax(1)==lab).float().mean()*100]):
                sums[i]+=float(val.detach())
        row=dict(epoch=epoch+1,loss=sums[0]/args.iterations,ce=sums[1]/args.iterations,
                 sar=sums[2]/args.iterations,episode_acc=sums[3]/args.iterations)
        history.append(row)
        print(mode,'pseudo',pseudo,'gamma',gamma,row,flush=True)
    return model.eval().requires_grad_(False),history


@torch.no_grad()
def generate(clip,model,cache,tokens,device,z=None,anchors=None,cache_layers=(3,7,11)):
    classes=list(cache)
    if isinstance(model,GlobalVisualResidual):
        v=global_centroids(cache,classes,[list(range(len(cache[c]))) for c in classes],z,device)
        return model(anchors,v)
    # Chunk class text encoding; all cached supports (same for each variant).
    out=[]
    for i in range(0,len(classes),8):
        cs=classes[i:i+8]
        p=prototypes(model,cache,cs,[list(range(len(cache[c]))) for c in cs],device,cache_layers)
        out.append(model(clip,tokens[i:i+len(cs)],p))
    return torch.cat(out)


def global_centroids(cache,classes,choices,z,device):
    """Use the same selected support IDs as VGAP; no calibrated visual bank."""
    out=[]
    for c,ix in zip(classes,choices):
        ids=torch.tensor([cache[c][j][0] for j in ix],device=z.device)
        out.append(F.normalize(z[ids].float().mean(0),dim=0).to(device))
    return torch.stack(out)
