"""Controlled base-session training for class-level VGAP."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from models.vgap import image_tokens,ClassVGAP
import models.clip.clip as tokenizer


def class_tokens(names,templates,device):
    if len(templates)!=1:
        raise ValueError('This experiment requires one prompt template')
    prompts=[templates[0].format(str(n).replace('_',' ').replace('-',' ')) for n in names]
    return tokenizer.tokenize(prompts).to(device)


@torch.no_grad()
def cache_support(clip,loader,ids,cap,seed,device):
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
    subset=DataLoader(Subset(loader.dataset,indices),batch_size=min(32,loader.batch_size),
                      shuffle=False,num_workers=loader.num_workers,pin_memory=True)
    result={int(c):[] for c in ids}
    for b in subset:
        images=b['image'].to(device)
        z,p=image_tokens(clip,images)
        if not any(result.values()):
            ref=F.normalize(clip.encode_image(images).float(),dim=-1)
            if not torch.allclose(z,ref,atol=.002,rtol=.002):
                raise RuntimeError('VGAP patch extraction differs from native image encoder')
        for j,c in enumerate(b['label'].tolist()):
            result[c].append((int(b['idx'][j]),[x[j].half().cpu() for x in p]))
    return result


def prototypes(model,cache,classes,choices,device):
    if model.mode=='prompt':
        return None
    out=[[] for _ in model.layers]
    # Process class-by-class to avoid a huge GPU patch tensor.
    for c,ix in zip(classes,choices):
        patches=[torch.stack([cache[c][j][1][l] for j in ix]).to(device)
                 for l in range(len(model.layers))]
        for l,p in enumerate(model.pool_images(patches)):
            out[l].append(p.mean(0))
    return [torch.stack(p) for p in out]


def train_variant(clip,cache,z,y,tokens,anchors,args,mode,gamma,pseudo,seed,device):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+71)
    model=ClassVGAP(clip,mode,gamma,args.prototypes).to(device)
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
            p=prototypes(model,cache,cs,choices,device)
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
def generate(clip,model,cache,tokens,device):
    classes=list(cache)
    # Chunk class text encoding; all cached supports (same for each variant).
    out=[]
    for i in range(0,len(classes),8):
        cs=classes[i:i+8]
        p=prototypes(model,cache,cs,[list(range(len(cache[c]))) for c in cs],device)
        out.append(model(clip,tokens[i:i+len(cs)],p))
    return torch.cat(out)
