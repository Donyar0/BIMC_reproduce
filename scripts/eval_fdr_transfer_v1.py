"""FDR-inspired transfer of supervised text corrections; not FDR reproduction.
Real FSCIL only. K5 visual features fixed; all final classifiers are text-only
except REF. Base class corrections are the sole transfer bank. No old images.
"""
import argparse, hashlib, json, math, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_language_refiner_v1 import unit, fit_text
ROOT=Path(__file__).resolve().parents[1]
METHODS=('E0','E1_GLOBAL','E2_GROUND','E3_RANDOM','REF_K2_FUSED')

@torch.no_grad()
def token_contributions(model,tokens):
    # Actual last-block EOS attention, including multi-head output projection.
    x=model.token_embedding(tokens).type(model.dtype)+model.positional_embedding.type(model.dtype)
    x=x.transpose(0,1)
    for block in model.transformer.resblocks[:-1]: x=block(x)
    block=model.transformer.resblocks[-1]
    h=block.ln_1(x).transpose(0,1)
    n,l,d=h.shape; heads=block.attn.num_heads; dh=d//heads
    eos=tokens.argmax(-1); ix=torch.arange(n,device=h.device)
    q,k,v=F.linear(h,block.attn.in_proj_weight,block.attn.in_proj_bias).reshape(n,l,3,heads,dh).unbind(2)
    valid=torch.arange(l,device=h.device)[None,:]<=eos[:,None]
    a=((q[ix,eos][:,None]*k).sum(-1)/math.sqrt(dh)).masked_fill(~valid[:,:,None],-torch.inf).softmax(1)
    parts=F.linear((a[:,:,:,None]*v).reshape(n,l,d),block.attn.out_proj.weight)
    bias=block.attn.out_proj.bias
    mid=x.transpose(0,1)[ix,eos]+parts.sum(1)+bias
    rest=x.transpose(0,1)[ix,eos]+bias+block.mlp(block.ln_2(mid))
    final=rest+parts.sum(1)
    actual=block(x).transpose(0,1)[ix,eos]
    torch.testing.assert_close(final,actual,atol=3e-4,rtol=3e-4)
    # Linear part of final LayerNorm at the observed output, not a causal effect.
    inv=(actual.var(-1,unbiased=False,keepdim=True)+model.ln_final.eps).rsqrt()
    def proj(z): return (((z-z.mean(-1,keepdim=True))*inv[:,None,:])*model.ln_final.weight)@model.text_projection
    c=proj(parts); r=proj(rest[:,None])[:,0]+model.ln_final.bias@model.text_projection
    f=model.ln_final(actual)@model.text_projection
    torch.testing.assert_close(r+c.sum(1),f,atol=3e-4,rtol=3e-4)
    return f,c

@torch.no_grad()
def grounding(model,knowledge,lo,end,desc,args):
    import models.clip.clip as clip
    from eval_s3_v1 import GROUPS
    prompts=[]; prefixes=[]; bodies=[]
    for row in knowledge[lo:end]:
        prefix='a photo of a '+row['class_name'].replace('_',' ').replace('-',' ')+', showing'
        for g in GROUPS:
            for phrase in row[g]:
                body=prefix+' '+phrase.strip().rstrip('.')
                prefixes.append(prefix); bodies.append(body); prompts.append(body+'.')
    tok=clip.tokenize(prompts); pre=clip.tokenize(prefixes); body=clip.tokenize(bodies)
    starts=pre.argmax(-1); ends=body.argmax(-1)
    for i,(s,e) in enumerate(zip(starts.tolist(),ends.tolist())):
        if not 0<s<e or not torch.equal(tok[i,:s],pre[i,:s]) or not torch.equal(tok[i,:e],body[i,:e]):
            raise ValueError('Cannot locate attribute token span: '+prompts[i])
    masks=[]; errors=[]
    for j in range(0,len(tok),args.batch):
        batch=tok[j:j+args.batch].to(args.device); f,c=token_contributions(model,batch)
        target=desc.flatten(0,1)[j:j+len(batch)]
        err=float((unit(f)-target).abs().max()); errors.append(err)
        if err>3e-4: raise RuntimeError('Description embedding mismatch: '+str(err))
        pos=torch.arange(batch.shape[1],device=batch.device)[None,:]
        valid=(pos>0)&(pos<batch.argmax(-1)[:,None])
        span=(pos>=starts[j:j+len(batch)].to(batch.device)[:,None])&(pos<ends[j:j+len(batch)].to(batch.device)[:,None])
        # FDR-inspired token-relative contribution, measured in final shared space.
        importance=(c.masked_fill(~valid[:,:,None],-torch.inf).softmax(1)*span[:,:,None]).sum(1)
        mask=torch.zeros_like(importance,dtype=torch.bool).scatter_(1,importance.topk(args.top_q,dim=-1).indices,True)
        masks.append(mask)
    return torch.cat(masks).reshape_as(desc),max(errors)

@torch.no_grad()
def corrections(t,desc,w,radius):
    d=desc-t[:,None]; r=(d-(d*t[:,None]).sum(-1,keepdim=True)*t[:,None])*w[:,:,None]
    scale=(radius/r.sum(1).norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    return r*scale[:,:,None]

@torch.no_grad()
def retrieve(delta,source_key,source_value,mask,args):
    result=[]; simlog=[]
    for q,m in zip(delta.flatten(0,1),mask.flatten(0,1)):
        q=q*m; keys=source_key*m
        valid=(keys.norm(dim=-1)>1e-8)&(source_value.norm(dim=-1)>1e-8)
        if q.norm()<1e-8 or not valid.any(): result.append(torch.zeros_like(q)); simlog.append(0.); continue
        sim=unit(keys[valid])@unit(q); k=min(args.top_r,len(sim)); score,idx=sim.topk(k)
        weight=(score*args.retrieval_scale).softmax(0)
        result.append((weight@source_value[valid][idx])*m); simlog.append(float(score.mean()))
    return torch.stack(result).reshape_as(delta),float(np.mean(simlog))

@torch.no_grad()
def transfer_candidates(t,desc,source_key,source_value,mask,args,session):
    d=desc-t[:,None]
    rng=torch.Generator().manual_seed(args.seed+1901+session)
    idx=torch.rand(mask.shape,generator=rng).topk(args.top_q,dim=-1).indices.to(mask.device)
    random=torch.zeros_like(mask).scatter_(-1,idx,True)
    out={}; diag=[]
    for name,m in [('E1_GLOBAL',torch.ones_like(mask)),('E2_GROUND',mask),('E3_RANDOM',random)]:
        r,sim=retrieve(d,source_key,source_value,m,args)
        # No arbitrary amplification of small transferred corrections.
        out[name]=torch.cat([d,r],1)
        diag.append(dict(method=name,session=session,source_similarity=sim,transfer_norm=float(r.norm(dim=-1).mean()),native_norm=float(d.norm(dim=-1).mean()),channels=int(m.sum(-1).max())))
    return out,diag


def fit_candidates(x,y,t,candidates,old,args,session):
    # Reuse the tested E2 loss and optimizer; fit_text expects desc-t.
    return fit_text(x,y,t,t[:,None]+candidates,old,args,session)


def self_test():
    from types import SimpleNamespace
    torch.manual_seed(19); torch.set_num_threads(2)
    args=SimpleNamespace(top_q=8,top_r=5,retrieval_scale=10.,seed=1,lr=.03,prior=20.,scale=20.,response_radius=.5,base_steps=3,inc_steps=3)
    x=unit(torch.randn(24,32)); t=unit(torch.randn(4,32)); desc=unit(torch.randn(4,6,32)); y=torch.arange(4).repeat_interleave(6)
    p,w,_=fit_text(x,y,t,desc,None,args,0); r=corrections(t,desc,w,args.response_radius)
    torch.testing.assert_close(unit(t+r.sum(1)),p,atol=1e-6,rtol=1e-6)
    mask=torch.zeros_like(desc,dtype=torch.bool); mask[:,:,:8]=True
    bank,diag=transfer_candidates(t,desc,(desc-t[:,None]).flatten(0,1),r.flatten(0,1),mask,args,1)
    assert all(v.shape==(4,12,32) for v in bank.values())
    assert not bank['E2_GROUND'][:,6:,8:].any()
    for m,c in bank.items():
        z,ww,loss=fit_candidates(x[12:],y[12:],t[2:],c[2:],p[:2],args,1)
        assert torch.isfinite(z).all() and ww.shape==(2,12) and math.isfinite(loss)
    # Actual MHA + causal mask test fixture, not synthetic incremental training.
    class Block(nn.Module):
        def __init__(self):
            super().__init__(); self.ln_1=nn.LayerNorm(32); self.ln_2=nn.LayerNorm(32); self.attn=nn.MultiheadAttention(32,4); self.mlp=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
        def forward(self,x):
            h=self.ln_1(x); m=torch.ones(len(x),len(x),device=x.device,dtype=torch.bool).triu(1)
            x=x+self.attn(h,h,h,attn_mask=m,need_weights=False)[0]; return x+self.mlp(self.ln_2(x))
    model=nn.Module(); model.dtype=torch.float32; model.token_embedding=nn.Embedding(64,32); model.positional_embedding=nn.Parameter(torch.randn(12,32)); model.transformer=nn.Module(); model.transformer.resblocks=nn.Sequential(Block(),Block()); model.ln_final=nn.LayerNorm(32); model.text_projection=nn.Parameter(torch.randn(32,24)); model.eval()
    tok=torch.randint(1,50,(4,12)); tok[:,7]=63; tok[:,8:]=0
    f,c=token_contributions(model,tok); assert f.shape==(4,24) and not c[:,8:].any()
    print('PASS: E2 correction identity, matched transfer controls, nonempty old classifier API, causal EOS contribution and projection')


def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_m1_v1 import visual_cache,text_for,read_knowledge,split_ids,fixed,means
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    import csv
    cfg=config(ds,args); dm=DatasetManager(cfg); ends=[int(np.max(x))+1 for x in dm.class_index_in_task]; base=ends[0]
    expected=[100]+[10]*10 if ds=='cub200' else [60]+[5]*8
    if [len(x) for x in dm.class_index_in_task]!=expected or not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))): raise ValueError('Unexpected FSCIL schedule')
    if ds=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                r=csv.reader(f); next(r); return list(dict.fromkeys(x[1] for x in r))
        if order('train')!=order('test'): raise ValueError('MiniImageNet label order mismatch')
    knowledge,khash=read_knowledge(Path(args.knowledge_root)/(ds+'.json'),dm.class_names)
    indices=split_ids(dm,cfg,args); cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+'_k5_last_contrib_sum2_v1')
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f'{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True)
    try: git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path.cwd(),stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError): git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),knowledge_sha256=khash,complete=False,note='FDR-inspired, not reproduction. Transfer base E2 supervised text corrections; no visual prototype fusion except REF. Channel masks are proxies, not latent concepts or B adaptation. Descriptions not independently future-blind; encoded on arrival. Queries evaluation only.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); start=time.monotonic()
    text={}; rows=[]; checks=[]; training=[]; query=[]; qy=[]; qid=[]; preds={}
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        ids=np.concatenate([indices[f'support_{j}'] for j in range(lo,end)])
        _,x,y=visual_cache(cache,f'support_s{session}',ids,dm.train_targets,args); y=torch.as_tensor(y,device=x.device,dtype=torch.long)
        with torch.no_grad(): t,desc=text_for(model,dm,knowledge,lo,end,args)
        mask,err=grounding(model,knowledge,lo,end,desc,args); checks.append(dict(session=session,embedding_error=err)); print(ds,session,'GROUNDING PASS',err,flush=True)
        if session==0:
            p,w,loss=fit_text(x,y,t,desc,None,args,0); r=corrections(t,desc,w,args.response_radius)
            torch.testing.assert_close(unit(t+r.sum(1)),p,atol=2e-6,rtol=2e-6)
            source_key=(desc-t[:,None]).flatten(0,1); source_value=r.flatten(0,1)
            torch.save(dict(key=source_key.cpu(),value=source_value.cpu(),base_weights=w.cpu()),out/'source_bank.pt')
            if args.preflight:
                candidates,diag=transfer_candidates(t[:2],desc[:2],source_key,source_value,mask[:2],args,0)
                assert all(torch.isfinite(v).all() for v in candidates.values())
                meta.update(preflight_pass=True,embedding_error=err); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('PASS REAL PREFLIGHT',ds,flush=True); return []
            for m in METHODS[:-1]: text[m]=p.clone()
            training.append(dict(method='SHARED_BASE',session=0,loss=loss))
        else:
            candidates,diag=transfer_candidates(t,desc,source_key,source_value,mask,args,session); checks.extend(diag)
            for m in METHODS[:-1]:
                if m=='E0': p,w,loss=fit_text(x,y,t,desc,text[m],args,session)
                else: p,w,loss=fit_candidates(x,y,t,candidates[m],text[m],args,session)
                text[m]=torch.cat([text[m],p]); training.append(dict(method=m,session=session,loss=loss,weight_norm=float(w.norm(dim=-1).mean()),shift=float((p-t).norm(dim=-1).mean())))
                torch.save(w.cpu(),out/f'{m}_weights_s{session}.pt')
        p=unit(fixed(t,desc,args.k5_radius)+unit(means(x,y-lo,end-lo)))
        text['REF_K2_FUSED']=p if session==0 else torch.cat([text['REF_K2_FUSED'],p])
        del x,y
        if args.split=='dev': ids=np.concatenate([indices[f'query_{j}'] for j in range(lo,end)]); labels=dm.train_targets
        else: labels=np.asarray(dm.test_targets); ids=np.flatnonzero((labels>=lo)&(labels<end))
        _,x,y=visual_cache(cache,f'{args.split}_query_s{session}',ids,labels,args); query.append(x.cpu()); qy.append(y); qid.append(ids); del x
        with torch.no_grad():
            x=torch.cat(query).to(args.device); yy=torch.as_tensor(np.concatenate(qy),device=x.device,dtype=torch.long)
            for m in METHODS:
                row,pred=metrics(x@text[m].T,yy,base,lo,m,session); rows.append(row); preds[f'{m}_s{session}']=pred.cpu().numpy()
            preds[f'y_s{session}']=yy.cpu().numpy(); preds[f'index_s{session}']=np.concatenate(qid)
        del x,yy
        write_csv(out/'session.csv',rows); write_csv(out/'checks.csv',checks); write_csv(out/'training.csv',training)
        torch.save({m:v.cpu() for m,v in text.items()},out/f'classifiers_s{session}.pt')
        print(ds,session,{r['method']:round(r['acc'],3) for r in rows if r['session']==session},flush=True)
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r['method']==m]; last=rr[-1]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,avg=float(np.mean([r['acc'] for r in rr])),final=last['acc'],final_base=last['base_acc'],final_novel=last['novel_acc'],final_base_to_novel=last['base_to_novel_pct'],final_novel_to_base=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary); np.savez_compressed(out/'predictions.npz',**preds); np.savez_compressed(out/'indices.npz',**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('DONE',out,flush=True); return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['all','cifar100','cub200','miniimagenet'],default='cub200'); p.add_argument('--split',choices=['dev','test'],default='dev'); p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu'); p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16'); p.add_argument('--data-root')
    p.add_argument('--seed',type=int,default=1); p.add_argument('--batch',type=int,default=64); p.add_argument('--workers',type=int,default=4); p.add_argument('--dev-queries',type=int,default=30); p.add_argument('--train-batch',type=int,default=256)
    p.add_argument('--cache-dir',default='output/k5_cache'); p.add_argument('--output',default='output/fdr_transfer_v1'); p.add_argument('--knowledge-root',default=str(ROOT/'description'/'llm_visual_knowledge_v1'))
    p.add_argument('--top-q',type=int,default=50); p.add_argument('--top-r',type=int,default=50); p.add_argument('--retrieval-scale',type=float,default=10.)
    p.add_argument('--k5-radius',type=float,default=.25); p.add_argument('--response-radius',type=float,default=.5); p.add_argument('--scale',type=float,default=20.); p.add_argument('--prior',type=float,default=20.); p.add_argument('--lr',type=float,default=.03); p.add_argument('--base-steps',type=int,default=80); p.add_argument('--inc-steps',type=int,default=60); p.add_argument('--self-test',action='store_true'); p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    if a.dataset=='all' and a.data_root: p.error('Single dataset required for data-root')
    if not 0<a.top_q<=512 or min(a.top_r,a.retrieval_scale,a.batch,a.train_batch,a.k5_radius,a.response_radius,a.scale,a.lr,a.base_steps,a.inc_steps)<=0 or a.prior<0: p.error('Invalid settings')
    if a.self_test: self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(a.seed); results=[]
        for ds in DATASETS if a.dataset=='all' else [a.dataset]: results.extend(run(ds,a))
        if not a.preflight: write_csv(Path(a.output)/f'summary_{a.split}_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv',results)
