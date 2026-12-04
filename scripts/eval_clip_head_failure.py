"""Frozen CLIP component diagnostics under CIL/FSCIL constraints.

E1: changing rival, fixed-rival control, per-head contributions.
E2: full vs 5-shot head ranking, held-out direct-readout intervention.
E3: same head ranking rule with joint vs current-session support access.
Not network pruning: all activations come from the intact frozen encoder.
Run from repository root. Cache contains offline class scores; future classes
and unavailable supports are never used for online selection/evaluation.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.data_manager import DatasetManager, TaskDataset
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip
from eval_clip_failure import DATASETS, PROMPT, config, fingerprint, write_csv
from eval_bimc_what_fails import validate
from utils.experiment_logger import collect_git_info


class HeadReadout:
    """Exact direct residual-stream decomposition in intact forward pass.

    Capture inputs to MHA, recompute only CLS-query attention, including V bias,
    and split output projection by head. Output projection bias is non-head.
    Final LN's centering is linear and its observed std is shared by all terms.
    The final image embedding norm is likewise shared for original logits.
    """
    def __init__(self, model, text):
        self.model = model
        self.v = model.visual
        self.text = text
        self.blocks = list(self.v.transformer.resblocks)
        self.heads = self.blocks[0].attn.num_heads
        self.n = len(self.blocks) * self.heads
        self.handles = []
        self.parts = []
        self.other = []
        self.final = None
        self.local_error = 0.
        for block in self.blocks:
            self.handles.append(block.attn.register_forward_hook(self.attn_hook))
            self.handles.append(block.mlp.register_forward_hook(self.mlp_hook))
        self.handles.append(self.v.ln_pre.register_forward_hook(self.initial_hook))
        self.handles.append(self.v.ln_post.register_forward_pre_hook(self.final_hook))

    def initial_hook(self, module, inputs, output):
        self.other.append(output[:, 0, :])

    def final_hook(self, module, inputs):
        self.final = inputs[0]

    def mlp_hook(self, module, inputs, output):
        self.other.append(output[0])

    def attn_hook(self, module, inputs, output):
        x = inputs[0]  # L,B,D; no mask in visual transformer
        length,batch,width = x.shape
        h = module.num_heads
        d = width // h
        w = module.in_proj_weight
        bias = module.in_proj_bias
        q = F.linear(x[0], w[:width], None if bias is None else bias[:width])
        kv = F.linear(x, w[width:], None if bias is None else bias[width:])
        k,v = kv.chunk(2, dim=-1)
        q = q.reshape(batch,h,d)
        k = k.reshape(length,batch,h,d).permute(1,2,0,3)
        v = v.reshape(length,batch,h,d).permute(1,2,0,3)
        a = torch.einsum("bhd,bhld->bhl", q, k) * (d ** -0.5)
        ctx = torch.einsum("bhl,bhld->bhd", a.softmax(-1), v)
        # W_out has shape [D_out,D_in]. Each head owns its input columns.
        ow = module.out_proj.weight.reshape(width,h,d).permute(1,2,0)
        part = torch.einsum("bhd,hde->bhe",ctx,ow)
        self.parts.append(part)
        ob = module.out_proj.bias
        expected = part.sum(1)
        if ob is not None:
            expected = expected + ob
            self.other.append(ob.expand(batch,-1))
        observed = output[0][0]
        self.local_error = max(self.local_error, float((expected-observed).abs().max()))

    def close(self):
        for h in self.handles:
            h.remove()

    @torch.no_grad()
    def __call__(self, images):
        self.parts, self.other, self.final = [], [], None
        self.local_error = 0.
        z = self.model.encode_image(images).float()
        if len(self.parts)!=len(self.blocks) or self.final is None:
            raise RuntimeError("Unexpected visual forward path")
        heads = torch.cat(self.parts,1).float()
        other = torch.stack(self.other).sum(0).float()
        stream = heads.sum(1)+other
        residual_error = float((stream-self.final).abs().max())
        ln = self.v.ln_post
        std = (self.final.float().var(-1,unbiased=False,keepdim=True)+ln.eps).sqrt()
        znorm = z.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        # Each residual term centered independently, then scale/project.
        matrix = (ln.weight.float()[:,None]*self.v.proj.float()) @ self.text.T
        matrix = matrix - matrix.mean(0,keepdim=True)
        head_scores = (heads @ matrix)/(std*znorm)[:,None,:]
        remainder = (other @ matrix)/std
        remainder = (remainder+(ln.bias.float()@self.v.proj.float())@self.text.T)/znorm
        scores = F.normalize(z,dim=-1)@self.text.T
        score_error = float((head_scores.sum(1)+remainder-scores).abs().max())
        if self.local_error>0.02 or residual_error>0.05 or score_error>0.0005:
            raise RuntimeError(f"Decomposition failed: attention={self.local_error}, "
                               f"residual={residual_error}, score={score_error}")
        return scores,head_scores,remainder,(self.local_error,residual_error,score_error)


@torch.no_grad()
def cache_features(dm,cfg,args):
    path=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fingerprint(dm,cfg)+"_head_readout_v1_"+args.cache_dtype)
    path.mkdir(parents=True,exist_ok=True)
    done=path/"complete.json"
    if done.exists() and not args.rebuild_cache:
        meta=json.loads(done.read_text())
        if all((path/(s+"_"+k+".npy")).exists() for s in ("train","test") for k in ("scores","heads","labels","remainder")):
            print("Using head cache:",path,flush=True)
            return path,meta
    if done.exists():
        done.unlink()
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    tokens=clip.tokenize([PROMPT.format(c.replace("_"," ").replace("-"," ")) for c in dm.class_names])
    text=torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(),dim=-1)
                    for t in tokens.split(args.batch)])
    readout=HeadReadout(model,text)
    errors=np.zeros(3)
    quant_error=0.
    try:
        for split,data,labels in (("train",dm.train_data,dm.train_targets),("test",dm.test_data,dm.test_targets)):
            ds=TaskDataset(data,labels,dm.test_transform)
            loader=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                              pin_memory=args.device.startswith("cuda"))
            n,c=len(ds),len(dm.class_names)
            hmap=np.lib.format.open_memmap(path/(split+"_heads.npy"),mode="w+",dtype=args.cache_dtype,shape=(n,readout.n,c))
            smap=np.lib.format.open_memmap(path/(split+"_scores.npy"),mode="w+",dtype="float32",shape=(n,c))
            rmap=np.lib.format.open_memmap(path/(split+"_remainder.npy"),mode="w+",dtype="float32",shape=(n,c))
            pos=0
            for b in tqdm(loader,desc=split+" head decomposition"):
                s,h,r,e=readout(b["image"].to(args.device,non_blocking=True))
                a=h.cpu().numpy()
                end=pos+len(a)
                if not np.array_equal(b["label"].numpy(),np.asarray(labels)[pos:end]):
                    raise RuntimeError("Label order mismatch")
                stored=a.astype(args.cache_dtype)
                quant_error=max(quant_error,float(np.max(np.abs(stored.astype(np.float32).sum(1)-a.sum(1)))))
                hmap[pos:end]=stored
                smap[pos:end]=s.cpu().numpy()
                rmap[pos:end]=r.cpu().numpy()
                errors=np.maximum(errors,e)
                pos=end
            if pos!=n:
                raise RuntimeError("Incomplete cache")
            hmap.flush(); smap.flush(); rmap.flush()
            del hmap,smap,rmap
            np.save(path/(split+"_labels.npy"),np.asarray(labels,dtype=np.int64))
    finally:
        readout.close()
    meta=dict(n_heads=readout.n,heads_per_layer=readout.heads,
              layers=len(readout.blocks),dtype=args.cache_dtype,
              max_attention_error=float(errors[0]),max_residual_error=float(errors[1]),
              max_score_error=float(errors[2]),max_cache_score_sum_error=quant_error)
    done.write_text(json.dumps(meta,indent=2))
    print("Decomposition checks:",meta,flush=True)
    return path,meta


def load_split(path,split):
    return tuple(np.load(path/(split+"_"+k+".npy"),mmap_mode="r")
                 for k in ("scores","heads","labels"))


def rivals(scores,ids,labels,end):
    s=np.array(scores[ids,:end])
    s[np.arange(len(ids)),labels]=-np.inf
    return s.argmax(1)


def pair_values(heads,ids,y,r):
    # Advanced indexing reads only the two relevant class columns per sample.
    h=np.arange(heads.shape[1])[None,:]
    return (heads[ids[:,None],h,y[:,None]].astype(np.float32)-
            heads[ids[:,None],h,r[:,None]].astype(np.float32))


def rank_scores(scores,heads,labels,ids,end,chunk):
    # Class-balanced average head margin, estimated ONLY on accessible supports.
    sums=np.zeros((end,heads.shape[1]),dtype=np.float64)
    counts=np.zeros(end,dtype=np.int64)
    for start in range(0,len(ids),chunk):
        ix=ids[start:start+chunk]
        y=labels[ix]
        r=rivals(scores,ix,y,end)
        d=pair_values(heads,ix,y,r)
        np.add.at(sums,y,d)
        np.add.at(counts,y,1)
    ok=counts>0
    if not ok.any():
        raise ValueError("Empty support set")
    return (sums[ok]/counts[ok,None]).mean(0)


def direct_scores(scores,heads,ids,end,removed,chunk):
    # Direct additive intervention, not a new forward pass. Fixed positive
    # normalization does not change argmax. Remove heads only; keep other terms.
    s=np.array(scores[ids,:end],dtype=np.float32)
    removed=np.asarray(removed,dtype=np.int64)
    if len(removed):
        for start in range(0,len(ids),chunk):
            ix=ids[start:start+chunk]
            # Sequential small disk reads; avoid materializing full N,H,C cache.
            delta=np.zeros((len(ix),end),dtype=np.float32)
            for h in removed:
                delta+=heads[ix,h,:end].astype(np.float32)
            s[start:start+len(ix)]-=delta
    return s


def corr(a,b):
    # Spearman without extra dependency. Stable index tie-break, reported as such.
    x=np.argsort(np.argsort(a,kind="stable"),kind="stable")
    y=np.argsort(np.argsort(b,kind="stable"),kind="stable")
    if np.std(x)==0 or np.std(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def pct(x):
    return float(np.mean(x)*100) if len(x) else None


def summarize_scores(s,y,base,start):
    pred=s.argmax(1)
    good=pred==y
    true=s[np.arange(len(y)),y]
    other=s.copy()
    other[np.arange(len(y)),y]=-np.inf
    return dict(acc=pct(good),base_acc=pct(good[y<base]),novel_acc=pct(good[y>=base]),
                current_acc=pct(good[y>=start]),historical_novel_acc=pct(good[(y>=base)&(y<start)]),
                mean_margin=float((true-other.max(1)).mean())),pred


def evaluate(dm,path,meta,args,out):
    tr,th,ty=load_split(path,"train")
    te,eh,ey=load_split(path,"test")
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(ey,dm.test_targets):
        raise RuntimeError("Cache labels mismatch")
    H=meta["n_heads"]
    if not 0<args.k<H:
        raise ValueError("--k must be between 1 and number of heads - 1")
    base=dm.num_init_cls
    base_ids=np.flatnonzero(ey<base)
    base_y=ey[base_ids]
    fixed_r=rivals(te,base_ids,base_y,base)
    fixed_d=pair_values(eh,base_ids,base_y,fixed_r)
    base_ranking=fixed_d.mean(0)
    prev_pred=np.full(len(ey),-1,dtype=np.int64)
    fixed_rows=[]; head_rows=[]; sample_rows=[]; eval_rows=[]; selection_rows=[]; paired_rows=[]
    first_r=np.full(len(ey),-1,dtype=np.int64)
    first_d=np.zeros((len(ey),H),dtype=np.float32)
    # Repeated nested support draws; same base support and same 5-shot indices
    # for joint/current-only conditions. No test labels enter ranking.
    orders={}
    for seed in range(args.seed,args.seed+args.repeats):
        orders[seed]=[np.random.default_rng(np.random.SeedSequence([seed,c])).permutation(
            np.flatnonzero(ty==c)) for c in range(len(dm.class_names))]
    base_idx=np.flatnonzero(ty<base)
    # Respect configured base budget even if a future dataset has extra samples.
    if dm.num_base_shot!=-1:
        base_idx=np.concatenate([orders[args.seed][c][:dm.num_base_shot] for c in range(base)])
    states={}
    for session,task in enumerate(dm.class_index_in_task):
        start,end=int(task[0]),int(task[-1])+1
        ids=np.flatnonzero(ey<end)
        y=ey[ids]
        orig=np.array(te[ids,:end])
        r=rivals(te,ids,y,end)
        d=pair_values(eh,ids,y,r)
        pred=orig.argmax(1)
        ok=pred==y
        old=prev_pred[ids]>=0
        lost=old&(prev_pred[ids]==y)&~ok
        first=first_r[ids]<0
        first_r[ids[first]]=r[first]
        first_d[ids[first]]=d[first]
        fixed_all=pair_values(eh,ids,y,first_r[ids])
        err=float(np.max(np.abs(fixed_all-first_d[ids])))
        if err>1e-6:
            raise RuntimeError("Fixed-pair control failed")
        base_now=pair_values(eh,base_ids,base_y,rivals(te,base_ids,base_y,end))
        base_fixed=pair_values(eh,base_ids,base_y,fixed_r)
        fixed_rows.append(dict(session=session,n_base=len(base_ids),n_test=len(ids),
            base_acc=pct(ok[y<base]),fixed_rival_max_delta=float(np.max(np.abs(base_fixed-fixed_d))),
            all_first_seen_rival_max_delta=err,base_mean_abs_contribution_change=float(np.abs(base_now-fixed_d).mean()),
            base_rank_spearman=corr(base_ranking,base_now.mean(0)),
            base_sign_flip_pct=pct((base_now*fixed_d<0).ravel()),
            old_correct_to_wrong=int(lost.sum())))
        for name,mask in (("all",np.ones(len(y),bool)),("base",y<base),("novel",y>=base),
                          ("current",y>=start),("correct",ok),("wrong",~ok),("old_correct_to_wrong",lost)):
            if not mask.any(): continue
            ds=d[mask]
            for h in range(H):
                head_rows.append(dict(session=session,group=name,head=h,
                    layer=h//meta["heads_per_layer"]+1,head_in_layer=h%meta["heads_per_layer"]+1,
                    n=int(mask.sum()),mean_margin_contribution=float(ds[:,h].mean()),
                    mean_abs_contribution=float(np.abs(ds[:,h]).mean()),positive_pct=pct(ds[:,h]>0)))
        # Per-image and per-class results plus full paired head-margin arrays.
        margin=orig[np.arange(len(y)),y]-orig[np.arange(len(y)),r]
        for j,i in enumerate(ids):
            sample_rows.append(dict(session=session,test_index=int(i),true_id=int(y[j]),
                true_name=dm.class_names[y[j]],pred_id=int(pred[j]),pred_name=dm.class_names[pred[j]],
                rival_id=int(r[j]),rival_name=dm.class_names[r[j]],margin=float(margin[j]),
                previous_pred=int(prev_pred[i]),correct=int(ok[j]),correct_to_wrong=int(lost[j])))
        np.savez_compressed(out/f"session_{session:02d}_head_margins.npz",test_index=ids,
            labels=y,pred=pred,rival=r,head_margin=d,first_seen_rival=first_r[ids],
            first_seen_head_margin=fixed_all)
        prev_pred[ids]=pred
        for seed in orders:
            order=orders[seed]
            few_seen=np.concatenate([base_idx]+[order[c][:args.shot] for c in range(base,end)])
            full_seen=np.concatenate([base_idx]+[order[c] for c in range(base,end)])
            few_cur=base_idx if session==0 else np.concatenate([order[c][:args.shot] for c in task])
            full_cur=base_idx if session==0 else np.concatenate([order[c] for c in task])
            # Same update rule for joint and current-only arms; historical raw
            # examples are accessed only in the explicitly offline joint arms.
            sets={"joint_full":full_seen,"joint_few":few_seen,"cil_current":full_cur,"fscil_current":few_cur}
            rankings={}
            for name,idx in sets.items():
                estimate=rank_scores(tr,th,ty,idx,end,args.chunk)
                key=(seed,name)
                state=estimate if key not in states else args.memory*states[key]+(1-args.memory)*estimate
                states[key]=state
                rankings[name]=state
            if session==0:
                states[(seed,"base_frozen")]=rankings["joint_full"].copy()
            rankings["base_frozen"]=states[(seed,"base_frozen")]
            reference=rankings["joint_full"]
            ref_removed=np.argsort(reference,kind="stable")[:args.k]
            rng=np.random.default_rng(np.random.SeedSequence([seed,session,777]))
            baseline_stats,baseline_pred=summarize_scores(orig,y,base,start)
            eval_rows.append(dict(session=session,seed=seed,method="original_clip",intervention="none",
                                  **baseline_stats))
            pred_map={}
            for name,rank in rankings.items():
                bottom=np.argsort(rank,kind="stable")[:args.k]
                top=np.argsort(-rank,kind="stable")[:args.k]
                selection_rows.append(dict(session=session,seed=seed,method=name,
                    n_support=len(sets[name]) if name in sets else len(base_idx),
                    spearman_to_joint_full=corr(rank,reference),
                    bottom_k_overlap=len(set(bottom)&set(ref_removed))/args.k,
                    bottom_heads=json.dumps(bottom.tolist()),top_heads=json.dumps(top.tolist()),
                    ranking=json.dumps(rank.tolist())))
                # Removing bottom heads is the diagnostic selection policy.
                # Removing top heads and random heads controls for head count.
                for action,removed in (("remove_bottom",bottom),("remove_top",top)):
                    s=direct_scores(te,eh,ids,end,removed,args.chunk)
                    row,p=summarize_scores(s,y,base,start)
                    eval_rows.append(dict(session=session,seed=seed,method=name,intervention=action,
                        **row,delta_acc=row["acc"]-baseline_stats["acc"],
                        rescued=int(((baseline_pred!=y)&(p==y)).sum()),
                        harmed=int(((baseline_pred==y)&(p!=y)).sum())))
                    if action=="remove_bottom": pred_map[name]=p
            for rep in range(args.random_repeats):
                removed=rng.choice(H,args.k,replace=False)
                row,p=summarize_scores(direct_scores(te,eh,ids,end,removed,args.chunk),y,base,start)
                eval_rows.append(dict(session=session,seed=seed,method="random",intervention="remove_random",
                    random_repeat=rep,**row,delta_acc=row["acc"]-baseline_stats["acc"],
                    rescued=int(((baseline_pred!=y)&(p==y)).sum()),harmed=int(((baseline_pred==y)&(p!=y)).sum())))
            for left,right in (("joint_full","joint_few"),("joint_full","cil_current"),
                               ("joint_few","fscil_current"),("cil_current","fscil_current")):
                a,b=pred_map[left]==y,pred_map[right]==y
                for group,mask in (("all",np.ones(len(y),bool)),("base",y<base),("novel",y>=base)):
                    if not mask.any(): continue
                    paired_rows.append(dict(session=session,seed=seed,reference=left,target=right,group=group,
                        n=int(mask.sum()),correct_to_wrong=int((a&~b&mask).sum()),
                        wrong_to_correct=int((~a&b&mask).sum()),delta_acc=pct(b[mask])-pct(a[mask])))
        for name,rows in (("fixed_rival_control",fixed_rows),("head_contributions",head_rows),
                          ("sample_predictions",sample_rows),("intervention_results",eval_rows),
                          ("head_selection",selection_rows),("paired_transitions",paired_rows)):
            write_csv(out/(name+".csv"),rows)
        print(f"S{session}: original={pct(ok):.3f}, fixed-pair delta={err:.3g}, "
              f"base contribution change={fixed_rows[-1]['base_mean_abs_contribution_change']:.6f}",flush=True)
    print("Completed:",out,flush=True)


def run(dataset,args):
    cfg=config(dataset,args)
    dm=DatasetManager(cfg)
    validate(dm,dataset)
    if args.shot<1 or any(np.sum(dm.train_targets==c)<args.shot for c in range(dm.num_init_cls,len(dm.class_names))):
        raise ValueError("Insufficient samples for requested shot")
    path,meta=cache_features(dm,cfg,args)
    out=Path(args.output)/dataset/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True,exist_ok=False)
    (out/"metadata.json").write_text(json.dumps(dict(args=vars(args),dataset=dataset,
        class_names=list(dm.class_names),class_tasks=[list(map(int,t)) for t in dm.class_index_in_task],
        decomposition=meta,cache=str(path),git=collect_git_info(),
        intervention="direct logit readout, not attention pruning or causal network ablation",
        joint="offline diagnostic access to all seen supports; current-only uses only arriving supports",
        ranking="class-balanced mean true-vs-strongest-rival head contribution; stable tie-break",
        trainable_parameters=0),indent=2))
    evaluate(dm,path,meta,args,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="cub200")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--shot",type=int,default=5)
    p.add_argument("--k",type=int,default=12,help="Number of heads suppressed")
    p.add_argument("--memory",type=float,default=0.5,help="Historical rank EMA weight, same for all updating arms")
    p.add_argument("--random-repeats",type=int,default=3)
    p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--cache-dtype",choices=["float16","float32"],default="float16")
    p.add_argument("--cache-dir",default="output/clip_head_cache")
    p.add_argument("--output",default="output/clip_head_failure")
    p.add_argument("--data-root",default=None)
    p.add_argument("--rebuild-cache",action="store_true")
    args=p.parse_args()
    if min(args.batch,args.repeats,args.shot,args.chunk,args.random_repeats)<1 or args.seed<0 or args.workers<0 or not 0<=args.memory<1:
        p.error("Invalid configuration")
    if args.data_root and args.dataset=="all":
        p.error("--data-root requires one dataset")
    os.chdir(ROOT)
    # Avoid TF32 approximation during reconstruction checks.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    for dataset in DATASETS if args.dataset=="all" else [args.dataset]:
        run(dataset,args)


if __name__=="__main__":
    main()
