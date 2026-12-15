"""Offline local evidence audit, CUB200. No test labels used for model adaptation."""
import argparse, json, sys, re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from main import setup_cfg
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip
from scripts.eval_clip_failure import write_csv

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--data_cfg",default="configs/datasets/cub200.yaml")
    p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,default=32)
    args=p.parse_args()
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    dm=DatasetManager(cfg)
    a=np.load(args.input,allow_pickle=False)
    y=a["label"]; ids=a["test_index"]; paths=a["sample_path"]
    assert np.array_equal(dm.test_targets[ids],y)
    assert np.array_equal(np.asarray(dm.test_data)[ids].astype(str),paths.astype(str))
    names=list(dm.class_names)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    model=load_clip_to_cpu(cfg).float().eval().to(args.device)
    raw=json.load(open(cfg.DATASET.GPT_PATH))
    key=lambda s:s.lower().replace("_"," ").replace("-"," ")
    raw={key(k):v for k,v in raw.items()}
    # Keep visible appearance descriptions; strip species name to reduce identity leakage.
    appearance=re.compile(r"plumage|feather|wing|tail|bill|beak|head|crown|throat|breast|belly|eye|leg|feet|back|rump|stripe|patch|spot|color|colour",re.I)
    exclude=re.compile(r"known to|typically found|habitat|diet|feed|nest|migration|inches|wingspan|years|breeding|courtship",re.I)
    texts=[]; owners=[]; originals=[]
    for c,name in enumerate(names):
        for s in raw[key(name)]:
            if not appearance.search(s) or exclude.search(s):continue
            clean=re.sub(re.escape(name.replace("_"," ")), "bird",s,flags=re.I)
            clean=re.sub(re.escape(key(name)), "bird",clean,flags=re.I)
            if clean==s:continue
            texts.append(clean);owners.append(c);originals.append(s)
    owners=np.asarray(owners)
    assert set(owners)==set(range(len(names))),"Missing visual descriptions; inspect filters"
    tokens=clip.tokenize(texts,truncate=True)
    bank=torch.cat([F.normalize(model.encode_text(t.to(args.device)),dim=-1) for t in tokens.split(128)])
    # Shared vs differential directions defined only by text similarity, not test outcomes.
    sim=(bank@bank.T).cpu().numpy()
    fused=a["bimc"]; rival=fused.copy();rival[np.arange(len(y)),y]=-np.inf
    rivals=rival.argmax(1)
    patterns=a["correctness_pattern"]
    # Compare every sample, including intermediate correctness groups.
    rows=[]; details=[]
    visual=model.visual
    for start in tqdm(range(0,len(y),args.batch)):
        stop=min(start+args.batch,len(y))
        images=torch.stack([dm.test_transform(Image.open(str(path)).convert("RGB")) for path in paths[start:stop]]).to(args.device)
        h=visual.conv1(images);h=h.flatten(2).transpose(1,2)
        h=torch.cat([visual.class_embedding[None,None,:].expand(len(h),1,-1),h],1)
        h=visual.ln_pre(h+visual.positional_embedding)
        h=visual.transformer(h.transpose(0,1)).transpose(0,1)
        z=F.normalize(visual.ln_post(h)@visual.proj,dim=-1)
        # Verify projected CLS matches ordinary CLIP forward.
        ref=F.normalize(model.encode_image(images),dim=-1)
        torch.testing.assert_close(z[:,0],ref,atol=2e-5,rtol=2e-5)
        for j,i in enumerate(range(start,stop)):
            c,k=int(y[i]),int(rivals[i])
            ci=np.flatnonzero(owners==c);ki=np.flatnonzero(owners==k)
            cross=sim[np.ix_(ci,ki)]
            # Relative split: least and most similar third of descriptions on each side.
            def split(m):
                order=np.argsort(m.max(1));n=max(1,len(order)//3)
                return order[:n],order[-n:]
            cd,cs=split(cross);kd,ks=split(cross.T)
            scores=(z[j]@bank[np.r_[ci,ki]].T).cpu().numpy()
            g=scores[0];patch=scores[1:];n=len(ci)
            # Top-5 spatial response per description; not a calibrated probability.
            local=np.sort(patch,axis=0)[-5:].mean(0)
            row=dict(test_index=int(ids[i]),label=c,rival=k,pattern=int(patterns[i]),path=str(paths[i]),
                global_cls_cosine=float((z[j,0].cpu().numpy()*a["feature"][i]).sum()))
            for tag,left,right in [("distinct",cd,kd),("shared",cs,ks)]:
                for mode,s in [("global",g),("local",local)]:
                    row[mode+"_"+tag+"_true"]=float(s[left].mean())
                    row[mode+"_"+tag+"_rival"]=float(s[n+right].mean())
                    row[mode+"_"+tag+"_margin"]=float(s[left].mean()-s[n+right].mean())
            rows.append(row)
            for side,idx,offset in [("true",ci,0),("rival",ki,n)]:
                for q,attr in enumerate(idx):
                    col=offset+q
                    details.append(dict(test_index=int(ids[i]),side=side,attribute_id=int(attr),
                        global_score=float(g[col]),local_score=float(local[col]),best_patch=int(patch[:,col].argmax())))
        write_csv(out/"samples.csv",rows)
    write_csv(out/"attribute_scores.csv",details)
    write_csv(out/"attributes.csv",[dict(attribute_id=i,class_id=int(c),text=t,original=originals[i]) for i,(c,t) in enumerate(zip(owners,texts))])
    print("Complete:",len(rows),"samples",flush=True)

if __name__=="__main__":
    main()
