"""What fails? Original frozen CLIP vs non-ensemble BiMC in CIL and FSCIL.

Run from repo root. Reuses the deterministic FP32 image feature cache from
eval_clip_failure.py. No training, MGC, NN, covariance or ensemble. Only
current-session supports and previously stored prototypes enter each classifier.
Full feature extraction is offline caching, not access by the learner.
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import setup_cfg
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip
from utils.experiment_logger import collect_git_info
from eval_clip_failure import DATASETS, PROMPT, features, write_csv


def percent(n, d):
    return 100.0 * int(n) / int(d) if d else None


def group_id(labels, base, start, session):
    if session == 0:
        return np.zeros_like(labels)
    return np.where(labels < base, 0, np.where(labels < start, 1, 2))


def support_indices(dm, seed):
    # Mirror DatasetManager's numpy sampling in task/class order.
    rng = np.random.RandomState(seed)
    full, few = {}, {}
    for session, task in enumerate(dm.class_index_in_task):
        for c in task:
            c = int(c)
            idx = np.flatnonzero(dm.train_targets == c)
            if not len(idx):
                raise ValueError(f"Empty training class {c}")
            n = int(dm.num_base_shot) if session == 0 else 5
            if n != -1 and len(idx) < n:
                raise ValueError(f"Class {c}: requested {n}, available {len(idx)}")
            picked = idx if n == -1 else rng.choice(idx, n, replace=False)
            few[c] = picked
            full[c] = picked if session == 0 else idx
    return full, few


@torch.inference_mode()
def description_bank(dm, cfg, args):
    # Identical key normalization and mean of normalized description embeddings
    # as BiMC.inference_all_description_feature.
    path = Path(cfg.DATASET.GPT_PATH)
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as f:
        descriptions = {k.lower().replace("_", " "): v for k, v in json.load(f).items()}
    model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    rows = []
    for name in dm.class_names:
        prompts = descriptions[name.lower().replace("_", " ")]
        if not prompts:
            raise ValueError(f"No descriptions for {name}")
        tokens = clip.tokenize(prompts)
        x = torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(), dim=-1)
                       for t in tokens.split(args.batch)])
        rows.append(F.normalize(x.mean(0), dim=0).cpu())
    del model
    return torch.stack(rows).to(args.device)


def append_csv(path, rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def sample_name(dm, i):
    v = dm.test_data[int(i)]
    return str(v) if isinstance(v, (str, np.str_, Path)) else f"test_index:{int(i)}"


def validate(dm, dataset):
    expected = np.arange(len(dm.class_names))
    if not np.array_equal(np.concatenate(dm.class_index_in_task), expected):
        raise ValueError("Class IDs must follow the existing BiMC task order")
    for labels in (dm.train_targets, dm.test_targets):
        if not np.array_equal(np.unique(labels), expected):
            raise ValueError("Missing or invalid class labels")
    if list(dm.template) != [PROMPT]:
        raise ValueError("Feature cache prompt differs from dataset template")
    if dataset == "miniimagenet":
        def order(split):
            path = Path(dm.root) / "miniimagenet" / "split" / (split + ".csv")
            with path.open(newline="") as f:
                reader = csv.reader(f)
                next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order("train") != order("test"):
            raise ValueError("miniImageNet train/test label order mismatch in existing loader")


def details(scores, y):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite classification scores")
    pred = scores.argmax(1)
    true = scores[np.arange(len(y)), y]
    rival_scores = scores.copy()
    rival_scores[np.arange(len(y)), y] = -np.inf
    rival = rival_scores.argmax(1)
    rival_score = rival_scores[np.arange(len(y)), rival]
    return dict(pred=pred, ok=pred == y, true_score=true, rival=rival,
                rival_score=rival_score, margin=true-rival_score,
                rank=1+(scores > true[:, None]).sum(1))


def evaluate(dm, method, seed, session, end, start, base, ids, y, scores,
             result, previous, first_failure, out):
    pred, ok = result["pred"], result["ok"]
    true_group = group_id(y, base, start, session)
    pred_group = group_id(pred, base, start, session)
    err = ~ok
    b = y < base
    n = ~b
    row = dict(method=method, seed=seed, session=session, classes=end,
               n_test=len(y), acc=percent(ok.sum(), len(y)),
               base_acc=percent((ok & b).sum(), b.sum()),
               novel_acc=percent((ok & n).sum(), n.sum()),
               historical_novel_acc=percent((ok & (true_group==1)).sum(), (true_group==1).sum()),
               current_novel_acc=percent((ok & (true_group==2)).sum(), (true_group==2).sum()),
               mean_margin=float(result["margin"].mean()),
               mean_rank=float(result["rank"].mean()))
    for source, target, source_mask, target_mask in (
        ("base", "base", b, pred < base),
        ("base", "novel", b, pred >= base),
        ("novel", "base", n, pred < base),
        ("novel", "novel", n, pred >= base)):
        count = int((err & source_mask & target_mask).sum())
        key = source + "_to_" + target
        row[key+"_count"] = count
        row[key+"_pct"] = percent(count, source_mask.sum())
        row[key+"_pct_of_errors"] = percent(count, (err & source_mask).sum())

    # Fixed cohorts: only images already seen in the previous session.
    old = previous[ids] >= 0
    was_correct = previous[ids] == y
    lost = old & was_correct & err
    rescued = old & ~was_correct & ok
    row["old_cohort_acc"] = percent((old & ok).sum(), old.sum())
    row["old_correct_to_wrong_count"] = int(lost.sum())
    row["old_correct_to_wrong_pct"] = percent(lost.sum(), (old & was_correct).sum())
    row["old_wrong_to_correct_count"] = int(rescued.sum())
    row["old_wrong_to_correct_pct"] = percent(rescued.sum(), (old & ~was_correct).sum())
    new_failure = lost & (first_failure[ids] < 0)
    first_failure[ids[new_failure]] = session

    groups = ["base", "historical_novel", "current_novel"]
    mix = []
    for a in range(3):
        mask = true_group == a
        for j in range(3):
            count = int((mask & (pred_group == j) & err).sum())
            mix.append(dict(method=method,seed=seed,session=session,
                            true_group=groups[a],pred_group=groups[j],
                            n_source=int(mask.sum()),n_source_errors=int((mask & err).sum()),
                            n_correct=int((mask & ok).sum()) if a==j else 0,
                            n_wrong=count,pct_of_source=percent(count,mask.sum()),
                            pct_of_source_errors=percent(count,(mask & err).sum())))
    append_csv(out/"group_confusion.csv",mix)

    classes, pairs = [], []
    cm = np.zeros((end,end), dtype=np.int64)
    np.add.at(cm,(y,pred),1)
    for c in range(end):
        mask = y == c
        num = int(mask.sum())
        wrong = num-int(cm[c,c])
        base_wrong = int(cm[c,:base].sum()) - (int(cm[c,c]) if c<base else 0)
        novel_wrong = int(cm[c,base:].sum()) - (int(cm[c,c]) if c>=base else 0)
        classes.append(dict(method=method,seed=seed,session=session,class_id=c,
                            class_name=dm.class_names[c],class_group=groups[group_id(np.array([c]),base,start,session)[0]],
                            n_test=num,n_correct=int(cm[c,c]),acc=percent(cm[c,c],num),
                            wrong_to_base_count=base_wrong,wrong_to_base_pct=percent(base_wrong,num),
                            wrong_to_novel_count=novel_wrong,wrong_to_novel_pct=percent(novel_wrong,num),
                            mean_margin=float(result["margin"][mask].mean()),
                            mean_rank=float(result["rank"][mask].mean())))
        for p in np.flatnonzero(cm[c]):
            if p != c:
                count = int(cm[c,p])
                pairs.append(dict(method=method,seed=seed,session=session,true_id=c,
                                  true_name=dm.class_names[c],pred_id=int(p),pred_name=dm.class_names[p],
                                  count=count,pct_of_true_class=percent(count,num),
                                  pct_of_true_class_errors=percent(count,wrong)))
    append_csv(out/"class_results.csv",classes)
    append_csv(out/"confusion_pairs.csv",pairs)
    records=[]
    for j,i in enumerate(ids):
        records.append(dict(method=method,seed=seed,session=session,test_index=int(i),
                            image=sample_name(dm,i),true_id=int(y[j]),true_name=dm.class_names[y[j]],
                            pred_id=int(pred[j]),pred_name=dm.class_names[pred[j]],correct=int(ok[j]),
                            true_group=groups[true_group[j]],pred_group=groups[pred_group[j]],
                            true_score=float(result["true_score"][j]),rival_id=int(result["rival"][j]),
                            rival_name=dm.class_names[result["rival"][j]],
                            rival_score=float(result["rival_score"][j]),margin=float(result["margin"][j]),
                            rank=int(result["rank"][j]),previous_pred=int(previous[i]),
                            first_correct_to_wrong_session=int(first_failure[i]),
                            transition=("correct_to_wrong" if lost[j] else "wrong_to_correct" if rescued[j]
                                        else "first_seen" if not old[j] else "unchanged_correctness")))
    append_csv(out/"sample_predictions.csv",records)
    append_csv(out/"failure_samples.csv",[r for r in records if not r["correct"]])
    previous[ids] = pred
    print(f"{method} S{session}: acc={row['acc']:.3f} "
          f"base={row['base_acc']} novel={row['novel_acc']} "
          f"B->N={row['base_to_novel_pct']} N->B={row['novel_to_base_pct']}",flush=True)
    return row


def compare(dm, seed, session, ids, y, results, out):
    rows, samples = [], []
    for left,right in (("clip","bimc_cil"),("clip","bimc_fscil"),("bimc_cil","bimc_fscil")):
        a,b = results[left],results[right]
        for name,mask in (("all",np.ones(len(y),bool)),("base",y<dm.num_init_cls),("novel",y>=dm.num_init_cls)):
            lost = a["ok"] & ~b["ok"] & mask
            gained = ~a["ok"] & b["ok"] & mask
            rows.append(dict(seed=seed,session=session,reference=left,target=right,group=name,
                             n=int(mask.sum()),both_correct=int((a["ok"]&b["ok"]&mask).sum()),
                             correct_to_wrong=int(lost.sum()),wrong_to_correct=int(gained.sum()),
                             both_wrong=int((~a["ok"]&~b["ok"]&mask).sum()),
                             harm_pct=percent(lost.sum(),(a["ok"]&mask).sum()),
                             rescue_pct=percent(gained.sum(),(~a["ok"]&mask).sum())))
        for j in np.flatnonzero(a["ok"] != b["ok"]):
            samples.append(dict(seed=seed,session=session,reference=left,target=right,
                                test_index=int(ids[j]),image=sample_name(dm,ids[j]),
                                true_id=int(y[j]),true_name=dm.class_names[y[j]],
                                reference_pred=int(a["pred"][j]),target_pred=int(b["pred"][j]),
                                reference_margin=float(a["margin"][j]),target_margin=float(b["margin"][j]),
                                transition="correct_to_wrong" if a["ok"][j] else "wrong_to_correct"))
    append_csv(out/"paired_transitions.csv",rows)
    append_csv(out/"paired_changed_samples.csv",samples)


@torch.inference_mode()
def run(dataset,args):
    cfg=setup_cfg(str(ROOT/"configs/datasets"/(dataset+".yaml")),
                  str(ROOT/"configs/trainers/bimc.yaml"))
    cfg.defrost()
    if args.data_root:
        cfg.DATASET.ROOT=args.data_root
    cfg.SEED=args.seed
    cfg.MODEL.BACKBONE.NAME=args.backbone
    cfg.TRAINER.BiMC.PREC="fp32"
    cfg.TRAINER.BiMC.USING_ENSEMBLE=False
    cfg.DATALOADER.NUM_WORKERS=args.workers
    cfg.freeze()
    dm=DatasetManager(cfg)
    validate(dm,dataset)
    cached=features(dm,cfg,args)
    train,ty,test,yall,text=(cached[k] for k in ("train","train_y","test","test_y","text"))
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(yall,dm.test_targets):
        raise ValueError("Feature cache labels mismatch")
    text=torch.from_numpy(text).to(args.device)
    test=torch.from_numpy(test).to(args.device)
    train=torch.from_numpy(train)
    desc=description_bank(dm,cfg,args) if cfg.TRAINER.BiMC.TEXT_CALIBRATION else text
    beta=float(cfg.DATASET.BETA)
    lam=float(cfg.TRAINER.BiMC.LAMBDA_T) if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
    vlam=float(cfg.TRAINER.BiMC.LAMBDA_I)
    tau=float(cfg.TRAINER.BiMC.TAU)
    base=dm.num_init_cls
    full,few=support_indices(dm,args.seed)
    out=Path(args.output)/dataset/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True,exist_ok=False)
    print("Results directory:",out,flush=True)
    (out/"config.yaml").write_text(cfg.dump(),encoding="utf-8")
    (out/"metadata.json").write_text(json.dumps(dict(dataset=dataset,seed=args.seed,
        git=collect_git_info(),class_names=list(dm.class_names),
        class_tasks=[list(map(int,t)) for t in dm.class_index_in_task],
        ensemble=False,precision="fp32",trainable_parameters=0,
        note="Original non-ensemble BiMC fused-prototype logits (pre-softmax). "
             "Full feature cache is offline; only current supports and historical stored prototypes used.",
        score_definition="cosine to normalized fused calibrated prototype",
        methods={"clip":"zero-shot", "bimc_cil":"full-shot novel",
                 "bimc_fscil":"5-shot novel"},args=vars(args)),indent=2),encoding="utf-8")
    (out/"support_indices.json").write_text(json.dumps(
        {name:{str(c):idx.tolist() for c,idx in bank.items()}
         for name,bank in (("bimc_cil",full),("bimc_fscil",few))}),encoding="utf-8")
    methods=("clip","bimc_cil","bimc_fscil")
    previous={m:np.full(len(yall),-1,dtype=np.int64) for m in methods}
    first_failure={m:np.full(len(yall),-1,dtype=np.int64) for m in methods}
    raw_banks={m:[] for m in methods[1:]}
    cal_banks={m:[] for m in methods[1:]}
    rows=[]
    for session,task in enumerate(dm.class_index_in_task):
        start,end=int(task[0]),int(task[-1])+1
        ids=np.flatnonzero(yall<end)
        y=yall[ids]
        q=test[ids.tolist()]
        scores={"clip":(q@text[:end].T).cpu().numpy()}
        artifacts=dict(test_index=ids,labels=y,clip=scores["clip"])
        for m,picked in (("bimc_cil",full),("bimc_fscil",few)):
            # Same normalized means, base-only visual calibration and text
            # calibration formula as models/bimc.py; no diversity branches.
            raw=F.normalize(torch.stack([train[picked[int(c)].tolist()].mean(0)
                                         for c in task]).to(args.device),dim=-1)
            cal=raw
            if session>0 and cfg.TRAINER.BiMC.VISION_CALIBRATION:
                bproto=F.normalize(raw_banks[m][0],dim=-1)
                weights=torch.softmax((F.normalize(raw,dim=-1)@bproto.T)*tau,dim=1)
                delta=F.normalize(weights@bproto,dim=-1)
                cal=F.normalize((1-vlam)*raw+vlam*delta,dim=-1)
            raw_banks[m].append(raw)
            cal_banks[m].append(cal)
            visual=torch.cat(cal_banks[m])
            fused=F.normalize(beta*((1-lam)*text[:end]+lam*desc[:end])+(1-beta)*visual,dim=-1)
            scores[m]=(q@fused.T).cpu().numpy()
            artifacts[m]=scores[m]
            artifacts[m+"_raw_visual"]=(q@torch.cat(raw_banks[m]).T).cpu().numpy()
            artifacts[m+"_calibrated_visual"]=(q@visual.T).cpu().numpy()
            artifacts[m+"_fused_prototypes"]=fused.cpu().numpy()
        if session==0:
            np.testing.assert_allclose(scores["bimc_cil"],scores["bimc_fscil"],atol=1e-6,rtol=1e-6)
        results={m:details(scores[m],y) for m in methods}
        for m in methods:
            rows.append(evaluate(dm,m,args.seed,session,end,start,base,ids,y,scores[m],
                                 results[m],previous[m],first_failure[m],out))
        compare(dm,args.seed,session,ids,y,results,out)
        np.savez_compressed(out/f"session_{session:02d}_scores.npz",**artifacts)
        write_csv(out/"session_results.csv",rows)
    summary=[]
    for m in methods:
        r=[v for v in rows if v["method"]==m]
        acc=[v["acc"] for v in r]
        summary.append(dict(method=m,seed=args.seed,final_acc=acc[-1],avg_acc=float(np.mean(acc)),
                            final_base_acc=r[-1]["base_acc"],final_novel_acc=r[-1]["novel_acc"]))
        print(m,"Final acc:",[round(a,3) for a in acc],flush=True)
    write_csv(out/"overall_results.csv",summary)
    print("Completed:",out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--data-root",default=None)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/bimc_what_fails")
    args=p.parse_args()
    if args.seed<0 or args.batch<1 or args.workers<0:
        p.error("Invalid seed/batch/workers")
    if args.dataset=="all" and args.data_root:
        p.error("--data-root requires a single dataset")
    os.chdir(ROOT)
    for ds in DATASETS if args.dataset=="all" else [args.dataset]:
        run(ds,args)


if __name__=="__main__":
    main()
