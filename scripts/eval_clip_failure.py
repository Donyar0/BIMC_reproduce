"""Frozen CLIP FSCIL diagnostic suite E0-E6. Run from repository root."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from yacs.config import CfgNode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import extend_cfg
from datasets.data_manager import DatasetManager, TaskDataset
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip
from utils.experiment_logger import collect_git_info

DATASETS = ("cifar100", "cub200", "miniimagenet")
PROMPT = "a photo of a {}."


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def config(dataset, args):
    cfg = CfgNode()
    extend_cfg(cfg)
    cfg.merge_from_file(str(ROOT / "configs" / "datasets" / (dataset + ".yaml")))
    if args.data_root:
        cfg.DATASET.ROOT = args.data_root
    cfg.MODEL.BACKBONE.NAME = args.backbone
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE = args.batch
    cfg.DATALOADER.TRAIN.BATCH_SIZE_INC = args.batch
    cfg.DATALOADER.TEST.BATCH_SIZE = args.batch
    cfg.SEED = args.seed
    return cfg


def fingerprint(dm, cfg):
    h = hashlib.sha256()
    h.update(json.dumps([str(Path(cfg.DATASET.ROOT).resolve()),
                         cfg.DATASET.NAME, cfg.MODEL.BACKBONE.NAME,
                         PROMPT, list(dm.class_names),
                         str(dm.test_transform), "fp32-v1"], sort_keys=True).encode())
    for data, labels in [(dm.train_data, dm.train_targets), (dm.test_data, dm.test_targets)]:
        h.update(np.asarray(labels, dtype=np.int64).tobytes())
        if isinstance(data, np.ndarray) and data.dtype.kind not in "OUS":
            h.update(np.ascontiguousarray(data).tobytes())
        else:
            for p in data:
                p = Path(p)
                stat = p.stat()
                h.update(str((str(p), stat.st_size, stat.st_mtime_ns)).encode())
    return h.hexdigest()[:24]


@torch.inference_mode()
def features(dm, cfg, args):
    cache = Path(args.cache_dir) / cfg.DATASET.NAME.lower()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (fingerprint(dm, cfg) + ".npz")
    if path.exists() and not args.rebuild_cache:
        print("Loading feature cache:", path, flush=True)
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)

    def encode(data, labels, name):
        ds = TaskDataset(data, labels, dm.test_transform)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
        chunks, ys = [], []
        for b in tqdm(loader, desc=name):
            x = b["image"].to(args.device, non_blocking=True)
            chunks.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy())
            ys.append(b["label"].numpy())
        y = np.concatenate(ys).astype(np.int64)
        if not np.array_equal(y, np.asarray(labels)):
            raise RuntimeError("Feature/label ordering mismatch")
        return np.concatenate(chunks), y

    prompts = [PROMPT.format(c.replace("_", " ").replace("-", " ")) for c in dm.class_names]
    tokens = clip.tokenize(prompts)
    text = torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(), dim=-1).cpu()
                      for t in tokens.split(args.batch)]).numpy()
    train, train_y = encode(dm.train_data, dm.train_targets, "train (offline cache)")
    test, test_y = encode(dm.test_data, dm.test_targets, "test")
    payload = dict(train=train, train_y=train_y, test=test, test_y=test_y, text=text)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)
    print("Saved feature cache:", path, flush=True)
    return payload


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Zero norm prototype")
    return x / norm


def sample_orders(labels, nclass, seed):
    # Independent per-class RNG: same supports at every session, nested across shots.
    return [np.random.default_rng(np.random.SeedSequence([seed, c])).permutation(
        np.flatnonzero(labels == c)) for c in range(nclass)]


def make_bank(train, orders, base, base_shot, shot):
    picked = []
    for c, idx in enumerate(orders):
        n = base_shot if c < base else shot
        chosen = idx if n == -1 else idx[:n]
        if not len(chosen):
            raise ValueError(f"Empty training class {c}")
        picked.append(chosen)
    bank = unit(np.stack([train[idx].mean(axis=0) for idx in picked]))
    return bank, picked


def accuracy(correct, mask):
    return float(correct[mask].mean() * 100) if mask.any() else None


def ratio(mask, denominator):
    return float(100 * (mask & denominator).sum() / denominator.sum()) if denominator.any() else None


def stats(scores, labels, ends, base, name, shot, seed, out, keep_scores):
    rows, details = [], {}
    prev = None
    zero = None
    for session, end in enumerate(ends):
        ids = np.flatnonzero(labels < end)
        y = labels[ids]
        s = scores[ids, :end]
        pred = s.argmax(axis=1)
        true = s[np.arange(len(y)), y]
        other = s.copy()
        other[np.arange(len(y)), y] = -np.inf
        rival = other.argmax(axis=1)
        margin = true - other.max(axis=1)
        ok = pred == y
        rank = 1 + (s > true[:, None]).sum(axis=1)
        bmask, nmask = y < base, y >= base
        first = (y >= base) & (y < ends[min(1, len(ends)-1)])
        row = dict(method=name, shot=shot, seed=seed, session=session, classes=end,
                   acc=accuracy(ok, np.ones(len(y), dtype=bool)),
                   base_acc=accuracy(ok,bmask), novel_acc=accuracy(ok,nmask),
                   session1_acc=accuracy(ok,first),
                   base_margin=float(margin[bmask].mean()) if bmask.any() else None,
                   session1_margin=float(margin[first].mean()) if first.any() else None,
                   margin=float(margin.mean()), mean_rank=float(rank.mean()),
                   novel_to_base_pct=ratio(pred < base,nmask),
                   base_to_novel_pct=ratio(pred >= base,bmask),
                   task_acc=json.dumps([accuracy(ok, (y >= (ends[t-1] if t else 0)) &
                                                   (y < ends[t])) for t in range(session+1)]))
        ba, na = row["base_acc"], row["novel_acc"]
        row["harmonic"] = (2*ba*na/(ba+na) if ba+na else 0.) if na is not None else None
        if prev is not None:
            old = y < ends[session-1]
            prev_ok = prev[ids[old]] == y[old]
            now_ok = ok[old]
            row["old_correct_to_wrong_pct"] = ratio(~now_ok,prev_ok)
            row["old_wrong_to_correct_pct"] = ratio(now_ok,~prev_ok)
            row["old_cohort_acc"] = accuracy(ok,old)
        prev = np.full(len(labels), -1, dtype=np.int64)
        prev[ids] = pred
        details.update({f"s{session}_{k}": v for k,v in
                        dict(test_index=ids, label=y, pred=pred, rival=rival,
                             margin=margin, rank=rank, true_score=true).items()})
        rows.append(row)
    if keep_scores:
        # Full score matrix is an OFFLINE analysis artifact; actual predictions above
        # always mask future classes. Do not use future class scores for adaptation.
        details["offline_all_class_scores"] = scores.astype(np.float32)
    np.savez_compressed(out / f"{name}_shot{shot}_seed{seed}.npz", **details)
    return rows


def run(dataset, args):
    cfg = config(dataset, args)
    dm = DatasetManager(cfg)
    c = len(dm.class_names)
    base = len(dm.class_index_in_task[0])
    ends = [int(np.max(t))+1 for t in dm.class_index_in_task]
    expected = np.arange(c)
    if not np.array_equal(np.concatenate(dm.class_index_in_task), expected):
        raise ValueError("Expected contiguous class IDs as in BiMC DatasetManager")
    if not np.array_equal(np.unique(dm.train_targets), expected) or not np.array_equal(np.unique(dm.test_targets), expected):
        raise ValueError("Train/test labels do not cover expected classes")
    # Existing miniImageNet loader maps CSV labels separately; explicitly validate.
    if dataset == "miniimagenet":
        def csv_order(name):
            with open(Path(dm.root)/"miniimagenet"/"split"/(name+".csv"), newline="") as f:
                reader = csv.reader(f)
                next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if csv_order("train") != csv_order("test"):
            raise ValueError("MiniImageNet train/test CSV class order mismatch; fix mapping before analysis")
    z = features(dm,cfg,args)
    train, ty, test, y, text = (z[k] for k in ("train","train_y","test","test_y","text"))
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError("Stale cache labels")
    out = Path(args.output) / dataset / datetime.now().strftime("seed_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out/"metadata.json").write_text(json.dumps(dict(
        dataset=dataset, class_names=list(dm.class_names), session_ends=ends,
        prompt=PROMPT, args=vars(args), git=collect_git_info(),
        note="Full train cache and full-shot reference are offline diagnostics; no future class scores used in session predictions.",
        train_count=np.bincount(ty,minlength=c).tolist(),
        test_count=np.bincount(y,minlength=c).tolist()), indent=2), encoding="utf-8")
    device = torch.device(args.device)
    q = torch.from_numpy(test).to(device)
    def score(bank):
        return (q @ torch.from_numpy(bank).to(device).T).cpu().numpy()
    ts = score(text)
    rows = stats(ts,y,ends,base,"text",0,args.seed,out,not args.no_scores)
    transitions, interaction, stability, summary = [], [], [], []
    class_rows, bank_data = [], {}
    for seed in range(args.seed,args.seed+args.repeats):
        orders = sample_orders(ty,c,seed)
        full_bank,_ = make_bank(train,orders,base,-1,-1)
        for shot in args.shots:
            bank,picked = make_bank(train,orders,base,cfg.DATASET.NUM_BASE_SHOT,shot)
            # E5: full novel training data, same base support policy.
            # E3 control: independently assemble banks in arrival order.
            online = np.concatenate([unit(np.stack([train[picked[i]].mean(axis=0)
                                    for i in task])) for task in dm.class_index_in_task],axis=0)
            np.testing.assert_allclose(online,bank,atol=1e-6,rtol=1e-6)
            key = f"shot{shot}_seed{seed}"
            bank_data[key+"_visual"] = bank
            for i,idx in enumerate(picked):
                bank_data[f"{key}_class{i}_support"] = idx
                class_rows.append(dict(seed=seed,shot=shot,class_id=i,
                    class_name=dm.class_names[i],n_support=len(idx),
                    reference_cosine=float(bank[i]@full_bank[i]),
                    prototype_error=float(np.linalg.norm(bank[i]-full_bank[i]))))
            vs = score(bank)
            # alpha is text score weight. No tuning on test data.
            fs = args.alpha * ts + (1-args.alpha) * vs
            for name,s in [("visual",vs),("fusion",fs)]:
                current = stats(s,y,ends,base,name,shot,seed,out,not args.no_scores)
                rows.extend(current)
                for session,end in enumerate(ends):
                    ids = np.flatnonzero(y < end)
                    a = ts[ids,:end].argmax(1)==y[ids]
                    b = s[ids,:end].argmax(1)==y[ids]
                    for group,mask in [("all",np.ones(len(ids),dtype=bool)),
                                        ("base",y[ids]<base),("novel",y[ids]>=base)]:
                        transitions.append(dict(method=name,shot=shot,seed=seed,session=session,
                            group=group,n=int(mask.sum()),both_correct=int((a&b&mask).sum()),
                            rescued=int((~a&b&mask).sum()),harmed=int((a&~b&mask).sum()),
                            both_wrong=int((~a&~b&mask).sum()),
                            rescue_rate_pct=ratio(b,~a&mask),harm_rate_pct=ratio(~b,a&mask)))
                if len(ends)>1:
                    first,last=current[1],current[-1]
                    interaction.append(dict(method=name,shot=shot,seed=seed,
                        session1_initial_acc=first["session1_acc"],
                        session1_final_acc=last["session1_acc"],
                        expansion_loss=first["session1_acc"]-last["session1_acc"],
                        expansion_margin_loss=first["session1_margin"]-last["session1_margin"]))
                summary.append(dict(method=name,shot=shot,seed=seed,
                                    final_acc=current[-1]["acc"],
                                    avg_acc=float(np.mean([r["acc"] for r in current]))))
                print(dataset,name,"shot",shot,"seed",seed,
                      "Final acc:",[round(r["acc"],2) for r in current],flush=True)
    # E4: across-seed dispersion; compare predictions for exactly the same cohort.
    for name in ("visual","fusion"):
        for shot in args.shots:
            for session,end in enumerate(ends):
                group=[r for r in rows if r["method"]==name and r["shot"]==shot and r["session"]==session]
                preds=[]
                for r in group:
                    with np.load(out/f"{name}_shot{shot}_seed{r['seed']}.npz") as f:
                        preds.append(f[f"s{session}_pred"])
                pairs=[np.mean(preds[i]!=preds[j])*100 for i in range(len(preds)) for j in range(i)]
                vals=[r["acc"] for r in group]
                stability.append(dict(method=name,shot=shot,session=session,
                    repeats=len(vals),acc_mean=float(np.mean(vals)),
                    acc_std=float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                    prediction_disagreement_pct=float(np.mean(pairs)) if pairs else None))
    # E6 paired difference-in-differences, against full-shot reference.
    refs={(r["method"],r["seed"]):r for r in interaction if r["shot"]==-1}
    for r in interaction:
        ref=refs.get((r["method"],r["seed"]))
        if ref:
            r["excess_expansion_loss_vs_full"]=r["expansion_loss"]-ref["expansion_loss"]
            r["excess_margin_loss_vs_full"]=r["expansion_margin_loss"]-ref["expansion_margin_loss"]
    text_rows=[r for r in rows if r["method"]=="text"]
    summary.insert(0,dict(method="text",shot=0,seed=args.seed,final_acc=text_rows[-1]["acc"],
                         avg_acc=float(np.mean([r["acc"] for r in text_rows]))))
    for name,data in [("session_metrics",rows),("summary",summary),("zero_shot_transitions",transitions),
                      ("prototype_diagnostics",class_rows),("sampling_stability",stability),
                      ("shot_expansion_interaction",interaction)]:
        write_csv(out/(name+".csv"),data)
    np.savez_compressed(out/"banks_and_support_indices.npz",text=text,**bank_data)
    # Feature cache stores original train/test array indices; prediction artifacts reference them.
    print("Results directory:",out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data-root",default=None,help="Override root for a single dataset")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--shots",nargs="+",type=int,default=[1,5,10,20,-1])
    p.add_argument("--alpha",type=float,default=0.5,help="Text score weight")
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--output",default="output/clip_failure_analysis")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--no-scores",action="store_true",help="Save predictions/margins without full score matrices")
    args=p.parse_args()
    if args.repeats<1 or args.seed<0 or args.batch<1 or not 0<=args.alpha<=1:
        p.error("Invalid repeat/seed/batch/alpha")
    if any(s==0 or s < -1 for s in args.shots) or len(set(args.shots))!=len(args.shots):
        p.error("Use unique positive shot counts and -1 for full")
    if args.dataset=="all" and args.data_root:
        p.error("--data-root requires a single dataset")
    for ds in DATASETS if args.dataset=="all" else [args.dataset]:
        run(ds,args)


if __name__=="__main__":
    main()
