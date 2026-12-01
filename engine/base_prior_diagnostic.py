"""Paired, training-free base-prior diagnosis using original BiMC (no ensemble)."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.data_manager import DatasetManager, TaskDataset
from models.bimc import BiMC
from utils.evaluator import AccuracyEvaluator
from utils.experiment_logger import collect_git_info, log_metrics

ARMS = ('clip_zero_shot', 'bimc_no_visual_cal', 'bimc_original')


def select_indices(targets, class_ids, shot, seed):
    """Same per-class support indices whenever that class is few-shot.

    A full-data base class uses all images, in original dataset order.
    This is a matched diagnostic sampler, not the historical global RNG sampler.
    """
    result = []
    for c in class_ids:
        c = int(c)
        candidates = np.flatnonzero(np.asarray(targets) == c)
        if len(candidates) == 0:
            raise ValueError(f'Missing images for class {c}')
        if shot != -1:
            if shot < 1 or len(candidates) < shot:
                raise ValueError(f'Cannot sample {shot} distinct images for class {c}')
            rng = np.random.RandomState((int(seed) + 100003 * c) % (2**32))
            candidates = rng.choice(candidates, shot, replace=False)
        result.append(candidates)
    return np.concatenate(result)


def make_loader(dm, indices, source, batch_size):
    x, y = (dm.train_data, dm.train_targets) if source == 'train' else (dm.test_data, dm.test_targets)
    ds = TaskDataset(np.asarray(x)[indices], np.asarray(y)[indices], dm.test_transform,
                     class_name=dm.class_names)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=dm.num_workers, pin_memory=True, drop_last=False)


def fused_proto(text, descriptions, visual, beta, lambda_t):
    # Exact original BiMC no-ensemble prototype formula.
    return F.normalize(beta * ((1-lambda_t)*text + lambda_t*descriptions)
                       + (1-beta)*visual, dim=-1)


def pct(mask, event):
    n = int(mask.sum().item())
    return round(100 * int((mask & event).sum().item()) / n, 4) if n else None


def bias_stats(pred, labels, num_base, current_start):
    base = labels < num_base
    novel = ~base
    current = labels >= current_start
    return dict(novel_to_base_pct=pct(novel, pred < num_base),
                base_to_novel_pct=pct(base, pred >= num_base),
                current_to_old_pct=pct(current, pred < current_start) if current_start else None,
                old_to_current_pct=pct(~current, pred >= current_start) if current_start else None)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


@torch.no_grad()
def run_diagnostic(cfg, protocol, output):
    if cfg.TRAINER.BiMC.USING_ENSEMBLE:
        raise ValueError('Diagnostic requires original no-ensemble BiMC')
    if not cfg.TRAINER.BiMC.VISION_CALIBRATION or not cfg.TRAINER.BiMC.TEXT_CALIBRATION:
        raise ValueError('Use original BiMC calibration settings')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(cfg.dump(), encoding='utf-8')
    dm = DatasetManager(cfg)
    model = BiMC(cfg, dm.template, cfg.DEVICE.DEVICE_NAME).eval().requires_grad_(False)
    evaluator = AccuracyEvaluator(dm.class_index_in_task)
    device = cfg.DEVICE.DEVICE_NAME
    nbase = len(dm.class_index_in_task[0])
    if sum(map(len, dm.class_index_in_task)) != cfg.DATASET.NUM_CLASSES:
        raise ValueError('Dataset class count mismatch')
    text_bank, desc_bank, raw_bank, calibrated_bank = [], [], [], []
    query_cache, label_cache = [], []  # offline evaluation only; never used for calibration
    support_manifest, rows = [], []
    git = collect_git_info()
    beta, lam = cfg.DATASET.BETA, cfg.TRAINER.BiMC.LAMBDA_T

    for task, group in enumerate(dm.class_index_in_task):
        start = time.perf_counter()
        group = [int(c) for c in group]
        first = group[0]
        names = np.array(dm.class_names)[group]
        shot = cfg.DATASET.NUM_BASE_SHOT if task == 0 else cfg.DATASET.NUM_INC_SHOT
        indices = select_indices(dm.train_targets, group, shot, cfg.SEED)
        support_manifest.append(dict(task_id=task, class_ids=group, names=names.tolist(),
                                     source_train_indices=indices.tolist()))
        train_loader = make_loader(dm, indices, 'train',
                      dm.train_batchsize_base if task == 0 else dm.train_batchsize_inc)
        text, _ = model.inference_text_feature(names, dm.template, first)
        _, _, desc = model.inference_all_description_feature(names, cfg.DATASET.GPT_PATH, first)
        features, targets, raw = model.inference_all_img_feature(train_loader, first)
        if targets.unique().tolist() != group:
            raise ValueError('Prototype class order mismatch')
        del features, targets, train_loader
        if task == 0:
            base = raw.clone()
            calibrated = raw
            coverage = None
        else:
            calibrated = model.soft_calibration(base, raw)
            coverage = float((F.normalize(raw.float(),dim=-1) @
                              F.normalize(base.float(),dim=-1).T).max(1).values.mean().item())
        text_bank.append(text)
        desc_bank.append(desc)
        raw_bank.append(raw)
        calibrated_bank.append(calibrated)
        t, d, v, vc = map(torch.cat, (text_bank, desc_bank, raw_bank, calibrated_bank))
        weights = dict(clip_zero_shot=t,
                       bimc_no_visual_cal=fused_proto(t,d,v,beta,lam),
                       bimc_original=fused_proto(t,d,vc,beta,lam))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stats_seconds = time.perf_counter()-start
        eval_start = time.perf_counter()

        # Only encode test images of classes introduced NOW; retain normalized
        # frozen CLIP features for subsequent offline evaluation. No future data,
        # test labels or test features are used by any prototype/weight update.
        test_indices = select_indices(dm.test_targets, group, -1, cfg.SEED)
        test_loader = make_loader(dm, test_indices, 'test', dm.test_batchsize)
        q, y = [], []
        for batch in test_loader:
            images, labels = model.parse_batch(batch)
            q.append(F.normalize(model.extract_img_feature(images),dim=-1).cpu())
            y.append(labels.cpu())
        query_cache.append(torch.cat(q))
        label_cache.append(torch.cat(y))
        labels = torch.cat(label_cache)
        scores = {arm: [] for arm in ARMS}
        for part in torch.cat(query_cache).split(dm.test_batchsize):
            part = part.to(device)
            for arm in ARMS:
                score = part @ weights[arm].T
                if arm != 'clip_zero_shot':
                    score = F.softmax(score,dim=-1)
                scores[arm].append(score.cpu())
        scores = {k:torch.cat(v) for k,v in scores.items()}
        predictions = {k:v.argmax(dim=-1) for k,v in scores.items()}
        acc = {k:dict(**evaluator.calc_accuracy(v,labels,task),
                      **bias_stats(predictions[k],labels,nbase,first))
               for k,v in scores.items()}
        before = predictions['bimc_no_visual_cal']==labels
        after = predictions['bimc_original']==labels
        novel = labels>=nbase
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        row = dict(task_id=task, seen_classes=len(t), current_classes=group,
                   methods=acc, max_base_similarity_mean=coverage,
                   calibration_gain_pp=round(acc['bimc_original']['mean_acc']-acc['bimc_no_visual_cal']['mean_acc'],4),
                   novel_wrong_to_right_pct=pct(novel, ~before & after),
                   novel_right_to_wrong_pct=pct(novel, before & ~after),
                   statistics_seconds=stats_seconds,
                   evaluation_seconds=time.perf_counter()-eval_start)
        rows.append(row)
        print(f'{protocol} task {task:02d} seen={len(t)}: '+
              ' | '.join(f"{arm}={acc[arm]['mean_acc']:.2f}" for arm in ARMS)+
              f" | visual gain={row['calibration_gain_pp']:+.2f} pp",flush=True)
        logged = {f'{arm}/{key}':value for arm, metrics in acc.items()
                  for key,value in metrics.items()
                  if isinstance(value,(int,float))}
        logged['visual_calibration_gain_pp'] = row['calibration_gain_pp']
        log_metrics(logged,step=task)
        summary = {}
        for arm in ARMS:
            a = [r['methods'][arm]['mean_acc'] for r in rows]
            last = rows[-1]['methods'][arm]
            summary[arm] = dict(avg_acc=sum(a)/len(a), last_acc=a[-1], base_session_acc=a[0],
                                final_base_acc=last['base_avg_acc'], final_novel_acc=last['inc_avg_acc'],
                                final_hm=last['harmonic_acc'], final_novel_to_base_pct=last['novel_to_base_pct'],
                                session_acc=a)
        result = dict(protocol=protocol, dataset=cfg.DATASET.NAME, seed=cfg.SEED, git=git,
                      complete=len(rows)==dm.num_tasks, base_classes=nbase,
                      base_shot=cfg.DATASET.NUM_BASE_SHOT, inc_way=cfg.DATASET.NUM_INC_CLS,
                      inc_shot=cfg.DATASET.NUM_INC_SHOT, class_order=list(range(cfg.DATASET.NUM_CLASSES)),
                      trainable_parameters=0, summaries=summary, sessions=rows,
                      total_seconds=sum(r['statistics_seconds']+r['evaluation_seconds'] for r in rows))
        atomic_json(output/'support_indices.json',support_manifest)
        atomic_json(output/'metrics.json',result)
    return result
