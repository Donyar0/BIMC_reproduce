"""Frozen FSCIL diagnostics, from repo root with OPENBLAS_NUM_THREADS=1.
Residual and spatial scores are probes, not QR-Prompt or SGLC reproductions.
The centered span includes target texts. Expansion isolates the effect of
adding text directions with old supports and candidates held fixed.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from eval_subspace_e8 import span, unit, save

BASE = ('clip', 'visual', 'fusion', 'residual', 'local')


def patches(dm, cfg, args):
    import torch
    from eval_clip_failure import fingerprint, load_clip_to_cpu, TaskDataset
    root = Path(args.cache_dir) / cfg.DATASET.NAME.lower()
    root.mkdir(parents=True, exist_ok=True)
    path = root / (fingerprint(dm, cfg) + '_last_grid2_v1.npz')
    if path.exists() and not args.rebuild_cache:
        with np.load(path) as f:
            return f['train'], f['test']
    model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    buf = []

    def capture(module, inputs, out):
        # OpenAI CLIP ViT-B/16, sequence first, drop CLS.
        z = out[1:].transpose(0, 1).float()
        if z.shape[1:] != (196, 768):
            raise ValueError(z.shape)
        grid = z.reshape(len(z), 2, 7, 2, 7, 768).mean((2, 4))
        buf.append(torch.nn.functional.normalize(grid.flatten(1), dim=1).half().cpu())

    handle = model.visual.transformer.resblocks[-1].register_forward_hook(capture)
    result = {}
    try:
        with torch.inference_mode():
            for split in ['train', 'test']:
                labels = np.asarray(getattr(dm, split+'_targets'))
                ds = TaskDataset(getattr(dm, split+'_data'), labels, dm.test_transform)
                buf.clear()
                offset = 0
                for batch in torch.utils.data.DataLoader(ds, batch_size=args.batch,
                                                         num_workers=args.workers):
                    y = batch['label'].numpy()
                    if not np.array_equal(y, labels[offset:offset+len(y)]):
                        raise ValueError('Patch order mismatch')
                    model.encode_image(batch['image'].to(args.device))
                    offset += len(y)
                result[split] = torch.cat(buf).numpy()
                if len(result[split]) != len(labels):
                    raise ValueError('Patch count mismatch')
                print('Local features', split, offset, flush=True)
    finally:
        handle.remove()
    np.savez(path, **result)
    return result['train'], result['test']


def cosine(q, p):
    return unit(q) @ unit(p).T


def projected(q, p, v):
    return cosine(q @ v, p @ v)


def summarize(mask, hit, controls, group, target, **meta):
    # Counts have explicit denominators. All controls use the same five probes.
    wrong = mask & ~hit.any(0)
    right = mask & hit.all(0)
    fixes = (controls & wrong).sum(1)
    harms = (~controls & right).sum(1)
    return dict(**meta, group=group, n=int(mask.sum()), all_wrong=wrong.sum(),
                fixed=(wrong & target).sum(), random_fixed_mean=fixes.mean(),
                random_fixed_sd=fixes.std(), all_right=right.sum(),
                broken=(right & ~target).sum(), random_broken_mean=harms.mean(),
                vs_fusion_gain=(mask & ~hit[2] & target).sum(),
                vs_fusion_loss=(mask & hit[2] & ~target).sum())


def evaluate(z, local, tasks, base_shot, out, args):
    out.mkdir(parents=True, exist_ok=True)
    train, ty, query, labels, texts = (z[k] for k in ('train','train_y','test','test_y','text'))
    lx, lq = local
    if len(lx) != len(ty) or len(lq) != len(labels):
        raise ValueError('Local cache size')
    rng = np.random.RandomState(args.seed)
    random = np.random.default_rng(args.seed)
    b = len(tasks[0])
    means, grids, ids, rows, metrics, expansion = [], [], [], [], [], []
    previous = None
    for session, task in enumerate(tasks):
        old = len(means)
        for c in task:
            pool = np.flatnonzero(ty == c)
            k = args.shot if session else base_shot
            if c != len(means) or not len(pool) or (session and len(pool) < k):
                raise ValueError('Class order or support count')
            idx = pool if k == -1 or k >= len(pool) else rng.choice(pool, k, replace=False)
            ids.append(idx.tolist())
            means.append(train[idx].mean(0))
            grids.append(unit(lx[idx].astype('f')).mean(0))
        n = len(means)
        ix = np.flatnonzero(labels < n)
        q, y, t, p = query[ix], labels[ix], texts[:n], np.stack(means)
        if not np.array_equal(np.unique(y), np.arange(n)):
            raise ValueError('Test coverage')
        v, _ = span(t)
        # Each residual prototype removes the component parallel to its own text.
        residual = p - (p*t).sum(1, keepdims=True)*t
        scores = dict(clip=q@t.T, visual=cosine(q,p), residual=cosine(q,residual),
                      local=cosine(lq[ix].astype('f'), np.stack(grids)),
                      relation=projected(q,p,v))
        scores['fusion'] = scores['clip'] + scores['visual']
        if not all(np.isfinite(a).all() for a in scores.values()):
            raise ValueError('Nonfinite score')
        pred = {m:a.argmax(1) for m,a in scores.items()}
        hit = np.stack([pred[m] == y for m in BASE])
        target = pred['relation'] == y
        controls = []
        extra = []
        if old:
            keep = y < old
            before = projected(q[keep],p[:old],previous).argmax(1)
            after = scores['relation'][keep,:old].argmax(1)
        for _ in range(args.controls):
            w = np.linalg.qr(random.standard_normal(v.shape))[0].astype('f')
            controls.append(projected(q,p,w).argmax(1))
            if old:
                # Expand the previous space by equally many random orthogonal axes.
                d = v.shape[1]-previous.shape[1]
                a = w[:,:d]
                r = np.linalg.qr(a-previous@(previous.T@a))[0]
                extra.append(projected(q[keep],p[:old],np.column_stack((previous,r))).argmax(1))
        if old:
            truth = y[keep]
            np.savez_compressed(out/f'old_{session}.npz',test_id=ix[keep],truth=truth,
                                before=before,after=after,random_pred=extra)
            for name, mask in [('all',truth>=0),('base',truth<b),('past_novel',truth>=b)]:
                if not mask.any():
                    continue
                a, h = before[mask]==truth[mask], after[mask]==truth[mask]
                rand = (np.asarray(extra)[:,mask]==truth[mask]).mean(1)
                expansion.append(dict(session=session,group=name,n=len(a),added_dim=d,
                                      fixed=(~a & h).sum(),broken=(a & ~h).sum(),
                                      before_pct=100*a.mean(),after_pct=100*h.mean(),
                                      random_pct=100*rand.mean(),random_sd_pp=100*rand.std()))
        previous = v
        controls = np.stack(controls)
        np.savez_compressed(out/f'random_{session}.npz',test_id=ix,pred=controls)
        ctrl = controls == y
        # Rank of strongest wrong text competitor by semantic similarity.
        sim = t@t.T
        np.fill_diagonal(sim,-np.inf)
        ranks = (-sim).argsort(1).argsort(1)+1
        logits = scores['clip'].copy()
        logits[np.arange(len(y)), y] = -np.inf
        competitor = logits.argmax(1)
        rank = ranks[y,competitor]
        align = (unit(p)*t).sum(1)
        groups = dict(all=y>=0,base=y<b,novel=y>=b,current=y>=old,
                      past_novel=(y>=b)&(y<old),near=rank<=5,far=rank>5,
                      low_alignment=align[y]<np.median(align),
                      high_alignment=align[y]>=np.median(align))
        for m in BASE:
            groups[m+'_novel_to_base'] = (y>=b)&(pred[m]<b)
            groups[m+'_base_to_novel'] = (y<b)&(pred[m]>=b)
        for name, mask in groups.items():
            if mask.any():
                rows.append(summarize(mask,hit,ctrl,name,target,session=session))
                metrics.append(dict(session=session,group=name,n=mask.sum(),
                                    **{m:100*(a[mask]==y[mask]).mean() for m,a in pred.items()},
                                    random_pct=100*ctrl[:,mask].mean()))
        flags = dict(test_id=ix,truth=y,competitor=competitor,semantic_rank=rank,
                     alignment=align[y], **pred, baseline_hits=hit.sum(0),
                     unique_fix=~hit.any(0)&target, unique_break=hit.all(0)&~target,
                     random_hits=ctrl.sum(0))
        with (out/f'samples_{session}.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(flags)
            writer.writerows(zip(*flags.values()))
        print(out,session,
              'relation %.2f' % (100*target.mean()),flush=True)
    save(out,'errors',rows)
    save(out,'accuracy_pct',metrics)
    if expansion:
        save(out,'old_only',expansion)
    (out/'supports.json').write_text(json.dumps(ids))


def main(args):
    from eval_clip_failure import config, DatasetManager, features
    for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
        cfg = config(ds,args)
        dm = DatasetManager(cfg)
        z = features(dm,cfg,args)
        for split in ['train','test']:
            if not np.array_equal(z[split+'_y'],getattr(dm,split+'_targets')):
                raise ValueError('Feature order')
        folder = Path(args.output)/ds/f'shot{args.shot}_seed{args.seed}_r{args.controls}'
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'args.json').write_text(json.dumps(dict(vars(args),classes=list(dm.class_names))))
        evaluate(z,patches(dm,cfg,args),dm.class_index_in_task,dm.num_base_shot,folder,args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    parser.add_argument('--output',default='output/error_attribution')
    parser.add_argument('--shot',type=int,default=5)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--controls',type=int,default=10)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root')
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rebuild-cache',action='store_true')
    parser.set_defaults(backbone='ViT-B/16',cache_dir='output/representation_cache')
    args = parser.parse_args()
    if min(args.shot,args.controls)<1:
        parser.error('shot and controls must be positive')
    main(args)
