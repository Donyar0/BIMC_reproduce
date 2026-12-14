"""E1-E3 frozen CLIP base-class diagnostic (not an incremental benchmark).

python scripts/eval_representation_e1.py --self-test
python scripts/eval_representation_e1.py --dataset all --device cuda:0

A single independent reference split per class is fixed across repetitions.
Nested supports, test images and text-defined hard/easy pairs are identical
across probes. SD describes resampling on these pools, not a confidence interval.
Each layer records raw CLS, spatial 2x2 patch means and a sketch of patch
channel correlations. Shared orthogonal projections match dimensions for
CLS and spatial summaries. These are proxies, not semantic annotations.
Visual profiles use current support centroids as axes (reference centroids
for reference profiles). Text profiles use fixed class-name embeddings.
Do not interpret a stable profile as evidence of causal knowledge use.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F

DATASETS = ('cifar100', 'cub200', 'miniimagenet')
SHOTS = (1, 2, 5, 10, 20)


def unit(x):
    return F.normalize(x.float(), dim=-1)


def table(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan(y, classes, repeats, seed):
    rng = np.random.default_rng(seed)
    refs, draws = [], []
    for c in range(classes):
        indices = rng.permutation(np.flatnonzero(y == c))
        # Leave at least 2 extra examples so even the 20-shot set can vary.
        n = min(100, len(indices)//4, len(indices)-max(SHOTS)-2)
        if n < 2:
            raise ValueError(f'Class {c} has {len(indices)} train images; need >=24')
        refs.append(indices[:n])
        draws.append(np.stack([rng.permutation(indices[n:])[:max(SHOTS)]
                               for _ in range(repeats)]))
    return refs, np.stack(draws, axis=1)


def projection(width, dim, seed, device):
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(width, dim, generator=gen)).Q.to(device)


def summarize(tokens, proj, triangle):
    # Transformer residual block outputs [sequence, batch, width].
    h = tokens.transpose(0, 1).float()
    grid = int((h.shape[1]-1)**.5)
    if grid*grid != h.shape[1]-1 or grid % 2:
        raise ValueError('Expected square, even patch grid')
    patch = h[:, 1:] @ proj[:, :proj.size(1)//4]
    spatial = patch.reshape(len(h), 2, grid//2, 2, grid//2, -1).mean((2, 4))
    # Pearson correlations across spatial positions, no diagonal.
    v = patch[:, :, :32]
    v = F.normalize(v-v.mean(1, keepdim=True), dim=1)
    corr = v.transpose(1, 2) @ v
    return dict(cls=h[:, 0] @ proj, patch=spatial.flatten(1),
                corr=corr[:, triangle[0], triangle[1]])


@torch.no_grad()
def collect(model, loader, device, seed):
    blocks = model.visual.transformer.resblocks
    width = model.visual.conv1.out_channels
    if len(blocks) != 12 or width != 768:
        raise ValueError('Expected ViT-B/16')
    proj = projection(width, 512, seed, device)
    tri = torch.triu_indices(32, 32, 1, device=device)
    batch, chunks, labels = {}, {}, []

    def hook(layer):
        def capture(module, inputs, output):
            for kind, value in summarize(output, proj, tri).items():
                batch[f'{kind}_L{layer:02}'] = unit(value)
        return capture

    handles = [b.register_forward_hook(hook(i+1)) for i, b in enumerate(blocks)]
    try:
        for i, item in enumerate(loader):
            batch.clear()
            batch['visual'] = unit(model.encode_image(item['image'].to(device)))
            if len(batch) != 37:
                raise RuntimeError('Missing layer outputs')
            for key, values in batch.items():
                chunks.setdefault(key, []).append(values.half().cpu())
            labels.append(item['label'].cpu())
            if i % 50 == 0:
                print('Extraction', i+1, '/', len(loader), flush=True)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v).numpy() for k, v in chunks.items()}, torch.cat(labels).numpy()


def get_data(ds, args):
    from eval_clip_failure import (config, DatasetManager, TaskDataset, fingerprint,
                                   load_clip_to_cpu, clip, PROMPT)
    cfg = config(ds, args)
    dm = DatasetManager(cfg)
    n = len(dm.class_index_in_task[0])
    if n != (100 if ds == 'cub200' else 60):
        raise ValueError('Unexpected base split')
    names = list(dm.class_names[:n])
    tr, te = np.asarray(dm.train_targets), np.asarray(dm.test_targets)
    train_ids, test_ids = np.flatnonzero(tr < n), np.flatnonzero(te < n)
    y, q = tr[train_ids].astype('int64'), te[test_ids].astype('int64')
    if not all(np.array_equal(np.unique(a), np.arange(n)) for a in (y, q)):
        raise ValueError('Class coverage mismatch')
    key = fingerprint(dm, cfg) + f'_e123_v1_p{args.projection_seed}'
    cache = Path(args.cache_dir)/ds/key
    cache.mkdir(parents=True, exist_ok=True)
    ready = cache/'complete.json'
    if args.rebuild_cache or not ready.exists():
        if ready.exists():
            ready.unlink()
        model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
        prompts = [PROMPT.format(c.replace('_',' ').replace('-',' ')) for c in names]
        with torch.no_grad():
            text = torch.cat([unit(model.encode_text(t.to(args.device))).cpu()
                              for t in clip.tokenize(prompts).split(args.batch)])
        np.save(cache/'text.npy', text.numpy())
        for split, data, idx, target in [('train',dm.train_data,train_ids,y),
                                         ('test',dm.test_data,test_ids,q)]:
            images = data[idx] if isinstance(data, np.ndarray) else [data[i] for i in idx]
            loader = torch.utils.data.DataLoader(TaskDataset(images, target, dm.test_transform),
                        batch_size=args.batch, shuffle=False, num_workers=args.workers)
            feats, labels = collect(model, loader, args.device, args.projection_seed)
            if not np.array_equal(labels, target):
                raise RuntimeError('Loader label mismatch')
            for name, a in feats.items():
                if not np.isfinite(a).all():
                    raise ValueError(name)
                np.save(cache/f'{split}_{name}.npy', a)
            keys = sorted(feats)
            del feats, loader, images
        ready.write_text(json.dumps(keys))
    return cache, names, y, q, train_ids, test_ids


def profile(x, axes):
    scores = x @ axes.T
    return unit(scores-scores.mean(1, keepdim=True))


def ridge(support, query, reg):
    # Multi-output linear ridge, closed form with centered labels and intercept.
    c, k, d = support.shape
    x = support.flatten(0, 1)
    center = x.mean(0)
    x = x-center
    # Balanced classes make X.T @ centered_one_hot equal to class sums.
    rhs = x.view(c, k, d).sum(1).T
    gram = x.T @ x
    gram.diagonal().add_(reg)
    weights = torch.linalg.solve(gram, rhs)
    return (query-center) @ weights


def metrics(scores, y, hard, easy):
    true = scores.gather(1, y[:, None])
    gaps = true-scores
    hard_gap = gaps.gather(1, hard[y])
    easy_gap = gaps.gather(1, easy[y])
    gaps.scatter_(1, y[:, None], float('inf'))
    margin = gaps.amin(1)
    return [100*(scores.argmax(1)==y).float().mean(), margin.mean(),
            100*(hard_gap>0).float().mean(), 100*(easy_gap>0).float().mean(),
            hard_gap.mean(), easy_gap.mean()]


def centered_proto(p):
    return unit(p-p.mean(0))


def evaluate(name, train, test, text, refs, draws, y, reg):
    c = len(text)
    sim = text @ text.T
    sim.fill_diagonal_(-torch.inf)
    order = sim.argsort(dim=1, descending=True)[:, :-1]
    m = max(1, (c-1)//5)
    hard, easy = order[:, :m], order[:, -m:]
    ref = torch.stack([train[i].mean(0) for i in refs])
    if name == 'visual_relation':
        axes = unit(ref)
        ref = torch.stack([profile(train[i], axes).mean(0) for i in refs])
    target = unit(ref)
    row_ids = torch.arange(c, device=train.device)
    results, stability = [], []
    for k in SHOTS:
        all_stats, estimates, by_class = [], [], []
        for take in draws:
            s = train[take[:, :k]]
            query = test
            if name == 'visual_relation':
                axes = unit(s.mean(1))
                s = profile(s.flatten(0, 1), axes).view(c, k, c)
                query = profile(test, axes)
            proto = unit(s.mean(1))
            estimates.append(proto)
            match = (proto*target).sum(1)
            centered = (centered_proto(proto)*centered_proto(target)).sum(1)
            other = proto @ target.T
            other[row_ids,row_ids] = -torch.inf
            within = (query*proto[y]).sum(1)
            cosine = query @ proto.T
            linear = ridge(s, query, reg)
            by_class.append(torch.stack([match, centered, match-other.amax(1)], 1))
            all_stats.append(torch.stack([match.mean(), centered.mean(),
                (match-other.amax(1)).mean(), within.mean(),
                *metrics(cosine,y,hard,easy), *metrics(linear,y,hard,easy)]))
        values = torch.stack(all_stats).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'Invalid stats: {name}')
        fields = ['ref_cos','centered_ref_cos','ref_gap','test_within_cos'] + [
            probe+'_'+stat for probe in ('cos','ridge')
            for stat in ('acc','margin','hard_pair_acc','easy_pair_acc','hard_gap','easy_gap')]
        for r, vals in enumerate(values):
            results.append(dict(feature=name, shot=k, repeat=r, **dict(zip(fields, vals))))
        p = torch.stack(estimates)
        # Mean pairwise cosine over distinct repetitions, per class.
        runs = len(p)
        consistency = (p.sum(0).square().sum(1)-p.square().sum((0,2)))/(runs*(runs-1))
        per = torch.stack(by_class)
        stats = torch.cat([per.mean(0),per.std(0),consistency[:,None]],1).cpu().numpy()
        for j, v in enumerate(stats):
            stability.append(dict(feature=name, shot=k, class_id=j, ref_cos=v[0],
                centered_ref_cos=v[1], ref_gap=v[2], ref_cos_sd=v[3],
                centered_ref_cos_sd=v[4], ref_gap_sd=v[5], repeat_cos=v[6]))
    return results, stability


def run(ds, args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cache, names, y, q, train_ids, test_ids = get_data(ds, args)
    out = Path(args.output)/ds/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Run', ds, out, flush=True)
    refs, draws = plan(y, len(names), args.repeats, args.seed)
    np.savez_compressed(out/'splits.npz', support=train_ids[draws],
        reference=train_ids[np.concatenate(refs)], ref_sizes=list(map(len, refs)), test=test_ids)
    meta = dict(args=vars(args), classes=names, cache=cache.name, shots=SHOTS,
                protocol='base-only; fixed independent reference; nested paired samples',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(meta, indent=2))
    dev = args.device
    labels = torch.as_tensor(q, device=dev)
    draws = torch.as_tensor(draws, device=dev)
    refs = [torch.as_tensor(i, device=dev) for i in refs]

    def load(key):
        return unit(torch.from_numpy(np.load(cache/(key+'.npy'))).to(dev))

    text = load('text')
    keys = json.loads((cache/'complete.json').read_text())
    keys += ['visual_relation','text_relation']
    all_runs, classes, summary = [], [], []
    for name in keys:
        source = 'visual' if name.endswith('_relation') else name
        train, test = load('train_'+source), load('test_'+source)
        if name == 'text_relation':
            train, test = profile(train, text), profile(test, text)
        if name == 'visual':
            scores = test @ text.T
            np.savez_compressed(out/'baseline.npz', labels=q, logits=scores.cpu().numpy(),
                                text=text.cpu().numpy())
            print('Base zero-shot', float((scores.argmax(1)==labels).float().mean()*100))
        reps, by_class = evaluate(name, train, test, text, refs, draws, labels, args.reg)
        all_runs.extend(reps)
        classes.extend(by_class)
        for k in SHOTS:
            group = [r for r in reps if r['shot']==k]
            result = dict(feature=name, shot=k, dim=len(text) if name=='visual_relation' else train.size(1))
            for key in list(group[0])[3:]:
                a = np.array([r[key] for r in group], dtype=float)
                result[key] = a.mean()
                result[key+'_sd'] = a.std(ddof=1)
            result['repeat_cos'] = np.mean([r['repeat_cos'] for r in by_class if r['shot']==k])
            summary.append(result)
            if k == 5:
                print(name, '5-shot cos %.2f ridge %.2f ref_gap %.4f' %
                      (result['cos_acc'],result['ridge_acc'],result['ref_gap']), flush=True)
        table(out/'summary.csv', summary)
    table(out/'repeats.csv', all_runs)
    table(out/'class_stability.csv', classes)
    lookup = {(r['feature'],r['shot'],r['repeat']):r for r in all_runs}
    contrasts = []
    for name in keys:
        local = 'patch_'+name.split('_')[-1] if '_L' in name else 'patch_L12'
        if name == local:
            continue
        for k in SHOTS:
            row = dict(feature=name, baseline=local, shot=k)
            for metric in ('centered_ref_cos','ref_gap','cos_acc','ridge_acc',
                           'cos_hard_pair_acc','ridge_hard_pair_acc'):
                delta = np.array([lookup[name,k,r][metric]-lookup[local,k,r][metric]
                                  for r in range(args.repeats)])
                row[metric+'_delta'] = delta.mean()
                row[metric+'_delta_sd'] = delta.std(ddof=1)
                row[metric+'_win_fraction'] = (delta>0).mean()
            contrasts.append(row)
    table(out/'paired_vs_patch.csv', contrasts)
    print('Completed', out, flush=True)


def self_test():
    torch.manual_seed(1)
    torch.set_num_threads(2)
    n = 8
    y = np.repeat(np.arange(n), 30)
    refs, draws = plan(y,n,3,1)
    for c, a in enumerate(refs):
        assert not np.intersect1d(a,draws[:,c]).size
        assert np.all(y[draws[:,c]]==c)
        assert all(len(set(row))==20 for row in draws[:,c])
    text = torch.eye(n)
    test = text.repeat_interleave(2,dim=0)
    query = torch.arange(n).repeat_interleave(2)
    train = text.repeat_interleave(30,dim=0)
    for name in ('visual','visual_relation','text_relation'):
        a, b = (profile(train,text),profile(test,text)) if name=='text_relation' else (train,test)
        reps, by_class = evaluate(name,a,b,text,refs,torch.as_tensor(draws),query,1.)
        assert len(reps)==15 and len(by_class)==n*5
        assert all(r['cos_acc']==100 and r['ridge_acc']==100 for r in reps)
        assert all(abs(r['repeat_cos']-1)<1e-5 for r in by_class)
    p = projection(768,512,1,'cpu')
    parts = summarize(torch.randn(197,2,768),p,torch.triu_indices(32,32,1))
    assert [v.shape[1] for v in parts.values()]==[512,512,496]
    print('Self-test passed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(*DATASETS,'all'), default='all')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--backbone', choices=['ViT-B/16'], default='ViT-B/16')
    p.add_argument('--data-root')
    p.add_argument('--cache-dir', default='output/representation_cache')
    p.add_argument('--output', default='output/representation_e1')
    p.add_argument('--rebuild-cache', action='store_true')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--reg', type=float, default=1.)
    for k, v in dict(seed=1, projection_seed=1, batch=32, workers=4, repeats=30).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.repeats<2 or args.batch<1 or args.reg<=0 or min(args.seed,args.projection_seed,args.workers)<0:
            p.error('Invalid parameters; use at least two repetitions')
        if args.dataset=='all' and args.data_root:
            p.error('Specify one dataset with --data-root')
        for dataset in DATASETS if args.dataset=='all' else [args.dataset]:
            run(dataset,args)
