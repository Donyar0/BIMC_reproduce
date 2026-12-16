"""E1: controlled attraction/repulsion probe on frozen CLIP features.
Place in BiMC/scripts/. This is a geometry intervention, not a reproduction
of CLOSER, MoTiC, NC-FSCIL or ConCM. Only base training data fit the adapter.
"""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DATASETS = ('cifar100', 'cub200', 'miniimagenet')
MODES = ('neutral', 'closer', 'farther')


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def mean_cos(p):
    p = unit(p)
    n = len(p)
    return (p.sum(0).square().sum() - n) / (n * (n - 1))


class Adapter(nn.Module):
    """Shared linear residual map; exactly identity at initialization."""
    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(self.down(x))


def fit(x, y, p, target, args):
    # Reset initialization and shuffle for each variant. No novel/test data here.
    torch.manual_seed(args.seed)
    model = Adapter(x.shape[1], min(args.rank, x.shape[1])).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    rng = torch.Generator(device='cpu').manual_seed(args.seed)
    history = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(x), generator=rng)
        losses = []
        for idx in order.split(args.train_batch):
            idx = idx.to(x.device)
            raw = x[idx]
            z = unit(model(raw))
            proto = unit(model(p))
            ce = F.cross_entropy(args.scale * (z @ proto.T), y[idx])
            geom = (mean_cos(proto) - target).square()
            anchor = (1 - (z * unit(raw)).sum(-1)).mean()
            loss = ce + args.geometry_weight * geom + args.anchor_weight * anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            actual = float(mean_cos(model(p)))
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses)),
                            target_cos=target, actual_cos=actual))
    return model.eval(), history


def make_supports(train, ty, base, c, base_shot, shot, seed):
    orders = [np.random.default_rng(np.random.SeedSequence([seed, i])).permutation(
        np.flatnonzero(ty == i)) for i in range(c)]
    ids = []
    for i, order in enumerate(orders):
        k = base_shot if i < base else shot
        if k is not None and k != -1 and len(order) < k:
            raise ValueError(f'class {i}: {len(order)} samples < required {k}')
        selected = order if k in (None, -1) else order[:k]
        if not len(selected):
            raise ValueError(f'empty support class {i}')
        ids.append(selected)
    means = np.stack([train[idx].mean(0) for idx in ids]).astype('float32')
    return means, ids


@torch.no_grad()
def evaluate(model, p, test, y, base, ends, eval_batch):
    # Transform raw feature means, then normalize. A shared linear map commutes
    # with averaging. Every condition uses this same prototype definition.
    q = unit(model(p))
    base_ok, novel_ok, base_joint_ok, novel_joint_ok = [], [], [], []
    sessions = [[] for _ in ends]
    for x, labels in zip(test.split(eval_batch), y.split(eval_batch)):
        s = unit(model(x)) @ q.T
        bm = labels < base
        nm = ~bm
        if bm.any():
            base_ok.extend((s[bm, :base].argmax(1) == labels[bm]).cpu().tolist())
            base_joint_ok.extend((s[bm].argmax(1) == labels[bm]).cpu().tolist())
        if nm.any():
            novel_ok.extend((s[nm, base:].argmax(1) + base == labels[nm]).cpu().tolist())
            novel_joint_ok.extend((s[nm].argmax(1) == labels[nm]).cpu().tolist())
        for k, end in enumerate(ends):
            mask = labels < end
            if mask.any():
                sessions[k].extend((s[mask, :end].argmax(1) == labels[mask]).cpu().tolist())
    acc = lambda x: 100. * float(np.mean(x)) if len(x) else None
    session_acc = [acc(s) for s in sessions]
    if any(a is None for a in session_acc):
        raise ValueError('empty evaluation session')
    b, n = acc(base_joint_ok), acc(novel_joint_ok)
    return dict(base_distance=float(1-mean_cos(q[:base])),
                novel_distance=float(1-mean_cos(q[base:])),
                base_only_acc=acc(base_ok), novel_only_acc=acc(novel_ok),
                base_joint_acc=b, novel_joint_acc=n,
                harmonic=2*b*n/(b+n) if b+n else 0.,
                final_acc=session_acc[-1], avg_acc=float(np.mean(session_acc)),
                session_acc=json.dumps(session_acc))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def experiment(dataset, z, base, ends, base_shot, args, out):
    train, ty, test, y = (z[k] for k in ('train', 'train_y', 'test', 'test_y'))
    c = ends[-1]
    for name, x, label in [('train', train, ty), ('test', test, y)]:
        if x.ndim != 2 or len(x) != len(label) or not np.isfinite(x).all():
            raise ValueError(f'invalid {name} features')
        if not np.array_equal(np.unique(label), np.arange(c)):
            raise ValueError(f'{name} labels must be contiguous and complete')
    if base < 2 or c-base < 2:
        raise ValueError('need at least two base and two novel classes')
    # Fixed class-specific draw, identical across all variants and sessions.
    means, ids = make_supports(train, ty, base, c, base_shot, args.shot, args.seed)
    base_ids = np.concatenate(ids[:base])
    device = torch.device(args.device)
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    x = tensor(train[base_ids]); labels = torch.as_tensor(ty[base_ids], device=device, dtype=torch.long)
    p = tensor(means); p_base = p[:base].contiguous()
    test = tensor(test); y = torch.as_tensor(y, device=device, dtype=torch.long)
    start_cos = float(mean_cos(p_base))
    # Same symmetric shift, limited by the feasible mean cosine range.
    delta = min(args.delta, 0.9*(start_cos + 1/(base-1)), 0.9*(1-start_cos))
    if delta < 1e-4:
        raise ValueError('initial class cosine too close to a geometric extreme')
    targets = {'neutral': start_cos, 'closer': start_cos+delta, 'farther': start_cos-delta}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'support_indices.npz', **{f'class_{i}': v for i,v in enumerate(ids)})
    meta = dict(dataset=dataset, args=vars(args), base=base, ends=ends,
                initial_base_cos=start_cos, target_delta=delta, targets=targets,
                note='Only base training supports fit adapters; novel 5-shot supports form prototypes at arrival. Offline feature cache is not a training input for future classes. No test-based tuning. Raw is a descriptive reference; neutral/closer/farther are matched interventions.')
    (out/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    rows, histories = [], []
    raw = evaluate(nn.Identity(), p, test, y, base, ends, args.eval_batch)
    rows.append(dict(dataset=dataset, mode='raw_reference', target_base_distance=1-start_cos, **raw))
    for mode in MODES:
        model, history = fit(x, labels, p_base, targets[mode], args)
        result = evaluate(model, p, test, y, base, ends, args.eval_batch)
        rows.append(dict(dataset=dataset, mode=mode, target_base_distance=1-targets[mode], **result))
        histories.extend(dict(dataset=dataset, mode=mode, **h) for h in history)
        print(f'{dataset:12s} {mode:8s} distance={result["base_distance"]:.4f} '
              f'base={result["base_only_acc"]:.2f}% novel={result["novel_only_acc"]:.2f}% '
              f'final={result["final_acc"]:.2f}%', flush=True)
        del model
    write_csv(out/'summary.csv', rows)
    write_csv(out/'train_history.csv', histories)
    d = {r['mode']: r['base_distance'] for r in rows}
    passed = d['closer'] < d['neutral']-args.min_gap and d['farther'] > d['neutral']+args.min_gap
    check = dict(passed=bool(passed), minimum_gap=args.min_gap, observed_distances=d,
                 note='If false, the distance intervention failed; do not interpret accuracy differences as attraction/repulsion effects.')
    (out/'geometry_check.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
    print('Geometry intervention:', 'PASS' if passed else 'FAIL (do not interpret)', flush=True)
    return rows


def run(dataset, args, out):
    # Existing repository cache and dataset APIs; imported lazily for self-test.
    from eval_clip_failure import config, features
    from datasets.data_manager import DatasetManager
    cfg = config(dataset, args)
    dm = DatasetManager(cfg)
    c = len(dm.class_names)
    if not np.array_equal(np.concatenate(dm.class_index_in_task), np.arange(c)):
        raise ValueError('Expected contiguous FSCIL class IDs')
    if dataset == 'miniimagenet':
        def csv_order(name):
            with open(Path(dm.root)/'miniimagenet'/'split'/(name+'.csv'), newline='') as f:
                reader = csv.reader(f); next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if csv_order('train') != csv_order('test'):
            raise ValueError('MiniImageNet train/test CSV class order mismatch')
    z = features(dm, cfg, args)
    if not np.array_equal(z['train_y'], dm.train_targets) or not np.array_equal(z['test_y'], dm.test_targets):
        raise ValueError('stale cache labels')
    ends = [int(np.max(t))+1 for t in dm.class_index_in_task]
    return experiment(dataset, z, len(dm.class_index_in_task[0]), ends,
                      cfg.DATASET.NUM_BASE_SHOT, args, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(*DATASETS, 'all'), default='all')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--data-root', default=None)
    p.add_argument('--backbone', default='ViT-B/16')
    p.add_argument('--batch', type=int, default=64, help='CLIP encoding batch size')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--shot', type=int, default=5)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--train-batch', type=int, default=512)
    p.add_argument('--eval-batch', type=int, default=1024)
    p.add_argument('--rank', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--scale', type=float, default=20.)
    p.add_argument('--delta', type=float, default=0.10, help='target change in mean base cosine')
    p.add_argument('--geometry-weight', type=float, default=100.)
    p.add_argument('--anchor-weight', type=float, default=1.)
    p.add_argument('--min-gap', type=float, default=0.01)
    p.add_argument('--cache-dir', default='output/clip_failure_cache')
    p.add_argument('--output', default='output/geometry_dilemma')
    p.add_argument('--rebuild-cache', action='store_true')
    p.add_argument('--self-test', action='store_true', help='synthetic CPU smoke test, not real results')
    args = p.parse_args()
    if min(args.shot,args.epochs,args.train_batch,args.eval_batch,args.rank,args.batch)<1 or args.seed<0:
        p.error('invalid positive integer arguments')
    if min(args.lr,args.scale,args.delta,args.geometry_weight,args.min_gap)<=0 or args.anchor_weight<0:
        p.error('invalid optimization arguments')
    if args.data_root and args.dataset == 'all' and not args.self_test:
        p.error('--data-root requires one dataset')
    if args.self_test:
        torch.set_num_threads(1)
        args.device='cpu'; args.epochs=3; args.train_batch=32; args.rank=8
        rng = np.random.default_rng(7)
        c, dim = 8, 16
        center = rng.normal(size=(c,dim)) + 0.8
        def toy(n):
            y=np.repeat(np.arange(c),n)
            x=center[y]+0.7*rng.normal(size=(len(y),dim))
            return (x/np.linalg.norm(x,axis=1,keepdims=True)).astype('float32'), y
        tr,ty=toy(25); te,y=toy(12)
        out=Path(args.output)/'synthetic_smoke_test'
        experiment('synthetic', dict(train=tr,train_y=ty,test=te,test_y=y),4,[4,6,8],-1,args,out)
        print('Synthetic smoke test completed (not benchmark evidence).', flush=True)
        return
    out=Path(args.output)/datetime.now().strftime(f'seed_{args.seed}_%Y%m%d_%H%M%S_%f')
    rows=[]
    for dataset in DATASETS if args.dataset=='all' else (args.dataset,):
        rows.extend(run(dataset,args,out/dataset))
    write_csv(out/'summary_all.csv',rows)
    print('Results directory:',out,flush=True)


if __name__=='__main__':
    main()
