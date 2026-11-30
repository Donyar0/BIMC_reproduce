"""Frozen-checkpoint dynamics diagnosis; no training, no test-label tuning."""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from yacs.config import CfgNode
from tqdm import tqdm

from main import extend_cfg
from utils.util import set_gpu, set_seed
from single_flow.s1_flow import unit
from single_flow.unified_flow import load_model



from eval_flow_ablation import load, discover, verify_bank, metrics, configurations

def probe(model, z, t):
    h = model.input_proj(z)
    c = model.time_embed(t)
    out = []
    for k in range(model.num_res_blocks):
        h = model.res_blocks[0 if model.shared_resblock else k](h, c)
        out.append(model.final_layer(h, c))
    return out

def margins(scores, y):
    true = scores.gather(1, y[:, None]).squeeze(1)
    other = scores.clone()
    other.scatter_(1, y[:, None], -float('inf'))
    return true, true - other.max(1).values

def group_mean(x, mask):
    return float(x[mask].float().mean()) if mask.any() else None

@torch.no_grad()
def evaluate(run, args):
    cfg = CfgNode()
    extend_cfg(cfg)
    cfg.merge_from_file(str(run / 'config.yaml'))
    if args.gpu is not None:
        cfg.DEVICE.GPU_ID = args.gpu
    if args.data_root is not None:
        cfg.DATASET.ROOT = args.data_root
    cfg.freeze()
    if cfg.METHOD.lower() != 'unified_flow':
        raise ValueError('Expected a unified_flow training run')
    set_gpu(cfg.DEVICE.GPU_ID)
    set_seed(cfg.SEED)

    from engine.unified_flow_engine import UnifiedFlowRunner
    runner = UnifiedFlowRunner(cfg)
    dm = runner.data_manager
    clip = runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device = runner.device
    checkpoint = load(run / 'base_flow.pt', args.trusted_checkpoints)
    if checkpoint.get('direction', 'text_to_visual') != cfg.FLOW.DIRECTION:
        raise ValueError('Saved direction differs from config')
    if bool(checkpoint['architecture'].get('shared_resblock', False)) != cfg.FLOW.SHARED_RESBLOCK:
        raise ValueError('Saved shared_resblock differs from config')
    if checkpoint['architecture']['num_res_blocks'] != cfg.FLOW.BLOCKS:
        raise ValueError('Saved effective depth differs from config')
    if any(checkpoint.get('training', {}).get(k, 0) != 0 for k in ('ce_weight', 'cycle_weight')):
        raise ValueError('Expected FM-only checkpoint')
    model = load_model(checkpoint, device).eval().requires_grad_(False)
    nbase = len(dm.class_index_in_task[0])
    base_ids = [int(c) for c in dm.class_index_in_task[0]]
    if checkpoint.get('base_class_ids') != base_ids:
        raise ValueError('Base class IDs differ from checkpoint')
    dimension = checkpoint['architecture']['in_channels']
    cases = configurations(cfg.FLOW)
    if not all(0 <= x <= 1 for _, *values in cases for x in values):
        raise ValueError('Invalid scoring configuration')

    # All sessions share the same deterministic test preprocessing and frozen CLIP.
    # Extract final-session features once, then select the seen classes per session.
    print(f'Source run: {run}', flush=True)
    features, labels = [], []
    for batch in tqdm(dm.get_dataloader(dm.num_tasks-1, source='test', mode='test'),
                      desc='Extract test features once'):
        images, target = runner.parse_batch(batch)
        features.append(unit(clip.extract_img_feature(images)).cpu())
        labels.append(target.cpu().long())
    z = torch.cat(features)
    y = torch.cat(labels)
    all_ids = [int(c) for group in dm.class_index_in_task for c in group]
    if sorted(set(y.tolist())) != all_ids or z.shape[1] != dimension:
        raise ValueError('Test label set or feature dimension mismatch')


    if cfg.FLOW.DIRECTION != 'visual_to_text':
        raise ValueError('This diagnostic requires visual_to_text')
    # CPU caches: one forward pass per candidate, reused across sessions.
    states = {}
    def store(family, steps, step, time, value):
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite state: {family}/{steps}/{step}')
        states.setdefault((family, steps, step, time), []).append(F.normalize(value, dim=-1).cpu())

    alphas = sorted(set([0., .05, .10, .15, .20, .30, .50, .75, 1., float(cfg.FLOW.ALPHA)]))
    for batch in tqdm(z.split(cfg.DATALOADER.TEST.BATCH_SIZE), desc='Compute trajectories'):
        batch = batch.to(device)
        t = torch.zeros((len(batch), 1), device=device)
        v = model(batch, t)
        for i, alpha in enumerate(alphas):
            store('alpha', 1, i, alpha, batch + alpha*v)
        vs = probe(model, batch, t)
        if not torch.allclose(vs[-1], v, atol=1e-6, rtol=1e-5):
            raise ValueError('Final internal probe differs from model output')
        store('loop', len(vs), 0, 0., batch)
        for i, vv in enumerate(vs, 1):
            store('loop', len(vs), i, 0., batch + cfg.FLOW.ALPHA*vv)
        for family, horizon, counts in [('short', float(cfg.FLOW.ALPHA), [8]), ('full', 1., [8, 16, 32])]:
            for n in counts:
                x = batch.clone()
                store(family, n, 0, 0., x)
                for i in range(n):
                    t = torch.full((len(x), 1), horizon*i/n, device=device)
                    x = x + horizon/n*model(x, t)
                    store(family, n, i+1, horizon*(i+1)/n, x)
    states = {key: torch.cat(parts) for key, parts in states.items()}
    rows, checks, oracle, samples, speed = [], [], [], [], []
    output = run / ('dynamics_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    sample_path = output/'sample_best_margin.csv'
    previous = None
    original_metrics = run / 'metrics.json'
    original = json.loads(original_metrics.read_text()) if original_metrics.is_file() else {}
    original_rows = {r['task_id']: r for r in original.get('sessions', [])}
    for task in range(dm.num_tasks):
        expected = [int(c) for group in dm.class_index_in_task[:task+1] for c in group]
        bank = load(run / f'bank_session{task}.pt', args.trusted_checkpoints)
        saved_flow = load(run / f'flow_session{task}.pt', args.trusted_checkpoints)
        if (saved_flow.get('direction', 'text_to_visual') != checkpoint.get('direction', 'text_to_visual')
                or saved_flow['architecture'] != checkpoint['architecture']
                or saved_flow['encoder_id'] != checkpoint['encoder_id']
                or saved_flow['state_dict'].keys() != checkpoint['state_dict'].keys()
                or any(not torch.equal(v, saved_flow['state_dict'][k])
                       for k, v in checkpoint['state_dict'].items())):
            raise ValueError(f'Flow is not frozen at session {task}')
        del saved_flow
        report = verify_bank(bank, checkpoint, expected, previous, dimension)
        checks.append(dict(session=task, seen_classes=len(expected),
                           new_classes=len(dm.class_index_in_task[task]),
                           class_ids=expected, class_names=[str(dm.class_names[c]) for c in expected],
                           frozen_flow=True, historical_rows_unchanged=True, banks=report))
        previous = bank
        mask = y < len(expected)
        targets = y[mask]
        query = z[mask].to(device)
        if sorted(set(targets.tolist())) != expected:
            raise ValueError(f'Missing test classes at session {task}')
        text = bank['text'].float().to(device)

        visual = query @ bank['real'].float().to(device).T
        raw = query @ text.T
        gamma = cfg.FLOW.GAMMA
        base = targets < nbase
        groups = {'all': torch.ones_like(base), 'base': base, 'novel': ~base}
        families = {}
        for key, state in states.items():
            family, steps, step, time = key
            calibrated = state[mask].to(device)
            semantic = calibrated @ text.T
            for branch, logits, baseline in [
                ('text', semantic, raw),
                ('fusion', gamma*visual+(1-gamma)*semantic, gamma*visual+(1-gamma)*raw)]:
                scores = logits.cpu()
                correct = scores.argmax(1) == targets
                before = baseline.cpu().argmax(1) == targets
                true, margin = margins(scores, targets)
                align = semantic.cpu().gather(1, targets[:, None]).squeeze(1)
                drift = (calibrated-query).norm(dim=1).cpu()
                result = metrics(scores, targets, nbase, runner.evaluator, task)
                row = dict(session=task, family=family, steps=steps, step=step,
                           time=time, branch=branch, **result)
                for name, group in groups.items():
                    row.update({name+'_margin': group_mean(margin, group),
                                name+'_alignment': group_mean(align, group),
                                name+'_drift': group_mean(drift, group),
                                name+'_correct_to_wrong_pct': pct_local(before & ~correct, group),
                                name+'_wrong_to_correct_pct': pct_local(~before & correct, group)})
                rows.append(row)
                families.setdefault((family, steps, branch), []).append((step, time, correct, margin))
                if family == 'alpha' and abs(time-cfg.FLOW.ALPHA)<1e-8 and branch == 'fusion' and original.get('method') == 'unified_flow_forward_only' and task in original_rows:
                    ref = original_rows[task]['mean_acc']
                    checks[-1].update(saved_full_acc=ref, reproduced_full_acc=row['mean_acc'],
                                      full_acc_delta=row['mean_acc']-ref)
                    if abs(row['mean_acc']-ref) > .1:
                        print('WARNING: saved full accuracy differs', task, row['mean_acc']-ref)
        # Visual baseline; unchanged across candidates within a session.
        rows.append(dict(session=task, family='visual', steps=0, step=0, time=0.,
                         branch='visual', **metrics(visual.cpu(), targets, nbase, runner.evaluator, task)))
        for (family, steps, branch), entries in families.items():
            correct = torch.stack([e[2] for e in entries])
            margins_all = torch.stack([e[3] for e in entries])
            best = margins_all.argmax(0)
            for name, group in groups.items():
                if not group.any():
                    continue
                fixed = correct[:, group].float().mean(1)
                upper = float(correct[:, group].any(0).float().mean()*100)
                idx = int(fixed.argmax())
                oracle.append(dict(session=task, family=family, steps=steps, branch=branch,
                                   group=name, oracle_acc=upper, best_fixed_acc=float(fixed[idx]*100),
                                   oracle_gap=upper-float(fixed[idx]*100), best_fixed_step=entries[idx][0],
                                   best_fixed_time=entries[idx][1]))
            # Stable sample IDs are indices into the once-extracted test set.
            for i, sample_id in enumerate(mask.nonzero().flatten().tolist()):
                j = int(best[i])
                samples.append(dict(session=task, sample_id=sample_id, label=int(targets[i]),
                                    family=family, steps=steps, branch=branch,
                                    best_margin_step=entries[j][0], best_margin_time=entries[j][1],
                                    best_margin=float(margins_all[j,i]),
                                    correct_any=bool(correct[:,i].any())))
        with sample_path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(samples[0]))
            if task == 0:
                writer.writeheader()
            writer.writerows(samples)
        samples.clear()
        print(f'Session {task}: {len(expected)} classes evaluated', flush=True)
    # Teacher-forced velocity diagnostic: true labels only for offline evaluation.
    target = previous['text'].float()[y]
    for time in [i/10 for i in range(11)]:
        err, cosine = [], []
        for x, end in zip(z.split(cfg.DATALOADER.TEST.BATCH_SIZE),
                          target.split(cfg.DATALOADER.TEST.BATCH_SIZE)):
            x, end = x.to(device), end.to(device)
            true = end-x
            v = model((1-time)*x+time*end, torch.full((len(x),1), time, device=device))
            err.append((v-true).square().mean(1).cpu())
            cosine.append(F.cosine_similarity(v,true,dim=1).cpu())
        for name, group in [('base', y<nbase), ('novel', y>=nbase)]:
            speed.append(dict(time=time, group=name, mse=group_mean(torch.cat(err),group),
                              direction_cosine=group_mean(torch.cat(cosine),group)))
    for name, records in [('metrics',rows), ('oracle',oracle),
                          ('velocity_error',speed)]:
        fields = list(dict.fromkeys(k for r in records for k in r))
        with (output/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    (output/'summary.json').write_text(json.dumps(dict(source_run=str(run),seed=cfg.SEED,
        shared_resblock=cfg.FLOW.SHARED_RESBLOCK, alpha=cfg.FLOW.ALPHA,
        bank_checks=checks, oracle=oracle, velocity=speed),indent=2,allow_nan=False))
    print(f'Results saved to: {output}',flush=True)

def pct_local(event, group):
    return float(event[group].float().mean()*100) if group.any() else None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir','--run_dir',required=True)
    parser.add_argument('--all-runs',action='store_true')
    parser.add_argument('--all-sessions',action='store_true',help='All sessions are always evaluated')
    parser.add_argument('--gpu')
    parser.add_argument('--data-root')
    parser.add_argument('--trusted-checkpoints','--trusted_checkpoints',action='store_true')
    args = parser.parse_args()
    for run in discover(args.run_dir,args.all_runs):
        evaluate(run,args)

if __name__ == '__main__':
    main()
