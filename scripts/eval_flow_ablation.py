"""No-training A-G diagnosis for a saved unified-flow experiment.

Pass a run directory or its parent. The latest complete run is selected
unless --all-runs is supplied. All results are percentages.
"""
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


def load(path, trusted):
    return torch.load(path, map_location='cpu', weights_only=not trusted)


def discover(path, all_runs):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f'Not a directory: {path}')
    if (path / 'base_flow.pt').is_file():
        return [path]
    candidates = []
    for f in path.rglob('base_flow.pt'):
        run = f.parent
        meta = run / 'metrics.json'
        if not meta.is_file() or not (run / 'config.yaml').is_file():
            continue
        if json.loads(meta.read_text()).get('complete', False):
            candidates.append(run)
    candidates.sort(key=lambda p: ((p / 'base_flow.pt').stat().st_mtime, str(p)))
    if not candidates:
        raise ValueError(f'No completed training runs under {path}')
    return candidates if all_runs else candidates[-1:]


def configurations(flow):
    a, b, n, g = flow.ALPHA, flow.BETA_BASE, flow.BETA_INC, flow.GAMMA
    return [
        ('A_raw_text', 0., 0., 0., 0.),
        ('B_flow_text', a, 0., 0., 0.),
        ('C_real_visual', 0., 0., 0., 1.),
        ('D_generated_visual', 0., 1., 1., 1.),
        ('E_fused_visual', 0., b, n, 1.),
        ('F_no_reverse', a, 0., 0., g),
        ('G_full', a, b, n, g),
    ]


def verify_bank(bank, checkpoint, expected, previous, dimension):
    if bank['class_ids'] != expected or expected != list(range(len(expected))):
        raise ValueError(f'Class ID/order mismatch: expected {expected}, got {bank["class_ids"]}')
    if bank['encoder_id'] != checkpoint['encoder_id']:
        raise ValueError('Checkpoint/bank encoder mismatch')
    report = {}
    for name in ('real', 'generated', 'text', 'prototypes'):
        x = bank[name].float()
        if x.shape != (len(expected), dimension) or not torch.isfinite(x).all():
            raise ValueError(f'Invalid {name} prototype shape or nonfinite values')
        if (x.norm(dim=-1) < 1e-8).any():
            raise ValueError(f'Zero vector in {name} bank')
        if previous is not None and not torch.equal(x[:len(previous['class_ids'])], previous[name].float()):
            raise ValueError(f'Historical {name} prototypes changed')
        report[name] = dict(shape=list(x.shape), min_norm=float(x.norm(dim=-1).min()),
                            max_norm=float(x.norm(dim=-1).max()))
    return report


def pct(n, d):
    return round(100.0 * int(n) / int(d), 4) if d else None


def metrics(logits, targets, nbase, evaluator, task):
    pred = logits.argmax(-1)
    novel = targets >= nbase
    base = ~novel
    pred_base = pred < nbase
    correct = pred == targets
    acc = evaluator.calc_accuracy(logits, targets, task)
    nb, nn = int(base.sum()), int(novel.sum())
    n2b = int((novel & pred_base).sum())
    b2n = int((base & ~pred_base).sum())
    novel_margin = None
    if nn:
        novel_margin = float((logits[novel, nbase:].max(1).values -
                              logits[novel, :nbase].max(1).values).mean())
    return dict(**acc, base_micro_acc=pct((correct & base).sum(), nb),
                novel_micro_acc=pct((correct & novel).sum(), nn),
                num_base_test=nb, num_novel_test=nn,
                novel_to_base_count=n2b, novel_to_base_pct=pct(n2b, nn),
                base_to_novel_count=b2n, base_to_novel_pct=pct(b2n, nb),
                predicted_base_pct=pct(pred_base.sum(), len(targets)),
                novel_best_score_margin=novel_margin)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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

    # Query calibration is identical for every session because FM is frozen.
    calibrated = []
    forward = checkpoint.get('direction', 'text_to_visual') == 'visual_to_text'
    for batch in z.split(cfg.DATALOADER.TEST.BATCH_SIZE):
        batch = batch.to(device)
        t = torch.full((len(batch), 1), 0. if forward else 1., device=device)
        update = model(batch, t)
        value = F.normalize(batch + (1 if forward else -1)*cfg.FLOW.ALPHA*update, dim=-1)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite calibrated query features')
        calibrated.append(value.cpu())
    z_cal = torch.cat(calibrated)
    rows, checks = [], []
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
        query_cal = z_cal[mask].to(device)
        if sorted(set(targets.tolist())) != expected:
            raise ValueError(f'Missing test classes at session {task}')
        real, gen, text = (bank[k].float().to(device) for k in ('real', 'generated', 'text'))
        raw_text = query @ text.T
        flow_text = query_cal @ text.T
        for name, alpha, beta_base, beta_inc, gamma in cases:
            beta = torch.full((len(expected), 1), beta_inc, device=device)
            beta[:nbase] = beta_base
            visual = F.normalize((1-beta)*real + beta*gen, dim=-1)
            semantic = raw_text if alpha == 0 else flow_text
            logits = (gamma*(query @ visual.T) + (1-gamma)*semantic).cpu()
            if not torch.isfinite(logits).all():
                raise ValueError(f'Nonfinite logits: {name}, session {task}')
            result = metrics(logits, targets, nbase, runner.evaluator, task)
            row = dict(experiment=name, session=task, seen_classes=len(expected),
                       alpha=alpha, beta_base=beta_base, beta_inc=beta_inc, gamma=gamma, **result)
            rows.append(row)
            print(f'{name} session={task} all={row["mean_acc"]:.2f} '
                  f'base={row["base_avg_acc"]:.2f} novel={row["inc_avg_acc"]:.2f} '
                  f'novel_to_base={row["novel_to_base_pct"]}', flush=True)
            if name == 'G_full' and task in original_rows:
                ref = original_rows[task]['mean_acc']
                delta = round(row['mean_acc'] - ref, 4)
                checks[-1].update(saved_full_acc=ref, reproduced_full_acc=row['mean_acc'],
                                  full_acc_delta=delta)
                if abs(delta) > .1:
                    print(f'WARNING: G_full differs from saved result by {delta} pp', flush=True)

    summary = []
    for name, *_ in cases:
        group = [r for r in rows if r['experiment'] == name]
        last = group[-1]
        summary.append(dict(experiment=name, base_session_acc=group[0]['mean_acc'],
                            final_acc=last['mean_acc'],
                            avg_session_acc=round(sum(r['mean_acc'] for r in group)/len(group), 4),
                            final_base_acc=last['base_avg_acc'], final_novel_acc=last['inc_avg_acc'],
                            final_novel_micro_acc=last['novel_micro_acc'],
                            final_harmonic_acc=last['harmonic_acc'],
                            final_novel_to_base_pct=last['novel_to_base_pct'],
                            final_base_to_novel_pct=last['base_to_novel_pct']))
    output = run / ('ablation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    write_csv(output / 'ablation_sessions.csv', rows)
    write_csv(output / 'ablation_summary.csv', summary)
    (output / 'ablation_results.json').write_text(json.dumps(
        dict(source_run=str(run), dataset=cfg.DATASET.NAME, seed=cfg.SEED,
             accuracy_unit='percent', summary=summary, sessions=rows, bank_checks=checks),
        indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for row in summary:
        print(row)
    print(f'Results saved to: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', '--run-dir', required=True)
    parser.add_argument('--all-runs', action='store_true')
    parser.add_argument('--gpu', help='Override saved GPU ID, e.g. 0;')
    parser.add_argument('--data-root', help='Override saved dataset path')
    parser.add_argument('--trusted_checkpoints', '--trusted-checkpoints', action='store_true',
                        help='Allow pickle loading ONLY for checkpoints you trust')
    args = parser.parse_args()
    for run in discover(args.run_dir, args.all_runs):
        evaluate(run, args)


if __name__ == '__main__':
    main()
