"""Run python scripts/diagnose_aggregation.py --dataset cub200 from repo root.
Uses original Runner statistics, actual non-ensemble predictions, and cosine
scores of its two calibrated inputs. VTF bits are visual/text/fused hits.
All pct columns use all samples of the row's group as denominator.
old = earlier sessions, current = just introduced (incremental sessions only),
novel = all non-base. Counts of flips compare identical test items one step apart.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def append(path, rows):
    if not rows:
        return
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not f.tell():
            writer.writeheader()
        writer.writerows(rows)


def report(out, session, records, previous, birth, names):
    groups = defaultdict(list)
    errors = Counter()
    samples, current = [], {}
    for uid, y, v, t, f, ties in records:
        preds = (v, t, f)
        old = previous.get(uid)
        if uid in current or (old is not None) != (birth[y] < session):
            raise ValueError('Inconsistent test sample identity: ' + uid)
        current[uid] = preds
        bits = ''.join(str(int(p == y)) for p in preds)
        row = dict(session=session, sample=uid, label=y, first_session=birth[y],
                   visual=v, text=t, fused=f, VTF=bits, ties_VTF=ties,
                   prev_visual=old[0] if old else '', prev_text=old[1] if old else '',
                   prev_fused=old[2] if old else '')
        samples.append(row)
        tags = ['all', 'base' if birth[y] == 0 else 'novel', y]
        if session:
            tags.append('current' if birth[y] == session else 'old')
        for g in tags:
            groups[g].append(row)
        for mode, p in zip(('visual','text','fused'), preds):
            if p != y:
                errors[mode, y, p] += 1
    if not previous.keys() <= current.keys():
        raise ValueError('Historical test samples missing')
    summaries = []
    for g, rows in groups.items():
        n = len(rows)
        counts = Counter(r['VTF'] for r in rows)
        stats = dict(session=session, group=g, name=names[g] if isinstance(g, int) else '',
                     n=n, tied_n=sum(r['ties_VTF'] != '000' for r in rows))
        for mode in ('visual','text','fused'):
            hits = sum(r[mode] == r['label'] for r in rows)
            stats[mode+'_pct'] = 100 * hits / n
            if session:
                for target, check in [('old', lambda b: b < session),
                                      ('current', lambda b: b == session),
                                      ('base', lambda b: b == 0)]:
                    stats[mode+'_error_to_'+target+'_pct'] = 100 * sum(
                        r[mode] != r['label'] and check(birth[r[mode]]) for r in rows) / n
            else:
                for target in ('old','current','base'):
                    stats[mode+'_error_to_'+target+'_pct'] = ''
            paired = [r for r in rows if r['prev_'+mode] != '']
            stats[mode+'_lost_n'] = sum(r['prev_'+mode] == r['label'] != r[mode] for r in paired)
            stats[mode+'_gained_n'] = sum(r['prev_'+mode] != r['label'] == r[mode] for r in paired)
        for k in range(8):
            stats['VTF_'+format(k,'03b')] = counts[format(k,'03b')]
        summaries.append(stats)
    append(out/'samples.csv', samples)
    append(out/'sessions.csv', [r for r in summaries if isinstance(r['group'], str)])
    append(out/'classes.csv', [r for r in summaries if isinstance(r['group'], int)])
    append(out/'confusions.csv', [
        dict(session=session, mode=m, actual=y, actual_name=names[y], predicted=p,
             predicted_name=names[p], actual_session=birth[y], predicted_session=birth[p], n=c)
        for (m,y,p),c in errors.most_common()])
    return current


def run(args, dataset):
    import hashlib
    import numpy as np
    import torch
    import torch.nn.functional as F
    from main import setup_cfg, set_gpu, set_seed
    from engine.engine import Runner
    cfg = setup_cfg('configs/datasets/'+dataset+'.yaml', args.train_cfg)
    opts = cfg.TRAINER.BiMC
    if opts.USING_ENSEMBLE:
        raise ValueError('Set USING_ENSEMBLE to False')
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    if torch.cuda.device_count() > 1:
        raise RuntimeError('Run with one visible GPU')
    out = Path(args.output)/dataset/datetime.now().strftime('seed'+str(cfg.SEED)+'_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    print('Diagnostics:', out, flush=True)

    class DiagnosticRunner(Runner):
        previous = {}

        @torch.no_grad()
        def inference_task_covariance(self, task_id, state_dict):
            dm, model = self.data_manager, self.model
            birth = {int(c): i for i, ids in enumerate(dm.class_index_in_task[:task_id+1]) for c in ids}
            if sorted(birth) != list(range(len(birth))):
                raise ValueError('Expected contiguous seen labels')
            loader = dm.get_dataloader(task_id, source='test', mode='test')
            s = state_dict
            weight = opts.LAMBDA_T if opts.TEXT_CALIBRATION else 0.
            visual = s['image_proto']
            text = (1-weight)*s['text_features'] + weight*s['description_proto']
            basis = [F.normalize(p, dim=-1) for p in (visual, text)]
            records, outputs, labels = [], [], []
            extract = model.extract_img_feature
            features = []
            occurrences = Counter()

            def capture(images):
                z = extract(images)
                features.append(z)
                return z

            with patch.object(model, 'extract_img_feature', capture):
                for batch in loader:
                    x, y = self.parse_batch(batch)
                    fused = model.forward_ours(x, len(birth), len(dm.class_index_in_task[0]),
                        visual, s['cov_image'], s['description_proto'], s['description_features'],
                        s['description_targets'], s['text_features'], beta=cfg.DATASET.BETA)
                    z = F.normalize(features.pop(), dim=-1)
                    scores = torch.stack([z @ p.t() for p in basis]+[fused], dim=1)
                    if not torch.isfinite(scores).all():
                        raise ValueError('Non-finite classification score')
                    top, pred = scores.max(dim=2)
                    ties = ((scores == top.unsqueeze(-1)).sum(-1)>1).int().tolist()
                    for idx, label, ps, flags in zip(batch['idx'].tolist(), y.tolist(), pred.tolist(), ties):
                        item = loader.dataset.images[idx]
                        raw = np.ascontiguousarray(item).tobytes() if isinstance(item, np.ndarray) else str(item).encode()
                        uid = str(label)+'-'+hashlib.sha256(raw).hexdigest()
                        occurrences[uid] += 1
                        uid += "-" + str(occurrences[uid])
                        records.append((uid,label,*ps,''.join(map(str,flags))))
                    outputs.append(fused)
                    labels.append(y)
            result = self.evaluator.calc_accuracy(torch.cat(outputs), torch.cat(labels), task_id)
            acc = 100*sum(r[1]==r[4] for r in records)/len(records)
            if abs(acc-result['mean_acc']) > .006:
                raise ValueError('Diagnostic accuracy differs from evaluator')
            self.previous = report(out, task_id, records, self.previous, birth, dm.class_names)
            return result

    DiagnosticRunner(cfg).run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['cub200','cifar100','miniimagenet','all'], default='cub200')
    parser.add_argument('--train_cfg', default='configs/trainers/bimc.yaml')
    parser.add_argument('--output', default='output/aggregation_diagnostics')
    args = parser.parse_args()
    for ds in (['cub200','cifar100','miniimagenet'] if args.dataset=='all' else [args.dataset]):
        run(args, ds)
