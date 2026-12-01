#!/usr/bin/env python3
"""Run paired P1/P2/P3/P4 base-prior diagnostics; no new models or training."""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import yaml
from main import setup_cfg
from utils.util import set_gpu, set_seed
from utils.experiment_logger import init_swanlab, finish
from engine.base_prior_diagnostic import run_diagnostic, atomic_json, ARMS


def main():
    import os
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cifar100','cub200','miniimagenet'],default='cifar100')
    p.add_argument('--protocols',nargs='+',choices=['P1','P2','P3','P4'],
                   default=['P1','P2','P3','P4'])
    p.add_argument('--protocol-config',default='configs/diagnostics/base_priors.yaml')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--gpu',default='0;')
    p.add_argument('--no-swanlab',action='store_true')
    p.add_argument('--swanlab_mode',default='online',choices=['online','offline','local','disabled'])
    p.add_argument('--swanlab_project',default='BIMC_reproduce')
    args = p.parse_args()
    if len(set(args.protocols)) != len(args.protocols):
        p.error('Duplicate protocol')
    if args.seed <= 0:
        p.error('Use a positive seed for matched sampling')
    args.data_cfg = f'configs/datasets/{args.dataset}.yaml'
    args.train_cfg = 'configs/trainers/bimc.yaml'
    args.use_swanlab = not args.no_swanlab
    config = yaml.safe_load(Path(args.protocol_config).read_text())
    ds = config['datasets'][args.dataset]
    root = ROOT/'output/bimc_modular/base_prior_diagnostic'/args.dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True,exist_ok=False)
    (root/'protocols.yaml').write_text(Path(args.protocol_config).read_text(),encoding='utf-8')
    print('Results directory:',root,flush=True)
    set_gpu(args.gpu)
    results, flat = {}, []
    for protocol in args.protocols:
        cfg = setup_cfg(args.data_cfg,args.train_cfg)
        cfg.defrost()
        cfg.SEED = args.seed
        cfg.DEVICE.GPU_ID = args.gpu
        cfg.DATASET.NUM_INIT_CLS = int(ds[protocol])
        cfg.DATASET.NUM_INC_CLS = int(ds['way'])
        cfg.DATASET.NUM_BASE_SHOT = int(config['protocols'][protocol]['base_shot'])
        cfg.DATASET.NUM_INC_SHOT = 5
        cfg.MODULAR.OUTPUT_DIR = str(root/protocol)
        cfg.freeze()
        set_seed(cfg.SEED)
        args.swanlab_experiment = f'{args.dataset}_base_prior_{protocol}_seed{args.seed}'
        init_swanlab(cfg,args)
        try:
            result = run_diagnostic(cfg,protocol,root/protocol)
        finally:
            finish()
        results[protocol] = result
        gain = result['summaries']['bimc_original']['avg_acc']-result['summaries']['bimc_no_visual_cal']['avg_acc']
        for arm in ARMS:
            s = result['summaries'][arm]
            flat.append(dict(protocol=protocol,method=arm,base_classes=result['base_classes'],
                             base_shot=result['base_shot'],sessions=len(result['sessions']),
                             **{k:v for k,v in s.items() if k!='session_acc'},
                             visual_calibration_avg_gain_pp=round(gain,4),
                             paired_protocol_seconds=result['total_seconds']))
        atomic_json(root/'summary.json',results)
        with (root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(flat[0]))
            w.writeheader();w.writerows(flat)
        print(f'{protocol} complete: visual-calibration Aavg gain {gain:+.4f} pp',flush=True)
    # Compare only identical numbers of seen classes across all executed protocols.
    # Overall Aavg has different class-count/session distributions across P1/P2/P3/P4.
    common = set.intersection(*(set(r['seen_classes'] for r in v['sessions']) for v in results.values()))
    fields=['protocol','seen_classes','method','accuracy','base_acc','novel_acc','visual_gain_pp']
    with (root/'matched_seen_classes.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for protocol,result in results.items():
            for row in result['sessions']:
                if row['seen_classes'] in common:
                    for arm in ARMS:
                        m=row['methods'][arm]
                        w.writerow(dict(protocol=protocol,seen_classes=row['seen_classes'],method=arm,
                                        accuracy=m['mean_acc'],base_acc=m['base_avg_acc'],
                                        novel_acc=m['inc_avg_acc'],visual_gain_pp=row['calibration_gain_pp']))
    print('Finished:',root/'summary.csv',flush=True)

if __name__=='__main__':
    main()
