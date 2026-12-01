#!/usr/bin/env python3
"""Run only H1/H2: shared four-loop Flow with 20/50 Base epochs."""
import argparse
import json
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ARMS={'H1':20,'H2':50}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cifar100','cub200','miniimagenet'],default='cub200')
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--lora-run',default='',help='Trusted original run directory containing config.yaml and base_lora_merged_visual.pt')
    p.add_argument('--no-cache',action='store_true')
    p.add_argument('--no-swanlab',action='store_true')
    a=p.parse_args()
    folder=ROOT/'output/recurrent_tangent_flow'/a.dataset/('compare_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    cache=str(folder/'feature_cache') if not a.no_cache else ''
    reuse=str(Path(a.lora_run).expanduser().resolve()) if a.lora_run else ''
    rows=[]
    print('Results directory:',folder,flush=True)
    for arm in a.arms:
        output=folder/arm
        cmd=[sys.executable,'-u','main.py','--data_cfg',f'configs/datasets/{a.dataset}.yaml',
             '--train_cfg','configs/trainers/recurrent_tangent_flow.yaml']
        if not a.no_swanlab:
            cmd+=['--use_swanlab','--swanlab_experiment',f'{a.dataset}_{arm}_loop4_seed1']
        cmd+=['--opts','FLOW.EPOCHS',str(ARMS[arm]),'FLOW.OUTPUT_DIR',str(output)]
        if cache: cmd+=['FLOW.FEATURE_CACHE',cache]
        if reuse: cmd+=['LORA.REUSE_RUN',reuse]
        log=folder/(arm+'.log')
        print('Running',arm,'log:',log,flush=True)
        with log.open('w') as f:
            rc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc: raise RuntimeError(f'{arm} failed; see {log}')
        runs=list(output.glob('*/seed_*'))
        if len(runs)!=1: raise RuntimeError(f'Expected one run under {output}')
        run=runs[0]
        result=json.loads((run/'metrics.json').read_text())
        if not result['complete']: raise RuntimeError(f'Incomplete {arm}')
        reuse=str(run)
        rows.append(dict(arm=arm,epochs=ARMS[arm],avg_acc=result['avg_acc'],
            final_acc=result['final_acc'],session0_acc=result['sessions'][0]['mean_acc'],
            fm_parameters=result['fm_parameters'],fm_seconds=result['fm_seconds'],
            total_seconds=result['total_seconds'],run=str(run)))
        (folder/'summary.json').write_text(json.dumps(rows,indent=2))
        with (folder/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(rows[-1],flush=True)
if __name__=='__main__': main()
