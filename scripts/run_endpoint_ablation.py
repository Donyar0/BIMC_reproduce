#!/usr/bin/env python3
"""Single-module endpoint ablations on BiMC; no FM."""
import argparse
import ast
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ARMS={"A0_bimc":("off",False),
      "V1_visual":("visual",False),"V2_visual_bidir":("visual",True),
      "T1_text":("text",False),"T2_text_bidir":("text",True)}

def records(raw,prefix):
    return [json.loads(l[len(prefix):]) for l in raw.splitlines() if l.startswith(prefix)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["cifar100","cub200","miniimagenet"],default="cifar100")
    p.add_argument("--arms",nargs="+",choices=list(ARMS),default=[k for k in ARMS if k != "A0_bimc"])
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--base-epochs",type=int,default=20)
    p.add_argument("--inc-epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--mix",type=float,default=.3)
    p.add_argument("--anchor",type=float,default=1.)
    p.add_argument("--margin",type=float,default=.1)
    p.add_argument("--fwd",type=float,default=5.)
    p.add_argument("--rev",type=float,default=5.)
    p.add_argument("--probes",type=int,default=32)
    p.add_argument("--no-ensemble",action="store_true")
    p.add_argument("--no-swanlab",action="store_true")
    p.add_argument("--output-dir",default="output/endpoint_ablation")
    a=p.parse_args()
    folder=ROOT/a.output_dir/a.dataset/("seed_%d_"%a.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    (folder/"args.json").write_text(json.dumps(vars(a),indent=2))
    rows=[]
    print("Results directory:",folder,flush=True)
    for arm in a.arms:
        mode,bidir=ARMS[arm]
        opts=dict(VDT_MODE="original" if mode=="off" else "endpoint",
                  VDT_USE_VISUAL_ADAPTER=False, ENDPOINT_MODE=mode,
                  ENDPOINT_BIDIR=bidir,ENDPOINT_BASE_EPOCHS=a.base_epochs,
                  ENDPOINT_INC_EPOCHS=a.inc_epochs,ENDPOINT_LR=a.lr,
                  ENDPOINT_MIX=a.mix,ENDPOINT_ANCHOR=a.anchor,
                  ENDPOINT_MARGIN=a.margin,ENDPOINT_FWD=a.fwd,ENDPOINT_REV=a.rev,
                  ENDPOINT_PROBES=a.probes,ENDPOINT_EXPORT=str(folder/arm/"bank"))
        cmd=[sys.executable,"-u","main.py","--data_cfg",f"configs/datasets/{a.dataset}.yaml",
             "--train_cfg","configs/trainers/bimc.yaml" if a.no_ensemble else "configs/trainers/bimc_ensemble.yaml"]
        if not a.no_swanlab:
            cmd+=["--use_swanlab","--swanlab_experiment",f"{a.dataset}_{arm}_seed{a.seed}"]
        cmd+=["--opts","SEED",str(a.seed)]
        for key,val in opts.items():
            cmd+=["TRAINER.BiMC."+key,str(val)]
        log=folder/(arm+".log")
        print("Running",arm,flush=True)
        with log.open("w",encoding="utf-8") as f:
            rc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
        raw=log.read_text(encoding="utf-8",errors="replace")
        found=re.findall(r"Final acc:\s*(\[[^\n]+\])",raw)
        acc=ast.literal_eval(found[-1]) if found else []
        match=re.findall(r"Final base acc:([\d.]+)\s*\| Final novel mean acc:([\d.]+)\s*\| Final harmonic acc:([\d.]+)",raw)
        bias=records(raw,"FINAL_BIAS_JSON:")
        forget=records(raw,"FORGETTING_JSON:")
        row=dict(arm=arm,mode=mode,bidir=bidir,status="success" if rc==0 and acc else "failed",
                 session0_acc=acc[0] if acc else None,
                 average_acc=sum(acc)/len(acc) if acc else None,
                 incremental_average=sum(acc[1:])/len(acc[1:]) if len(acc)>1 else None,
                 last_acc=acc[-1] if acc else None,
                 base_acc=float(match[-1][0]) if match else None,
                 novel_acc=float(match[-1][1]) if match else None,
                 harmonic=float(match[-1][2]) if match else None,
                 novel_to_base_pct=bias[-1]["novel_to_base_pct"] if bias else None,
                 base_to_novel_pct=bias[-1]["base_to_novel_pct"] if bias else None,
                 forgetting=forget[-1]["forgetting"] if forget else None,
                 session_acc=acc,return_code=rc,log=str(log))
        rows.append(row)
        (folder/"results.json").write_text(json.dumps(rows,indent=2))
        with (folder/"summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        print(row,flush=True)
        if row["status"]!="success":
            return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
