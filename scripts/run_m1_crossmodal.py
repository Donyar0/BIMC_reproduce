#!/usr/bin/env python3
"""Controlled M1 ablations, without rerunning original BiMC or historical B1."""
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
ARMS={
    "C0_text_episode":("episodic_text",4),
    "C1_cross1":("cross",1),
    "C2_cross4":("cross",4),
    "C3_schedule":("scheduled",4),
    "C4_gate":("gated",4),
    "C5_memory":("memory",4),
    "D0_text_full_loo":("episodic_text",4),
    "D1_cross1_full_loo":("cross",1),
    "D2_cross4_full_loo":("cross",4),
    "D3_schedule_full_loo":("scheduled",4),
    "E1_mix_uniform":("mix_uniform",4),
    "E2_mix_global":("mix_global",4),
    "E3_mix_router":("mix_router",4),
}

def records(raw,prefix):
    return [json.loads(line[len(prefix):]) for line in raw.splitlines() if line.startswith(prefix)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["cifar100","cub200","miniimagenet"],default="cub200")
    p.add_argument("--arms",nargs="+",choices=list(ARMS),default=[k for k in ARMS if k.startswith("E")])
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--episodes",type=int,default=80)
    p.add_argument("--support",type=int,default=5)
    p.add_argument("--base-support",type=int,default=20)
    p.add_argument("--query",type=int,default=4)
    p.add_argument("--base-draws",type=int,default=4)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--strength",type=float,default=.25)
    p.add_argument("--mix-schedule",choices=["uniform","scheduled"],default="scheduled")
    p.add_argument("--mix-fusion",choices=["support","full_loo"],default="full_loo")
    p.add_argument("--kappa",type=float,default=10.)
    p.add_argument("--memory-rate",type=float,default=.5)
    p.add_argument("--no-ensemble",action="store_true")
    p.add_argument("--no-swanlab",action="store_true")
    p.add_argument("--output-dir",default="output/m1_mixture_of_loops")
    a=p.parse_args()
    folder=ROOT/a.output_dir/a.dataset/("seed_%d_"%a.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    (folder/"args.json").write_text(json.dumps(vars(a),indent=2))
    rows=[]
    print("Results directory:",folder,flush=True)
    for arm in a.arms:
        mode,loops=ARMS[arm]
        fusion_mode=a.mix_fusion if arm.startswith("E") else ("full_loo" if arm.startswith("D") else "support")
        opts=dict(M1_MODE=mode,M1_FUSION_VISUAL=fusion_mode,M1_MIX_SCHEDULE=a.mix_schedule,VDT_LOOP_STEPS=loops,VDT_EPOCHS=a.epochs,VDT_LR=a.lr,
            M1_EPISODES=a.episodes,M1_SUPPORT=a.support,M1_BASE_SUPPORT=a.base_support,
            M1_QUERY=a.query,M1_BASE_DRAWS=a.base_draws,M1_CROSS_STRENGTH=a.strength,
            M1_KAPPA=a.kappa,M1_MEMORY_RATE=a.memory_rate)
        cmd=[sys.executable,"-u","main.py","--data_cfg",f"configs/datasets/{a.dataset}.yaml",
             "--train_cfg","configs/trainers/bimc.yaml" if a.no_ensemble else "configs/trainers/bimc_ensemble.yaml"]
        if not a.no_swanlab:
            cmd+=["--use_swanlab","--swanlab_experiment",f"{a.dataset}_{arm}_seed{a.seed}"]
        cmd+=["--opts","SEED",str(a.seed)]
        for k,v in opts.items():
            cmd+=["TRAINER.BiMC."+k,str(v)]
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
        cross=records(raw,"M1_CROSS_JSON:")
        (folder/(arm+"_diagnostics.json")).write_text(json.dumps(cross,indent=2))
        row=dict(arm=arm,fusion_visual=fusion_mode,status="success" if rc==0 and acc else "failed",return_code=rc,
            session0_acc=acc[0] if acc else None,
            average_acc=sum(acc)/len(acc) if acc else None,
            incremental_average=sum(acc[1:])/len(acc[1:]) if len(acc)>1 else None,
            last_acc=acc[-1] if acc else None,
            base_acc=float(match[-1][0]) if match else None,
            novel_acc=float(match[-1][1]) if match else None,
            harmonic=float(match[-1][2]) if match else None,
            novel_to_base_pct=bias[-1].get("novel_to_base_pct") if bias else None,
            base_to_novel_pct=bias[-1].get("base_to_novel_pct") if bias else None,
            forgetting=forget[-1].get("forgetting") if forget else None,
            base_gate=cross[0].get("gate_mean") if cross else None,
            last_gate=cross[-1].get("gate_mean") if cross else None,
            base_mix_weights=cross[0].get("mixture_mean") if cross else None,
            last_mix_weights=cross[-1].get("mixture_mean") if cross else None,
            base_first_last_cosine=cross[0].get("first_last_cosine") if cross else None,
            last_first_last_cosine=cross[-1].get("first_last_cosine") if cross else None,
            session_acc=acc,log=str(log))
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
