#!/usr/bin/env python3
"""Matched stability/plasticity ablations, no Flow Matching."""
import argparse
import ast
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "bimc": ("original", False, "full", False, False, 4),
    "E0_linear_frozen": ("linear", False, "full", False, False, 4),
    "E1_linear_inc": ("linear", True, "full", False, False, 4),
    "E2_loop_frozen": ("loop", False, "full", False, False, 4),
    "E3_loop_full_inc": ("loop", True, "full", False, False, 4),
    "E4_loop_lowrank": ("loop", True, "lowrank", False, False, 4),
    "E5_loop_memory": ("loop", True, "lowrank", True, False, 4),
    "E6_loop_scheduled": ("loop", True, "lowrank", True, True, 4),
    "loop1_memory": ("loop", True, "lowrank", True, False, 1),
    "B0_text_control": ("loop", True, "lowrank", True, True, 4),
    "B1_fusion_frozen": ("loop", False, "lowrank", False, True, 4),
    "B2_fusion_inc": ("loop", True, "lowrank", True, True, 4),
    "B3_fusion_replay": ("loop", True, "lowrank", True, True, 4),
    "B4_fusion_boundary": ("loop", True, "lowrank", True, True, 4),
    "B5_textbase_boundary": ("loop", True, "lowrank", True, True, 4),
    "B6_linear_fusion_frozen": ("linear", False, "full", False, False, 4),
}

def last_json(raw, prefix):
    rows = [json.loads(line[len(prefix):]) for line in raw.splitlines() if line.startswith(prefix)]
    return rows[-1] if rows else {}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar100","cub200","miniimagenet"], default="cifar100")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=[k for k in ARMS if k.startswith("E")])
    p.add_argument("--boundary-suite", action="store_true", help="Run B0-B6 fusion/boundary ablations")
    p.add_argument("--replay-weight", type=float, default=1.)
    p.add_argument("--margin-weight", type=float, default=5.)
    p.add_argument("--boundary-scale", type=float, default=20.)
    p.add_argument("--boundary-margin", type=float, default=.1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--inc-epochs", type=int, default=20)
    p.add_argument("--inc-lr", type=float, default=5e-4)
    p.add_argument("--memory-weight", type=float, default=10.)
    p.add_argument("--objective", choices=["text_ce","fusion_ce"], default="text_ce")
    p.add_argument("--no-ensemble", action="store_true")
    p.add_argument("--no-swanlab", action="store_true")
    p.add_argument("--output-dir", default="output/loop_text_ablation")
    a = p.parse_args()
    if a.boundary_suite:
        a.arms = [k for k in ARMS if k.startswith('B')]
    folder = ROOT / a.output_dir / a.dataset / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    (folder/"args.json").write_text(json.dumps(vars(a),indent=2))
    rows = []
    print("Results directory:",folder,flush=True)
    for arm in a.arms:
        mode, inc, strategy, memory, scheduled, loops = ARMS[arm]
        opts = dict(VDT_MODE=mode, VDT_USE_VISUAL_ADAPTER=False,
                    VDT_TRAIN_OBJECTIVE=a.objective, VDT_INC_OBJECTIVE=a.objective,
                    VDT_INC_EPOCHS=a.inc_epochs if inc else 0,
                    VDT_INC_LR=a.inc_lr, VDT_INC_EVAL_MODE=True,
                    VDT_LOOP_STEPS=loops, VDT_INC_STRATEGY=strategy,
                    VDT_MEMORY_WEIGHT=a.memory_weight if memory else 0.,
                    VDT_INC_SCHEDULED=scheduled)
        if arm.startswith("B"):
            opts["VDT_TRAIN_OBJECTIVE"] = "text_ce" if arm in ("B0_text_control","B5_textbase_boundary") else "fusion_ce"
            opts["VDT_INC_OBJECTIVE"] = "text_ce" if arm == "B0_text_control" else "fusion_ce"
            opts["VDT_BOUNDARY_CE_WEIGHT"] = a.replay_weight if arm in ("B3_fusion_replay","B4_fusion_boundary","B5_textbase_boundary") else 0.
            opts["VDT_BOUNDARY_MARGIN_WEIGHT"] = a.margin_weight if arm in ("B4_fusion_boundary","B5_textbase_boundary") else 0.
            opts["VDT_BOUNDARY_SCALE"] = a.boundary_scale
            opts["VDT_BOUNDARY_MARGIN"] = a.boundary_margin
        cmd = [sys.executable,"-u","main.py","--data_cfg",f"configs/datasets/{a.dataset}.yaml",
               "--train_cfg", "configs/trainers/bimc.yaml" if a.no_ensemble else "configs/trainers/bimc_ensemble.yaml"]
        if not a.no_swanlab:
            cmd += ["--use_swanlab","--swanlab_experiment",f"{a.dataset}_{arm}_seed{a.seed}"]
        cmd += ["--opts","SEED",str(a.seed)]
        for key,value in opts.items():
            cmd += ["TRAINER.BiMC."+key,str(value)]
        log = folder/(arm+".log")
        print("Running",arm,flush=True)
        with log.open("w",encoding="utf-8") as f:
            rc = subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
        raw = log.read_text(encoding="utf-8",errors="replace")
        found = re.findall(r"Final acc:\s*(\[[^\n]+\])",raw)
        accs = ast.literal_eval(found[-1]) if found else []
        match = re.findall(r"Final base acc:([\d.]+)\s*\| Final novel mean acc:([\d.]+)\s*\| Final harmonic acc:([\d.]+)",raw)
        bias = last_json(raw,"FINAL_BIAS_JSON:")
        drift = last_json(raw,"VDT_INCREMENTAL_UPDATE_JSON:")
        forget = last_json(raw,"FORGETTING_JSON:")
        boundary = last_json(raw,"BOUNDARY_JSON:")
        row = dict(arm=arm,status="success" if rc==0 and accs else "failed",
                   return_code=rc,average_acc=sum(accs)/len(accs) if accs else None,
                   session0_acc=accs[0] if accs else None,
                   last_acc=accs[-1] if accs else None,
                   base_acc=float(match[-1][0]) if match else None,
                   novel_acc=float(match[-1][1]) if match else None,
                   harmonic=float(match[-1][2]) if match else None,
                   novel_to_base_pct=bias.get("novel_to_base_pct"),
                   base_to_novel_pct=bias.get("base_to_novel_pct"),
                   forgetting=forget.get("forgetting"),
                   old_proto_cosine=drift.get("previous_text_proto_cosine_before_after"),
                   old_new_margin_before=boundary.get("before",{}).get("old_new_margin_mean"),
                   old_new_margin_after=boundary.get("after",{}).get("old_new_margin_mean"),
                   old_new_violation_after=boundary.get("after",{}).get("old_new_violation_pct"),
                   log=str(log),session_acc=accs)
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
