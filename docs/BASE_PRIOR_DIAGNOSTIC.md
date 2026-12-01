# Base-prior diagnosis (P1–P4)

All experiments run on the same feature/bimc-modular branch. This is a protocol/diagnostic study, not a new replacement method. Keep original BiMC no-ensemble scoring and frozen CLIP ViT-B/16. Evaluate three arms on identical support and query features: CLIP zero-shot (original name/template only), BiMC without visual soft calibration (text calibration retained), original BiMC (both calibrations). No HMA, FM, LoRA, adapters, or parameter training. MGC/CMNN have zero ensemble weight and are not computed in the diagnostic. Original models/bimc.py and normal runner are untouched.

See configs/diagnostics/base_priors.yaml for the grid. P1=conventional, P2=20% base classes, P3=G-FSCIL low-base, P4=all sessions 5-shot. P3 follows the base-count/way/shot rule of Yin et al. ACM MM 2026, DOI 10.1145/3767308.3836063, on CIFAR100/CUB200; miniImageNet is our extension. P2 and P4 are diagnostics, not exact reproductions of other papers. Class order follows existing BiMC datasets. Use per-class fixed random sampling so shared few-shot classes have identical supports across protocols. This differs from the historical global RNG sampler, so P1 is a paired reference evaluated in the same run, not a substitute for historical baseline numbers. All base images are used for P1–P3.

Run from repository root:
```bash
python -u scripts/run_base_prior_diagnostic.py --dataset cifar100
# Quick P3 only:
python -u scripts/run_base_prior_diagnostic.py --dataset cifar100 --protocols P3
# Optional --no-swanlab or --seed 2024
```

Frozen CLIP encodes only current-session support and newly introduced test classes. Query feature cache is evaluation-only, scoped to each protocol; every session rescored with all seen classes, no future test features or query-driven adaptation. No historical real support is retained by the algorithm. Cached evaluation may differ slightly from original batch composition in floating point. No extra gradient optimization.

Output: output/bimc_modular/base_prior_diagnostic/<dataset>/seed_<seed>_<timestamp>/; protocol config, per-protocol metrics.json, support_indices.json, summary.csv/json and matched_seen_classes.csv. Logs within-protocol visual calibration gain, base/novel and current/old confusion, mean maximum similarity to base prototypes, and paired corrections/regressions among novel queries. Novel accuracy follows original evaluator (mean incremental-session accuracy); bias rates are sample-weighted. Compare paired visual-calibration gain and identical seen-class counts/final accuracy; raw Aavg across different protocols averages different class-count sequences. Base/novel group definitions also differ across protocols. Paper comparisons need matched backbone, class order, sampling and seeds. No results yet.
