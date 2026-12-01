# Experiment archive

Record each candidate's method, protocol, results, decision and historical implementation commit. A failed candidate is removed from the active implementation, not from Git history.

## M2-HMA — retired (2026-12-01)

- Historical implementation: [7939dd1](https://github.com/Donyar0/BIMC_reproduce/commit/7939dd1899a884620f876c657d87c40508bfe9f8).
- Reference: [MPA, AAAI 2026](https://github.com/ww36user/MPA/blob/main/test.py).
- Protocol: original BiMC, no ensemble, CLIP ViT-B/16 frozen, seed 1, 5-shot incremental sessions. Augment novel support images only; base and query images unchanged. Average normalized visual features to construct novel prototypes, then use original BiMC base-to-novel soft calibration. Original text, covariance inputs and classifier retained. No trainable parameters.
- Full: 20 views (original, three center crops, five rotations, color jitter, and horizontal flips). Light: 8 views (original, three center crops and flips).
- Results below transcribed from the user-provided completed metrics1.json (CIFAR100), metrics2.json (CUB200), metrics(1).json (miniImageNet), and CUB200 Light console output. Values in percent; elapsed times are logged session totals, not process wall clock.

| Method | CIFAR100 Aavg / Last | CUB200 Aavg / Last | miniImageNet Aavg / Last |
| --- | --- | --- | --- |
| BiMC paper, no ensemble (previously recorded reference) | 75.54 / 72.50 | 75.36 / 72.25 | 92.97 / 91.81 |
| HMA Full | 74.7067 / 70.91 | 74.4336 / 71.25 | 93.1244 / 92.06 |
| HMA Light | not run/reported | 75.2436 / 72.35 | not run/reported |

| Full metric | CIFAR100 | CUB200 | miniImageNet |
| --- | --- | --- | --- |
| Session 0 | 79.68 | 82.19 | 95.00 |
| Final base | 76.37 | 79.92 | 93.18 |
| Final incremental mean | 62.72 | 62.72 | 90.38 |
| Final harmonic mean | 68.88 | 70.28 | 91.76 |
| Logged total seconds | 126.1993 | 86.7344 | 129.5425 |

Session accuracy sequences:

- CIFAR100 Full: [79.68, 77.69, 76.96, 74.64, 73.91, 73.20, 73.11, 72.26, 70.91]
- CUB200 Full: [82.19, 79.16, 78.31, 74.95, 74.08, 72.72, 72.19, 72.04, 70.75, 71.13, 71.25]
- miniImageNet Full: [95.00, 94.80, 93.29, 93.01, 93.05, 92.76, 92.08, 92.07, 92.06]
- CUB200 Light: [82.19, 79.80, 79.01, 75.46, 74.85, 73.97, 73.32, 72.80, 71.76, 72.17, 72.35]

Decision: retire HMA, including Full and Light. Full did not show consistent gains against the reported paper reference; Light recovered CUB200 performance but did not exceed reference Aavg. These are single-seed exploratory comparisons against paper numbers, not causal matched local baseline comparisons. Uploaded JSON Git fields were empty; the linked commit identifies the historical implementation, not a verified run provenance. No further HMA experiments planned. Restore original M2. Raw logs remain with their owner; no local outputs or SwanLab runs are deleted by this cleanup.
