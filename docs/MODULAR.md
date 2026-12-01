# BiMC modular experiments

All new experiments share this branch, forked from original main 07784de287ed912eb18cee8a594ae710e37e1f7c.
M1 (text) and M3 (classification) are unchanged. M2-HMA replaces ONLY the novel-class visual prototype estimator, then calls original BiMC soft calibration with frozen base prototypes. Base session and test images use exactly the original single-view encoding. No extra parameter training, no extra query data, no SVM, no transductive refinement. Original support features are kept for covariance and counts, so M3 inputs other than the visual prototype remain unchanged.

Reference: MPA (AAAI 2026) https://github.com/ww36user/MPA/blob/main/test.py
Full 20 views: original/flip, three center crops (120/170/200 at 224), rotations (45/90/180/270/315), color jitter, each with/without flip. Unlike MPA, normalize each D-dimensional view feature and average all views in each class, then normalize the prototype. Color jitter in RGB, fixed per-batch CPU RNG isolated from the original run. Light optional 8 views: original/flip and three crops each. Default experiment is full HMA plus original base soft calibration. Use same ensemble flag as historical B0: bimc_m2_hma.yaml matches bimc.yaml (ensemble off), bimc_m2_hma_ensemble.yaml matches bimc_ensemble.yaml (ensemble on). Do not compare across these protocols. Original baseline config remains available; no automatic rerun.

Run:
python -u main.py --data_cfg configs/datasets/cub200.yaml --train_cfg configs/trainers/bimc_m2_hma.yaml --use_swanlab --swanlab_experiment cub200_M2_HMA_seed1

Optional light: use configs/trainers/bimc_m2_hma_light.yaml.
Unit checks: python -m unittest models.test_hma
Results: output/bimc_modular/m2_hma/<dataset>/seed_1_*/metrics.json and config.yaml. No GPU measurements yet.
