# M1 — B1 text prototype calibration

This clean branch keeps the selected B1 method from feature/calibText-loop-incremental at 0de1063a82f6036f22c28238bc622f022b6999f3: frozen CLIP ViT-B/16, class-name + GPT descriptions, shared 4-loop text Transformer (hidden 128, heads 4, residual 0.2), 20 base epochs, Fusion CE with leave-one-out positive visual prototype. Incremental sessions freeze the adapter. Original BiMC visual calibration, covariance and MGC/CMNN ensemble are preserved. No FM, no learned visual calibration, no incremental adapter, no distillation/replay/margin loss. Original branches remain intact for provenance.

The inactive B1 low-rank branch was removed; its initialization RNG draws are preserved to minimize seed drift. Fusion CE implementation and dataset configs unchanged. New branch has not yet been re-run, so numerical equivalence to the historical B1 results is not established.

Run a single M1 experiment:
```bash
python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/bimc_ensemble.yaml --use_swanlab --swanlab_experiment M1_B1_cifar100
```
Use cub200.yaml or miniimagenet.yaml for the other datasets. No original BiMC rerun required. Use the historical matched B1/E2 comparisons and official reported BiMC separately; do not mix unequal protocols or select a different method per dataset. The historical B1 result should not be represented as a new run of this branch.

Test: python -m unittest discover -s tests -p 'test_vdt*.py'
