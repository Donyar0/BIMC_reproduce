# Three-module FSCIL research baseline

当前保留 exp/vrpl 的 R1_rawblend（CIFAR100 seed=1 历史 A_avg 78.74%, Final 75.04%）。这是研发基线，不是多种子验证后的最终结果。

## Three modules

1. `single_flow/global_adapter.py`: frozen CLIP + residual visual Adapter, global CE + feature anchor.
2. `single_flow/loop_classifier.py`: four shared Transformer updates, real CE at every step, historical relation retention and prototype anchor. No virtual classes or cumulative drift cap in R1.
3. `single_flow/classification.py`: BiMC statistics and cosine classifier; final score = 0.5 raw BiMC + 0.25 adapted BiMC + 0.25 Loop probability.

Adapter and Loop train only in session 0; both freeze during increment. Keep per-class statistics, not historical images.

## Run

```bash
python -m unittest single_flow.test_three_module
python scripts/run_three_module.py --data_cfg configs/datasets/cifar100.yaml --adapter-epochs 1 --epochs 1 --iterations 5
nohup python -u scripts/run_three_module.py --data_cfg configs/datasets/cifar100.yaml > three_module.log 2>&1 &
```

Use `--adapter-run <directory>` to load a previous global adapter, or `--loop-run <directory>` to reuse both adapter_global.pt and R1.pt from the same run. Use --trusted-checkpoints only for trusted local checkpoints if necessary. All outputs are written to a new timestamped directory under output/three_module. Report bimc, R0_global, R1 and R1_rawblend for controlled comparison.

Legacy experiments are archived on exp/vrpl, exp/dpcl-loop-bimc, exp/loop-classifier, exp/few-to-many-flow and their commits. Original BiMC baseline and dataset configuration remain available. DPCL inspired earlier experiments but the current global adapter does not use its virtual-label mechanism.

## Module 2: recurrent prototype flow

The original R1 remains the default. Select variants explicitly with `--variants`.
F2 is single-step direct regression (no FM), F3 is MLP FM, F4 is shared class-attention FM, F5 adds multi-step query CE (weight 0.1 by default).
All use a base-only pseudo-incremental episode. Pseudo-novel support and additional reference samples form few/rich fused prototypes; query samples are disjoint from both. Pseudo-base targets are identity. Linear Euclidean paths are trained by conditional velocity matching; Euler integrates shared velocity for four steps, normalizing classifier readouts only. Incremental training is disabled. Module 1 and Module 3 are unchanged.

```bash
# Existing matching adapter and R1 weights; train only new module-2 variants
python -u scripts/run_three_module.py --data_cfg configs/datasets/cifar100.yaml --loop-run <original_run_directory> --variants R1 F2 F3 F4 F5 --trusted-checkpoints
```

Use `--adapter-run` instead if only the adapter is available. Each new variant reports its standalone classifier (`_only`), existing BiMC fusion, and original raw blend. Target error before/after, episode CE and drift are logged. R1 is the historical reference, not a parameter-matched FM ablation; F2/F3 share the same architecture and sampling, F4/F5 add class attention. No test-driven hyperparameter selection.

## Installation

### Dataset

Please follow [CEC](https://github.com/icoz69/CEC-CVPR2021) to download *mini*-ImageNet, CUB-200 and CIFAR-100.

### Requirement

- `torch==1.13.1`
- `torchvision==0.14.1`
- `yacs==0.1.8` 
- `tqdm==4.66.1`
- `ftfy==6.1.1`
- `regex==2023.10.3`
- `scikit-learn==1.3.2`

## Experiments

First, remember to modify the data path `ROOT` in the `dataset` configuration file.

~~~BASH
# CIFAR BIMC
python main.py --data_cfg ./configs/datasets/cifar100.yaml --train_cfg ./configs/trainers/bimc.yaml

# CIFAR BIMC_Ensemble
python main.py --data_cfg ./configs/datasets/cifar100.yaml --train_cfg ./configs/trainers/bimc_ensemble.yaml

# MiniImagenet BIMC
python main.py --data_cfg ./configs/datasets/miniimagenet.yaml --train_cfg ./configs/trainers/bimc.yaml

# MiniImagenet BIMC_Ensemble
python main.py --data_cfg ./configs/datasets/miniimagenet.yaml --train_cfg ./configs/trainers/bimc_ensemble.yaml

# CUB200 BIMC
python main.py --data_cfg ./configs/datasets/cub200.yaml --train_cfg ./configs/trainers/bimc.yaml

# CUB200 BIMC_Ensemble
python main.py --data_cfg ./configs/datasets/cub200.yaml --train_cfg ./configs/trainers/bimc_ensemble.yaml
~~~

## Acknowledgment

In this repository, we build our code based on the following excellent open-source projects. We sincerely thank all the authors for sharing their great work:

- [LP-DiF](https://github.com/1170300714/LP-DiF)
- [TEEN](https://github.com/wangkiw/TEEN)
- [FeCAM](https://github.com/dipamgoswami/FeCAM)
- [CuPL](https://github.com/sarahpratt/CuPL)
- [AdaptCLIPZS](https://github.com/cvl-umass/AdaptCLIPZS)
- [LibContinual](https://github.com/RL-VIG/LibContinual)
- [LibFewShot](https://github.com/RL-VIG/LibFewShot)


