# MM-FM feature-space pilot

Inspired by [MM-FM](https://github.com/GaoxiangLuo/MM-FM), in particular src/stage2/transport/gmm_sampler.py and transport.py. The upstream MIT license is preserved in LICENSE-MM-FM. This is a simplified adaptation, not an exact reproduction: class-local Lloyd modes and shrunk spherical variance replace the upstream spatial-token GMM. Continuous CLIP conditions replace class IDs. Base-only MLP velocity training, frozen incremental stage, recentered residual generation, unchanged BiMC inference with visual prototype blending. No Loop Transformer yet. No historical individual visual features retained by this path. The original BiMC ensemble/covariance options remain available; default ensemble is off. Run from repository root:

    python main.py --data_cfg configs/datasets/cifar100.yaml --train_cfg configs/trainers/mm_flow.yaml

Controls: set COUPLED false for independent mixture sampling, MODES 1 for single mode, STEPS 0 for no FM, BLEND 0 for original uncalibrated visual prototype. For original BiMC use its original config. Note STEPS=0 skips training; recentering and prototype averaging can suppress the effect of distribution shape, so this is a pilot only. No GPU experiment has been executed.
