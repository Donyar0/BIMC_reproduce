from yacs.config import CfgNode as CN
from utils.util import set_gpu, set_seed
from utils.experiment_logger import finish, init_swanlab
import argparse

def print_args(cfg):
    print("************")
    print("** Config **")
    print("************")
    print(cfg)
    print("************")


def extend_cfg(cfg):
    """
    Add new config variables.

    E.g.
        from yacs.config import CfgNode as CN
        cfg.TRAINER.MY_MODEL = CN()
        cfg.TRAINER.MY_MODEL.PARAM_A = 1.
        cfg.TRAINER.MY_MODEL.PARAM_B = 0.5
        cfg.TRAINER.MY_MODEL.PARAM_C = False
    """

    # Device setting
    cfg.DEVICE = CN()
    cfg.DEVICE.DEVICE_NAME = ''
    cfg.DEVICE.GPU_ID = ''

    cfg.METHOD = ''
    cfg.SEED = -1

    # For dataset config
    cfg.DATASET = CN()
    cfg.DATASET.NAME = ''
    cfg.DATASET.ROOT = ''
    cfg.DATASET.GPT_PATH = ''
    cfg.DATASET.NUM_CLASSES   = -1
    cfg.DATASET.NUM_INIT_CLS  = -1
    cfg.DATASET.NUM_INC_CLS   = -1
    cfg.DATASET.NUM_BASE_SHOT = -1
    cfg.DATASET.NUM_INC_SHOT  = -1
    cfg.DATASET.BETA = -1.0
    cfg.DATASET.ENSEMBLE_ALPHA = -1.0
    
    # For data
    cfg.DATALOADER = CN()
    cfg.DATALOADER.TRAIN = CN()
    cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE = -1
    cfg.DATALOADER.TRAIN.BATCH_SIZE_INC = -1
    cfg.DATALOADER.TEST = CN()
    cfg.DATALOADER.TEST.BATCH_SIZE = -1
    cfg.DATALOADER.NUM_WORKERS = -1

    # For model
    cfg.MODEL = CN()
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.NAME = ''

    # For methods
    cfg.TRAINER = CN()
    cfg.TRAINER.BiMC = CN()
    cfg.TRAINER.BiMC.PREC = ''
    cfg.TRAINER.BiMC.VISION_CALIBRATION = False
    cfg.TRAINER.BiMC.LAMBDA_I = -1.0
    cfg.TRAINER.BiMC.TAU = -1
    # The original TEXT_CALIBRATION/LAMBDA_T are unused for this method.
    cfg.TRAINER.BiMC.TEXT_CALIBRATION = False
    cfg.TRAINER.BiMC.LAMBDA_T = 0.0
    cfg.TRAINER.BiMC.VDT_MODE = 'linear'
    cfg.TRAINER.BiMC.ENDPOINT_MODE = 'off'
    cfg.TRAINER.BiMC.ENDPOINT_BIDIR = False
    cfg.TRAINER.BiMC.ENDPOINT_BASE_EPOCHS = 20
    cfg.TRAINER.BiMC.ENDPOINT_INC_EPOCHS = 20
    cfg.TRAINER.BiMC.ENDPOINT_EPISODES = 10
    cfg.TRAINER.BiMC.ENDPOINT_SHOTS = 5
    cfg.TRAINER.BiMC.ENDPOINT_MIX = 0.3
    cfg.TRAINER.BiMC.ENDPOINT_LR = 0.001
    cfg.TRAINER.BiMC.ENDPOINT_ANCHOR = 1.0
    cfg.TRAINER.BiMC.ENDPOINT_PROBES = 32
    cfg.TRAINER.BiMC.ENDPOINT_MARGIN = 0.1
    cfg.TRAINER.BiMC.ENDPOINT_FWD = 5.0
    cfg.TRAINER.BiMC.ENDPOINT_REV = 5.0
    cfg.TRAINER.BiMC.ENDPOINT_EXPORT = ''
    cfg.TRAINER.BiMC.VDT_LOOP_HIDDEN = 128
    cfg.TRAINER.BiMC.VDT_LOOP_HEADS = 4
    cfg.TRAINER.BiMC.VDT_LOOP_STEPS = 4
    cfg.TRAINER.BiMC.VDT_INC_STRATEGY = 'full'
    cfg.TRAINER.BiMC.VDT_INC_RANK = 16
    cfg.TRAINER.BiMC.VDT_INC_GAMMA = 1.0
    cfg.TRAINER.BiMC.VDT_INC_SCHEDULED = False
    cfg.TRAINER.BiMC.VDT_MEMORY_WEIGHT = 0.0
    cfg.TRAINER.BiMC.VDT_BOUNDARY_CE_WEIGHT = 0.0
    cfg.TRAINER.BiMC.VDT_BOUNDARY_MARGIN_WEIGHT = 0.0
    cfg.TRAINER.BiMC.VDT_BOUNDARY_SCALE = 20.0
    cfg.TRAINER.BiMC.VDT_BOUNDARY_MARGIN = 0.1
    cfg.TRAINER.BiMC.VDT_INC_EVAL_MODE = False
    cfg.TRAINER.BiMC.VDT_ORIGINAL_LAMBDA_T = 0.5
    cfg.TRAINER.BiMC.VDT_RATIO = 0.2
    cfg.TRAINER.BiMC.VDT_DROPOUT = 0.1
    cfg.TRAINER.BiMC.VDT_EPOCHS = 20
    # Original classifier CE or actual BiMC fused-prototype CE.
    cfg.TRAINER.BiMC.VDT_TRAIN_OBJECTIVE = 'text_ce'
    cfg.TRAINER.BiMC.VDT_INC_OBJECTIVE = 'text_ce'
    # Optional incremental-session five-shot CE updates (0 = frozen baseline).
    cfg.TRAINER.BiMC.VDT_INC_EPOCHS = 0
    cfg.TRAINER.BiMC.VDT_INC_LR = 0.00001
    # Visual CLIP-A-self: base train only, frozen for all incremental sessions.
    cfg.TRAINER.BiMC.VDT_USE_VISUAL_ADAPTER = False
    cfg.TRAINER.BiMC.VDT_VISUAL_REDUCTION = 4
    cfg.TRAINER.BiMC.VDT_VISUAL_RATIO = 0.2
    cfg.TRAINER.BiMC.VDT_VISUAL_DROPOUT = 0.1
    cfg.TRAINER.BiMC.VDT_VISUAL_EPOCHS = 20
    cfg.TRAINER.BiMC.VDT_VISUAL_STEPS = 5
    cfg.TRAINER.BiMC.VDT_VISUAL_EPISODE_SHOTS = 5
    cfg.TRAINER.BiMC.VDT_VISUAL_EPISODE_QUERIES = 5
    cfg.TRAINER.BiMC.VDT_VISUAL_LR = 0.0001
    # Episodic visual loss: visual_ce (baseline) or fusion_ce (new).
    cfg.TRAINER.BiMC.VDT_VISUAL_OBJECTIVE = 'visual_ce'
    # Toggle only novel-class second-stage BiMC calibration (visual Adapter).
    cfg.TRAINER.BiMC.VDT_VISUAL_NOVEL_CALIBRATION = True
    # 0 = use all available training/support images per class in inference.
    cfg.TRAINER.BiMC.VDT_VISUAL_MAX_SUPPORT = 0
    cfg.TRAINER.BiMC.VDT_BATCH_SIZE = 256
    cfg.TRAINER.BiMC.VDT_LR = 0.0001
    cfg.TRAINER.BiMC.VDT_WEIGHT_DECAY = 0.0001
    cfg.TRAINER.BiMC.GAMMA_BASE = -1.0
    cfg.TRAINER.BiMC.GAMMA_INC = -1.0
    cfg.TRAINER.BiMC.USING_ENSEMBLE = False



    

def setup_cfg(dataset_cfg_file, method_cfg_file, overrides=None):
    cfg = CN()
    extend_cfg(cfg)

    # 1. From the dataset config file
    cfg.merge_from_file(dataset_cfg_file)

    # 2. From the method config file
    cfg.merge_from_file(method_cfg_file)

    if overrides:
        cfg.merge_from_list(overrides)

    cfg.freeze()
    return cfg


def main():
    # Set up the argument parser
    parser = argparse.ArgumentParser(description="Run the pipeline")

    parser.add_argument('--data_cfg', type=str, help="Path to the data configuration file")
    parser.add_argument('--train_cfg', type=str, help="Path to the training configuration file")
    parser.add_argument('--use_swanlab', action='store_true', help="Enable SwanLab experiment logging")
    parser.add_argument('--swanlab_project', type=str, default='BIMC_reproduce', help="SwanLab project name")
    parser.add_argument('--swanlab_experiment', type=str, default='', help="SwanLab experiment name")
    parser.add_argument('--swanlab_mode', type=str, default='online', choices=['online', 'offline', 'local', 'disabled'],
                        help="SwanLab running mode")

    parser.add_argument('--opts', nargs='*', default=[], help='YACS KEY VALUE overrides, e.g. TRAINER.BiMC.VDT_RATIO 0.1')

    args = parser.parse_args()

    data_cfg = args.data_cfg
    train_cfg = args.train_cfg

    cfg = setup_cfg(data_cfg, train_cfg, args.opts)

    # Seed before dataset construction, adapter initialization and random splits.
    set_gpu(cfg.DEVICE.GPU_ID)
    set_seed(cfg.SEED)
    import os
    import json
    import random
    import numpy as np
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    print("EXPERIMENT_CONFIG_JSON:" + json.dumps({
        "seed": cfg.SEED,
        "dataset": cfg.DATASET.NAME,
        "vdt_mode": cfg.TRAINER.BiMC.VDT_MODE,
        "endpoint_mode": cfg.TRAINER.BiMC.ENDPOINT_MODE,
        "endpoint_bidir": cfg.TRAINER.BiMC.ENDPOINT_BIDIR,
        "endpoint_margin": cfg.TRAINER.BiMC.ENDPOINT_MARGIN,
        "endpoint_fwd": cfg.TRAINER.BiMC.ENDPOINT_FWD,
        "endpoint_rev": cfg.TRAINER.BiMC.ENDPOINT_REV,
        "endpoint_probes": cfg.TRAINER.BiMC.ENDPOINT_PROBES,
        "vdt_loop_steps": cfg.TRAINER.BiMC.VDT_LOOP_STEPS,
        "vdt_inc_strategy": cfg.TRAINER.BiMC.VDT_INC_STRATEGY,
        "vdt_inc_rank": cfg.TRAINER.BiMC.VDT_INC_RANK,
        "vdt_inc_gamma": cfg.TRAINER.BiMC.VDT_INC_GAMMA,
        "vdt_inc_scheduled": cfg.TRAINER.BiMC.VDT_INC_SCHEDULED,
        "vdt_memory_weight": cfg.TRAINER.BiMC.VDT_MEMORY_WEIGHT,
        "vdt_boundary_ce_weight": cfg.TRAINER.BiMC.VDT_BOUNDARY_CE_WEIGHT,
        "vdt_boundary_margin_weight": cfg.TRAINER.BiMC.VDT_BOUNDARY_MARGIN_WEIGHT,
        "vdt_boundary_scale": cfg.TRAINER.BiMC.VDT_BOUNDARY_SCALE,
        "vdt_boundary_margin": cfg.TRAINER.BiMC.VDT_BOUNDARY_MARGIN,
        "vdt_inc_eval_mode": cfg.TRAINER.BiMC.VDT_INC_EVAL_MODE,
        "vdt_ratio": cfg.TRAINER.BiMC.VDT_RATIO,
        "vdt_epochs": cfg.TRAINER.BiMC.VDT_EPOCHS,
        "vdt_train_objective": cfg.TRAINER.BiMC.VDT_TRAIN_OBJECTIVE,
        "vdt_inc_objective": cfg.TRAINER.BiMC.VDT_INC_OBJECTIVE,
        "vdt_inc_epochs": cfg.TRAINER.BiMC.VDT_INC_EPOCHS,
        "vdt_inc_lr": cfg.TRAINER.BiMC.VDT_INC_LR,
        "vdt_use_visual_adapter": cfg.TRAINER.BiMC.VDT_USE_VISUAL_ADAPTER,
        "vdt_visual_epochs": cfg.TRAINER.BiMC.VDT_VISUAL_EPOCHS,
        "vdt_visual_steps": cfg.TRAINER.BiMC.VDT_VISUAL_STEPS,
        "vdt_visual_episode_shots": cfg.TRAINER.BiMC.VDT_VISUAL_EPISODE_SHOTS,
        "vdt_visual_episode_queries": cfg.TRAINER.BiMC.VDT_VISUAL_EPISODE_QUERIES,
        "vdt_visual_lr": cfg.TRAINER.BiMC.VDT_VISUAL_LR,
        "vdt_visual_objective": cfg.TRAINER.BiMC.VDT_VISUAL_OBJECTIVE,
        "vdt_visual_novel_calibration": cfg.TRAINER.BiMC.VDT_VISUAL_NOVEL_CALIBRATION,
        "vdt_visual_max_support": cfg.TRAINER.BiMC.VDT_VISUAL_MAX_SUPPORT,
        "vdt_lr": cfg.TRAINER.BiMC.VDT_LR,
        "vdt_original_lambda_t": cfg.TRAINER.BiMC.VDT_ORIGINAL_LAMBDA_T,
        "ensemble": cfg.TRAINER.BiMC.USING_ENSEMBLE,
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
    }, sort_keys=True))
    init_swanlab(cfg, args)

    # Import and run the trainer
    from engine.engine import Runner
    engine = Runner(cfg)
    try:
        engine.run()
    finally:
        finish()


if __name__ == '__main__':
    main()
