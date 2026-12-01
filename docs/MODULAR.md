# BiMC modular experiments

Development branch: `feature/bimc-modular`, based on original BiMC commit `07784de287ed912eb18cee8a594ae710e37e1f7c`.

Current active implementation: original BiMC only. M1 = text calibration, M2 = visual prototype construction and base-to-novel soft calibration, M3 = classification. CLIP stays frozen. All three module settings default to `original`; unsupported settings fail fast. Add new candidates independently on this branch via configuration, and remove failed candidates after documenting results in [EXPERIMENTS.md](EXPERIMENTS.md). Do not create a separate branch for every candidate or rerun the historical baseline by default.

Existing trainer configs `configs/trainers/bimc.yaml` (no ensemble) and `configs/trainers/bimc_ensemble.yaml` (with ensemble) are unchanged. Match the historical protocol when comparing results.

The runner retains SwanLab, per-session statistics/evaluation timing, Git metadata and JSON output. Default local results go to `output/bimc_modular/original/<dataset>/seed_1_<timestamp>/`; set `MODULAR.OUTPUT_DIR` in a trainer config to choose a separate directory. No additional training or new model component is active.

HMA is retired. Its source and configurations are preserved in [historical commit 7939dd1](https://github.com/Donyar0/BIMC_reproduce/commit/7939dd1899a884620f876c657d87c40508bfe9f8); see the experiment archive for results. No baseline rerun was performed as part of the cleanup.


For the low-base G-FSCIL diagnostic, see [BASE_PRIOR_DIAGNOSTIC.md](BASE_PRIOR_DIAGNOSTIC.md). This is a separate evaluation entry point, not an active module replacement.
