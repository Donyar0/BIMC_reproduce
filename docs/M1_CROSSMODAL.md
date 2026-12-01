# M1 visual-guided cross-modal loop ablation

Parent: feature/m1-clean at 858d8e007bb6119b4120ff249dc002cb4382f886. B1 default execution unchanged. No original BiMC rerun, no FM, no visual prototype update, no changes to MGC/CMNN or final fusion coefficients. New variants learn only a text adapter on base images and freeze for increments, following the previous M1 design. Each arriving class's text endpoint is computed once and cached. No old image embeddings retained.

C0 pure text loop with matched episodic Fusion CE; C1 one cross-attention loop; C2 four shared cross-attention loops; C3 increasing injection .1/.2/.3/.4 vs constant .25 each (same coefficient sum, not equal actual gradients); C4 adds sample-count and leave-one-out agreement gate; C5 adds EMA across-loop cross-attention memory (first state initialized by first visual residual). Cross-attention queries are text descriptions, K/V are detached visual support embeddings. Only text is updated, no reverse attention. Memory is within a forward pass, not long-term class memory.

All variants share disjoint support/query sampling, seed-specific independent CPU generator, all base classes, alternating 5 and 20 supports/class, 4 query/class, 80 episodes per epoch, 20 epochs. Support prototypes (not full class means) used during training Fusion CE, preventing query leakage. Inference retains original BiMC full base visual prototypes and novel calibrated prototypes. Base text interaction averages four deterministic 20-support draws; novel uses all current support (normally 5). C0 matches the training protocol, not inference support conditioning. C1 vs C2 compares different compute depths; C0 vs C2 adds extra cross-attention parameters. No claims of isolated parameter-count advantage. Hyperparameters are initial choices, not tuned on test.

Run: python scripts/run_m1_crossmodal.py --dataset cifar100
Optional --arms C0_text_episode C1_cross1 C2_cross4 C3_schedule C4_gate C5_memory
Output: output/m1_crossmodal/<dataset>/seed_<seed>_<timestamp>/summary.csv, results.json, per-arm logs and diagnostics.
Tests: python -m unittest discover -s tests -p 'test_vdt*.py'.
