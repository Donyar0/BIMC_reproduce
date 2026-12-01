# D0-D3: Full-base visual Fusion CE with disjoint cross-modal support

Parent: feature/m1-crossmodal-loop at 10458041a84c2c4cbd93abb5efefbb5543e685b6. No FM, no changes to visual calibration or inference, no incremental optimization. Historical B1 and C0-C5 remain unchanged and are not rerun by default.

D0/D1/D2/D3 correspond to C0/C1/C2/C3 respectively. The only training-objective change is M1_FUSION_VISUAL=full_loo: use the full base visual centroids and replace each query's positive visual prototype by the normalized full class sum minus that query. Reuses existing linear_adapter_ce. Cross-attention still receives disjoint 5/20-shot support. Negative classes use full centroids. No test images are used. The episodic sampler, 4 query/class, 80 episodes/epoch, 20 epochs, LR, optimizer, network and inference are kept fixed. This isolates support-versus-full visual prototype quality, not total query coverage. It does not recreate B1's full-sample query traversal; if D0 remains below B1, query sampling/optimization differences still need investigation.

Run: python scripts/run_m1_crossmodal.py --dataset cub200
Default arms D0-D3 only; C arms remain opt-in with --arms. Other datasets cifar100 and miniimagenet. Results in output/m1_crossmodal_full_loo/<dataset>/seed_<seed>_<timestamp>. Summary records fusion_visual and logs record the number of full base samples. Test: python -m unittest discover -s tests -p 'test_vdt*.py'. Real-data GPU experiments are not performed here.
