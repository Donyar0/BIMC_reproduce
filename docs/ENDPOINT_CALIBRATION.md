# Single-module endpoint ablations (no FM)

Based on BiMC. V1/V2 replace visual calibration with ConCM-inspired memory completion trained on base pseudo-5-shot episodes (own-class excluded from attention bank), then optimize arriving visual prototypes with LOO Fusion CE. Base prototypes initialized from full means. Shared completion network frozen after base; arriving class residuals optimized both base and incremental. T1/T2 keep BiMC visual calibration and optimize arriving semantic prototypes anchored to the original BiMC text interpolation, inspired by FedSPA. No federated training, no GloVe or original ConCM attribute dictionary. These are independent adaptations, not exact reproductions.

V2/T2 use current-session-only masked CE and bidirectional hard margins (Yin et al., ACM MM 2026, Eq.15-18). Old probes approximated by class-wise diagonal Gaussian feature replay, with incremental variance shrunk toward the mean base within-class variance; sample 64 and retain 32 most aligned to the old centroid. No LDM or image replay. No historical instance embeddings retained. Old class endpoints remain fixed. Margin=.1 in raw cosine units, forward/reverse weights 5 each, CE scale 100, anchor 1. All hyperparameters are pilot choices. No test data in training. MGC/CMNN unchanged, CE only supervises the fused branch. V1/T1 all-seen CE vs V2/T2 masked CE + both margins; comparison tests the complete bidirectional scheme, not separate individual terms.

Run python scripts/run_endpoint_ablation.py --dataset cifar100
Optional --arms A0_bimc V1_visual V2_visual_bidir T1_text T2_text_bidir, --no-ensemble, --no-swanlab.
A0 is original BiMC control. Endpoint banks exported for V/T arms with normalized endpoints and raw feature distribution statistics. Bank is not sufficient to reconstruct exact base samples for FM training; those must be extracted again in session0. No FM training here.

References: https://github.com/wire-wqz/ConCM ; https://github.com/eejiarong/FedSPA-main ; https://github.com/NiHaoWoJiaoYYC/G-FSCIL ; https://doi.org/10.1145/3767308.3836063 .
Test: python -m unittest discover -s tests -p test_endpoint_calibration.py.
