"""PolicyKF benchmark suite (depends on policykf; policykf never imports it).

Top level: fixed-denominator rollout, statistics, report and numeric ledger;
datagen: B1-B8 evaluation sets, Octave/MATLAB-aligned generators and data pools;
baselines: classical and Bayesian reference filters; tune: TPE+ASHA tuning;
finetune: fixed-pool fine-tuning; l96: Lorenz-96 extension.
Entry point: python -m policykf_bench <command>.
"""
