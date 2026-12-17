# Figure 1 — CartPole policy evaluation

Run from the F2BMLD repository root. The paper comparison uses learning rates 0.001 for all three networks, lambda 0.3, both weight penalties 0.00001, both diffusion coefficients 0.00001, batch size 32, 10 updates of each inner network and 50,000 outer iterations. Adam uses betas (0.5, 0.9) with additive Gaussian perturbations as in methods/f2bmld/learner.py. The implementation is an empirical variant of the theoretical dynamics.

## Inputs

The [Figure 1 notebook](../../plotting_notebooks/plotting.ipynb) uses the CSV files in
[paper_data](../../paper_data/) and runs independently of the training inputs.
To repeat training, install [requirements.txt](../../requirements.txt) with
Python 3.10 and a CUDA build of PyTorch 2.6. The recorded run used CUDA 11.8.

The separate `cartpole-inputs.zip` archive contains the five offline datasets,
five DQN policies, Monte Carlo reference values and the archived DFIV weights
and logs. The archive is excluded from version control. Only load trusted
pickle and checkpoint files. Extract into a clean checkout and verify the
[177 input hashes](../../paper_data/inputs.sha256) before use. The archive SHA-256 is
`24a3220df850d21c920e4b58296ee4af8133cecbacb296aec940030faae0054e`.

```bash
unzip -n cartpole-inputs.zip
sha256sum -c --quiet paper_data/inputs.sha256
```

## Reproduction

Run the following from the repository root. The script checks the inputs
and CUDA availability, prepares the datasets, verifies the update equations,
trains F²BMLD and evaluates it alongside the archived DFIV models. It refuses to overwrite an
existing output directory.

```bash
bash utils/cartpole_paper/run.sh results/cartpole_repeat
```

The default output directory is `results/cartpole_paper`. Set `run` in
[plotting.ipynb](../../plotting_notebooks/plotting.ipynb) to
`"results/cartpole_repeat"` to plot a new run. Leave it as `None` to plot the
included tables.

For a short CPU check with the original inputs, use a separate directory.

```bash
python utils/cartpole_paper/prepare.py --out results/check --noise 0.2 --steps 4 --seeds 0 1
python utils/cartpole_paper/verify.py --data results/check
```

## Single-model training

The [F²BMLD](../../main/run_f2bmld.py) and [DFIV](../../main/run_dfiv.py)
scripts train one model each on CUDA when available or on CPU. Each checks
the selected dataset, DQN and Monte Carlo reference against the input manifest
before loading them. Neither requires an existing DFIV checkpoint.

For a comparison at the same training step, run

```bash
python main/run_f2bmld.py --noise_level 0.2 --seed 0 --max_steps 30000
python main/run_dfiv.py --noise_level 0.2 --seed 0 --max_steps 30000
```

Both scripts use the greedy DQN, discount 0.99 and the same training split
for a given noise level and seed. F²BMLD uses the settings above. DFIV uses
two hidden layers of width 50, batches of 1,024, ten instrument updates per
value update, learning rates of 0.001 for the instrument and 0.0001 for the
value network, and regularization coefficients of 0.00001.

Each run creates a method, noise and seed directory under `results/standalone/`.
Pass a fresh `--results_root` to repeat it. The directory contains

- `config.json` with settings and input and split hashes.
- `eval_metrics.csv` with losses and policy values on 1,000 fixed initial states
  every 100 updates and at the final update.
- `final_metrics.json` with the final estimate and absolute error on 20,000 states.
- PyTorch state dictionaries for the trained networks. The value model is
  `treatment_net.pth` for F²BMLD and `value_func.pth` for DFIV.

The standalone F²BMLD run uses a different Gaussian noise stream from the
batched run. Fresh DFIV runs use seeded minibatches and the same fixed
evaluation states as F²BMLD. Their trajectories can differ from the archived
DFIV logs. The Figure 1 notebook and batched script leave these runs separate.

## Evaluation protocol

The comparison uses 55 archived DFIV checkpoints. Of these, 53 have logs
ending at 30,000 updates, one at 50,000 and one has no usable log.
`matched_30k.csv` compares the 54 available log pairs at 30,000 updates.

The parallel runner uses the local network initialization and training split for each seed. It precomputes the deterministic greedy policy and independent shuffled minibatches per seed, pads short batches with zero weight and fixes the minibatch schedule before training. It batches independent learner updates with CUDA graphs and fused Adam. The verification script supplies identical data and perturbations to the batched and original update formulas and checks every parameter on CPU in double precision.

The batched run keeps the original 14 seeds per noise level to preserve the
random streams. Figure 1 reports seeds 0–10. Seeds 11–13 were used for development.
Both panels use single checkpoints at the selected configuration. The original initial states for DFIV logs are unavailable. The trajectory and common-iteration comparisons use those logs and 1,000 fixed initial states for F2BMLD. At the final checkpoints, the two methods use the same 20,000 states.

The archived Monte Carlo reference stops at termination or the 500-step
CartPole time limit. Both learners bootstrap through time limits because
the offline transitions record only terminations. This difference can
affect absolute errors for policies that often reach the time limit.

## How we chose the setting

We selected the displayed setting after observing its policy-value errors on the reporting data. This is an exploratory comparison. The initial runs used diffusion 0.01, weight penalties 0.00001, lambda 0.3 and learning rates 0.0001, 0.0003 and 0.001. The development criterion was the mean squared conditional Bellman error on 1,024 held-out anchors per environment for seeds 11–13, integrating over both executed actions. Those seeds use different splits of the same datasets. Among the three rates and two prediction rules (last or mean of the last 50 evaluations), this criterion favored 0.001 with averaging. The subsequent run with smaller diffusion used single checkpoints and had lower policy-value errors.
