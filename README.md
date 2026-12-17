# F²BMLD

PyTorch implementation of **Fully First-Order Bilevel Mean-Field Langevin Dynamics**
for the paper *Towards a Unified Analysis of Neural Networks in Nonparametric
Instrumental Variable Regression: Optimization and Generalization*.

**Accepted for publication in the Journal of Machine Learning Research (JMLR) in 2026.**

Figure 1 estimates the discounted return of a fixed DQN policy
from offline CartPole transitions. It compares F²BMLD with Deep Feature Instrumental
Variables (DFIV) across five levels of environment noise.

<p align="center">
  <img src="docs/box_plot.png" width="54%" alt="Absolute policy-value error across environment noise levels">
  <img src="docs/trajectory_plot.png" width="43%" alt="Policy-value estimates over 50,000 updates at noise 0.1 and seed 6">
</p>

The left panel shows 11 seeds per method and noise level. The right panel
shows one run at noise 0.1, seed 6. We chose the displayed F²BMLD setting
after inspecting policy-value errors. The saved DFIV checkpoints have
different training budgets. See the [experiment protocol](utils/cartpole_paper/README.md)
and the [comparison at 30,000 updates](paper_data/matched_30k.csv).

## Reproduce Figure 1

The repository includes the [evaluation tables](paper_data/). Plotting works
on CPU without training data or model weights. Run the following commands
from the repository root with Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-figures.txt
jupyter nbconvert --execute --to notebook --output-dir=figures/executed plotting_notebooks/plotting.ipynb
```

The [Figure 1 notebook](plotting_notebooks/plotting.ipynb) writes
`figures/box_plot.pdf` and `figures/trajectory_plot.pdf`. The executed notebook
goes to `figures/executed/`, leaving the source unchanged.

## Repeat the Figure 1 experiment

Install the training dependencies in the same environment. The CPU check
compares the batched and individual F²BMLD updates on synthetic transitions
with identical minibatches and perturbations.

```bash
python -m pip install -r requirements.txt
python utils/cartpole_paper/verify.py
```

Follow the [CartPole guide](utils/cartpole_paper/README.md) to verify the
separate input archive, train F²BMLD on CUDA and evaluate both methods.
The comparison uses the archived DFIV checkpoints and logs.

## Train one model

After installing the [CartPole inputs](utils/cartpole_paper/README.md#inputs),
run either command from the repository root. Both default to the right panel's
environment noise of 0.1, seed 6 and 50,000 outer updates.

```bash
python main/run_f2bmld.py
python main/run_dfiv.py
```

For a short CPU check, run

```bash
python main/run_dfiv.py --device cpu --max_steps 5 --results_root results/check_dfiv
```

Both scripts accept the same options. Use `--help` for details.
Each writes weights, metrics and the run configuration
under `results/standalone/` by default.

These commands train fresh models. For the published panels, use the
[Figure 1 notebook](plotting_notebooks/plotting.ipynb) with its default tables.
See the [single-run protocol](utils/cartpole_paper/README.md#single-model-training)
for the differences from the archived runs.

## Code guide

- [Preparation](utils/cartpole_paper/prepare.py) builds the data splits and minibatch schedule.
- [Training](utils/cartpole_paper/train.py) runs the batched F²BMLD updates.
- [Verification](utils/cartpole_paper/verify.py) checks those updates against the [individual learner](methods/f2bmld/learner.py).
- [Evaluation](utils/cartpole_paper/evaluate.py) generates the tables for both panels and the comparison at 30,000 updates.
