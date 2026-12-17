"""Train one DFIV learner for the Figure 1 CartPole comparison."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from methods.dfiv import DFIVLearner, make_ope_networks
from utils.cartpole_paper.single import run


def build(spec, device, **kwargs):
    value, instrument = make_ope_networks("bsuite_cartpole", spec, "50,50", "50,50", device=device)
    learner = DFIVLearner(value, instrument, device=device, **kwargs)
    return learner, value, {"value_func": value, "instrumental_feature": instrument}


if __name__ == "__main__":
    run(
        "dfiv",
        build,
        batch_size=1024,
        discount=0.99,
        value_learning_rate=1e-4,
        instrumental_learning_rate=0.001,
        stage1_reg=1e-5,
        stage2_reg=1e-5,
        value_reg=1e-5,
        instrumental_reg=1e-5,
        instrumental_iter=10,
        value_iter=1,
    )
