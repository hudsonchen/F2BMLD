"""Train one F²BMLD learner for the Figure 1 CartPole comparison."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from methods.f2bmld import F2BMLDLearner, make_ope_networks
from utils.cartpole_paper.single import run


def build(spec, device, **kwargs):
    treatment, instrument, tilde = make_ope_networks(spec, "50,1", "50,1", device=device)
    learner = F2BMLDLearner(treatment, instrument, tilde, device=device, **kwargs)
    return (
        learner,
        treatment,
        {
            "treatment_net": treatment,
            "instrument_net": instrument,
            "instrument_tilde_net": tilde,
        },
    )


if __name__ == "__main__":
    run(
        "f2bmld",
        build,
        batch_size=32,
        discount=0.99,
        treatment_learning_rate=0.001,
        instrument_learning_rate=0.001,
        stage1_reg=1e-5,
        stage2_reg=1e-5,
        lagrange_reg=0.3,
        stage1_ent=1e-5,
        stage2_ent=1e-5,
        enable_langevin_noise=True,
        instrument_iter=10,
        instrument_tilde_iter=10,
        treatment_iter=1,
    )
