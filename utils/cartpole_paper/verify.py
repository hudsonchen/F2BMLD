"""Validate the parallel update against the original learner on the same batches and noise."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from methods.f2bmld import F2BMLDLearner, make_ope_networks
from utils.cartpole_paper.prepare import encode, pack, root
from utils.cartpole_paper.train import Learners
from utils.load_pretrained_policy import DQN, load_pretrained_dqn


def test_batches(policy, spec):
    """Small deterministic inputs for exercising the update without the paper archive."""
    x, y = torch.randn(2, 1024, 4)
    actions = torch.randint(2, (len(x),))
    with torch.no_grad():
        next_actions = policy(y.double()).argmax(1)
    reward = torch.ones(len(x), 1)
    discount = 0.99 * (torch.rand(len(x), 1) > 0.1)
    initial = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        nets = make_ope_networks(spec, "50,1", "50,1")
        initial.append(torch.stack([pack(m) for m in nets]))
    return {
        "init": torch.stack(initial),
        "samples": torch.cat([encode(x, actions), encode(y, next_actions), reward, discount], 1),
        "indices": torch.arange(len(x)).view(4, 2, 4, 32),
    }


def verify(data_dir):
    torch.manual_seed(117)
    models = []
    spec = {"obs_dim": 4, "act_dim": 2}
    if data_dir is None:
        policy = DQN(4, 2).double().eval()
        data = test_batches(policy, spec)
        print("Checking updates on synthetic transitions.")
    else:
        policy = load_pretrained_dqn(root / "pretrained_dqns/policy_net_0.2.pth").double()
        data = torch.load(data_dir / "data_0.2.pt", weights_only=True)
        if data["seeds"][:2] != [0, 1] or len(data["indices"]) < 4:
            raise ValueError("Prepare at least four steps with seeds 0 and 1 first.")

    def greedy(y):
        return policy(y).argmax(1)

    for seed in range(2):
        torch.manual_seed(seed)
        nets = make_ope_networks(spec, "50,1", "50,1")
        assert torch.equal(torch.stack([pack(m) for m in nets]), data["init"][seed])
        models.append(
            F2BMLDLearner(
                *(m.double() for m in nets),
                greedy,
                0.99,
                0.001,
                0.001,
                1e-5,
                1e-5,
                0.3,
                1e-5,
                1e-5,
                True,
                10,
                10,
                1,
                [],
            )
        )
    a = Learners(data["init"][:2].double(), 0.001, sigma=1e-5)
    raw = data["samples"]
    samples = torch.nn.functional.pad(raw.double(), (0, 1), value=1.0)
    samples[:, 13] = 0.99 * (samples[:, 13] != 0).double()
    for t in range(4):
        batch = samples[data["indices"][t, :2].long()].clone()
        if t == 2:
            batch[1, 1, 12:, 14] = 0
        eps = [
            torch.randn((10, 2, 2, 401), dtype=torch.double),
            torch.randn((2, 401), dtype=torch.double),
        ]
        a.step(batch, eps)
        for i, m in enumerate(models):

            def unpack(b):
                b = b[b[:, 14] > 0]
                assert torch.equal(greedy(b[:, 6:10]), b[:, 10:12].argmax(1))
                return b[:, :4], b[:, 4:6].argmax(1), b[:, 12], (b[:, 13] == 0).double(), b[:, 6:10]

            data_iter = iter([unpack(b) for b in batch[i]])
            m.update_batch = lambda data_iter=data_iter: (next(data_iter), next(data_iter))
            noises = iter([*eps[0][:, 0, i], *eps[0][:, 1, i], eps[1][i]])

            def inject(params, step_size, diffusion, noises=noises):
                z = next(noises)
                for p, e in zip(
                    params,
                    [z[:300].reshape(6, 50).T, z[300:350], z[350:400].reshape(1, 50), z[400:]],
                ):
                    p.data.add_(e, alpha=(2 * step_size * diffusion) ** 0.5)

            with patch("methods.f2bmld.learner.add_langevin_noise", inject):
                m.step()
            w = torch.stack(
                [pack(net) for net in (m.treatment_net, m.instrument_net, m.instrument_tilde_net)]
            )
            got = torch.stack([a.q[i], a.inner[0, i], a.inner[1, i]]).detach()
            print(
                "step",
                t + 1,
                "seed",
                i,
                "maximum absolute difference",
                float((got - w).abs().max()),
            )
            torch.testing.assert_close(got, w, atol=1e-10, rtol=0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data", type=Path, help="Prepared paper inputs. Omit to use synthetic transitions."
    )
    torch.set_num_threads(1)
    verify(ap.parse_args().data)
