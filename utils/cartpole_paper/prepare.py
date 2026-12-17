"""Prepare the paper CartPole split and minibatch order, independently of device."""

import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from methods.f2bmld import make_ope_networks
from utils.load_data import make_environment
from utils.load_pretrained_policy import DQN, load_pretrained_dqn

root = Path(__file__).resolve().parents[2]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encode(x, a):
    return torch.cat([x, F.one_hot(a.long(), 2).float()], dim=-1)


def pack(model):
    w, b, v, h = list(model.parameters())
    return torch.cat((w.T.flatten(), b, v.flatten(), h)).detach()


@torch.no_grad()
def prepare(out, p, seeds, steps):
    policy_file = root / f"pretrained_dqns/policy_net_{p}.pth"
    data_file = root / f"datasets/dqn_generated_dataset_env_noise_{p}.pkl"
    net = load_pretrained_dqn(policy_file)
    with data_file.open("rb") as fp:
        data = pickle.load(fp)
    x, u, r, done, y = [torch.tensor(np.asarray(s)) for s in zip(*data)]
    del data
    x, y = x.float(), y.float()
    u = u.long()
    actions = torch.cat([net(chunk).argmax(1) for chunk in y.split(4096)])
    inputs = torch.cat(
        [
            encode(x, u),
            encode(y, actions),
            r.float()[:, None],
            0.99 * (1.0 - done.float()[:, None]),
        ],
        1,
    )
    n = len(x) - 10240
    env, spec = make_environment("CartPole-v1", 0.0)
    idx = []
    init = []
    held = []
    split_hashes = []
    for seed in seeds:
        torch.manual_seed(seed)
        DQN(4, 2)
        perm = torch.randperm(len(x))
        train, dev = perm[:n], perm[n:]
        split_hashes.append(hashlib.sha256(perm.numpy().tobytes()).hexdigest())
        torch.manual_seed(seed)
        init.append(torch.stack([pack(m) for m in make_ope_networks(spec, "50,1", "50,1")]))
        # Four successive minibatches per outer iteration, as in F2BMLDLearner.step.
        g = torch.Generator().manual_seed(177600 + seed)
        n_batches = (n + 31) // 32
        parts = []
        for _ in range((steps * 4 + n_batches - 1) // n_batches):
            order = train[torch.randperm(n, generator=g)].to(torch.int32)
            parts.append(F.pad(order, (0, (-n) % 32), value=-1).view(-1, 32))
        idx.append(torch.cat(parts, 0)[: steps * 4].view(steps, 4, 32).clone())
        # Exact conditional expectation over the two possible executed actions.
        anchors = dev[:1024]
        env.reset(seed=2026)
        outcomes = []
        for action in [0, 1]:
            obs = []
            rewards = []
            masks = []
            for state in x[anchors].numpy():
                env.reset()
                env.unwrapped.state = state.astype(np.float64)
                nxt, rew, term, _, _ = env.step(action)
                obs.append(nxt)
                rewards.append(rew)
                masks.append(float(not term))
            z = torch.tensor(np.stack(obs))
            prob = p / 2 + (1 - p) * (u[anchors] == action).float()
            outcomes.append(
                torch.cat(
                    [
                        encode(z, net(z).argmax(1)),
                        torch.tensor(rewards)[:, None],
                        torch.tensor(masks)[:, None],
                        prob[:, None],
                    ],
                    1,
                )
            )
        held.append(torch.cat([inputs[anchors, :6], *outcomes], 1))
    result = {
        "p": p,
        "seeds": seeds,
        "init": torch.stack(init),
        "samples": inputs,
        "indices": torch.stack(idx, 1),
        "dev": torch.stack(held),
        "meta": {
            "policy": digest(policy_file),
            "data": digest(data_file),
            "split": split_hashes,
            "n_train": n,
            "steps": steps,
            "shuffle_seed_offset": 177600,
        },
    }
    torch.save(result, out / f"data_{p}.pt")
    print(p, n, "seeds", seeds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(14)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.noise, args.seeds, args.steps)
