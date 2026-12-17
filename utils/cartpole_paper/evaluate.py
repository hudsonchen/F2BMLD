"""Evaluate the Figure 1 checkpoints and compare the available pairs at 30,000 updates."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from methods.dfiv.bsuite_network import ValueFunction
from utils.cartpole_paper.prepare import encode, load_pretrained_dqn, make_environment, root
from utils.cartpole_paper.train import predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rollout_key(repo, p, s):
    return repo / f"results/dfiv_env_noise_{p}__policy_noise_0.0_seed_{s}"


def dfiv_logs(folder):
    train = [int(v) for v in re.findall(r"num_steps: (\d+)", (folder / "train.log").read_text())]
    assert train[::2] == train[1::2]
    q = [float(v) for v in re.findall(r"Q0_mean: ([-0-9.e+]+)", (folder / "val.log").read_text())]
    assert len(q) == len(train[::2]) and train[::2] == list(range(100, 100 * len(q) + 1, 100))
    return np.array(q)


def sample_initial():
    env, spec = make_environment("CartPole-v1", 0.0)
    env.reset(seed=20261217)
    return torch.tensor(np.stack([env.reset()[0] for _ in range(20000)])), spec


@torch.no_grad()
def evaluate(results):
    obs, spec = sample_initial()
    truth_file = root / "results/truth_policy_value_dict.pkl"
    truth = pd.read_pickle(truth_file)
    lr, sigma, zeta, lagrange = 0.001, 1e-5, 1e-5, 0.3
    folder = results / "primary" / f"lr_{lr:g}"
    info = json.loads((folder / "config.json").read_text())
    state = torch.load(folder / "metrics.pt", map_location="cpu", weights_only=True)
    assert state["keys"] == [(p / 10, s) for p in range(5) for s in range(14)]
    assert state["q"].shape == (500, 70, 401)
    assert (
        info["steps"] == 50000
        and info["lr"] == lr
        and info["sigma"] == sigma
        and info["zeta"] == zeta
        and info["lagrange"] == lagrange
    )
    box = []
    series = []
    matched = []
    ckhash = digest(folder / "metrics.pt")
    for k in range(5):
        p = k / 10
        target, se = truth[p]
        policy_file = root / f"pretrained_dqns/policy_net_{p}.pth"
        assert digest(policy_file) == info["sources"][k]["policy"]
        policy = load_pretrained_dqn(policy_file)
        actions = policy(obs).argmax(1)
        x = encode(obs, actions)
        for s in range(11):
            f = rollout_key(root, p, s)
            dfiv = ValueFunction(spec, [50, 50])
            dfiv.load_state_dict(
                torch.load(f / "value_func.pth", weights_only=True, map_location="cpu")
            )
            dfiv_value = dfiv(obs, actions).double().mean().item()
            logs = dfiv_logs(f)
            q = state["q"][:, state["keys"].index((p, s))]

            def estimate(weights, inputs):
                return torch.cat(
                    [
                        predict(part, inputs.expand(len(part), -1, -1)).double().mean(1)
                        for part in weights.split(4)
                    ]
                )

            value = estimate(q[-1:], x).item()
            for method, score, step, sha in [
                (
                    "DFIV",
                    dfiv_value,
                    len(logs) * 100 if len(logs) else None,
                    digest(f / "value_func.pth"),
                ),
                ("F2BMLD", value, 50000, ckhash),
            ]:
                box.append(
                    {
                        "method": method,
                        "p": p,
                        "seed": s,
                        "steps": step,
                        "value": score,
                        "truth": target,
                        "truth_se": se,
                        "abs_error": abs(score - target),
                        "sha256": sha,
                    }
                )
            trace = estimate(q, x[:1000]).numpy()
            if len(logs):
                matched.append(
                    {
                        "p": p,
                        "seed": s,
                        "step": 30000,
                        "dfiv_error": abs(logs[299] - target),
                        "f2bmld_error": abs(trace[299] - target),
                        "dfiv_sd": logs[200:300].std(ddof=1),
                        "f2bmld_sd": trace[200:300].std(ddof=1),
                    }
                )
            if (p, s) == (0.1, 6):
                df = pd.read_pickle(f / "eval_df.pkl")
                np.testing.assert_array_equal(df.num_steps, np.arange(100, 50001, 100))
                np.testing.assert_allclose(logs, df.Q0_mean, atol=5.1e-5, rtol=0)
                for t, v, u in zip(df.num_steps, trace, df.Q0_mean):
                    series.append({"step": t, "F2BMLD": v, "DFIV": u})
    tab = pd.DataFrame(box)
    tab.steps = tab.steps.astype("Int64")
    assert len(tab) == 110 and np.isfinite(tab.abs_error).all()
    tab.to_csv(results / "primary.csv", index=False)
    print("lr", lr, "truth sha", digest(truth_file))
    print(tab.pivot_table(index="p", columns="method", values="abs_error", aggfunc="median"))
    paired = tab.pivot(index=["p", "seed"], columns="method", values="abs_error")
    print("lower error", int((paired.F2BMLD < paired.DFIV).sum()), len(paired))
    pair = pd.DataFrame(matched)
    assert len(pair) == 54
    pd.DataFrame(series).to_csv(results / "trajectory.csv", index=False)
    pair.to_csv(results / "matched_30k.csv", index=False)
    print(
        "matched",
        len(pair),
        int((pair.f2bmld_error < pair.dfiv_error).sum()),
        int((pair.f2bmld_sd < pair.dfiv_sd).sum()),
    )
    print(pair.groupby("p").median())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    evaluate(args.results)
