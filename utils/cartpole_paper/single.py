"""Shared offline inputs, training loop and policy-value evaluation for one seed."""

import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from utils.cartpole_paper.evaluate import sample_initial
from utils.cartpole_paper.prepare import digest, root
from utils.load_pretrained_policy import load_pretrained_dqn


def inputs(noise):
    manifest = (root / "paper_data/inputs.sha256").read_text().splitlines()
    hashes = {name: sha for sha, name in (line.split() for line in manifest)}
    paths = {
        "policy": f"pretrained_dqns/policy_net_{noise}.pth",
        "data": f"datasets/dqn_generated_dataset_env_noise_{noise}.pkl",
        "truth": "results/truth_policy_value_dict.pkl",
    }
    for name in paths.values():
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Extract cartpole-inputs.zip at {root}.")
        if digest(root / name) != hashes[name]:
            raise ValueError(f"Figure 1 input checksum mismatch for {name}")
    return {k: root / v for k, v in paths.items()}, {k: hashes[v] for k, v in paths.items()}


def batches(columns, train, batch_size, shuffle_seed):
    # Isolate permutations from the learner's Gaussian perturbations.
    generator = torch.Generator().manual_seed(shuffle_seed)
    while True:
        order = train[torch.randperm(len(train), generator=generator)].to(columns[0].device)
        for idx in order.split(batch_size):
            yield tuple(column.index_select(0, idx) for column in columns)


def parse_args(method, batch_size):
    parser = argparse.ArgumentParser(
        description=f"Train {method.upper()} on the Figure 1 offline CartPole data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--noise_level",
        type=float,
        choices=[0, 0.1, 0.2, 0.3, 0.4],
        default=0.1,
        help="Environment noise for the offline dataset and greedy DQN",
    )
    parser.add_argument("--seed", type=int, default=6, help="Split and training seed")
    parser.add_argument("--max_steps", type=int, default=50000, help="Outer updates")
    parser.add_argument("--batch_size", type=int, default=batch_size, help="Transitions per batch")
    parser.add_argument(
        "--evaluate_every", type=int, default=100, help="Updates between evaluations"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device",
    )
    parser.add_argument(
        "--results_root", default="results/standalone", help="Parent output directory"
    )
    args = parser.parse_args()
    if min(args.max_steps, args.batch_size, args.evaluate_every) < 1:
        parser.error("Counts must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    out = Path(args.results_root) / f"{method}_noise_{args.noise_level}_seed_{args.seed}"
    if out.exists():
        parser.error(f"{out} already exists. Choose a different --results_root.")
    return args, out


def run(method, build, batch_size, **settings):
    args, out = parse_args(method, batch_size)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    paths, hashes = inputs(args.noise_level)
    with paths["truth"].open("rb") as fp:
        truth, truth_se = pickle.load(fp)[args.noise_level]
    with paths["data"].open("rb") as fp:
        data = pickle.load(fp)
    columns = tuple(
        torch.as_tensor(np.asarray(values), dtype=dtype, device=args.device)
        for values, dtype in zip(
            zip(*data), [torch.float32, torch.long, torch.float32, torch.float32, torch.float32]
        )
    )
    del data

    # Match prepare.py's CPU random stream for the split and F²BMLD initialization.
    torch.manual_seed(args.seed)
    dqn = load_pretrained_dqn(paths["policy"])
    perm = torch.randperm(len(columns[0]))
    train = perm[:-10240]
    shuffle_seed = 177600 + args.seed
    dataset = batches(columns, train, args.batch_size, shuffle_seed)
    obs, spec = sample_initial()
    with torch.no_grad():
        actions = dqn(obs).argmax(1)
    trace_obs = obs[:1000].to(args.device)
    trace_actions = actions[:1000].to(args.device)
    dqn.to(args.device)

    @torch.no_grad()
    def greedy(states):
        return dqn(states).argmax(1)

    if method == "f2bmld":
        torch.manual_seed(args.seed)
    learner, value, models = build(spec, args.device, dataset=dataset, policy=greedy, **settings)
    config = {
        **vars(args),
        **settings,
        "method": method,
        "torch": str(torch.__version__),
        "policy_noise": 0.0,
        "shuffle_seed": shuffle_seed,
        "n_train": len(train),
        "split": hashlib.sha256(perm.numpy().tobytes()).hexdigest(),
        "inputs": hashes,
    }
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Training {method.upper()} on {args.device}. Output directory {out}", flush=True)
    with (out / "eval_metrics.csv").open("w", newline="") as fp:
        writer = None
        for step in range(1, args.max_steps + 1):
            metrics = learner.step()
            if step % args.evaluate_every and step != args.max_steps:
                continue
            with torch.no_grad():
                estimate = value(trace_obs, trace_actions).double().mean().item()
            if not np.isfinite(estimate):
                raise FloatingPointError(f"Nonfinite prediction at update {step}")
            metrics.update(Q0_mean=estimate, Policy_Value_Absolute_Error=abs(estimate - truth))
            if writer is None:
                writer = csv.DictWriter(fp, fieldnames=list(metrics))
                writer.writeheader()
            writer.writerow(metrics)
            fp.flush()
            print(f"Step {step} / {args.max_steps}   Q0 {estimate:.6f}", flush=True)

    # Score the saved model on CPU using all 20,000 initial states, as in evaluate.py.
    with torch.no_grad():
        score = value.cpu()(obs, actions).double().mean().item()
    if not np.isfinite(score):
        raise FloatingPointError("Nonfinite final policy value")
    for name, model in models.items():
        torch.save(model.cpu().state_dict(), out / f"{name}.pth")
    final = {
        "method": method,
        "p": args.noise_level,
        "seed": args.seed,
        "steps": args.max_steps,
        "num_initial_states": len(obs),
        "value": score,
        "truth": float(truth),
        "truth_se": float(truth_se),
        "abs_error": abs(score - float(truth)),
    }
    (out / "final_metrics.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final))
