"""Run independent CartPole learners in parallel, with one Adam state per parameter."""

import argparse
import json
import math
import time
from pathlib import Path

import torch


def predict(w, x):
    # w packs the two linear layers in methods/f2bmld/bsuite_network.py.
    hidden = torch.relu(torch.bmm(x, w[:, :300].view(-1, 6, 50)) + w[:, None, 300:350])
    return (hidden * w[:, None, 350:400]).sum(2) + w[:, 400:401]


class Learners:
    def __init__(self, init, lr, lam=0.3, zeta=1e-5, sigma=0.01):
        self.q = init[:, 0].contiguous().clone().requires_grad_()
        self.inner = init[:, 1:].transpose(0, 1).contiguous().clone().requires_grad_()
        self.lam, self.zeta = lam, zeta
        self.std = math.sqrt(2 * lr * sigma)
        self.scale = init.new_tensor([self.std, self.std * math.sqrt(lam)])[:, None, None]
        self.optim = [
            torch.optim.Adam([w], lr=lr, betas=(0.5, 0.9), fused=w.is_cuda, capturable=w.is_cuda)
            for w in (self.inner, self.q)
        ]

    def step(self, batch, eps=None):
        # The fourth batch is consumed but unused by the zero-epsilon treatment update.
        a, b, c = batch[:, :3].unbind(1)
        x, y, _r, m, mask = a[:, :, :6], a[:, :, 6:12], a[:, :, 12], a[:, :, 13], a[:, :, 14]
        weight = mask / mask.sum(1, keepdim=True)
        v = b[:, :, 14]
        v = v / v.sum(1, keepdim=True)
        with torch.no_grad():
            target = predict(self.q, x) - m * predict(self.q, y)
        # Both inner loops have independent parameters and a frozen treatment target.
        for t in range(10):
            i, j = self.inner.unbind()
            e = (predict(i, x) - target).square()
            f = (predict(j, x) - target).square()
            g = (predict(j, b[:, :, :6]) - b[:, :, 12]).square()
            loss = ((e + self.lam * f) * weight + g * v).sum() + self.zeta * (
                i.square().sum() + self.lam * j.square().sum()
            )
            (self.inner.grad,) = torch.autograd.grad(loss, self.inner)
            self.optim[0].step()
            with torch.no_grad():
                noise = torch.randn_like(self.inner) if eps is None else eps[0][t]
                self.inner.addcmul_(noise, self.scale)
        x, y, m, mask = c[:, :, :6], c[:, :, 6:12], c[:, :, 13], c[:, :, 14]
        target = predict(self.q, x) - m * predict(self.q, y)
        with torch.no_grad():
            p = predict(self.inner[0], x)
            q = predict(self.inner[1], x)
        diff = (target - q).square() - (target - p).square()
        loss = (
            self.lam * (diff * (mask / mask.sum(1, keepdim=True))).sum()
            + self.zeta * self.q.square().sum()
        )
        (self.q.grad,) = torch.autograd.grad(loss, self.q)
        self.optim[1].step()
        with torch.no_grad():
            noise = torch.randn_like(self.q) if eps is None else eps[1]
            self.q.add_(noise, alpha=self.std)


def run(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    parts = []
    indices = []
    init = []
    dev = []
    keys = []
    offset = 0
    meta = []
    for p in (0.0, 0.1, 0.2, 0.3, 0.4):
        data = torch.load(args.data / f"data_{p}.pt", map_location="cpu", weights_only=True)
        sel = [data["seeds"].index(seed) for seed in args.seeds]
        keys.extend((p, s) for s in args.seeds)
        meta.append(data["meta"])
        init.append(data["init"][sel])
        dev.append(data["dev"][sel])
        x = data["samples"]
        parts.append(torch.nn.functional.pad(x, (0, 1), value=1.0))
        ix = data["indices"][: args.steps, sel]
        indices.append(torch.where(ix < 0, -1, ix + offset))
        offset += len(x)
    data = torch.cat(parts + [torch.zeros(1, 15)]).cuda()
    order = torch.cat(indices, 1).cuda()
    init = torch.cat(init).cuda()
    dev = torch.cat(dev)
    assert len(order) == args.steps and args.steps % 100 == 0
    del parts, indices
    print("GPU", torch.cuda.get_device_name(), len(keys), "learners", flush=True)
    for lr in args.lr:
        path = args.out / f"lr_{lr:g}"
        path.mkdir(exist_ok=True, parents=True)
        if (path / "metrics.pt").exists():
            raise FileExistsError(path)
        agent = Learners(init, lr, sigma=args.sigma, lam=args.lagrange, zeta=args.zeta)
        static = torch.empty_like(order[0])
        static.copy_(order[0])

        def update(agent=agent, static=static):
            agent.step(data[static])

        # Initialize optimizer buffers before capture. Restore every tensor in place.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update()
        with torch.no_grad():
            agent.q.copy_(init[:, 0])
            agent.inner.copy_(init[:, 1:].transpose(0, 1))
            for opt in agent.optim:
                for state in opt.state.values():
                    for buf in state.values():
                        buf.zero_()
        torch.cuda.manual_seed(84321)
        samples = torch.empty((args.steps // 100, len(keys), 401), device="cuda")
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for t in range(args.steps):
            static.copy_(order[t])
            graph.replay()
            if (t + 1) % 100 == 0:
                samples[t // 100].copy_(agent.q.detach())
            if (t + 1) % 1000 == 0 or t == 99:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                print(
                    lr,
                    t + 1,
                    round(elapsed, 2),
                    "s",
                    round((t + 1) / elapsed, 1),
                    "steps/s",
                    "norm",
                    float(agent.q.detach().norm()),
                    flush=True,
                )
        assert samples.isfinite().all()
        assert [int(next(iter(o.state.values()))["step"]) for o in agent.optim] == [
            args.steps * 10,
            args.steps,
        ]
        torch.save(
            {"keys": keys, "q": samples.cpu(), "dev": dev, "inner": agent.inner.detach().cpu()},
            path / "metrics.pt",
        )
        (path / "config.json").write_text(
            json.dumps(
                {
                    "keys": keys,
                    "lr": lr,
                    "steps": args.steps,
                    "sigma": args.sigma,
                    "zeta": args.zeta,
                    "lagrange": args.lagrange,
                    "batch_size": 32,
                    "instrument_iter": 10,
                    "instrument_tilde_iter": 10,
                    "width": 50,
                    "discount": 0.99,
                    "policy_noise": 0.0,
                    "noise_seed": 84321,
                    "device": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                    "sources": meta,
                },
                indent=2,
            )
        )
        del graph, agent, samples


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(14)))
    ap.add_argument("--lr", nargs="+", type=float, default=[0.001])
    ap.add_argument("--sigma", type=float, default=1e-5)
    ap.add_argument("--lagrange", type=float, default=0.3)
    ap.add_argument("--zeta", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=50000)
    run(ap.parse_args())
