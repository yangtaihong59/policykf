"""Time full AdamW updates on a CUDA graph. Never save pilot weights as trained weights."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policykf_bench.l96.lorenz import training
from policykf_bench.l96.model import (
    BATCH,
    CAP,
    GRAD_SCALE,
    SEED,
    WINDOW,
    D,
    T,
    backward_window,
    chunk,
    clip,
    initial,
    model,
    prepare,
)

MICRO = 512
WARM = 3
TIMED = 20


def draw(seed, index):
    t = time.perf_counter()
    family, arrays = training(seed, index, BATCH, dim=D, cap=CAP)
    data = {k: torch.from_numpy(v) for k, v in arrays.items()}
    return (
        data,
        time.perf_counter() - t,
        dict(zip(*[v.tolist() for v in np.unique(family, return_counts=True)])),
    )


class Update:
    def __init__(self, seed, period, *, mode="full", scaled=False, robust=False, leaky_bias=False):
        torch.manual_seed(seed)
        self.mode, self.robust = mode, robust
        self.net = model(scaled=scaled, robust=robust, leaky_bias=leaky_bias).cuda()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0.01)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=period)
        print(
            torch.cuda.get_device_properties(0),
            self.net.config(),
            sum(p.numel() for p in self.net.parameters()),
            flush=True,
        )
        self.graph = None

    def capture(self, d):
        # Allocate stable gradient buffers before capture. All windows add to them.
        self.state = initial(self.net, d)
        self.data = {k: v.contiguous().clone() for k, v in chunk(d, 0).items()}
        args = (self.net, self.state, self.data, MICRO / BATCH, self.mode, self.robust)
        _, loss, stats = backward_window(*args)
        expected = [p.grad.clone() for p in self.net.parameters()]
        self.opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.result = backward_window(*args)
        self.graph.replay()
        torch.testing.assert_close(self.result[1], loss)
        torch.testing.assert_close(self.result[2], stats)
        self.graph.replay()
        for p, g in zip(self.net.parameters(), expected):
            torch.testing.assert_close(p.grad, 2 * g, rtol=2e-4, atol=1.0e-4 * GRAD_SCALE)
        self.opt.zero_grad(set_to_none=False)
        print("verified graph loss, status and gradient accumulation", flush=True)

    def update(self, d):
        tic = time.perf_counter()
        self.opt.zero_grad(set_to_none=False)
        loss = torch.zeros((), device="cuda", dtype=torch.float64)
        stats = torch.zeros(6, device="cuda", dtype=torch.int64)
        for j in range(0, BATCH, MICRO):
            sub = {k: v[j : j + MICRO] for k, v in d.items()}
            state = initial(self.net, sub)
            for t in range(0, T, WINDOW):
                for buf, v in zip(self.state, state):
                    buf.copy_(v)
                for k, v in chunk(sub, t).items():
                    self.data[k].copy_(v)
                self.graph.replay()
                state, term, flags = self.result
                loss.add_(term)
                stats.add_(flags)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        counts = stats.tolist()
        value = loss.item()
        if any(counts[-2:]) or not np.isfinite(value):
            raise FloatingPointError((counts, value))
        norms = clip(self.net, GRAD_SCALE)
        self.opt.step()
        self.sched.step()
        torch.cuda.synchronize()
        end = time.perf_counter()
        return dict(
            loss=value,
            norms=norms,
            counts=counts,
            forward_backward=middle - tic,
            optimizer=end - middle,
            lr=self.sched.get_last_lr()[0],
            peak_GB=torch.cuda.max_memory_allocated() / 1e9,
        )


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    times = []
    with torch.cuda.stream(torch.cuda.Stream()), ThreadPoolExecutor(max_workers=1) as pool:
        runner = Update(SEED, 6400)
        item = pool.submit(draw, SEED, 0)
        for i in range(WARM + TIMED):
            begin = time.perf_counter()
            data, gen, hist = item.result()
            if i + 1 < WARM + TIMED:
                item = pool.submit(draw, SEED, i + 1)
            ready = time.perf_counter()
            d = prepare({k: v.cuda(non_blocking=True) for k, v in data.items()})
            torch.cuda.synchronize()
            loaded = time.perf_counter()
            if i == 0:
                runner.capture({k: v[:MICRO] for k, v in d.items()})
            start = time.perf_counter()
            row = runner.update(d)
            elapsed = time.perf_counter() - start + loaded - begin
            row.update(
                update=i + 1,
                seconds=elapsed,
                generation=gen,
                wait=ready - begin,
                transfer=loaded - ready,
                batch=BATCH,
                micro=MICRO,
                hist=hist,
                truth_frozen=int((~data["valid"][:, -1]).sum()),
                warm=i < WARM,
            )
            print(json.dumps(row), flush=True)
            with (out / "progress.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if i >= WARM:
                times.append(elapsed)
            del d, data
    mean = float(np.mean(times))
    hours = mean * 6400 / 3600
    summary = dict(
        mean=mean,
        hours=hours,
        updates=0 if hours > 24 else min(6400, int(28800 / mean)),
        timed=len(times),
    )
    print(summary, flush=True)
    (out / "budget.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "DONE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
