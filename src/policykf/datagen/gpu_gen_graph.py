"""Isolated CUDA Graph candidate. Frozen policykf.datagen.gpu_gen remains the reference.

No RNG draws are captured/reordered; only deterministic temporal recurrences are
replayed with exactly the reference operations. CPU path executes the same kernels.
"""

from __future__ import annotations

import torch

from policykf.datagen.gpu_gen import DT, device_seed
from policykf.datagen.gpu_gen import DeviceGenerator as ReferenceGenerator
from policykf.datagen.gpu_gen import oracle_full as reference_oracle


class RecurrenceGraphs:
    def __init__(self):
        self.records = {}

    def run(self, key, function, inputs):
        if inputs[0].device.type != "cuda":
            return function(*inputs)
        signature = tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device) for x in inputs)
        record = self.records.get((key, signature))
        if record is None:
            static = tuple(torch.empty_like(x) for x in inputs)
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            stream = torch.cuda.Stream(device=inputs[0].device)
            stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    outputs = function(*static)
            torch.cuda.current_stream(inputs[0].device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = function(*static)
            record = (static, graph, outputs)
            self.records[(key, signature)] = record
        static, graph, outputs = record
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        # Public results must survive subsequent replays or batches.
        if isinstance(outputs, tuple):
            return tuple(x.clone() for x in outputs)
        return outputs.clone()


def markov(up, um, age, a, length, pp, mp):
    if up.device.type == "cuda":
        if __package__:
            from .gpu_gen_kernels import markov_cuda
        else:
            from gpu_gen_kernels import markov_cuda
        return markov_cuda(up, um, age, a, length, pp, mp)
    B, T = up.shape
    pchain, mchain = torch.empty_like(up, dtype=torch.bool), torch.empty_like(um, dtype=torch.bool)
    for t in range(T):
        birth = age[:, t] == 0
        pp = up[:, t] < torch.where(birth, a, torch.where(pp, 1 - 1 / length, a / (1 - a) / length))
        mp = um[:, t] < torch.where(birth, a, torch.where(mp, 1 - 1 / length, a / (1 - a) / length))
        pchain[:, t], mchain[:, t] = pp, mp
    return pchain, mchain, pp, mp


def ar_process(ar, age, e, vk):
    if e.device.type == "cuda":
        if __package__:
            from .gpu_gen_kernels import ar_cuda
        else:
            from gpu_gen_kernels import ar_cuda
        return ar_cuda(ar, age, e, vk)
    v = torch.empty_like(e)
    for t in range(e.shape[1]):
        vk = ar[:, t, None] * torch.where((age[:, t] == 0)[:, None], 0.0, vk) + e[:, t]
        v[:, t] = vk
    return v, vk


class DeviceGenerator(ReferenceGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graphs = RecurrenceGraphs()

    def realize(self, p, age, *, prev_ar=None, prev_pm=None, prev_mm=None, draws=None):
        B, T = age.shape

        def draw(key, generate):
            return generate() if draws is None else draws[key]

        s = self.schedule(p, age)
        fid = p["family_id"]
        pm = draw("uniform_q", lambda: self.u((B, T, 1))) < s["qprob"]
        u = draw("uniform_r", lambda: self.u((B, T, 2)))
        u = torch.where((fid != 3)[:, None, None], u[..., :1], u)
        mm = u < s["rprob"]
        up = draw("uniform_markov_q", lambda: self.u((B, T)))
        um = draw("uniform_markov_r", lambda: self.u((B, T)))
        pp = torch.zeros(B, device=self.device, dtype=torch.bool) if prev_pm is None else prev_pm
        mp = torch.zeros_like(pp) if prev_mm is None else prev_mm
        pchain, mchain, pp, mp = self.graphs.run(
            "markov", markov, (up, um, age, p["persist_p"], p["length"], pp, mp)
        )
        pchain &= (p["persist_side"] != 0)[:, None]
        mchain &= (p["persist_side"] != 1)[:, None]
        # FAMILY_IDS is frozen; use its public identifier, not numerical assumptions.
        from policykf.datagen.noise import FAMILY_IDS

        pers = (fid == FAMILY_IDS["F13"])[:, None, None]
        pm = torch.where(pers, pchain[..., None], pm)
        mm = torch.where(pers, mchain[..., None], mm)
        qk = torch.where(pers, p["persist_k"][:, None, None], s["qk"])
        rk = torch.where(pers, p["persist_k"][:, None, None], s["rk"])
        qs = (s["qc"][..., None] * torch.where(pm, qk, 1.0)).expand(-1, -1, 4)
        rs = (s["rc"][..., None] * torch.where(mm, rk, 1.0)).expand(-1, -1, 2)
        nw = draw("normal_w", lambda: self.n((B, T, 4)))
        drive = torch.stack(
            (
                torch.addcmul(nw[..., 0] * self.Cq[0, 0], nw[..., 2], self.Cq[0, 2]),
                torch.addcmul(nw[..., 1] * self.Cq[1, 1], nw[..., 3], self.Cq[1, 3]),
                nw[..., 2] * self.Cq[2, 2],
                nw[..., 3] * self.Cq[3, 3],
            ),
            -1,
        )
        w = qs.sqrt() * drive
        eps = draw("normal_v", lambda: self.n((B, T, 2))) @ self.Cr.T
        concentration = p["nu"][:, None, None].expand(B, T, 2) / 2
        lam = (
            draw("gamma_unit", lambda: torch._standard_gamma(concentration, generator=self.rng))
            / concentration
        )
        shift = (
            p["delta"][:, None]
            * ((20 / lam).sqrt() * draw("normal_skew", lambda: self.n((B, T, 2)))).abs()
        )
        skew = (fid == 8)[:, None, None] & mm
        shift = torch.where(skew, shift, 0.0)
        rs = torch.where(skew, s["rc"][..., None] / lam, rs)
        e = rs.sqrt() * eps + shift
        vk = torch.zeros((B, 2), device=self.device, dtype=DT) if prev_ar is None else prev_ar
        v, vk = self.graphs.run("ar", ar_process, (s["ar"], age, e, vk))
        n = dict(
            w=w,
            v=v + s["bias_true"],
            meas_contam=mm,
            proc_contam=pm[..., 0],
            q_scale=qs,
            r_scale=rs,
            bias_true=s["bias_true"],
            family_id=fid,
            ar_coef=s["ar"][:, 0],
            r_corr=torch.zeros(B, device=self.device, dtype=DT),
            skew_precision=lam,
            skew_shift=shift,
            rate_true=s["rate_true"],
        )
        return n, dict(ar=vk, pm=pp, mm=mp)

    def batch(self, p, T, *, p0_profile="fixed", with_oracle=False, with_rates=False):
        batch = super().batch(p, T, p0_profile=p0_profile, with_oracle=False, with_rates=with_rates)
        if with_oracle:
            keys = ("q_scale", "r_scale", "bias_true", "ar_coef", "r_corr", "skew_shift")

            def teacher(z, *fields):
                return reference_oracle(self, z, dict(zip(keys, fields)))

            xo = self.graphs.run(
                "oracle", teacher, (batch.arrays["z"], *(batch.latents[k] for k in keys))
            )
            mse = (batch.arrays["x_true"][..., :2] - xo[..., :2]).square().sum(-1)
            batch.arrays.update(
                oracle_x=xo, oracle_mse=mse.mean(1), oracle_tail_mse=mse[:, 19:].mean(1)
            )
        return batch


def sample_batch(
    model,
    B,
    T,
    seed,
    epoch,
    batch_idx,
    mix="v1",
    with_rates=False,
    p0_profile="fixed",
    with_oracle=False,
    *,
    device="cuda",
    generator=None,
):
    gen = generator or DeviceGenerator(model, device, device_seed(seed, epoch, batch_idx))
    gen.rng.manual_seed(device_seed(seed, epoch, batch_idx))
    return gen.batch(
        gen.params(B, T, mix=mix),
        T,
        p0_profile=p0_profile,
        with_oracle=with_oracle,
        with_rates=with_rates,
    )
