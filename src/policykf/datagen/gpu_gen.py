"""Device-resident CV data and full-latent oracle teacher in FP64; the default CPU path is kept independent.

Parameters, schedules, noise, and labels are all drawn on the selected Torch device without reading
tensor scalars or copying back to NumPy.
Corresponds to: policykf/noise.py, persistence.py, sim.py, data.py, oracle_full.py.

E10 Stage 3 training events (``sample_batch(push_prob=, bias_step_prob=)``, default 0/off; when off,
no draws are made and batches are bitwise identical to before): matches the distribution of
policykf.datagen.data.with_training_events (push parameters, bias steps), drawn on device with an
independent torch.Generator (event_seed(seed, epoch, batch_idx, substream)) without touching the main
random stream. Because the RNG stream differs from NumPy, the two paths are validated for distributional
equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from policykf.datagen.data import (
    EVENT_T_RANGE,
    PUSH_M_RANGE,
    PUSH_SCALE_PROB,
    PUSH_SCALE_RANGE,
    PUSH_STREAM,
    STEP_M_RANGE,
    STEP_STREAM,
    soft_mix_components,
    train_mix,
)
from policykf.datagen.model import Measurement, TrackModel
from policykf.datagen.noise import FAMILY_IDS

DT = torch.float64


@dataclass
class DeviceBatch:
    arrays: dict[str, torch.Tensor]
    latents: dict[str, torch.Tensor]

    def to_torch(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        device = torch.device(device)
        actual = self.arrays["z"].device
        if device.type != actual.type or (
            device.index is not None and device.index != actual.index
        ):
            raise ValueError("Device-generated batch must be consumed on its original device")
        return self.arrays

    @property
    def size(self) -> int:
        return self.arrays["z"].shape[0]


def device_seed(seed: int, epoch: int = 0, batch_idx: int = 0) -> int:
    """Fixed integer mixing; independent of process hash or CPU random streams."""
    value = seed & ((1 << 64) - 1)
    for n in (epoch, batch_idx):
        value = ((value ^ (n + 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    return value & ((1 << 63) - 1)


def event_seed(seed: int, epoch: int, batch_idx: int, stream: int) -> int:
    """Device substream seed for training events: mixes a substream tag onto the batch seed, independent of the main stream."""
    return device_seed(device_seed(seed, epoch, batch_idx), stream, 0)


class DeviceGenerator:
    """Single-device owner. Model constants are copied only at init; all subsequent sampling stays on device."""

    def __init__(self, model: TrackModel, device: str | torch.device = "cuda", seed: int = 0):
        if model.measurement is not Measurement.LINEAR:
            raise ValueError("device generator requires linear measurements")
        if model.nx != 4 or model.nz != 2:
            raise ValueError("Only 4-state 2D CV models are supported")
        self.device = torch.device(device)
        self.model = model
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        for key in ("F", "H", "Q0", "R0", "P0", "x0"):
            setattr(self, key, torch.as_tensor(getattr(model, key), dtype=DT, device=self.device))
        # Upper-triangular utchol convention; must not be replaced by standard lower-triangular chol.
        self.Cq = torch.linalg.cholesky(self.Q0.flip((-1, -2))).flip((-1, -2))
        self.Cr = torch.linalg.cholesky(self.R0.flip((-1, -2))).flip((-1, -2))
        self.sr = self.R0.diagonal().sqrt()
        self.tables = {}
        for mix in (
            "v1",
            "v2",
            "v3",
            "v4",
            "balanced_persistence",
            "rprior_iid_v1",
            "rprior_iid_soft_v1",
            "balanced_persistence_f10m_v1",
        ):
            if mix == "rprior_iid_soft_v1":
                rows = soft_mix_components()
            else:
                rows = tuple(
                    (f, mix == "rprior_iid_v1" and f == "F10", p) for f, p in train_mix(mix).items()
                )
            self.tables[mix] = (
                torch.tensor([FAMILY_IDS[f] for f, _, _ in rows], device=self.device),
                torch.tensor([iid for _, iid, _ in rows], device=self.device),
                torch.tensor([p for _, _, p in rows], device=self.device, dtype=DT),
            )

    def u(self, shape: tuple[int, ...], lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return torch.rand(shape, generator=self.rng, device=self.device, dtype=DT) * (hi - lo) + lo

    def n(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self.rng, device=self.device, dtype=DT)

    def logu(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return self.u(shape, math.log(lo), math.log(hi)).exp()

    def integer(
        self, shape: tuple[int, ...], lo: int | torch.Tensor, hi: int | torch.Tensor
    ) -> torch.Tensor:
        return (self.u(shape) * (hi - lo) + lo).floor().long()

    def params(
        self,
        B: int,
        horizon: int | torch.Tensor,
        *,
        family: str | None = None,
        mix: str = "balanced_persistence",
        iid_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Fixed-width latent parameters; segment padding does not alter valid segments; horizon may vary per lane."""
        if isinstance(horizon, int) and horizon < 120:
            raise ValueError("Full training mix requires horizon >= 120")
        h = (
            torch.full((B,), horizon, device=self.device, dtype=torch.long)
            if isinstance(horizon, int)
            else horizon
        )
        if family is None:
            ids, iids, prob = self.tables[mix]
            c = torch.multinomial(prob, B, replacement=True, generator=self.rng)
            fid, iid = ids[c], iids[c]
        else:
            fid = torch.full((B,), FAMILY_IDS[family], device=self.device, dtype=torch.long)
            iid = torch.full((B,), iid_only or family == "F10m", device=self.device)
        p = dict(family_id=fid, horizon=h, iid=iid)
        p["p"] = self.u((B, 2), 0.01, 0.2)
        p["kappa"] = self.logu((B, 2), 50, 2000)
        p["p3"] = self.u((B, 2), 0.01, 0.2)
        p["k3"] = self.logu((B, 2), 50, 2000)
        p["ar"] = self.u((B,), 0.2, 0.8)
        p["combo"] = self.integer((B,), 0, 3)  # 0 bias, 1 AR, 2 cosine
        p["cq0"] = self.logu((B,), 0.1, 10)
        p["cr0"] = self.logu((B,), 0.1, 10)
        wide = fid == FAMILY_IDS["F12"]
        p["cq0"] = torch.where(wide, self.logu((B,), 0.05, 100), p["cq0"])
        p["cr0"] = torch.where(wide, self.logu((B,), 0.05, 100), p["cr0"])
        p["cq1"] = p["cq0"] * self.u((B,), 0, 0.5)
        p["cr1"] = p["cr0"] * self.u((B,), 0, 0.5)
        # F4: draw segment counts and boundaries per side; sort fixed-width independent samples and mask padded slots.
        for side in ("proc", "meas"):
            ns = self.integer((B,), 3, 5)
            m = h // 10
            cuts = self.integer((B, 3), 0, (h - ns * m + 1)[:, None])
            valid = torch.arange(3, device=self.device)[None] < (ns - 1)[:, None]
            cuts = torch.where(valid, cuts, h[:, None]).sort(1).values
            starts = torch.cat(
                (
                    torch.zeros((B, 1), device=self.device, dtype=torch.long),
                    cuts + m[:, None] * torch.arange(1, 4, device=self.device),
                ),
                1,
            )
            starts = torch.where(
                torch.arange(4, device=self.device)[None] < ns[:, None], starts, h[:, None]
            )
            p[side + "_starts"], p[side + "_nseg"] = starts, ns
            p[side + "_p"] = self.u((B, 4), 0, 0.3)
            p[side + "_k"] = self.logu((B, 4), 50, 1000)
        # F5: first segment is zero; switch count shrinks for short horizons, matching the original while loop.
        ramp = torch.where(
            self.u((B,)) < 0.5,
            torch.ones(B, device=self.device, dtype=torch.long),
            self.integer((B,), 5, 41),
        )
        ns = self.integer((B,), 1, 4)
        gap = ramp + 10
        ns = torch.minimum(ns, torch.maximum(torch.ones_like(ns), (h * 0.9).long() // gap))
        avail = (h * 0.9).long() - ns * gap
        cuts = self.integer((B, 3), 0, (avail + 1)[:, None])
        cuts = (
            torch.where(torch.arange(3, device=self.device)[None] < ns[:, None], cuts, h[:, None])
            .sort(1)
            .values
        )
        starts = (
            (h * 0.05).long()[:, None]
            + cuts
            + torch.arange(3, device=self.device)[None] * gap[:, None]
        )
        p["bias_starts"] = torch.where(
            torch.arange(3, device=self.device)[None] < ns[:, None], starts, h[:, None]
        )
        p["bias_nsw"], p["ramp_len"] = ns, ramp
        levels = (
            torch.where(self.u((B, 3, 2)) < 0.5, 1.0, -1.0) * self.u((B, 3, 2), 0.5, 5.0) * self.sr
        )
        levels = torch.cat((torch.zeros((B, 1, 2), device=self.device, dtype=DT), levels), 1)
        # Repeat the last valid level for padded slots so finite differences are zero on padding.
        level_idx = torch.minimum(
            torch.arange(4, device=self.device)[None].expand(B, -1), ns[:, None]
        )
        p["bias_levels"] = levels.gather(1, level_idx[..., None].expand(-1, -1, 2))
        p["skew_p"] = self.u((B,), 0.05, 0.2)
        p["delta"] = torch.where(self.u((B, 2)) < 0.5, 1.0, -1.0) * self.u((B, 2), 0, 3) * self.sr
        p["nu"] = self.u((B,), 3, 10)
        # F11: 2..3 segments; cap segment count to feasible values on short horizons.
        ns = self.integer((B,), 2, torch.minimum(h // 60, torch.full_like(h, 3)) + 1)
        cuts = self.integer((B, 2), 0, (h - ns * 60 + 1)[:, None])
        cuts = (
            torch.where(
                torch.arange(2, device=self.device)[None] < (ns - 1)[:, None], cuts, h[:, None]
            )
            .sort(1)
            .values
        )
        starts = torch.cat(
            (
                torch.zeros((B, 1), device=self.device, dtype=torch.long),
                cuts + torch.tensor([60, 120], device=self.device),
            ),
            1,
        )
        p["rate_starts"] = torch.where(
            torch.arange(3, device=self.device)[None] < ns[:, None], starts, h[:, None]
        )
        p["rate_nseg"] = ns
        p["rate_p"] = torch.where(self.u((B, 3)) < 0.4, 0.0, self.logu((B, 3), 0.002, 0.2))
        p["rate_k"] = self.logu((B, 3), 50, 2000)
        p["rate_side"] = self.integer((B, 3), 0, 3)  # meas,proc,both
        p["persist_p"] = self.u((B,), 0.02, 0.2)
        p["length"] = self.logu((B,), 2, 40)
        p["persist_k"] = self.logu((B,), 50, 2000)
        u = self.u((B,))
        p["persist_side"] = (u >= 0.75).long() + (u >= 0.875).long()
        p["step_mode"] = self.integer((B,), 0, 3)  # q,r,async
        a = self.integer((B,), h // 5, 2 * h // 5)
        b = self.integer((B,), 3 * h // 5, 4 * h // 5)
        swap = self.u((B,)) < 0.5
        p["q_cut"], p["r_cut"] = torch.where(swap, a, b), torch.where(swap, b, a)
        for side in ("q", "r"):
            amp = self.logu((B,), 2, 32)
            direction = self.u((B,)) < 0.5
            levels = torch.stack(
                (torch.where(direction, 1.0, amp), torch.where(direction, amp, 1.0)), 1
            )
            off = p["step_mode"] == (1 if side == "q" else 0)
            p[side + "_levels"] = torch.where(off[:, None], 1.0, levels)
        return p

    def schedule(self, p: dict[str, torch.Tensor], age: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map latent parameters to per-step schedules; age[B,T] gives the exact within-trajectory step index."""
        B, T = age.shape
        f = p["family_id"][:, None]
        isf = lambda name: f == FAMILY_IDS[name]
        qprob = torch.zeros((B, T, 1), device=self.device, dtype=DT)
        rprob = torch.zeros((B, T, 2), device=self.device, dtype=DT)
        qk, rk = torch.ones_like(qprob), torch.ones_like(rprob)
        f10 = isf("F10") | isf("F10m")
        qprob = torch.where((isf("F2") | f10)[..., None], p["p"][:, None, :1], qprob)
        qk = torch.where((isf("F2") | f10)[..., None], p["kappa"][:, None, :1], qk)
        rprob = torch.where((isf("F1") | isf("F6") | f10)[..., None], p["p"][:, None, 1:], rprob)
        rk = torch.where((isf("F1") | isf("F6") | f10)[..., None], p["kappa"][:, None, 1:], rk)
        rprob = torch.where(isf("F3")[..., None], p["p3"][:, None], rprob)
        rk = torch.where(isf("F3")[..., None], p["k3"][:, None], rk)
        rprob = torch.where(isf("F8")[..., None], p["skew_p"][:, None, None], rprob)
        for side in ("proc", "meas"):
            seg = (p[side + "_starts"][:, None] <= age[..., None]).sum(-1) - 1
            prob = p[side + "_p"].gather(1, seg)[..., None]
            kap = p[side + "_k"].gather(1, seg)[..., None]
            if side == "proc":
                qprob, qk = (
                    torch.where(isf("F4")[..., None], prob, qprob),
                    torch.where(isf("F4")[..., None], kap, qk),
                )
            else:
                rprob, rk = (
                    torch.where(isf("F4")[..., None], prob, rprob),
                    torch.where(isf("F4")[..., None], kap, rk),
                )
        seg = (p["rate_starts"][:, None] <= age[..., None]).sum(-1) - 1
        prob, kap, side = (p[k].gather(1, seg) for k in ("rate_p", "rate_k", "rate_side"))
        qprob = torch.where(isf("F11")[..., None], (prob * (side != 0))[..., None], qprob)
        rprob = torch.where(isf("F11")[..., None], (prob * (side != 1))[..., None], rprob)
        qk, rk = (
            torch.where(isf("F11")[..., None], kap[..., None], qk),
            torch.where(isf("F11")[..., None], kap[..., None], rk),
        )
        combo = p["combo"][:, None]
        extra = f10 & ~p["iid"][:, None]
        cosmask = isf("F7") | isf("F12") | (extra & (combo == 2))
        angle = torch.cos(math.pi * (age.to(DT) + 1) / p["horizon"][:, None])
        qc = torch.where(cosmask, p["cq0"][:, None] + p["cq1"][:, None] * angle, 1.0)
        rc = torch.where(cosmask, p["cr0"][:, None] + p["cr1"][:, None] * angle, 1.0)
        for side in ("q", "r"):
            scale = torch.where(
                age < p[side + "_cut"][:, None],
                p[side + "_levels"][:, :1],
                p[side + "_levels"][:, 1:],
            )
            if side == "q":
                qc = torch.where(isf("F14"), scale, qc)
            else:
                rc = torch.where(isf("F14"), scale, rc)
        frac = (
            (age.to(DT)[..., None] - p["bias_starts"][:, None] + 1) / p["ramp_len"][:, None, None]
        ).clamp(0, 1)
        bias = torch.einsum("bts,bsn->btn", frac, p["bias_levels"].diff(dim=1))
        bias = torch.where((isf("F5") | (extra & (combo == 0)))[..., None], bias, 0.0)
        ar = torch.where((isf("F6") | (extra & (combo == 1))), p["ar"][:, None], 0.0).expand(-1, T)
        rate = torch.stack((rprob.mean((1, 2)), qprob.mean((1, 2))), 1)
        pers = isf("F13")
        pm = p["persist_p"][:, None] * (p["persist_side"] != 1)[:, None]
        pq = p["persist_p"][:, None] * (p["persist_side"] != 0)[:, None]
        rate = torch.where(pers, torch.cat((pm, pq), 1), rate)
        return dict(
            qprob=qprob,
            rprob=rprob,
            qk=qk,
            rk=rk,
            qc=qc,
            rc=rc,
            bias_true=bias,
            ar=ar,
            rate_true=rate,
        )

    def realize(
        self,
        p: dict[str, torch.Tensor],
        age: torch.Tensor,
        *,
        prev_ar: torch.Tensor | None = None,
        prev_pm: torch.Tensor | None = None,
        prev_mm: torch.Tensor | None = None,
        draws: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        B, T = age.shape

        # Validation can inject shared underlying random draws; production uses the native device stream.
        def draw(key, generate):
            return generate() if draws is None else draws[key]

        s = self.schedule(p, age)
        fid = p["family_id"]
        pm = draw("uniform_q", lambda: self.u((B, T, 1))) < s["qprob"]
        u = draw("uniform_r", lambda: self.u((B, T, 2)))
        u = torch.where((fid != 3)[:, None, None], u[..., :1], u)
        mm = u < s["rprob"]
        # Independent Markov chains per side for persistent contamination; initial step drawn from stationary distribution.
        up = draw("uniform_markov_q", lambda: self.u((B, T)))
        um = draw("uniform_markov_r", lambda: self.u((B, T)))
        pp = torch.zeros(B, device=self.device, dtype=torch.bool) if prev_pm is None else prev_pm
        mp = torch.zeros_like(pp) if prev_mm is None else prev_mm
        pchain, mchain = (
            torch.empty_like(up, dtype=torch.bool),
            torch.empty_like(um, dtype=torch.bool),
        )
        a, length = p["persist_p"], p["length"]
        for t in range(T):
            birth = age[:, t] == 0
            pp = up[:, t] < torch.where(
                birth, a, torch.where(pp, 1 - 1 / length, a / (1 - a) / length)
            )
            mp = um[:, t] < torch.where(
                birth, a, torch.where(mp, 1 - 1 / length, a / (1 - a) / length)
            )
            pchain[:, t], mchain[:, t] = pp, mp
        pchain &= (p["persist_side"] != 0)[:, None]
        mchain &= (p["persist_side"] != 1)[:, None]
        pers = (fid == FAMILY_IDS["F13"])[:, None, None]
        pm = torch.where(pers, pchain[..., None], pm)
        mm = torch.where(pers, mchain[..., None], mm)
        qk = torch.where(pers, p["persist_k"][:, None, None], s["qk"])
        rk = torch.where(pers, p["persist_k"][:, None, None], s["rk"])
        qs = (s["qc"][..., None] * torch.where(pm, qk, 1.0)).expand(-1, -1, 4)
        rs = (s["rc"][..., None] * torch.where(mm, rk, 1.0)).expand(-1, -1, 2)
        nw = draw("normal_w", lambda: self.n((B, T, 4)))
        # Each position row of the CV upper-triangular square root has only two entries; explicit FMA matches NumPy BLAS accumulation order.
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
        v = torch.empty_like(e)
        for t in range(T):
            vk = s["ar"][:, t, None] * torch.where((age[:, t] == 0)[:, None], 0.0, vk) + e[:, t]
            v[:, t] = vk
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

    def initials(
        self, B: int, profile: str, *, independent_anchor: bool = False
    ) -> dict[str, torch.Tensor]:
        if profile == "fixed":
            return dict(x0_hat=self.x0 + self.n((B, 4)) @ torch.linalg.cholesky(self.P0).T)
        if profile != "random_p0_v1":
            raise ValueError(profile)
        sigma = torch.stack((self.logu((B,), 3, 300), self.logu((B,), 1, 30)), 1)
        anchor = (
            self.u((B,)) < 0.25
            if independent_anchor
            else torch.zeros(B, device=self.device, dtype=torch.bool)
        )
        if not independent_anchor:
            anchor[torch.randperm(B, generator=self.rng, device=self.device)[: B // 4]] = True
        sigma = torch.where(anchor[:, None], sigma.new_tensor([100.0, 10.0]), sigma)
        diag = sigma.square().repeat_interleave(2, 1)
        group = 1 + (sigma[:, 0] >= 10).long() + (sigma[:, 0] >= 100).long()
        return dict(
            x0_hat=self.x0 + self.n((B, 4)) * diag.sqrt(),
            P0_filter=torch.diag_embed(diag),
            p0_group=torch.where(anchor, 0, group),
        )

    def family_batch(
        self,
        family: str,
        B: int,
        T: int,
        *,
        p0_profile: str = "fixed",
        with_oracle: bool = False,
        with_rates: bool = False,
        iid_only: bool = False,
    ) -> DeviceBatch:
        p = self.params(B, T, family=family, iid_only=iid_only)
        return self.batch(
            p, T, p0_profile=p0_profile, with_oracle=with_oracle, with_rates=with_rates
        )

    def batch(
        self,
        p: dict[str, torch.Tensor],
        T: int,
        *,
        p0_profile: str = "fixed",
        with_oracle: bool = False,
        with_rates: bool = False,
    ) -> DeviceBatch:
        B = p["family_id"].shape[0]
        age = torch.arange(T, device=self.device)[None].expand(B, -1)
        n, _ = self.realize(p, age)
        # Closed-form CV integration; avoids Python loops over batch or time for state simulation.
        vel = n["w"][..., 2:].cumsum(1)
        pos = n["w"][..., :2].cumsum(1) + self.model.T * (vel.cumsum(1) - vel)
        x = torch.cat(
            (
                self.x0[:2] + self.model.T * (age + 1)[..., None] * self.x0[2:] + pos,
                self.x0[2:] + vel,
            ),
            -1,
        )
        z = x @ self.H.T + n["v"]
        arrays = {
            k: n[k]
            for k in ("meas_contam", "proc_contam", "bias_true", "family_id", "q_scale", "r_scale")
        }
        arrays.update(x_true=x, z=z, **self.initials(B, p0_profile))
        if with_rates:
            arrays["rate_true"] = n["rate_true"]
        if with_oracle:
            xo = oracle_full(self, z, n)
            mse = (x[..., :2] - xo[..., :2]).square().sum(-1)
            arrays.update(oracle_x=xo, oracle_mse=mse.mean(1), oracle_tail_mse=mse[:, 19:].mean(1))
        return DeviceBatch(arrays, dict(**p, **{k: v for k, v in n.items() if k not in p}))


def sample_batch(
    model: TrackModel,
    B: int,
    T: int,
    seed: int,
    epoch: int,
    batch_idx: int,
    mix: str = "v1",
    with_rates: bool = False,
    p0_profile: str = "fixed",
    with_oracle: bool = False,
    *,
    device: str | torch.device = "cuda",
    generator: DeviceGenerator | None = None,
    push_prob: float = 0.0,
    bias_step_prob: float = 0.0,
) -> DeviceBatch:
    gen = generator or DeviceGenerator(model, device, device_seed(seed, epoch, batch_idx))
    gen.rng.manual_seed(device_seed(seed, epoch, batch_idx))
    batch = gen.batch(
        gen.params(B, T, mix=mix),
        T,
        p0_profile=p0_profile,
        with_oracle=with_oracle,
        with_rates=with_rates,
    )
    if push_prob > 0 or bias_step_prob > 0:
        batch = DeviceBatch(
            training_events(gen, batch.arrays, seed, epoch, batch_idx, push_prob, bias_step_prob),
            batch.latents,
        )
    return batch


def training_events(
    gen: DeviceGenerator,
    arrays: dict[str, torch.Tensor],
    seed: int,
    epoch: int,
    batch_idx: int,
    push_prob: float,
    bias_step_prob: float,
) -> dict[str, torch.Tensor]:
    """Device implementation of E10 Stage 3 training events, matching policykf.datagen.data.with_training_events in distribution.

    Each enabled event type resets a dedicated generator to event_seed(..., substream) and draws candidate
    parameters for all B trajectories in fixed order; returns a new arrays dict (push only appends parameter
    fields; bias step updates z and bias_true and appends parameter fields).
    """
    z = arrays["z"]
    B, T = z.shape[:2]
    lo, hi = EVENT_T_RANGE
    if T <= hi:
        raise ValueError(f"Training event step range [{lo}, {hi}] requires T > {hi}, got T={T}")
    if not (0.0 <= push_prob <= 1.0 and 0.0 <= bias_step_prob <= 1.0):
        raise ValueError("Event probabilities must lie in [0, 1]")
    rng = gen.__dict__.get("_event_rng")
    if rng is None:
        rng = gen.__dict__["_event_rng"] = torch.Generator(device=gen.device)

    def u(shape: tuple[int, ...], a: float = 0.0, b: float = 1.0) -> torch.Tensor:
        return torch.rand(shape, generator=rng, device=gen.device, dtype=DT) * (b - a) + a

    def direction() -> torch.Tensor:
        phi = u((B,), 0.0, 2 * math.pi)
        return torch.stack((phi.cos(), phi.sin()), 1)

    out = dict(arrays)
    if push_prob > 0:
        rng.manual_seed(event_seed(seed, epoch, batch_idx, PUSH_STREAM))
        on = u((B,)) < push_prob
        t = (u((B,)) * (hi + 1 - lo) + lo).floor().long()
        m = u((B,), math.log(PUSH_M_RANGE[0]), math.log(PUSH_M_RANGE[1])).exp()
        d = direction()
        scaled = u((B,)) < PUSH_SCALE_PROB
        c = u((B,), math.log(PUSH_SCALE_RANGE[0]), math.log(PUSH_SCALE_RANGE[1])).exp()
        out["push_t"] = torch.where(on, t, -1)
        out["push_offset"] = torch.where(on[:, None], m[:, None] * gen.sr * d, 0.0)
        out["push_scale"] = torch.where(on & scaled, c, 1.0)
    if bias_step_prob > 0:
        rng.manual_seed(event_seed(seed, epoch, batch_idx, STEP_STREAM))
        on = u((B,)) < bias_step_prob
        t = (u((B,)) * (hi + 1 - lo) + lo).floor().long()
        m = u((B,), math.log(STEP_M_RANGE[0]), math.log(STEP_M_RANGE[1])).exp()
        level = torch.where(on[:, None], m[:, None] * gen.sr * direction(), 0.0)
        step = ((torch.arange(T, device=gen.device)[None] >= t[:, None]) & on[:, None])[..., None]
        out["z"] = torch.where(step, z + level[:, None], z)
        out["bias_true"] = torch.where(
            step, arrays["bias_true"] + level[:, None], arrays["bias_true"]
        )
        out["bias_step_t"] = torch.where(on, t, -1)
        out["bias_step_level"] = level
    return out


def oracle_full(
    gen: DeviceGenerator,
    z: torch.Tensor,
    noise: dict[str, torch.Tensor],
    *,
    initial_mean: torch.Tensor | None = None,
    initial_P: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP64 full-latent conditional mean using unified 6-state augmentation (zero AR coefficient for non-AR rows).

    Depends only on z, Q/R scales, AR, bias, and skew latents; never reads realized w/v or x_true.
    """
    if z.dtype != DT:
        raise ValueError("oracle_full requires FP64")
    B, T, _ = z.shape
    if (initial_mean is None) != (initial_P is None):
        raise ValueError("initial_mean and initial_P must be provided together")
    a = noise.get("ar_coef", torch.zeros(B, device=z.device, dtype=DT))
    rho = noise.get("r_corr", torch.zeros_like(a))
    F = torch.zeros((B, 6, 6), device=z.device, dtype=DT)
    F[:, :4, :4] = gen.F
    F[:, 4:, 4:] = a[:, None, None] * torch.eye(2, device=z.device, dtype=DT)
    H = torch.cat((gen.H, torch.eye(2, device=z.device, dtype=DT)), 1)
    x = torch.zeros((B, 6), device=z.device, dtype=DT)
    x[:, :4] = gen.x0 if initial_mean is None else initial_mean
    P = torch.zeros((B, 6, 6), device=z.device, dtype=DT)
    if initial_P is not None:
        P[:, :4, :4] = initial_P
    C = (1 - rho)[:, None, None] * torch.eye(2, device=z.device, dtype=DT) + rho[:, None, None]
    Rb = gen.sr[:, None] * C * gen.sr[None]
    zeff = z - noise["bias_true"] - noise.get("skew_shift", torch.zeros_like(z))
    sq, sr = noise["q_scale"].sqrt(), noise["r_scale"].sqrt()
    xs = torch.empty((B, T, 4), device=z.device, dtype=DT)
    for k in range(T):
        W = torch.zeros_like(P)
        W[:, :4, :4] = sq[:, k, :, None] * gen.Q0 * sq[:, k, None, :]
        W[:, 4:, 4:] = sr[:, k, :, None] * Rb * sr[:, k, None, :]
        x = (F @ x[..., None])[..., 0]
        P = F @ P @ F.transpose(-1, -2) + W
        HP = H @ P
        S = HP @ H.T
        K = torch.linalg.solve_ex(S, HP, check_errors=False).result.transpose(-1, -2)
        x = x + (K @ (zeff[:, k] - x @ H.T)[..., None])[..., 0]
        P = P - K @ HP
        P = 0.5 * (P + P.transpose(-1, -2))
        xs[:, k] = x[:, :4]
    return xs


class PersistentPool:
    """Persistent trajectory pool: integer lifetimes in [4000, 20000], exact-step resets, O(B * width) memory.

    next_batch outputs are compatible with E6 e6_reset/reset_at/x0/P0 fields. Each width does not exceed
    the minimum lifetime, so each lane resets at most once per chunk. State, next-generation parameters,
    and RNG remain on device. Chunk boundaries are part of this generator's stream identity; bitwise
    parity with NumPy or different chunkings is not claimed.
    """

    def __init__(
        self,
        model: TrackModel,
        batch: int,
        seed: int,
        *,
        device: str = "cuda",
        mix: str = "balanced_persistence",
        limits: tuple[int, int] = (4000, 20000),
        with_oracle: bool = False,
    ):
        if not 120 <= limits[0] <= limits[1]:
            raise ValueError("Invalid lifetime range")
        self.gen = DeviceGenerator(model, device, seed)
        self.B, self.mix, self.limits = batch, mix, limits
        self.with_oracle = with_oracle
        self.params, self.initial = self._new()
        self.next_params, self.next_initial = self._new()
        g = self.gen
        self.age = torch.zeros(batch, device=g.device, dtype=torch.long)
        self.generation = torch.zeros_like(self.age)
        self.x = g.x0.expand(batch, -1).clone()
        self.ar = torch.zeros((batch, 2), device=g.device, dtype=DT)
        self.pm = torch.zeros(batch, device=g.device, dtype=torch.bool)
        self.mm = torch.zeros_like(self.pm)
        self.ox = torch.zeros((batch, 6), device=g.device, dtype=DT)
        self.ox[:, :4] = g.x0
        self.oP = torch.zeros((batch, 6, 6), device=g.device, dtype=DT)
        self.first = True
        self.steps = 0

    def _new(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        g = self.gen
        life = g.integer((self.B,), self.limits[0], self.limits[1] + 1)
        return g.params(self.B, life, mix=self.mix), g.initials(
            self.B, "random_p0_v1", independent_anchor=True
        )

    @staticmethod
    def _choose(mask: torch.Tensor, yes: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        return torch.where(mask.reshape(mask.shape + ((1,) * (yes.ndim - mask.ndim))), yes, no)

    def next_batch(self, width: int) -> DeviceBatch:
        if not 1 <= width <= self.limits[0]:
            raise ValueError("Chunk width must be positive and at most the minimum lifetime")
        g, B = self.gen, self.B
        t = torch.arange(width, device=g.device)
        remain = self.params["horizon"] - self.age
        crossed = t[None] >= remain[:, None]
        oldage = torch.minimum(self.age[:, None] + t, self.params["horizon"][:, None] - 1)
        newage = (t[None] - remain[:, None]).clamp_min(0)
        old, oldcarry = g.realize(
            self.params, oldage, prev_ar=self.ar, prev_pm=self.pm, prev_mm=self.mm
        )
        new, newcarry = g.realize(self.next_params, newage)
        stepfields = (
            "w",
            "v",
            "meas_contam",
            "proc_contam",
            "q_scale",
            "r_scale",
            "bias_true",
            "skew_shift",
        )
        n = {k: self._choose(crossed, new[k], old[k]) for k in stepfields}
        n["ar_steps"] = torch.where(crossed, new["ar_coef"][:, None], old["ar_coef"][:, None])
        reset = t[None] == remain[:, None]
        if self.first:
            reset[:, 0] = True
        reset_at = torch.where(remain < width, remain, -1)
        if self.first:
            reset_at = torch.zeros_like(reset_at)
        # First call never expires mid-chunk; subsequent calls reset at most once per lane.
        ini = self.initial if self.first else self.next_initial
        xs = torch.empty((B, width, 4), device=g.device, dtype=DT)
        x = self.x
        oxs = torch.empty_like(xs) if self.with_oracle else None
        H = torch.cat((g.H, torch.eye(2, device=g.device, dtype=DT)), 1)
        for k in range(width):
            x = self._choose(reset[:, k], g.x0.expand(B, -1), x)
            x = x @ g.F.T + n["w"][:, k]
            xs[:, k] = x
            if self.with_oracle:
                # Full-latent oracle teacher also carries across windows, resetting only on exact birth steps.
                a = torch.where(crossed[:, k], new["ar_coef"], old["ar_coef"])
                F = torch.zeros((B, 6, 6), device=g.device, dtype=DT)
                F[:, :4, :4] = g.F
                F[:, 4:, 4:] = a[:, None, None] * torch.eye(2, device=g.device, dtype=DT)
                xbirth = torch.zeros_like(self.ox)
                xbirth[:, :4] = g.x0
                self.ox = self._choose(reset[:, k], xbirth, self.ox)
                self.oP = self._choose(reset[:, k], torch.zeros_like(self.oP), self.oP)
                sq, sr = n["q_scale"][:, k].sqrt(), n["r_scale"][:, k].sqrt()
                W = torch.zeros_like(self.oP)
                W[:, :4, :4] = sq[:, :, None] * g.Q0 * sq[:, None, :]
                W[:, 4:, 4:] = sr[:, :, None] * g.R0 * sr[:, None, :]
                self.ox = (F @ self.ox[..., None])[..., 0]
                self.oP = F @ self.oP @ F.transpose(-1, -2) + W
                HP = H @ self.oP
                K = torch.linalg.solve_ex(HP @ H.T, HP, check_errors=False).result.transpose(-1, -2)
                zeff = x @ g.H.T + n["v"][:, k] - n["bias_true"][:, k] - n["skew_shift"][:, k]
                self.ox = self.ox + (K @ (zeff - self.ox @ H.T)[..., None])[..., 0]
                self.oP = self.oP - K @ HP
                self.oP = 0.5 * (self.oP + self.oP.transpose(-1, -2))
                oxs[:, k] = self.ox[:, :4]
        self.x = x
        done = crossed[:, -1]
        self.age = torch.where(done, width - remain, self.age + width)
        self.generation += done.long()
        for name, attr in (("ar", "ar"), ("pm", "pm"), ("mm", "mm")):
            setattr(self, attr, self._choose(done, newcarry[name], oldcarry[name]))
        fid = self._choose(
            crossed,
            new["family_id"][:, None].expand(-1, width),
            old["family_id"][:, None].expand(-1, width),
        )
        arrays = {
            k: n[k] for k in ("meas_contam", "proc_contam", "q_scale", "r_scale", "bias_true")
        }
        arrays.update(
            x_true=xs,
            z=xs @ g.H.T + n["v"],
            family_id=fid,
            e6_reset=reset,
            e6_reset_at=reset_at,
            e6_x0=ini["x0_hat"],
            e6_P0=ini["P0_filter"],
            x0_hat=ini["x0_hat"],
            P0_filter=ini["P0_filter"],
        )
        if self.with_oracle:
            mse = (xs[..., :2] - oxs[..., :2]).square().sum(-1)
            arrays.update(
                oracle_x=oxs,
                oracle_mse=mse.mean(1),
                oracle_tail_mse=mse[:, 19:].mean(1) if width >= 20 else torch.zeros_like(mse[:, 0]),
            )
        fresh, freshini = self._new()
        self.params = {
            k: self._choose(done, self.next_params[k], v) for k, v in self.params.items()
        }
        self.initial = {
            k: self._choose(done, self.next_initial[k], v) for k, v in self.initial.items()
        }
        self.next_params = {k: self._choose(done, fresh[k], v) for k, v in self.next_params.items()}
        self.next_initial = {
            k: self._choose(done, freshini[k], v) for k, v in self.next_initial.items()
        }
        self.first = False
        self.steps += width
        return DeviceBatch(
            arrays,
            dict(
                **n,
                age=self.age.clone(),
                generation=self.generation.clone(),
                life=self.params["horizon"].clone(),
            ),
        )

    def state_dict(self) -> dict:
        """Device tensor snapshot; caller decides whether to persist to disk, with no CPU copy on the hot path."""
        names = (
            "params",
            "initial",
            "next_params",
            "next_initial",
            "age",
            "generation",
            "x",
            "ar",
            "pm",
            "mm",
            "ox",
            "oP",
            "first",
            "steps",
        )
        import copy

        return dict(
            schema="policykf.device_stream.v1",
            batch=self.B,
            mix=self.mix,
            limits=self.limits,
            with_oracle=self.with_oracle,
            rng=self.gen.rng.get_state().clone(),
            state=copy.deepcopy({k: getattr(self, k) for k in names}),
        )

    def load_state_dict(self, payload: dict) -> None:
        expected = (self.B, self.mix, self.limits, self.with_oracle)
        if (
            payload["schema"] != "policykf.device_stream.v1"
            or (payload["batch"], payload["mix"], payload["limits"], payload["with_oracle"])
            != expected
        ):
            raise ValueError("Persistent pool restore contract mismatch")
        import copy

        for k, v in copy.deepcopy(payload["state"]).items():
            setattr(self, k, v)
        self.gen.rng.set_state(payload["rng"])
