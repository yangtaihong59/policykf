"""Online training data sampling.

Each batch draws B trajectories: families are drawn independently with F9 at 20% and F1-F8 plus F10
splitting the remaining 80% equally; each trajectory independently calls ``noiseset`` for within-family
parameters, and same-family trajectories are grouped into a spec sequence passed to ``trajsim`` for a
single vectorized generation (A0's noisegen requires a single family per call). The random stream is
``np.random.default_rng(SeedSequence([seed, epoch, batch_idx]))``, bitwise reproducible for the same triple.

Mixture versions:
    v1 (default, unchanged): F9 20%, F1-F8 and F10 split 80% equally.
    v2 (``mix="v2"``): F9 20%, F11 (rate-switching) 20%, F1-F8 and F10 split 60% equally.
    v3 (``mix="v3"``): based on v2, splits F7's share
    (0.6/9) equally between F7 and F12 (wide-range slow drift, c0 in [0.05, 100]), leaving the rest unchanged;
    key order F1..F10, F11, F12.
    v4: F9 stays 20%, other v3 families halved to 40% total,
    F13 persistent contamination 20%, F14 scale step 20%; v1/v2/v3 paths unchanged.
    balanced_persistence: clean 20%, non-clean families 60%,
    persistent contamination 15%, scale step 5%.
Family counts are drawn via a single multinomial in train_mix(mix) key order; the v1 path is bitwise
identical to before (guarded by tests/fixtures/reference_v1.npz).

Optional true rate labels (``with_rates=True``, off by default): ``Batch.rate_true`` [B,2] = time-averaged
scheduled contamination rates (p_meas, p_proc) per trajectory spec (``noise.mean_contam_rate``, consumes no
RNG draws and leaves other fields unchanged), used by ``--prior-rate`` training to feed noisy prior rates
into the network.

Perturbation-sample training events (``push_prob`` / ``bias_step_prob`` default 0/off;
when off, batches are bitwise identical to before; ``with_training_events``). Both event types use
independent substreams SeedSequence([seed, epoch, batch_idx, PUSH_STREAM / STEP_STREAM]) without touching
existing RNG calls; all candidate parameters per trajectory are always drawn in fixed order, while the
switch probabilities only determine whether each event occurs:
- Filter state perturbation: occurs once per trajectory with probability push_prob at t_p uniform in
  [50, 350]; after the measurement update at t_p, position estimate gets an offset of m * sigma_R
  (m log-uniform in [2, 20], angle uniform in [0, 2*pi)); half of perturbed trajectories also scale P
  by c (c log-uniform in [0.01, 1]). Data only records push_t (-1 if none), push_offset [B,2] (m), and
  push_scale [B]; ground truth and measurements are unchanged, and perturbations are applied during
  rollout by core.run.
- Sensor bias step: with probability bias_step_prob, adds a step measurement bias at t_s in [50, 350]
  (magnitude [2, 20] * sigma_R log-uniform, random direction), persisting until the end; added to both z
  and bias_true (matching F5 bias labeling: not marked as contamination), and also records bias_step_t
  (-1 if none) and bias_step_level [B,2].
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from policykf.datagen.model import Measurement, TrackModel
from policykf.datagen.noise import FAMILY_IDS, TRAIN_FAMILIES, NoiseSpec, mean_contam_rate, noiseset
from policykf.datagen.sim import trajsim

CLEAN_FAMILY = "F9"
CLEAN_SHARE = 0.20
SWITCH_FAMILY = "F11"
SWITCH_SHARE = 0.20
SLOW_FAMILY = "F7"
WIDE_SLOW_FAMILY = "F12"
MIX_VERSIONS: tuple[str, ...] = (
    "v1",
    "v2",
    "v3",
    "v4",
    "balanced_persistence",
    "rprior_iid_v1",
    "rprior_iid_soft_v1",
    "balanced_persistence_f10m_v1",
)
# E10 Stage 3 training events (push-training)
EVENT_T_RANGE = (50, 350)  # Event step range (inclusive, 0-based); requires sequence length T > 350
PUSH_M_RANGE = (2.0, 20.0)  # Push magnitude m (multiples of sigma_R), log-uniform
PUSH_SCALE_RANGE = (0.01, 1.0)  # Covariance P scaling factor c, log-uniform
PUSH_SCALE_PROB = 0.5  # Probability of also scaling P when a push occurs
STEP_M_RANGE = (2.0, 20.0)  # Bias step magnitude (multiples of sigma_R), log-uniform
PUSH_STREAM = 0x50555348  # Independent substream tag for push parameters ("PUSH")
STEP_STREAM = 0x53544550  # Independent substream tag for bias step parameters ("STEP")


def train_mix(mix: str = "v1") -> dict[str, float]:
    """Training family mixture probabilities.

    v1 (default): F9 0.2, remaining 9 families 0.8/9 each (key order F1..F10, unchanged).
    v2: F9 0.2, F11 0.2, F1-F8 and F10 0.6/9 each (key order F1..F10, F11).
    v3: same as v2, except F7 and F12 each get 0.3/9 (key order F1..F10, F11, F12).
    """
    if mix not in MIX_VERSIONS:
        raise ValueError(f"Unknown training mix {mix!r}; expected one of {MIX_VERSIONS}")
    if mix == "balanced_persistence_f10m_v1":
        return {**{f: 0.90 * p for f, p in train_mix("balanced_persistence").items()}, "F10m": 0.10}
    if mix == "rprior_iid_soft_v1":
        narrow, wide = train_mix("rprior_iid_v1"), train_mix("balanced_persistence")
        return {f: 0.8 * narrow.get(f, 0.0) + 0.2 * p for f, p in wide.items()}
    if mix == "rprior_iid_v1":
        return {"F9": 0.20 / 0.35, "F1": 0.05 / 0.35, "F2": 0.05 / 0.35, "F10": 0.05 / 0.35}
    if mix == "balanced_persistence":
        out = {f: p if f == CLEAN_FAMILY else 0.75 * p for f, p in train_mix("v3").items()}
        return {**out, "F13": 0.15, "F14": 0.05}
    if mix == "v4":
        out = {f: p if f == CLEAN_FAMILY else p / 2 for f, p in train_mix("v3").items()}
        return {**out, "F13": 0.20, "F14": 0.20}
    others = [f for f in TRAIN_FAMILIES if f != CLEAN_FAMILY]
    if mix == "v1":
        out = {f: (1.0 - CLEAN_SHARE) / len(others) for f in others}
        out[CLEAN_FAMILY] = CLEAN_SHARE
        return {f: out[f] for f in TRAIN_FAMILIES}
    out = {f: (1.0 - CLEAN_SHARE - SWITCH_SHARE) / len(others) for f in others}
    out[CLEAN_FAMILY] = CLEAN_SHARE
    out[SWITCH_FAMILY] = SWITCH_SHARE
    if mix == "v2":
        return {f: out[f] for f in (*TRAIN_FAMILIES, SWITCH_FAMILY)}
    half = out[SLOW_FAMILY] / 2.0  # v3: split F7 share equally with F12
    out[SLOW_FAMILY] = half
    out[WIDE_SLOW_FAMILY] = half
    return {f: out[f] for f in (*TRAIN_FAMILIES, SWITCH_FAMILY, WIDE_SLOW_FAMILY)}


def soft_mix_components() -> tuple[tuple[str, bool, float], ...]:
    """80% E1 narrow prior + 20% full wide prior, preserving both F10 sources."""
    narrow = tuple((f, f == "F10", 0.8 * p) for f, p in train_mix("rprior_iid_v1").items())
    wide = tuple((f, False, 0.2 * p) for f, p in train_mix("balanced_persistence").items())
    return narrow + wide


def val_families(mix: str = "v1") -> tuple[str, ...]:
    """Training-time validation families: v1 is F1-F10 (unchanged); v2 appends F11; v3 appends F12."""
    if mix in ("rprior_iid_v1", "rprior_iid_soft_v1", "balanced_persistence_f10m_v1"):
        return val_families("balanced_persistence")
    if mix in ("v4", "balanced_persistence"):
        return (*val_families("v3"), "F13", "F14")
    if mix not in MIX_VERSIONS:
        raise ValueError(f"Unknown training mix {mix!r}")
    if mix == "v1":
        return TRAIN_FAMILIES
    if mix == "v2":
        return (*TRAIN_FAMILIES, SWITCH_FAMILY)
    return (*TRAIN_FAMILIES, SWITCH_FAMILY, WIDE_SLOW_FAMILY)


@dataclass(frozen=True)
class Batch:
    """Training/validation batch (NumPy). Shapes: x_true [B,T,nx], z [B,T,nz], x0_hat [B,nx],
    meas_contam [B,T,nz], proc_contam [B,T], bias_true [B,T,nz], family_id [B],
    q_scale [B,T,nx], r_scale [B,T,nz] (per-step Q/R scale labels, supervising the s head since v3);
    rate_true [B,2] optional (default None): time-averaged scheduled contamination rate (p_meas, p_proc)."""

    x_true: np.ndarray
    z: np.ndarray
    x0_hat: np.ndarray
    meas_contam: np.ndarray
    proc_contam: np.ndarray
    bias_true: np.ndarray
    family_id: np.ndarray
    q_scale: np.ndarray
    r_scale: np.ndarray
    rate_true: np.ndarray | None = None
    P0_filter: np.ndarray | None = None
    p0_group: np.ndarray | None = None
    oracle_x: np.ndarray | None = None  # [B,T,nx] full-latent oracle teacher, NumPy FP64
    oracle_mse: np.ndarray | None = None  # [B] full-horizon position MSE
    oracle_tail_mse: np.ndarray | None = None  # [B] position MSE for t >= 20 (k >= 19)
    push_t: np.ndarray | None = None  # [B] int64 push step (-1 = none), E10 Stage 3
    push_offset: np.ndarray | None = None  # [B,nz] position offset for push (m)
    push_scale: np.ndarray | None = None  # [B] P scaling factor on push (1 = unscaled)
    bias_step_t: np.ndarray | None = None  # [B] int64 bias step start step (-1 = none)
    bias_step_level: np.ndarray | None = (
        None  # [B,nz] step bias (m), already added to z and bias_true
    )
    redraws: np.ndarray | None = None

    def to_torch(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        out = {}
        for f in fields(self):
            a = getattr(self, f.name)
            if a is None:
                continue
            dtype = torch.float64 if a.dtype.kind == "f" else None
            out[f.name] = torch.as_tensor(a, dtype=dtype, device=device)
        return out

    @property
    def size(self) -> int:
        return int(self.z.shape[0])


def _concat(parts: list[Batch]) -> Batch:
    def cat(name: str) -> np.ndarray | None:
        xs = [getattr(p, name) for p in parts]
        if all(x is None for x in xs):
            return None
        if any(x is None for x in xs):
            raise ValueError(f"Batch field {name} is partially None and cannot be concatenated")
        return np.concatenate(xs, axis=0)

    return Batch(**{f.name: cat(f.name) for f in fields(Batch)})


def family_batch(
    model: TrackModel,
    family: str | NoiseSpec,
    B: int,
    T: int,
    rng: np.random.Generator,
    *,
    with_rates: bool = False,
    with_oracle: bool = False,
    iid_only: bool = False,
) -> Batch:
    """B trajectories from a single family: calls noiseset per trajectory if given a family name,
    or shares the given NoiseSpec (e.g., paper benchmarks).

    When with_rates=True, also populates rate_true [B,2] (consumes no RNG; other fields unchanged).
    """
    if with_oracle and model.measurement is not Measurement.LINEAR:
        raise ValueError("oracle_full requires a linear sensor")
    if isinstance(family, NoiseSpec):
        spec: NoiseSpec | list[NoiseSpec] = family
    else:
        spec = (
            [noiseset(family, rng, model, T, iid_only=True) for _ in range(B)]
            if iid_only
            else [noiseset(family, rng, model, T) for _ in range(B)]
        )
    tb = (
        trajsim(model, spec, T, B, rng, with_latents=True)
        if with_oracle
        else trajsim(model, spec, T, B, rng)
    )
    oracle_fields = {}
    if with_oracle:
        from policykf.datagen.oracle_full import oracle_full_run

        xo = oracle_full_run(tb).x
        mse = np.square(tb.x_true[..., :2] - xo[..., :2]).sum(-1)
        oracle_fields = dict(
            oracle_x=xo,
            oracle_mse=mse.mean(1),
            oracle_tail_mse=(mse[:, 19:].mean(1) if T >= 20 else np.zeros(B)),
        )
    n = tb.noise
    rate_true = None
    if with_rates:
        specs = [spec] * B if isinstance(spec, NoiseSpec) else spec
        rate_true = np.asarray(
            [mean_contam_rate(s, model, T) for s in specs], dtype=np.float64
        ).reshape(B, 2)
    return Batch(
        x_true=tb.x_true,
        z=tb.z,
        redraws=tb.redraws,
        x0_hat=tb.x0_hat,
        meas_contam=n.meas_contam,
        proc_contam=n.proc_contam,
        bias_true=n.bias_true,
        family_id=n.family_id,
        q_scale=n.q_scale,
        r_scale=n.r_scale,
        rate_true=rate_true,
        **oracle_fields,
    )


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
    push_prob: float = 0.0,
    bias_step_prob: float = 0.0,
) -> Batch:
    """Sample one online batch according to the training mix (vectorized per family, then concatenated in family order).

    mix="v1" (default) is bitwise identical to before; with_rates only adds the rate_true field. When
    push_prob / bias_step_prob > 0, overlays E10 Stage 3 training events at the end (with_training_events,
    independent substreams; not called when both are 0).
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, batch_idx]))
    if mix == "rprior_iid_soft_v1":
        # Sample narrow and wide sources separately to preserve the distinct iid_only semantics of both F10 components.
        components = soft_mix_components()
        counts = rng.multinomial(B, [p for _, _, p in components])
        parts = [
            family_batch(
                model,
                f,
                int(n),
                T,
                rng,
                with_rates=with_rates,
                with_oracle=with_oracle,
                iid_only=iid,
            )
            for (f, iid, _), n in zip(components, counts, strict=True)
            if n > 0
        ]
        batch = with_initial_covariance(_concat(parts), model, [seed, epoch, batch_idx], p0_profile)
    else:
        probs = train_mix(mix)
        fams = list(probs)
        counts = rng.multinomial(B, [probs[f] for f in fams])
        parts = [
            family_batch(
                model,
                f,
                int(n),
                T,
                rng,
                with_rates=with_rates,
                with_oracle=with_oracle,
                iid_only=(mix == "rprior_iid_v1" and f == "F10"),
            )
            for f, n in zip(fams, counts, strict=True)
            if n > 0
        ]
        batch = with_initial_covariance(_concat(parts), model, [seed, epoch, batch_idx], p0_profile)
    if push_prob > 0 or bias_step_prob > 0:
        batch = with_training_events(
            batch, model, [seed, epoch, batch_idx], push_prob, bias_step_prob
        )
    return batch


def fixed_set(
    model: TrackModel,
    families: tuple[str, ...],
    per_family: int,
    T: int,
    seed: int,
    *,
    with_rates: bool = False,
    p0_profile: str = "fixed",
    with_oracle: bool = False,
) -> Batch:
    """Fixed validation set: per_family trajectories per family, stream SeedSequence([seed, family_id, T])."""
    parts = []
    for f in families:
        rng = np.random.default_rng(np.random.SeedSequence([seed, FAMILY_IDS[f], T]))
        parts.append(
            family_batch(
                model, f, per_family, T, rng, with_rates=with_rates, with_oracle=with_oracle
            )
        )
    return with_initial_covariance(_concat(parts), model, [seed, T], p0_profile)


PRIOR_NOISE_DEX = 0.5
PRIOR_STREAM = (
    0x505249  # Independent substream tag for prior noise (does not share RNG with data stream)
)


def noisy_prior(
    rate_true: np.ndarray, rng: np.random.Generator, dex: float = PRIOR_NOISE_DEX
) -> np.ndarray:
    """Training prior rate: add uniform +/-dex noise to log10(max(rate_true, 1e-4)), clip to [-4, 0], return probabilities [B,2].

    When the true rate is 0 (no contamination on that side), noise is added around log10 = -4 and clipped,
    yielding a small prior in [1e-4, 10^{-3.5}].
    """
    r = np.asarray(rate_true, dtype=np.float64)
    lg = np.log10(np.maximum(r, 1e-4)) + rng.uniform(-dex, dex, size=r.shape)
    return 10.0 ** np.clip(lg, -4.0, 0.0)


__all__ = [
    "Batch",
    "CLEAN_SHARE",
    "EVENT_T_RANGE",
    "MIX_VERSIONS",
    "PUSH_M_RANGE",
    "PUSH_SCALE_PROB",
    "PUSH_SCALE_RANGE",
    "PUSH_STREAM",
    "SLOW_FAMILY",
    "STEP_M_RANGE",
    "STEP_STREAM",
    "WIDE_SLOW_FAMILY",
    "with_training_events",
    "PRIOR_NOISE_DEX",
    "PRIOR_STREAM",
    "SWITCH_SHARE",
    "family_batch",
    "fixed_set",
    "noisy_prior",
    "sample_batch",
    "train_mix",
    "val_families",
]


P0_PROFILE = "random_p0_v1"
P0_REFERENCE = (10000.0, 10000.0, 100.0, 100.0)
P0_GROUPS = ("anchor", "position_std_3_10", "position_std_10_100", "position_std_100_300")


def with_initial_covariance(batch: Batch, model: TrackModel, identity, profile: str) -> Batch:
    """Sample P0 and matching initial error on independent substreams without resampling truth, measurements, or labels."""
    if profile == "fixed":
        return batch
    if profile != P0_PROFILE or model.nx not in (4, 7):
        raise ValueError(
            f"Unknown initial covariance profile or state dimension: {profile}, {model.nx}"
        )
    B = batch.size
    rng = np.random.default_rng(np.random.SeedSequence([*identity, 0x50303131]))
    sigma = np.exp(rng.uniform(np.log([3.0, 1.0]), np.log([300.0, 30.0]), (B, 2)))
    anchor = rng.permutation(B)[: B // 4]
    sigma[anchor] = [100.0, 10.0]
    diag = np.repeat(sigma**2, 2, axis=1)
    if model.measurement is Measurement.RANGE_BEARING:
        diag = diag[:, [0, 2, 1, 3]]
    if model.measurement is Measurement.RADAR:
        diag = np.column_stack([np.tile(sigma**2, (1, 3)), np.full(B, model.P0[6, 6])])
    P = diag[:, :, None] * np.eye(model.nx)[None]
    erng = np.random.default_rng(np.random.SeedSequence([*identity, 0x45303131]))
    x0_hat = model.x0 + erng.standard_normal((B, model.nx)) * np.sqrt(diag)
    group = np.digitize(sigma[:, 0], [10.0, 100.0]).astype(np.int64) + 1
    group[anchor] = 0
    return replace(batch, x0_hat=x0_hat, P0_filter=P, p0_group=group)


def _direction(rng: np.random.Generator, B: int) -> np.ndarray:
    """[B,2] unit direction vectors with azimuth uniform in [0, 2*pi)."""
    phi = rng.uniform(0.0, 2.0 * np.pi, size=B)
    return np.stack((np.cos(phi), np.sin(phi)), axis=1)


def with_training_events(
    batch: Batch, model: TrackModel, identity, push_prob: float, bias_step_prob: float
) -> Batch:
    """Perturbation-sample training events: push parameters and bias steps on independent substreams.

    For each enabled event type, candidate parameters (occurrence, step, magnitude, direction, and for push
    whether P is scaled and c) are drawn in fixed order for all B trajectories; probabilities only control
    occurrence, so event parameters match across probabilities under the same seed. Disabled event types
    (prob == 0) neither draw nor write fields.
    """
    B, T = batch.z.shape[:2]
    lo, hi = EVENT_T_RANGE
    radar = model.measurement is Measurement.RADAR
    if radar:
        lo, hi = round(T / 8), min(round(7 * T / 8), T - 21)
        if lo > hi or bias_step_prob:
            raise ValueError("radar push requires a full recovery window and no extra bias")
    if T <= hi:
        raise ValueError(f"Training event step range [{lo}, {hi}] requires T > {hi}, got T={T}")
    if not (0.0 <= push_prob <= 1.0 and 0.0 <= bias_step_prob <= 1.0):
        raise ValueError("Event probabilities must lie in [0, 1]")
    sig = np.sqrt(np.diag(model.R0))
    out: dict[str, np.ndarray] = {}
    if push_prob > 0:
        rng = np.random.default_rng(np.random.SeedSequence([*identity, PUSH_STREAM]))
        on = rng.random(B) < push_prob
        t = rng.integers(lo, hi + 1, size=B)
        m = np.exp(rng.uniform(np.log(PUSH_M_RANGE[0]), np.log(PUSH_M_RANGE[1]), size=B))
        d = _direction(rng, B)
        if radar:
            height = rng.uniform(-1.0, 1.0, B)
            d = np.column_stack((d * np.sqrt(1 - height**2)[:, None], height))
        scaled = rng.random(B) < PUSH_SCALE_PROB
        c = np.exp(rng.uniform(np.log(PUSH_SCALE_RANGE[0]), np.log(PUSH_SCALE_RANGE[1]), size=B))
        # State perturbation is in metres on both axes.
        pos_sig = sig[0] if model.measurement is not Measurement.LINEAR else sig[None, :]
        out.update(
            push_t=np.where(on, t, -1).astype(np.int64),
            push_offset=np.where(on[:, None], m[:, None] * pos_sig * d, 0.0),
            push_scale=np.where(on & scaled, c, 1.0),
        )
    if bias_step_prob > 0:
        rng = np.random.default_rng(np.random.SeedSequence([*identity, STEP_STREAM]))
        on = rng.random(B) < bias_step_prob
        t = rng.integers(lo, hi + 1, size=B)
        m = np.exp(rng.uniform(np.log(STEP_M_RANGE[0]), np.log(STEP_M_RANGE[1]), size=B))
        level = np.where(on[:, None], m[:, None] * sig[None, :] * _direction(rng, B), 0.0)
        step = ((np.arange(T)[None, :] >= t[:, None]) & on[:, None])[..., None]  # [B,T,1]
        out.update(
            z=np.where(step, batch.z + level[:, None, :], batch.z),
            bias_true=np.where(step, batch.bias_true + level[:, None, :], batch.bias_true),
            bias_step_t=np.where(on, t, -1).astype(np.int64),
            bias_step_level=level,
        )
    return replace(batch, **out)
