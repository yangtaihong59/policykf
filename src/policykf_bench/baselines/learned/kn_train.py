"""Wide-prior training for KalmanNet and Adaptive KalmanNet (B2 matched-budget comparison), aligned with rkn_train.

python -m policykf_bench.baselines.learned.kn_train --method kalmannet|adaptive_kalmannet --seed S --out DIR
       [--lr 1e-3] [--schedule const|cosine] [--max-updates N] [--base-from DIR]

Data, batch stream, validation set, loss, and optimizer match rkn_train: device generator v4,
balanced_persistence_f10m_v1, random_p0_v1, 2048x400 (two 1024 microbatches), indexed by
(seed, epoch, step), 32 updates/epoch, full budget 200 epochs = 6400 updates; all-4-state MSE in
conditioned coordinates, TBPTT 100, Adam, 32-step linear warmup, grad norm clip 1.0, no push events.
Weight decay uses each method's official default (KalmanNet 1e-4, Adaptive 1e-3; matching v2 protocol).

Warm start + main phase totaling 6400 updates:
1. F9 warm start (nominal Gaussian F9 batches only, constant lr 1e-3 + warmup; shared across LR arms
   and reusable via --base-from for the same method/seed). Each stage is 12 epochs: horizon curriculum
   8/16/32/64/128 for 2 epochs each, then T=400 for 2 epochs (matching v2 gate training of 384 updates),
   selecting the best F9 validation epoch at stage end. Randomly initialized gains diverge exponentially
   on T=400 (nonfinite first-batch grads), requiring short-horizon warmup as in v2. KalmanNet runs one
   stage (main network); Adaptive runs two stages (main network, then freeze main network and warm-start
   hypernetwork on F9, as uninitialized hypernetwork modulation also diverges on full prior).
2. Main phase (full wide prior: KalmanNet 188 epochs, Adaptive 176 epochs): KalmanNet trains all
   parameters with a fresh Adam; Adaptive trains only the hypernetwork (upstream knet_trainable=False,
   use_context_mod=True). LR arm, warmup, and cosine schedule count from the start of this phase.

No early stopping: trains through the full budget; best.pt saves the lowest main-phase validation ARMSE
epoch (for evaluation). Also logs early_stop_v1 (5-epoch validation ARMSE windows, main epoch >= 25,
two consecutive windows < 2% relative improvement) and saves best-es.pt up to the stop point—equivalent
to resuming RKN after early stop (indexed stream, continuous optimizer state).
Nonfinite loss or grad: skip update and count; stop after 20 total or 3 consecutive skips (status=failed_nonfinite).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from policykf.datagen.data import fixed_set, val_families
from policykf.datagen.gpu_gen import device_seed
from policykf.datagen.gpu_gen_graph import DeviceGenerator, sample_batch
from policykf.datagen.model import trackset
from policykf.datagen.noise import FAMILY_IDS
from policykf_bench.baselines.learned import adaptive_kalmannet, kalmannet
from policykf_bench.baselines.learned.rkn_train import (
    EPOCHS,
    MICRO,
    MIX,
    P0_PROFILE,
    STEPS_PER_EPOCH,
    TBPTT,
    VAL_PER_FAMILY,
    VAL_SEED,
    WARMUP,
    B,
    T,
    early_stop,
    save,
    write_json,
)

METHODS = {
    "kalmannet": (kalmannet, kalmannet.KNetNet, 1e-4),
    "adaptive_kalmannet": (adaptive_kalmannet, adaptive_kalmannet.AdaptiveNet, 1e-3),
}
WARM_EPOCHS, BASE_LR = 12, 1e-3  # Per warm-start stage: 10 curriculum epochs + 2 epochs at T=400
CURRICULUM = (8, 16, 32, 64, 128)


@torch.no_grad()
def validate(mod, net, c, val: dict) -> dict:
    net.eval()
    st = mod.init_state(net, c, val["x0_hat"], val["P0_filter"])
    err2, nmse = [], []
    for k in range(val["z"].shape[1]):
        st, x = mod.step(net, c, st, val["z"][:, k])
        e = x - val["x_true"][:, k]
        err2.append((e[:, :2] ** 2).sum(-1))
        nmse.append(((e / c.d) ** 2).mean(-1))
    net.train()
    err2, nmse = torch.stack(err2, 1), torch.stack(nmse, 1)
    fam, inv, per = val["family_id"], {v: k for k, v in FAMILY_IDS.items()}, {}
    for f in torch.unique(fam).tolist():
        v = float(torch.sqrt(err2[fam == f].mean(0)).mean())
        per[inv[int(f)]] = v if math.isfinite(v) else float("inf")
    return {
        "armse_macro_m": float(np.mean(list(per.values()))),
        "armse_m": per,
        "norm_mse": float(nmse.mean()),
    }


def lr_at(u: int, base: float, schedule: str, total: int) -> float:
    w = min(1.0, (u + 1) / WARMUP)
    if schedule == "cosine":
        w *= 0.5 * (1.0 + math.cos(math.pi * u / total))
    return base * w


def payload(net, cfg, **extra) -> dict:
    return dict(kn_config=net.config(), state_dict=net.state_dict(), config=cfg, **extra)


def curriculum(rel_epoch: int) -> int:
    """Horizon curriculum within an F9 warm-start stage (64 updates each at 8,16,32,64,128, then 400)."""
    return CURRICULUM[(rel_epoch - 1) // 2] if rel_epoch <= 2 * len(CURRICULUM) else T


def train_updates(
    a,
    mod,
    net,
    c,
    gen,
    model,
    opt,
    out,
    log,
    state,
    epochs,
    lr_base,
    schedule,
    total,
    family,
    val,
    on_epoch,
) -> None:
    """Shared update loop: advances state['update'/'phase_update'/'epoch'];
    on_epoch(ev) handles best tracking, early-stop logging, and checkpointing."""
    dev = c.d.device
    progress = os.environ.get("POLICYKF_PROGRESS_PATH")
    start = state["epoch"]
    while state["epoch"] < epochs and state["status"] == "training":
        epoch = state["epoch"] + 1
        t0, losses, norms, skipped_epoch = time.time(), [], [], 0
        for step in range(STEPS_PER_EPOCH):
            u = state["update"]
            for g in opt.param_groups:
                g["lr"] = lr_at(state["phase_update"], lr_base, schedule, total)
            Te = T
            if family is None:
                d = sample_batch(
                    model,
                    B,
                    T,
                    a.seed,
                    epoch - 1,
                    step,
                    mix=MIX,
                    p0_profile=P0_PROFILE,
                    device=dev,
                    generator=gen,
                ).to_torch(dev)
            else:
                gen.rng.manual_seed(device_seed(a.seed, epoch - 1, step))
                d = gen.batch(gen.params(B, T, family=family), T, p0_profile=P0_PROFILE).to_torch(
                    dev
                )
                Te = curriculum(epoch - start)
            opt.zero_grad(set_to_none=True)
            total_loss, ok = 0.0, True
            for s0 in range(0, B, MICRO):
                s1 = s0 + MICRO
                st = mod.init_state(net, c, d["x0_hat"][s0:s1], d["P0_filter"][s0:s1])
                for t1 in range(0, Te, TBPTT):
                    t2 = min(Te, t1 + TBPTT)
                    preds = []
                    for k in range(t1, t2):
                        st, x = mod.step(net, c, st, d["z"][s0:s1, k])
                        preds.append(x)
                    e = (torch.stack(preds, 1) - d["x_true"][s0:s1, t1:t2]) / c.d
                    loss = e.square().mean() * (MICRO * (t2 - t1) / (B * Te))
                    if not bool(torch.isfinite(loss)):
                        ok = False
                        break
                    loss.backward()
                    total_loss += float(loss.detach())
                    st = mod.detach(st)
                if not ok:
                    break
            params = [p for g in opt.param_groups for p in g["params"]]
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0) if ok else torch.tensor(float("nan"))
            if ok and bool(torch.isfinite(gn)):
                opt.step()
                state["consec"] = 0
                losses.append(total_loss)
                norms.append(float(gn))
            else:
                opt.zero_grad(set_to_none=True)
                state["skipped"] += 1
                state["consec"] += 1
                skipped_epoch += 1
                with (out / "skipped.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                update=u,
                                epoch=epoch,
                                step=step,
                                loss_finite=ok,
                                grad_norm=float(gn),
                            )
                        )
                        + "\n"
                    )
                if state["skipped"] >= 20 or state["consec"] >= 3:
                    state["status"] = "failed_nonfinite"
                    break
            state["update"] = u + 1
            state["phase_update"] += 1
            if progress:
                write_json(
                    Path(progress),
                    dict(
                        status="training",
                        epoch=epoch,
                        updates=state["update"],
                        loss=total_loss,
                        pid=os.getpid(),
                        utc=time.time(),
                    ),
                )
        if state["status"] != "training":
            break
        ev = validate(mod, net, c, val)
        state["epoch"] = epoch
        row = dict(
            epoch=epoch,
            phase=getattr(net, "phase", "base"),
            updates=state["update"],
            lr=opt.param_groups[0]["lr"],
            train_loss_mean=float(np.mean(losses)) if losses else None,
            grad_norm_mean=float(np.mean(norms)) if norms else None,
            grad_norm_max=float(np.max(norms)) if norms else None,
            skipped=skipped_epoch,
            val=ev,
            sec_per_update=(time.time() - t0) / STEPS_PER_EPOCH,
        )
        row.update(on_epoch(ev) or {})
        with log.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    phase=row["phase"],
                    val=ev["armse_macro_m"],
                    skipped=state["skipped"],
                )
            ),
            flush=True,
        )


def train(a) -> dict:
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    mod, cls, wd = METHODS[a.method]
    model = trackset()
    c = mod.conditioning(model, dev)
    torch.manual_seed(a.seed)
    net = cls().to(dev)
    limit = a.max_updates or EPOCHS * STEPS_PER_EPOCH
    if limit % STEPS_PER_EPOCH or not 0 < limit <= EPOCHS * STEPS_PER_EPOCH:
        raise ValueError(
            "max_updates must be a positive multiple of STEPS_PER_EPOCH within the full budget"
        )
    adaptive = a.method == "adaptive_kalmannet"
    stages = ("base", "hyper") if adaptive else ("base",)  # Warm-start stages (F9 only)
    warm_epochs = WARM_EPOCHS * len(stages)
    main_total = (
        EPOCHS - warm_epochs
    ) * STEPS_PER_EPOCH  # Cosine horizon over full-budget main phase
    cfg = dict(
        method=a.method,
        seed=a.seed,
        lr=a.lr,
        schedule=a.schedule,
        weight_decay=wd,
        warmup_updates=WARMUP,
        clip_norm=1.0,
        batch=B,
        microbatch=MICRO,
        T=T,
        tbptt=TBPTT,
        mix=MIX,
        p0_profile=P0_PROFILE,
        steps_per_epoch=STEPS_PER_EPOCH,
        epochs=EPOCHS,
        max_updates=limit,
        cosine_horizon_updates=main_total,
        warm=dict(
            stages=list(stages),
            epochs_per_stage=WARM_EPOCHS,
            family="F9",
            curriculum_T=list(CURRICULUM),
            curriculum_epochs_each=2,
            lr=BASE_LR,
            schedule="const",
            selection="F9 validation ARMSE",
            base_from=a.base_from,
            after=(
                "freeze main network, train hypernetwork only"
                if adaptive
                else "continue all parameters on the full prior, fresh Adam"
            ),
        ),
        early_stop="early_stop_v1 on validation ARMSE macro over main-phase epochs, "
        "recorded only (best-es.pt); training runs the full budget, "
        "best.pt = best main-phase epoch",
        loss="normalized all4 state MSE (conditioned coordinates)",
        push_prob=0.0,
        val=dict(seed=VAL_SEED, per_family=VAL_PER_FAMILY, T=T, families="val_families(mix)"),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
    )
    write_json(out / "config.json", cfg)
    (out / "train_log.jsonl").write_text("")
    val = fixed_set(
        model, val_families(MIX), VAL_PER_FAMILY, T, VAL_SEED, p0_profile=P0_PROFILE
    ).to_torch(dev)
    write_json(out / "baseline_identity.json", validate(mod, net, c, val))
    gen = DeviceGenerator(model, dev)
    state = dict(update=0, phase_update=0, epoch=0, skipped=0, consec=0, status="training")
    t_start = time.time()

    # F9 warm start: short-horizon curriculum then T=400 per stage, selecting best F9 val; Adaptive trains main then frozen-base hyper.
    if a.base_from:
        src = Path(a.base_from) / "base.pt"
        p = torch.load(src, map_location=dev, weights_only=False)
        if p["config"]["seed"] != a.seed or p["config"]["method"] != a.method:
            raise ValueError("base checkpoint must come from the same method and seed")
        net.load_state_dict(p["state_dict"])
        shutil.copy(src, out / "base.pt")
        shutil.copy(Path(a.base_from) / "base_log.jsonl", out / "base_log.jsonl")
        state.update(update=p["updates"], epoch=p["epoch_end"])
        if adaptive:
            net.enable_hyper()
    else:
        for stage in stages:
            if stage == "hyper":
                net.enable_hyper()
                torch.manual_seed(a.seed + 1)
                for m in (net.hyper.fc1, net.hyper.gru, net.hyper.fc2):
                    m.reset_parameters()
            state["phase_update"] = 0
            warm_params = net.trainable() if adaptive else list(net.parameters())
            opt = torch.optim.Adam(warm_params, lr=BASE_LR, weight_decay=wd)
            wbest = {}

            def on_base(ev, wbest=wbest, stage=stage):
                v = ev["armse_m"]["F9"]
                if not wbest or v < wbest["f9"]:
                    wbest.update(
                        f9=v,
                        epoch=state["epoch"],
                        sd={k: t.detach().clone() for k, t in net.state_dict().items()},
                    )
                return dict(warm_stage=stage, warm_f9_best_epoch=wbest["epoch"])

            train_updates(
                a,
                mod,
                net,
                c,
                gen,
                model,
                opt,
                out,
                out / "base_log.jsonl",
                state,
                state["epoch"] + WARM_EPOCHS,
                BASE_LR,
                "const",
                main_total,
                "F9",
                val,
                on_base,
            )
            if state["status"] != "training":
                return _finish(out, state, cfg, None, None, t_start)
            net.load_state_dict(wbest["sd"])
        save(
            out / "base.pt",
            payload(
                net,
                cfg,
                updates=state["update"],
                epoch_end=state["epoch"],
                best_epoch=wbest["epoch"],
                f9_armse=wbest["f9"],
            ),
        )
    state["phase_update"] = 0
    params = net.trainable() if adaptive else list(net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=wd)
    hist, best, es = [], {}, dict(stopped_at=None)
    phase0 = state["epoch"]

    def on_main(ev):
        e_rel = state["epoch"] - phase0
        hist.append(ev["armse_macro_m"])
        if not best or ev["armse_macro_m"] < best["armse_macro_m"]:
            best.update(
                epoch=state["epoch"], updates=state["update"], armse_macro_m=ev["armse_macro_m"]
            )
            save(
                out / "best.pt",
                payload(net, cfg, epoch=state["epoch"], updates=state["update"], val=ev),
            )
            if es["stopped_at"] is None:
                shutil.copy(out / "best.pt", out / "best-es.pt")
                es["best"] = dict(best)
        stop, _ = early_stop(hist, e_rel)
        if stop and es["stopped_at"] is None:
            es["stopped_at"] = state["epoch"]
        return dict(best_epoch=best["epoch"], es_stopped_at=es["stopped_at"])

    train_updates(
        a,
        mod,
        net,
        c,
        gen,
        model,
        opt,
        out,
        out / "train_log.jsonl",
        state,
        limit // STEPS_PER_EPOCH,
        a.lr,
        a.schedule,
        main_total,
        None,
        val,
        on_main,
    )
    save(out / "last.pt", payload(net, cfg, epoch=state["epoch"], updates=state["update"]))
    windows = early_stop(hist, len(hist))[1] if hist else []
    return _finish(
        out, state, cfg, best, dict(es, windows=windows, phase_start_epoch=phase0), t_start
    )


def _finish(out, state, cfg, best, es, t_start) -> dict:
    if state["status"] == "training":
        state["status"] = "budget_reached"
    summary = dict(
        status=state["status"],
        updates=state["update"],
        epochs=state["epoch"],
        trajectory_steps=state["update"] * B * T,
        budget_fraction=state["update"] / 6400,
        skipped_updates=state["skipped"],
        best=best,
        early_stop=es and {k: v for k, v in es.items() if k != "windows"},
        windows=es and es.get("windows"),
        wall_s=time.time() - t_start,
    )
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", choices=tuple(METHODS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--schedule", choices=("const", "cosine"), default="const")
    p.add_argument("--max-updates", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--base-from",
        help="Adaptive: reuse base.pt from another run directory with the same seed (skip main-network warmup)",
    )
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
