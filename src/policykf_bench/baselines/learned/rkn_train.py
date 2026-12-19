"""Wide-prior training for Recursive KalmanNet (B2 matched-budget comparison).

python -m policykf_bench.baselines.learned.rkn_train --seed S --out DIR [--feature square|asinh]
       [--lr 5e-4] [--schedule const|cosine] [--max-updates N] [--no-early-stop] [--resume]

Matches the main PolicyKF data recipe: device generator v4, balanced_persistence_f10m_v1,
random_p0_v1, 2048x400 batches (accumulated over two 1024 microbatches), same (seed, epoch, step)
stream, 32 updates/epoch, full budget 200 epochs = 6400 updates = 5.24e9 trajectory steps; no push
events (not part of RKN's design). Loss matches v2 open-source protocol: all-4-state MSE in
conditioned coordinates (/ d^2, averaged over trajectory steps), TBPTT 100. Adam (wd 0), 32-step
linear warmup, global grad norm clip 1.0; schedule=cosine decays over 6400 updates after warmup.

Validation: same validation set used by PolicyKF (seed 2026311102, 64 trajectories/family, T=400);
computes per-family position ARMSE (mean_t sqrt(mean_i e^2)) and their 15-family macro mean at each
epoch end. Early stop (early_stop_v1 on val ARMSE): 5-epoch window means, stop at epoch >= 25 when
two consecutive windows show < 2% relative improvement; best.pt saves the lowest validation ARMSE
epoch for evaluation. Nonfinite loss/grad skips the update and stops after 20 total or 3 consecutive
skips (status=failed_nonfinite), preserving best.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from policykf.datagen.data import fixed_set, val_families
from policykf.datagen.gpu_gen import sample_batch
from policykf.datagen.gpu_gen_graph import DeviceGenerator
from policykf.datagen.model import trackset
from policykf.datagen.noise import FAMILY_IDS
from policykf_bench.baselines.learned import rkn

MIX, P0_PROFILE = "balanced_persistence_f10m_v1", "random_p0_v1"
B, MICRO, T, TBPTT = 2048, 1024, 400, 100
STEPS_PER_EPOCH, EPOCHS, WARMUP = 32, 200, 32
VAL_SEED, VAL_PER_FAMILY = 2026311102, 64


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(path)


def save(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(net, c, val: dict) -> dict:
    net.eval()
    st = rkn.init_state(net, c, val["x0_hat"], val["P0_filter"])
    err2, nmse = [], []
    for k in range(val["z"].shape[1]):
        st, x = rkn.step(net, c, st, val["z"][:, k], with_cov=False)
        e = x - val["x_true"][:, k]
        err2.append((e[:, :2] ** 2).sum(-1))
        nmse.append(((e / c.d) ** 2).mean(-1))
    net.train()
    err2, nmse = torch.stack(err2, 1), torch.stack(nmse, 1)  # [N,T]
    fam = val["family_id"]
    inv = {v: k for k, v in FAMILY_IDS.items()}
    per = {}
    for f in torch.unique(fam).tolist():
        m = fam == f
        v = float(torch.sqrt(err2[m].mean(0)).mean())
        per[inv[int(f)]] = v if math.isfinite(v) else float("inf")
    macro = float(np.mean(list(per.values())))
    return {"armse_macro_m": macro, "armse_m": per, "norm_mse": float(nmse.mean())}


def lr_at(u: int, base: float, schedule: str) -> float:
    w = min(1.0, (u + 1) / WARMUP)
    if schedule == "cosine":
        w *= 0.5 * (1.0 + math.cos(math.pi * u / (EPOCHS * STEPS_PER_EPOCH)))
    return base * w


def early_stop(history: list[float], epoch: int) -> tuple[bool, list[dict]]:
    """early_stop_v1 (validation ARMSE): 5-epoch window means; stop at epoch >= 25 if last two windows improve < 2%."""
    wins = []
    for end in range(5, epoch + 1, 5):
        mean = float(np.mean(history[end - 5 : end]))
        prev = wins[-1]["mean"] if wins else None
        wins.append(
            {
                "epoch": end,
                "mean": mean,
                "rel_improvement": None if prev is None else (prev - mean) / prev,
            }
        )
    stop = (
        epoch >= 25
        and epoch % 5 == 0
        and len(wins) >= 3
        and all(w["rel_improvement"] is not None and w["rel_improvement"] < 0.02 for w in wins[-2:])
    )
    return stop, wins


def train(a) -> dict:
    out = Path(a.out)
    dev = torch.device("cuda")
    model = trackset()
    c = rkn.conditioning(model, dev)
    torch.manual_seed(a.seed)
    net = rkn.RKNNet(a.feature).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=0.0)
    cfg = dict(
        method="recursive_kalmannet",
        feature=a.feature,
        seed=a.seed,
        lr=a.lr,
        schedule=a.schedule,
        weight_decay=0.0,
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
        max_updates=a.max_updates,
        early_stop=None if a.no_early_stop else "early_stop_v1 on validation ARMSE macro",
        loss="normalized all4 state MSE (conditioned coordinates)",
        push_prob=0.0,
        val=dict(seed=VAL_SEED, per_family=VAL_PER_FAMILY, T=T, families="val_families(mix)"),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(dev),
    )
    state = dict(update=0, epoch=0, history=[], best=None, skipped=0, consec=0, status="training")
    if a.resume:
        last = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(last["state_dict"])
        opt.load_state_dict(last["optimizer"])
        state = last["state"]
        if a.no_early_stop and state["status"] == "early_stop_v1":
            # Early-stopped snapshot archived as best-es.pt / summary-es.json; resume to full budget with best.pt tracking overall best.
            state["status"] = "training"
            state["early_stopped_at"] = state["epoch"]
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "config.json", cfg)
        (out / "train_log.jsonl").write_text("")
    val = fixed_set(
        model, val_families(MIX), VAL_PER_FAMILY, T, VAL_SEED, p0_profile=P0_PROFILE
    ).to_torch(dev)
    if not a.resume:
        write_json(out / "baseline_identity.json", validate(net, c, val))
    gen = DeviceGenerator(model, dev)
    limit = a.max_updates or EPOCHS * STEPS_PER_EPOCH
    if limit % STEPS_PER_EPOCH or not 0 < limit <= EPOCHS * STEPS_PER_EPOCH:
        raise ValueError(
            "max_updates must be a positive multiple of STEPS_PER_EPOCH within the full budget"
        )
    progress = os.environ.get("POLICYKF_PROGRESS_PATH")
    while state["update"] < limit and state["status"] == "training":
        epoch = state["epoch"] + 1
        t0, losses, norms, skipped_epoch = time.time(), [], [], 0
        for step in range(STEPS_PER_EPOCH):
            u = state["update"]
            for g in opt.param_groups:
                g["lr"] = lr_at(u, a.lr, a.schedule)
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
            opt.zero_grad(set_to_none=True)
            total, ok = 0.0, True
            for s0 in range(0, B, MICRO):
                s1 = s0 + MICRO
                st = rkn.init_state(net, c, d["x0_hat"][s0:s1], d["P0_filter"][s0:s1])
                for t1 in range(0, T, TBPTT):
                    preds = []
                    for k in range(t1, t1 + TBPTT):
                        st, x = rkn.step(net, c, st, d["z"][s0:s1, k], with_cov=False)
                        preds.append(x)
                    e = (torch.stack(preds, 1) - d["x_true"][s0:s1, t1 : t1 + TBPTT]) / c.d
                    loss = e.square().mean() * (MICRO * TBPTT / (B * T))
                    if not bool(torch.isfinite(loss)):
                        ok = False
                        break
                    loss.backward()
                    total += float(loss.detach())
                    st = rkn.detach(st)
                if not ok:
                    break
            gn = (
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if ok
                else torch.tensor(float("nan"))
            )
            if ok and bool(torch.isfinite(gn)):
                opt.step()
                state["consec"] = 0
                losses.append(total)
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
            if progress:
                write_json(
                    Path(progress),
                    dict(
                        status="training",
                        epoch=epoch,
                        updates=state["update"],
                        loss=total,
                        pid=os.getpid(),
                        utc=time.time(),
                    ),
                )
        if state["status"] != "training":
            break
        ev = validate(net, c, val)
        state["epoch"] = epoch
        state["history"].append(ev["armse_macro_m"])
        stop, wins = early_stop(state["history"], epoch)
        improved = state["best"] is None or ev["armse_macro_m"] < state["best"]["armse_macro_m"]
        if improved:
            state["best"] = dict(
                epoch=epoch, updates=state["update"], armse_macro_m=ev["armse_macro_m"]
            )
            save(
                out / "best.pt",
                dict(
                    rkn_config=net.config(),
                    state_dict=net.state_dict(),
                    epoch=epoch,
                    updates=state["update"],
                    val=ev,
                    config=cfg,
                ),
            )
        row = dict(
            epoch=epoch,
            updates=state["update"],
            lr=opt.param_groups[0]["lr"],
            train_loss_mean=float(np.mean(losses)) if losses else None,
            grad_norm_mean=float(np.mean(norms)) if norms else None,
            grad_norm_max=float(np.max(norms)) if norms else None,
            skipped=skipped_epoch,
            val=ev,
            best_epoch=state["best"]["epoch"],
            sec_per_update=(time.time() - t0) / STEPS_PER_EPOCH,
        )
        with (out / "train_log.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    val=ev["armse_macro_m"],
                    best=state["best"]["epoch"],
                    skipped=state["skipped"],
                )
            ),
            flush=True,
        )
        if stop and not a.no_early_stop:
            state["status"] = "early_stop_v1"
            state["windows"] = wins
        save(
            out / "last.pt",
            dict(
                rkn_config=net.config(),
                state_dict=net.state_dict(),
                optimizer=opt.state_dict(),
                state=state,
                config=cfg,
            ),
        )
    if state["status"] == "training":
        state["status"] = "budget_reached"
    summary = dict(
        status=state["status"],
        updates=state["update"],
        epochs=state["epoch"],
        early_stopped_at=state.get("early_stopped_at"),
        trajectory_steps=state["update"] * B * T,
        budget_fraction=state["update"] / 6400,
        skipped_updates=state["skipped"],
        best=state["best"],
        windows=(early_stop(state["history"], state["epoch"])[1] if state["epoch"] else []),
    )
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--feature", choices=rkn.FEATURES, default="square")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--schedule", choices=("const", "cosine"), default="const")
    p.add_argument("--max-updates", type=int)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--resume", action="store_true")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
