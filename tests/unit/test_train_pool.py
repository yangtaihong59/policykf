"""Contracts for fixed-pool loading, deterministic splitting, full-parameter warm start, and holdout early stopping."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
    state_dict_sha256,
)
from policykf.core.net import PolicyKFNet
from policykf.core.run import RunConfig, run
from policykf.datagen.model import trackset
from policykf.train.recipe import load_recipe
from policykf_bench.finetune.pool import (
    effective_weights,
    initialize,
    load_pool,
    split_indices,
    train_pool,
)

RECIPE = Path(__file__).resolve().parents[2] / "configs/recipes/finetune-pool.yaml"


@pytest.fixture
def pool_case(tmp_path):
    model = trackset()
    records = []
    for i in range(8):
        p = tmp_path / f"input-{i}.npz"
        np.savez(
            p,
            **{k: getattr(model, k) for k in ("F", "H", "Q0", "R0", "P0")},
            x0=model.x0[None],
            x0_hat=np.array([[i, -i, 0.0, 0.0]]),
            z=np.full((1, 4, 2), i, dtype=np.float64),
            x_true=np.full((1, 4, 4), i * 0.1, dtype=np.float64),
            q_event=np.full((1, 4, 4), i % 2 == 0),
            r_event=np.full((1, 4, 2), i % 3 == 0),
            q_scale=np.ones((1, 4, 4)),
            r_scale=np.ones((1, 4, 2)),
        )
        records.append(dict(path=str(p), sha256=sha256_file(p), trajectory_id=i))
    (tmp_path / "pools.yaml").write_text(
        yaml.safe_dump(
            dict(
                schema_version=1,
                forbidden=[],
                pools=dict(tiny=dict(kind="tune", format="native", n=8, T=4, records=records)),
            )
        )
    )
    recipe = load_recipe(
        RECIPE,
        [
            "net.hidden=4",
            "device=cpu",
            "compile=eager",
            "data.pool=tiny",
            "data.train_count=6",
            "data.holdout_count=2",
            "data.batch=2",
            "data.steps_per_epoch=3",
            "optim.epochs=2",
            "early_stop.patience=1",
        ],
    )
    torch.manual_seed(71)
    net = PolicyKFNet(**recipe["net"])
    # Nonzero action and calibration heads so zero heads cannot mask missing parameter loads; keep magnitudes numerically benign.
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    net.r_train = recipe["model"]["r"]
    parent = tmp_path / "parent.pt"
    sd = net.state_dict()
    digest = save_checkpoint(
        parent,
        dict(
            schema=CHECKPOINT_SCHEMA,
            net_config=net.config(),
            state_dict=sd,
            state_dict_sha256=state_dict_sha256(sd),
            config=dict(model=recipe["model"]),
        ),
    )
    recipe["init"] = dict(checkpoint=str(parent), sha256=digest)
    return tmp_path, recipe, net


def test_pool_reader_labels_and_deterministic_split(pool_case):
    root, recipe, _ = pool_case
    _, data, _ = load_pool("tiny", root)
    np.testing.assert_array_equal(data["proc_contam"][:, 0], np.arange(8) % 2 == 0)
    np.testing.assert_array_equal(data["meas_contam"][:, 0, 0], np.arange(8) % 3 == 0)
    assert data["z"].dtype == np.float64 and data["z"].shape == (8, 4, 2)
    tr, ho = split_indices(1000, 800, 200, 2026111901)
    tr2, ho2 = split_indices(1000, 800, 200, 2026111901)
    assert tr[:8].tolist() == [732, 969, 156, 708, 709, 175, 943, 404]
    assert ho[:8].tolist() == [618, 192, 550, 862, 877, 284, 123, 359]
    assert np.array_equal(tr, tr2) and np.array_equal(ho, ho2)
    assert not set(tr) & set(ho) and sorted([*tr, *ho]) == list(range(1000))
    assert not np.array_equal(ho, split_indices(1000, 800, 200, 2)[1])
    with pytest.raises(ValueError, match="partition"):
        split_indices(1000, 800, 201, 0)
    w, disabled = effective_weights(data, recipe["loss"])
    assert not disabled and w.label == 0.5 and w.scale == 0.5
    w, disabled = effective_weights(
        {k: v for k, v in data.items() if k not in ("meas_contam", "proc_contam")}, recipe["loss"]
    )
    assert disabled == ["label", "reg", "scale"] and w.label == w.reg == w.scale == 0


def test_microbatch_preserves_full_batch_loss_and_gradient(pool_case):
    from policykf.train.loop import backward

    root, recipe, parent = pool_case
    model, data, _ = load_pool("tiny", root)
    data = {k: torch.as_tensor(v) for k, v in data.items()}
    weights, _ = effective_weights(data, recipe["loss"])
    reference = None
    for microbatch in (0, 4, 2, 1):
        r = copy.deepcopy(recipe)
        r["data"]["batch"] = 8
        r["optim"]["microbatch"] = microbatch
        net = copy.deepcopy(parent)
        parts = backward(net, model, data, weights, r, torch.optim.AdamW(net.parameters()))
        grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
        if reference is None:
            reference = parts, grads
        else:
            eps = 8 * torch.finfo(next(net.parameters()).dtype).eps
            for key in parts:
                assert parts[key] == pytest.approx(reference[0][key], rel=eps, abs=eps)
            for key in grads:
                # Network gradients are FP32; rounding bound over 8 reductions follows dtype epsilon while KF state stays FP64.
                torch.testing.assert_close(grads[key], reference[1][key], rtol=eps, atol=eps)


def test_zero_updates_preserve_all_parameters_and_outputs_bitwise(pool_case, monkeypatch):
    root, recipe, parent = pool_case
    model, data, cell = load_pool("tiny", root)
    import policykf_bench.finetune.pool as pool

    monkeypatch.setattr(pool, "load_pool", lambda name: (model, data, cell))
    warm, _ = initialize(recipe)
    assert state_dict_sha256(warm.state_dict()) == state_dict_sha256(parent.state_dict())
    summary = train_pool(recipe, 123, root / "zero", max_updates=0)
    saved, _ = load_checkpoint(root / "zero/best.pt")
    assert summary["updates"] == summary["best_update"] == 0
    assert (root / "zero/holdout_summary.npz").exists()
    assert not (root / "zero/holdout.npz").exists()
    assert state_dict_sha256(saved.state_dict()) == state_dict_sha256(parent.state_dict())
    parent.eval()
    saved.eval()
    with torch.no_grad():
        a, b = (
            run(n, model, data["z"], data["x0_hat"], RunConfig(influence_cap=100))
            for n in (parent, saved)
        )
    for name in ("x", "P", "P_rep", "lam_act", "alpha", "b", "s", "log_gamma"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def test_holdout_stop_saves_best_and_replays(pool_case, monkeypatch):
    root, recipe, _ = pool_case
    model, data, cell = load_pool("tiny", root)
    import policykf_bench.finetune.pool as pool
    from policykf_bench.finetune.pool import verify_stop

    monkeypatch.setattr(pool, "load_pool", lambda name: (model, data, cell))
    # epoch 0=3m, epoch 1=2m, epoch 2=4m; final value saves the best holdout error.
    values = iter((9.0, 4.0, 16.0, 4.0))
    monkeypatch.setattr(pool, "errors", lambda *args: np.full((2, 4), next(values)))
    out = root / "trained"
    recipe["output"]["holdout_errors"] = "full"
    summary = train_pool(recipe, 123, out)
    assert summary["early_stopped"] and summary["updates"] == 6
    assert summary["best_update"] == 3 and summary["best_holdout_armse_m"] == 2.0
    with np.load(out / "holdout_summary.npz") as a, np.load(out / "holdout.npz") as b:
        np.testing.assert_array_equal(a["trajectory_rmse_m"], np.sqrt(b["err2_pos"].mean(1)))
        assert np.sqrt(a["mean_err2_by_step"]).mean() == summary["best_holdout_armse_m"]
    assert verify_stop(dict(expected_updates=6), out, summary) == 3
    wrong = dict(summary, best_update=6)
    with pytest.raises(ValueError, match="selection"):
        verify_stop(dict(expected_updates=6), out, wrong)
    # Must not pass off the last epoch before interruption as patience-based early stopping.
    wrong = dict(summary, updates=3, epochs_completed=1)
    with pytest.raises(ValueError):
        verify_stop(dict(expected_updates=6), out, wrong)


def test_training_rejects_development_or_reserve_pools(pool_case):
    root, _, _ = pool_case
    raw = yaml.safe_load((root / "pools.yaml").read_text())
    for kind in ("native", "tune-reserve"):
        cfg = root / kind
        cfg.mkdir()
        raw["pools"]["tiny"]["kind"] = kind
        (cfg / "pools.yaml").write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="kind=tune"):
            load_pool("tiny", cfg)


def test_pool_recipe_contract_and_init_mismatch(pool_case):
    _, recipe, _ = pool_case
    with pytest.raises(ValueError, match="Fixed pool must"):
        load_recipe(RECIPE, ["data.push_prob=0.03"])
    wrong = copy.deepcopy(recipe)
    wrong["net"]["hidden"] = 8
    with pytest.raises(ValueError, match="does not match recipe"):
        initialize(wrong)
    wrong = copy.deepcopy(recipe)
    wrong["init"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-?256"):
        initialize(wrong)


def test_pool_missing_labels_disable_supervision(pool_case, monkeypatch):
    root, recipe, _ = pool_case
    model, data, cell = load_pool("tiny", root)
    import policykf_bench.finetune.pool as pool

    data = {k: v for k, v in data.items() if k in ("z", "x_true", "x0_hat")}
    monkeypatch.setattr(pool, "load_pool", lambda name: (model, data, cell))
    recipe["optim"]["epochs"] = 1
    summary = train_pool(recipe, 123, root / "no-label")
    assert summary["disabled_losses"] == ["label", "reg", "scale"]
    row = json.loads((root / "no-label/train_log.jsonl").read_text())
    assert all(row["train_loss"][k] == 0 for k in ("label", "reg", "scale"))
