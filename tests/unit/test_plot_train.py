"""Training progress line and plot-train on small fake train_log.jsonl files."""

from __future__ import annotations

import builtins
import json

import numpy as np
import pytest

from policykf.__main__ import main as cli
from policykf.train import plot
from policykf.train.loop import mean_val_rmse, progress_line


def _row(epoch: int, train: float, val: float, rmse: tuple[float, ...]) -> dict:
    fams = {
        f"F{i}": {"n": 4, "rmse_pos_median_m": r, "rmse_pos_mean_m": 2 * r}
        for i, r in enumerate(rmse)
    }
    return {
        "epoch": epoch,
        "updates": 2 * epoch,
        "lr": 1e-3,
        "train_loss": {"total": train},
        "val": {"loss": {"total": val}, "per_family": fams},
        "sec_per_update": 0.5,
    }


def _write_run(path, n: int, scale: float = 1.0):
    path.mkdir()
    rows = [_row(e, scale * 1000 / e, scale * 900 / e, (10 / e, 20 / e)) for e in range(1, n + 1)]
    (path / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_progress_line_format():
    row = _row(5, 9686.4, 9667.2, (10.0, 20.4))
    assert mean_val_rmse(row) == pytest.approx(15.2)
    line = progress_line(row, 200, 15.1, 5 * 15.0)
    assert line == (
        "epoch 5/200 | train 9686 | val 9667 | val pos RMSE 15.2 m | 15.1 s/epoch | ETA 49 min"
    )
    assert progress_line(_row(3, 1, 1, (1.0,)), 3, 2.0, 6.0).endswith("ETA 0 s")


def test_read_log(tmp_path):
    _write_run(tmp_path / "run", 4)
    log = plot.read_log(tmp_path / "run")
    np.testing.assert_array_equal(log["epoch"], [1, 2, 3, 4])
    np.testing.assert_allclose(log["val"], [900, 450, 300, 225])
    np.testing.assert_allclose(log["rmse"], [15, 7.5, 5, 3.75])


def test_plot_train_cli_overlays_runs(tmp_path):
    pytest.importorskip("matplotlib")
    _write_run(tmp_path / "a", 20)
    _write_run(tmp_path / "b", 12, scale=1.1)
    out = tmp_path / "fig" / "curves.png"
    assert cli(["plot-train", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_train_missing_matplotlib(tmp_path, monkeypatch):
    _write_run(tmp_path / "a", 3)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit) as exc:
        plot.main([str(tmp_path / "a"), "--out", str(tmp_path / "x.png")])
    assert 'pip install "policykf[plot]"' in str(exc.value)
    assert not (tmp_path / "x.png").exists()


def test_cli_usage_lists_plot_train(capsys):
    assert cli([]) == 2
    assert "plot-train" in capsys.readouterr().err
