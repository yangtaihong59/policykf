"""Fixed-pool training windows; holdout retains native length and default path does not crop."""

from __future__ import annotations

import numpy as np

from policykf_bench.pools import check_forbidden


def training_windows(
    data: dict, cell: dict, indices: np.ndarray, window: dict | None
) -> tuple[dict, np.ndarray | None, dict | None]:
    """Fix one training window per trajectory while preserving each trajectory's original prior error.

    Truth time 0 corresponds to after the first prediction; for start > 0, the prior truth is taken at start - 1.
    No noise is resampled and holdout data is untouched; P0, hidden state, and calibration state initialize as usual.
    """
    if window is None:
        return data, None, None
    length, seed = int(window["length"]), int(window["seed"])
    T = data["z"].shape[1]
    if not 0 < length <= T:
        raise ValueError("Training window length must be within native trajectory length")
    starts = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))).integers(
        0, T - length + 1, len(indices)
    )
    # load_pool already verified the entire tune pool; here we only read initial truth metadata for the same records.
    initial = []
    for i in indices:
        with np.load(check_forbidden(cell["records"][int(i)]["path"]), allow_pickle=False) as a:
            initial.append(a["x0"].reshape(4))
    initial = np.asarray(initial, dtype=np.float64)
    if not np.isfinite(initial).all():
        raise ValueError("Non-finite initial truth value for training window")
    rows = np.asarray(indices)[:, None]
    times = starts[:, None] + np.arange(length)[None, :]
    result = {k: v[rows, times].copy() for k, v in data.items() if k != "x0_hat"}
    prior = data["x_true"][indices, np.maximum(starts - 1, 0)].copy()
    prior[starts == 0] = initial[starts == 0]
    result["x0_hat"] = prior + (data["x0_hat"][indices] - initial)
    lookup = np.full(len(data["z"]), -1, dtype=np.int64)
    lookup[indices] = np.arange(len(indices))
    return (
        result,
        lookup,
        dict(
            length=length,
            seed=seed,
            trajectory_indices=indices.tolist(),
            starts=starts.tolist(),
            holdout_T=T,
            state_reset="original_P0_and_zero_hidden_calibration",
        ),
    )
