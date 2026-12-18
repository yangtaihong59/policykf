"""ctypes wrapper for the C implementation (build/libpolicykf_*.so).

    lib = CLib("fp64")                       # or "fp32", "macs" (MAC-instrumented build)
    x, P, diag = lib.run("AORKF", pack_model(F, H, Q0, R0, P0, x0_hat), z)

Methods: KF | GPB | AORKF | SSMKF-S | SWRKF | ASTF | RSTKF. For GPB, par=(Kp, Kk, L, prune).
Uses author defaults when par=None. All arrays are passed and returned as double.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

BUILD = Path(os.environ.get("POLICYKF_C_BUILD", Path(__file__).resolve().parents[2] / "build"))
METHODS = {"KF": 0, "GPB": 1, "AORKF": 2, "SSMKF-S": 3, "SWRKF": 4, "ASTF": 5, "RSTKF": 6}
NDIAG = 4
GPB1 = (3, 3, 1, 1e-16)
RPRIOR = (5, 5, 4, 1e-16)

_dp = ctypes.POINTER(ctypes.c_double)


def _ptr(a: np.ndarray | None):
    if a is None:
        return None
    assert a.dtype == np.float64 and a.flags["C_CONTIGUOUS"]
    return a.ctypes.data_as(_dp)


def pack_model(F, H, Q0, R0, P0, x0_hat) -> np.ndarray:
    """Pack F16 H8 Q16 R4 P0 16 x0 4 into 64 contiguous float64 values."""
    parts = [np.asarray(a, dtype=np.float64).reshape(-1) for a in (F, H, Q0, R0, P0, x0_hat)]
    out = np.concatenate(parts)
    assert out.shape == (64,)
    return np.ascontiguousarray(out)


class CLib:
    def __init__(self, precision: str = "fp64"):
        self.path = BUILD / f"libpolicykf_{precision}.so"
        self.lib = ctypes.CDLL(str(self.path))
        L = self.lib
        L.policykf_h_real_bytes.restype = ctypes.c_int
        L.policykf_h_work_bytes.restype = ctypes.c_long
        L.policykf_h_work_bytes.argtypes = [ctypes.c_int, _dp, ctypes.c_int, _dp]
        L.policykf_h_state_bytes.restype = ctypes.c_long
        L.policykf_h_state_bytes.argtypes = [ctypes.c_int]
        L.policykf_h_run.restype = ctypes.c_int
        L.policykf_h_run.argtypes = [
            ctypes.c_int,
            _dp,
            ctypes.c_int,
            _dp,
            _dp,
            ctypes.c_int,
            _dp,
            _dp,
            _dp,
            _dp,
            ctypes.c_int,
        ]
        L.policykf_h_step_from.restype = ctypes.c_int
        L.policykf_h_step_from.argtypes = [
            ctypes.c_int,
            _dp,
            ctypes.c_int,
            _dp,
            _dp,
            _dp,
            _dp,
            _dp,
            _dp,
            _dp,
        ]
        L.policykf_h_gpb_bank.restype = ctypes.c_int
        L.policykf_h_gpb_bank.argtypes = [ctypes.c_int, ctypes.c_int, _dp]
        L.policykf_h_macs.restype = ctypes.c_ulonglong
        L.policykf_h_macs_reset.restype = None
        L.policykf_h_policykf_info.restype = ctypes.c_int
        L.policykf_h_policykf_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_long),
        ]
        L.policykf_h_policykf_run.restype = ctypes.c_int
        L.policykf_h_policykf_run.argtypes = [
            ctypes.c_char_p,
            ctypes.c_long,
            _dp,
            _dp,
            ctypes.c_int,
            ctypes.c_int,
            _dp,
            ctypes.c_double,
            _dp,
            _dp,
            _dp,
            _dp,
            _dp,
            _dp,
            ctypes.c_int,
        ]
        if hasattr(L, "policykf_h_policykf_run_guard"):
            L.policykf_h_policykf_run_guard.restype = ctypes.c_int
            L.policykf_h_policykf_run_guard.argtypes = [
                *L.policykf_h_policykf_run.argtypes,
                ctypes.c_double,
            ]
        L.policykf_h_net_eval.restype = ctypes.c_int
        L.policykf_h_net_eval.argtypes = [
            ctypes.c_char_p,
            ctypes.c_long,
            _dp,
            _dp,
            ctypes.c_int,
            _dp,
            _dp,
        ]
        self.real_bytes = L.policykf_h_real_bytes()

    @staticmethod
    def _par(par):
        if par is None:
            return None, 0
        a = np.ascontiguousarray(np.asarray(par, dtype=np.float64))
        return a, int(a.size)

    def work_bytes(self, method: str, model: np.ndarray, par=None) -> int:
        p, n = self._par(par)
        return int(self.lib.policykf_h_work_bytes(METHODS[method], _ptr(p), n, _ptr(model)))

    def state_bytes(self, method: str) -> int:
        return int(self.lib.policykf_h_state_bytes(METHODS[method]))

    def run(self, method: str, model: np.ndarray, z: np.ndarray, par=None, bank=None):
        """Full trajectory: returns x [T,4], P [T,4,4], diag [T,4]."""
        z = np.ascontiguousarray(np.asarray(z, dtype=np.float64).reshape(-1, 2))
        T = z.shape[0]
        x = np.empty((T, 4))
        P = np.empty((T, 16))
        d = np.empty((T, NDIAG))
        p, n = self._par(par)
        b = None if bank is None else np.ascontiguousarray(np.asarray(bank, dtype=np.float64))
        rc = self.lib.policykf_h_run(
            METHODS[method],
            _ptr(p),
            n,
            _ptr(model),
            _ptr(z),
            T,
            _ptr(x),
            _ptr(P),
            _ptr(d),
            _ptr(b),
            0 if b is None else b.shape[0],
        )
        if rc != 0:
            raise RuntimeError(f"policykf_h_run({method}) returned {rc}")
        return x, P.reshape(T, 4, 4), d

    def step_from(self, method: str, model: np.ndarray, x_in, P_in, z, par=None):
        """Teacher-forced single step starting from previous posterior (x_in, P_in)."""
        xi = np.ascontiguousarray(np.asarray(x_in, dtype=np.float64).reshape(4))
        Pi = np.ascontiguousarray(np.asarray(P_in, dtype=np.float64).reshape(16))
        zz = np.ascontiguousarray(np.asarray(z, dtype=np.float64).reshape(2))
        xo = np.empty(4)
        Po = np.empty(16)
        d = np.empty(NDIAG)
        p, n = self._par(par)
        rc = self.lib.policykf_h_step_from(
            METHODS[method],
            _ptr(p),
            n,
            _ptr(model),
            _ptr(xi),
            _ptr(Pi),
            _ptr(zz),
            _ptr(xo),
            _ptr(Po),
            _ptr(d),
        )
        if rc != 0:
            raise RuntimeError(f"policykf_h_step_from({method}) returned {rc}")
        return xo, Po.reshape(4, 4), d

    def gpb_bank(self, Kp: int, Kk: int) -> np.ndarray:
        S = (Kp * Kk + 1) ** 2
        out = np.empty((S, 13))
        n = self.lib.policykf_h_gpb_bank(Kp, Kk, _ptr(out))
        assert n == S
        return out

    def policykf_info(self, blob: bytes) -> dict:
        info = (ctypes.c_long * 8)()
        rc = self.lib.policykf_h_policykf_info(blob, len(blob), info)
        if rc != 0:
            raise RuntimeError(
                f"policykf_h_policykf_info returned {rc}"
                + (
                    ": unsupported blob version, re-export v2 with export_weights.py"
                    if rc == -4
                    else ""
                )
            )
        keys = (
            "hidden",
            "layers",
            "resln",
            "n_params",
            "net_bytes",
            "real_bytes",
            "work_bytes",
            "state_bytes",
        )
        return dict(zip(keys, list(info), strict=True))

    def policykf_run(
        self,
        blob: bytes,
        model: np.ndarray,
        z,
        push_k: int = -1,
        push_dx=(0.0, 0.0),
        push_scale: float = 1.0,
        feats: bool = False,
        hidden: bool = False,
        nh: int = 0,
        legacy_p_ref: bool | None = None,
        influence_cap: float | None = None,
    ) -> dict:
        """PolicyKF full trajectory: x [T,4], P, P_rep [T,4,4], b, lam, alpha, s, log_gamma, log_s [T,2] (optional feat, h)."""
        z = np.ascontiguousarray(np.asarray(z, dtype=np.float64).reshape(-1, 2))
        T = z.shape[0]
        x, P, Pr, o = np.empty((T, 4)), np.empty((T, 16)), np.empty((T, 16)), np.empty((T, 12))
        fe = np.empty((T, 23)) if feats else None
        hs = np.empty((T, nh)) if hidden else None
        dx = np.ascontiguousarray(np.asarray(push_dx, dtype=np.float64).reshape(2))
        if legacy_p_ref is None:
            legacy_p_ref = os.environ.get("POLICYKF_C_LEGACY_P_REF", "0") == "1"
        args = (
            blob,
            len(blob),
            _ptr(model),
            _ptr(z),
            T,
            int(push_k),
            _ptr(dx),
            float(push_scale),
            _ptr(x),
            _ptr(P),
            _ptr(Pr),
            _ptr(o),
            _ptr(fe),
            _ptr(hs),
            int(legacy_p_ref),
        )
        if influence_cap is None:
            rc = self.lib.policykf_h_policykf_run(*args)
        else:
            if not hasattr(self.lib, "policykf_h_policykf_run_guard"):
                raise RuntimeError("This C library build does not support influence_cap")
            rc = self.lib.policykf_h_policykf_run_guard(*args, float(influence_cap))
        if rc != 0:
            raise RuntimeError(f"policykf_h_policykf_run returned {rc}")
        out = dict(
            x=x,
            P=P.reshape(T, 4, 4),
            P_rep=Pr.reshape(T, 4, 4),
            b=o[:, 0:2],
            lam=o[:, 2:4],
            alpha=o[:, 4:6],
            s=o[:, 6:8],
            log_gamma=o[:, 8:10],
            log_s=o[:, 10:12],
        )
        if feats:
            out["feat"] = fe
        if hidden:
            out["h"] = hs
        return out

    def net_eval(self, blob: bytes, feats: np.ndarray, h_in: np.ndarray):
        """Single-step network evaluation (teacher forcing): outs [T,10] (log_lam, log_alpha, db, log_s, log_gamma x2), h_out [T,L*H]."""
        fe = np.ascontiguousarray(np.asarray(feats, dtype=np.float64).reshape(-1, 23))
        T = fe.shape[0]
        hi = np.ascontiguousarray(np.asarray(h_in, dtype=np.float64).reshape(T, -1))
        o, ho = np.empty((T, 10)), np.empty_like(hi)
        rc = self.lib.policykf_h_net_eval(blob, len(blob), _ptr(fe), _ptr(hi), T, _ptr(o), _ptr(ho))
        if rc != 0:
            raise RuntimeError(f"policykf_h_net_eval returned {rc}")
        return o, ho

    def macs(self) -> int:
        return int(self.lib.policykf_h_macs())

    def macs_reset(self) -> None:
        self.lib.policykf_h_macs_reset()


def bank_from_python(bank: dict) -> np.ndarray:
    """Convert prior.build_bank output to C label bank layout (S x 13)."""
    return np.ascontiguousarray(
        np.concatenate([bank["sq"], bank["sr"], bank["lp"], bank["lw0"][:, None]], axis=1)
    )
