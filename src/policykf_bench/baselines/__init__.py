"""Python ports of robust/adaptive Kalman filter baselines.

Unified interface ``xxx_run(model, z [B,T,nz], x0_hat [B,nx], **params) -> BaselineResult``;
single-step functions keep the original MATLAB names (kf, hkf, ssmkf_1, new_ssmkf_1, aorkf,
new_stkf, apivbkf_1, ivbkf, swrkf, ssmkf_2) for line-by-line verification. See ``_common`` for
time and shape conventions.
"""

from __future__ import annotations

from policykf_bench.baselines._common import BaselineResult
from policykf_bench.baselines.aorkf import aorkf_run
from policykf_bench.baselines.gsm import (
    gsm_run,
    sl_ghsst_run,
    sl_ghvg_run,
    st_ghsst_run,
    st_ghvg_run,
    vg_ghsst_run,
    vg_ghvg_run,
)
from policykf_bench.baselines.huber import hkf_run
from policykf_bench.baselines.ivbkf import ivbkf_run
from policykf_bench.baselines.kf import kf_oracle_run, kf_run, oracle_QR
from policykf_bench.baselines.modelbased import mckf_run, nuv_am_run, nuv_em_run
from policykf_bench.baselines.rstkf import apivbkf_run, rstkf_fixed_run
from policykf_bench.baselines.ssmkf import new_ssmkf_1_run, ssmkf_1_run
from policykf_bench.baselines.ssmkf_multi import ssmkf_2_run
from policykf_bench.baselines.stkf import apivbkf_1_run, new_stkf_run
from policykf_bench.baselines.stkf_yh12 import mixture_stkf_run, stkf_yh12_run
from policykf_bench.baselines.swrkf import swrkf_run
from policykf_bench.baselines.vakf import swvakf_run, vbakf_pr_run

# Baseline registry (name -> full-sequence runner, all using published defaults)
BASELINES = {
    "KF-nominal": kf_run,
    "Huber-KF": hkf_run,
    "SSMKF": ssmkf_1_run,
    "SSMKF-S": new_ssmkf_1_run,
    "AORKF": aorkf_run,
    "new_stkf": new_stkf_run,
    "ASTF": new_stkf_run,
    "RSTKF": apivbkf_1_run,
    "RSTKF@YH10": apivbkf_1_run,
    "RSTKF@YH07": apivbkf_run,
    "RSTKF_adaptive": apivbkf_run,
    "RSTKF_fixed": rstkf_fixed_run,
    "STKF": stkf_yh12_run,
    "mixture_STKF": mixture_stkf_run,
    "IVBKF": ivbkf_run,
    "VBAKF-PR": vbakf_pr_run,
    "SWVAKF": swvakf_run,
    "SWRKF": swrkf_run,
    "SSMKF-multi": ssmkf_2_run,
    "MORKF": ssmkf_2_run,
    "NUV-OIKF": nuv_am_run,
    "NUV-OIKF-EM": nuv_em_run,
    "MCKF": mckf_run,
    "sl_ghsst": sl_ghsst_run,
    "sl_ghvg": sl_ghvg_run,
    "st_ghsst": st_ghsst_run,
    "st_ghvg": st_ghvg_run,
    "vg_ghsst": vg_ghsst_run,
    "vg_ghvg": vg_ghvg_run,
}

__all__ = [
    "BASELINES",
    "BaselineResult",
    "aorkf_run",
    "apivbkf_1_run",
    "apivbkf_run",
    "gsm_run",
    "hkf_run",
    "ivbkf_run",
    "kf_oracle_run",
    "kf_run",
    "mckf_run",
    "mixture_stkf_run",
    "new_ssmkf_1_run",
    "new_stkf_run",
    "nuv_am_run",
    "nuv_em_run",
    "oracle_QR",
    "rstkf_fixed_run",
    "sl_ghsst_run",
    "sl_ghvg_run",
    "ssmkf_1_run",
    "ssmkf_2_run",
    "st_ghsst_run",
    "st_ghvg_run",
    "stkf_yh12_run",
    "swrkf_run",
    "swvakf_run",
    "vbakf_pr_run",
    "vg_ghsst_run",
    "vg_ghvg_run",
]
