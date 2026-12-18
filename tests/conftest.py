"""Shared pytest configuration for PolicyKF.

The ``policykf`` package is imported as an installed distribution (``src/`` layout);
this file never adds ``src/`` to ``sys.path``. Adding the repository root to
``sys.path`` only exposes the ``tests`` helper namespace under ``--import-mode=importlib``
when pytest is invoked from outside the repository.

Tests marked ``@pytest.mark.cuda`` are skipped automatically when
``torch.cuda.is_available()`` is False.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("POLICYKF_REPO", str(_REPO_ROOT))


def pytest_collection_modifyitems(config, items):
    gpu_items = [it for it in items if it.get_closest_marker("cuda")]
    if not gpu_items:
        return
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:
        available = False
    if available:
        return
    skip = pytest.mark.skip(reason="CUDA required: torch.cuda.is_available() is False")
    for it in gpu_items:
        it.add_marker(skip)
