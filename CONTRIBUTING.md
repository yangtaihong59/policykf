# Contributing to PolicyKF

Thank you for your interest in contributing to PolicyKF.

## Development Setup

Python 3.10+ is required. From the repository root:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,tune,bayes]"
```

## Code Quality and Tests

Run all checks from the repository root before opening a pull request:

```bash
# Lint and formatting
ruff check .

# CPU test suite (skips CUDA, PolyNav, and missing release assets automatically)
pytest -m "not cuda" -q

# Standalone C99 library build and parity suite
make -C c
make -C c test

# Static web demo golden and scenario statistics checks (requires Node.js 18+)
node web/tests/check_golden.mjs
node web/tests/check_scenario_stats.mjs
```

## Guidelines

- Keep all code, comments, CLI help strings, error messages, configuration comments, and documentation in English (Chinese translations belong in `README.zh-CN.md` or `web/js/i18n.js`).
- Preserve bit-exact reproducibility for data generators (`src/policykf/datagen/`), reference filter steps (`src/policykf/core/step.py`), and C/Web parity suites.
- Do not commit large data artifacts (> 1 MB), trained checkpoints, or local machine/device configuration files (`device.json`, `hosts.yaml`).
- Follow the repository's `src/` package layout and keep tests under `tests/`.
