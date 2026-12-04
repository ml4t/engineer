# ml4t-engineer

[![CI](https://github.com/ml4t/engineer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ml4t/engineer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ml4t-engineer)](https://pypi.org/project/ml4t-engineer/)
[![Python](https://img.shields.io/pypi/pyversions/ml4t-engineer)](https://pypi.org/project/ml4t-engineer/)
[![Downloads](https://static.pepy.tech/badge/ml4t-engineer/month)](https://pepy.tech/project/ml4t-engineer)

Feature engineering, labeling, alternative bars, and leakage-safe datasets for
financial ML.

`ml4t-engineer` provides 136 registry features across 11 categories, path-dependent
and fixed-horizon labeling, activity-based bar sampling, and train-only preprocessing.
The core interface uses Polars DataFrames.

## The ML4T library ecosystem

Six libraries cover one workflow, from raw market data to a strategy running against a
broker. They share the data, artifact, and lifecycle contracts in
[`ml4t-specs`](https://github.com/ml4t/specs), and they are the libraries used throughout
[Machine Learning for Trading, 3rd Edition](https://github.com/stefan-jansen/machine-learning-for-trading).

![The six ML4T libraries arranged as one left-to-right workflow: market data, feature and label
engineering, modeling, signal and strategy evaluation, backtesting, and live deployment](https://raw.githubusercontent.com/ml4t/engineer/00a9e6e216107180a70b7a68cc9de3807610cf33/docs/images/ml4t_ecosystem_workflow_color.png)

| Stage | Library | What it does |
|---|---|---|
| Data | [`ml4t-data`](https://github.com/ml4t/data) | Market data acquisition from 19+ providers behind one interface |
| Signal | `ml4t-engineer` (this repository) | Features, labels, alternative bars, and leakage-safe datasets |
| Models | [`ml4t-models`](https://github.com/ml4t/models) | Finance-native latent factors, SDFs, prediction, and portfolio learning |
| Evaluation | [`ml4t-diagnostic`](https://github.com/ml4t/diagnostic) | Feature validation, strategy diagnostics, and the Deflated Sharpe Ratio |
| Strategy | [`ml4t-backtest`](https://github.com/ml4t/backtest) | Event-driven backtesting with realistic execution |
| Deployment | [`ml4t-live`](https://github.com/ml4t/live) | Live trading with broker integrations and risk checks |

## Installation

Development source supports Python 3.12, 3.13, 3.14, and 3.15 on Linux, macOS, and Windows.
Python 3.15 support and the calendar API below are available in release 0.2.1.
Release 0.1.6 supports Python 3.12-3.14; use its
[version-matched quick start](https://github.com/ml4t/engineer/tree/v0.1.6#quick-start)
instead of passing the new `calendar` argument to that release.

```bash
pip install ml4t-engineer
```

The examples below work with release 0.2.1. To use development changes, run them
from a [source checkout](#development) with `uv sync --no-dev`.

The quick start uses only core dependencies. Optional extras provide TA-Lib validation,
DuckDB and PyArrow storage, market calendars, visualization, statistics, and ML tools:

```bash
pip install "ml4t-engineer[ta]"
pip install "ml4t-engineer[store]"
pip install "ml4t-engineer[calendars]"
pip install "ml4t-engineer[viz]"
pip install "ml4t-engineer[stats]"
pip install "ml4t-engineer[ml]"
```

The development `ta` extra uses TA-Lib 0.8.2 or later in the 0.8 series; its wheels
include the native library. For source builds, follow the
[upstream installation guide](https://github.com/TA-Lib/ta-lib-python#installation).
The core package does not require an external service, credentials, or special hardware.

## Quick Start

<!-- ml4t-exec -->
```python
from datetime import date, timedelta

import polars as pl
from ml4t.engineer import compute_features

close = [100.0 + i * 0.1 + (i % 7) * 0.2 for i in range(100)]
ohlcv = pl.DataFrame(
    {
        "timestamp": [date(2024, 1, 1) + timedelta(days=i) for i in range(100)],
        "open": close,
        "high": [price + 1.0 for price in close],
        "low": [price - 1.0 for price in close],
        "close": close,
        "volume": [100_000 + i * 100 for i in range(100)],
    }
)

features = compute_features(ohlcv, ["rsi", "macd", "atr"], calendar=None)

assert {"rsi", "macd", "atr"} <= set(features.columns)
assert features.height == ohlcv.height
```

`compute_features()` returns the input columns with the requested feature columns
appended. This example explicitly uses observation-row mode with `calendar=None`;
periods count rows, not scheduled sessions or elapsed days. Use the feature registry
to inspect categories and parameters before building larger pipelines.

## Supported Workflows

- Technical, volatility, risk, microstructure, statistical, and ML-oriented features
- Triple-barrier, ATR-barrier, percentile, fixed-horizon, trend-scanning, and meta-labels
- Tick, volume, dollar, imbalance, and run bars
- Train/test splitting with train-only scaling
- Feature metadata search and discovery

See the [documentation](https://www.ml4trading.io/docs/engineer/) for tutorials,
task-oriented guides, explanations, and the API reference. Report defects and request
changes through [GitHub Issues](https://github.com/ml4t/engineer/issues).

## Development

Read [CONTRIBUTING.md](https://github.com/ml4t/engineer/blob/main/CONTRIBUTING.md) before opening
an issue or pull request.

```bash
git clone https://github.com/ml4t/engineer.git
cd engineer
uv sync --dev --extra docs --extra ta --extra store --extra viz
uv run ruff check src/ tests/ examples/ scripts/
uv run ruff format --check src/ tests/ examples/ scripts/
uv run ty check
uv run pytest tests/ -q
uv build
uv run python -c "import ml4t.engineer"
uv run mkdocs build --strict
```

Pull requests must also pass the supported Python and operating-system matrix,
dependency and vulnerability review, clean-wheel installation, documented workflow
tests, and ecosystem qualification.

## Project Information

- [Documentation](https://www.ml4trading.io/docs/engineer/)
- [Contributing](https://github.com/ml4t/engineer/blob/main/CONTRIBUTING.md)
- [Issue tracker](https://github.com/ml4t/engineer/issues)
- [Releases and changelog](https://github.com/ml4t/engineer/releases)
- [License](https://github.com/ml4t/engineer/blob/main/LICENSE)
