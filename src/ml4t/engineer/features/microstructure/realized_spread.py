import polars as pl

from ml4t.engineer.core.decorators import feature
from ml4t.engineer.core.validation import (
    validate_window,
)


@feature(
    name="realized_spread",
    category="microstructure",
    description="Rolling close-to-range midpoint displacement as a fraction of the midpoint",
    normalized=False,
    formula="",
    ta_lib_compatible=False,
)
def realized_spread(
    high: pl.Expr | str,
    low: pl.Expr | str,
    close: pl.Expr | str,
    period: int = 20,
) -> pl.Expr:
    """Measure how far each close is from its bar's high-low midpoint.

    For each bar, compute `2 * abs(close - midpoint) / midpoint`, where
    `midpoint = (high + low) / 2`, then take the rolling mean.
    The legacy name is retained for compatibility. Use this feature for
    OHLC price displacement. Realized bid-ask spread requires signed
    trades and quote midpoints observed after execution.

    Parameters
    ----------
    high, low, close : pl.Expr | str
        Price columns
    period : int, default 20
        Rolling window period

    Returns
    -------
    pl.Expr
        Dimensionless rolling average of the relative displacement

    Raises
    ------
    ValueError
        If period is not positive
    TypeError
        If period is not an integer
    """
    # Validate inputs
    validate_window(period, min_window=1, name="period")

    high = pl.col(high) if isinstance(high, str) else high
    low = pl.col(low) if isinstance(low, str) else low
    close = pl.col(close) if isinstance(close, str) else close

    midpoint = (high + low) / 2
    displacement = 2 * (close - midpoint).abs() / midpoint
    return displacement.rolling_mean(period)
