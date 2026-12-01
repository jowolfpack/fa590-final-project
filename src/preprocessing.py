"""Shared preprocessing functions for the FA590 final project."""

import pandas as pd


def winsorize_upper(df: pd.DataFrame, col: str = "RET", q: float = 0.99,
                    date_col: str = "DATE") -> pd.Series:
    """Cap `col` at its per-month q-quantile (upper tail only).

    The lower tail is not clipped: returns are bounded at -100%.
    Per-month quantiles use only same-month data, so there is no look-ahead.
    Use the result as the TRAINING target only; evaluate on the raw `col`.
    """
    cap = df.groupby(date_col)[col].transform(lambda r: r.quantile(q))
    return df[col].clip(upper=cap)
