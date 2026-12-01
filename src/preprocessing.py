"""Shared preprocessing functions for the FA590 final project."""

import pandas as pd

from src.config import ID_COLS, RETURN_COLS, TEST_START


def winsorize_upper(df: pd.DataFrame, col: str = "RET", q: float = 0.99,
                    date_col: str = "DATE") -> pd.Series:
    """Cap `col` at its per-month q-quantile (upper tail only).

    The lower tail is not clipped: returns are bounded at -100%.
    Per-month quantiles use only same-month data, so there is no look-ahead.
    Use the result as the TRAINING target only; evaluate on the raw `col`.
    """
    cap = df.groupby(date_col)[col].transform(lambda r: r.quantile(q))
    return df[col].clip(upper=cap)


def char_cols(df: pd.DataFrame) -> list[str]:
    """The 94 firm characteristics (everything except ids, returns, macro and sic2)."""
    return [c for c in df.columns
            if c not in ID_COLS + RETURN_COLS
            and not c.startswith(("macro_", "sic2_"))]


def feature_cols(df: pd.DataFrame) -> list[str]:
    """All model inputs: characteristics + macro variables + sic2 dummies."""
    return [c for c in df.columns if c not in ID_COLS + RETURN_COLS + ["target"]]


def _monthly_percentile(df: pd.DataFrame, col: str, date_col: str) -> pd.Series:
    """Percentile of `col` within each month, in (0, 1). Ties get the average rank."""
    g = df.groupby(date_col)[col]
    return (g.rank(method="average") - 0.5) / g.transform("count")


def rank_normalize(df: pd.DataFrame, cols: list[str] | None = None,
                   date_col: str = "DATE") -> pd.DataFrame:
    """Rank-normalize the characteristics within each month to (-1, 1). Works in place.

    Uses only same-month data, so there is no look-ahead. Median-filled values
    and characteristics that are constant in a month end up close to 0.
    Processes one column at a time to keep memory low.
    """
    cols = char_cols(df) if cols is None else cols
    for c in cols:
        df[c] = (2 * _monthly_percentile(df, c, date_col) - 1).astype("float32")
    return df


def rank_target(df: pd.DataFrame, col: str = "RET", date_col: str = "DATE") -> pd.Series:
    """Training target: percentile of the return within each month, in (0, 1)."""
    return _monthly_percentile(df, col, date_col).astype("float32")


def split_test(df: pd.DataFrame, test_start: str = TEST_START,
               date_col: str = "DATE") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (everything before the test period, test period).

    The first part is free for training and validation; the test part is only
    used for the final evaluation.
    """
    is_test = df[date_col] >= pd.Timestamp(test_start)
    return df[~is_test], df[is_test]
