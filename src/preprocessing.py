"""Shared preprocessing functions for the FA590 final project."""

import pandas as pd

from src.config import HELPER_COLS, ID_COLS, MIN_SIZE_Q, RETURN_COLS, TEST_START, VALID_START


def winsorize_upper(df: pd.DataFrame, col: str = "RET", q: float = 0.99,
                    date_col: str = "DATE") -> pd.Series:
    """Cap `col` at its per-month q-quantile (upper tail only).

    The lower tail is not clipped: returns are bounded at -100%.
    Per-month quantiles use only same-month data, so there is no look-ahead.
    Use the result as the TRAINING target only; evaluate on the raw `col`.
    """
    cap = df.groupby(date_col)[col].transform(lambda r: r.quantile(q))
    return df[col].clip(upper=cap)


def filter_universe(df: pd.DataFrame, q: float = MIN_SIZE_Q, size_col: str = "mvel1",
                    date_col: str = "DATE") -> pd.DataFrame:
    """Drop the smallest q share of stocks by market cap in each month (micro-caps).

    Must be applied to RAW mvel1, i.e. before rank_normalize. mvel1 is the previous
    month's market cap, so the filter uses no future information.
    """
    cutoff = df.groupby(date_col)[size_col].transform(lambda s: s.quantile(q))
    return df[df[size_col] > cutoff].reset_index(drop=True)


def char_cols(df: pd.DataFrame) -> list[str]:
    """The 94 firm characteristics (everything except ids, returns, macro and sic2)."""
    return [c for c in df.columns
            if c not in ID_COLS + RETURN_COLS + HELPER_COLS
            and not c.startswith(("macro_", "sic2_"))]


def feature_cols(df: pd.DataFrame) -> list[str]:
    """All model inputs: characteristics + macro variables + sic2 dummies."""
    return [c for c in df.columns if c not in ID_COLS + RETURN_COLS + HELPER_COLS]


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


def tuning_split(df: pd.DataFrame, date_col: str = "DATE"):
    """One-time tuning split: (train: before VALID_START, validation: VALID_START..TEST_START)."""
    d = df[date_col]
    train = df[d < pd.Timestamp(VALID_START)]
    valid = df[(d >= pd.Timestamp(VALID_START)) & (d < pd.Timestamp(TEST_START))]
    return train, valid


def yearly_refits(df: pd.DataFrame, date_col: str = "DATE"):
    """Yield (year, train, test) for every test year: train = all data before the year
    (expanding window), test = that year's months. Usage:

        preds = []
        for year, train, test in yearly_refits(data):
            model.fit(train[features], train[y_col])
            preds.append(test.assign(pred=model.predict(test[features])))
        test_all = pd.concat(preds)
    """
    d = df[date_col]
    for year in range(pd.Timestamp(TEST_START).year, d.max().year + 1):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        yield year, df[d < start], df[(d >= start) & (d < end)]
