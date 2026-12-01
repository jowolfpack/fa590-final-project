"""Shared evaluation functions: identical metrics for all models.

All functions expect a DataFrame with columns DATE, RET (raw return) and a
prediction column. Evaluation always uses the raw RET, never RET_w.
"""

import numpy as np
import pandas as pd

from src.config import TOP_N


def r2_naive(y_true, y_pred, naive: float) -> float:
    """R² against a constant naive prediction instead of the sample mean
    (Gu, Kelly & Xiu 2020). naive = 0 for raw returns, 0.5 for ranks."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - naive) ** 2)


def mse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def rank_ic(df: pd.DataFrame, pred_col: str = "pred", ret_col: str = "RET",
            date_col: str = "DATE") -> pd.Series:
    """Spearman correlation between prediction and realized return, per month."""
    return df.groupby(date_col).apply(
        lambda g: g[pred_col].corr(g[ret_col], method="spearman"), include_groups=False)


def ic_summary(ic: pd.Series) -> dict:
    """Mean monthly rank IC and its t-statistic."""
    return {"mean_ic": ic.mean(),
            "t_stat": ic.mean() / (ic.std() / np.sqrt(ic.count())),
            "months": int(ic.count())}


def top_n_portfolio(df: pd.DataFrame, pred_col: str = "pred", n: int = TOP_N,
                    ret_col: str = "RET", date_col: str = "DATE") -> pd.Series:
    """Monthly return of the equal-weighted portfolio of the n highest predictions."""
    return df.groupby(date_col).apply(
        lambda g: g.nlargest(n, pred_col)[ret_col].mean(), include_groups=False)


def benchmark(df: pd.DataFrame, ret_col: str = "RET", date_col: str = "DATE") -> pd.Series:
    """Monthly return of the equal-weighted portfolio of all stocks."""
    return df.groupby(date_col)[ret_col].mean()


def portfolio_stats(monthly: pd.Series) -> dict:
    """Mean, volatility and Sharpe ratio as defined in the project statement
    (no risk-free rate), monthly and annualized (x12, x sqrt(12))."""
    mean, vol = monthly.mean(), monthly.std()
    return {"mean_m": mean, "vol_m": vol, "sharpe_m": mean / vol,
            "mean_a": 12 * mean, "vol_a": np.sqrt(12) * vol,
            "sharpe_a": np.sqrt(12) * mean / vol,
            "months": int(monthly.count())}


def evaluate(df: pd.DataFrame, pred_col: str = "pred", target_col: str = "target",
             naive: float = 0.5) -> pd.Series:
    """All metrics for one model on one period, as one row for the results table."""
    ic = ic_summary(rank_ic(df, pred_col))
    port = portfolio_stats(top_n_portfolio(df, pred_col))
    bench = portfolio_stats(benchmark(df))
    return pd.Series({
        "R2": r2_naive(df[target_col], df[pred_col], naive),
        "MSE": mse(df[target_col], df[pred_col]),
        "rank_IC": ic["mean_ic"], "IC_t": ic["t_stat"],
        "top100_ret_a": port["mean_a"], "top100_vol_a": port["vol_a"],
        "top100_sharpe_a": port["sharpe_a"],
        "bench_ret_a": bench["mean_a"], "bench_sharpe_a": bench["sharpe_a"],
    })
