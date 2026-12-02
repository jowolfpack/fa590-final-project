"""Shared evaluation functions: identical metrics for all models.

All functions expect a DataFrame with columns DATE, RET (raw return) and a
prediction column. Evaluation always uses the raw RET, never RET_w.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import TOP_N, WEIGHT_COL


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


def benchmark_vw(df: pd.DataFrame, weight_col: str = WEIGHT_COL, ret_col: str = "RET",
                 date_col: str = "DATE") -> pd.Series:
    """Monthly return of the value-weighted portfolio of all stocks
    (weights: previous month's raw market cap)."""
    w = df[weight_col]
    return (df[ret_col] * w).groupby(df[date_col]).sum() / w.groupby(df[date_col]).sum()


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
    """All metrics for one model on one period, as one row for the results table.

    R2, MSE and rank IC use ALL stocks in df; the portfolio metrics use the top 100.
    Call it once on test predictions (out-of-sample) and once on predictions for the
    training data (in-sample) to show the gap.
    """
    ic = ic_summary(rank_ic(df, pred_col))
    port_r = top_n_portfolio(df, pred_col)
    port = portfolio_stats(port_r)
    ew = portfolio_stats(benchmark(df))
    vw = portfolio_stats(benchmark_vw(df))
    return pd.Series({
        "R2": r2_naive(df[target_col], df[pred_col], naive),
        "MSE": mse(df[target_col], df[pred_col]),
        "rank_IC": ic["mean_ic"], "IC_t": ic["t_stat"],
        "top100_ret_a": port["mean_a"], "top100_vol_a": port["vol_a"],
        "top100_sharpe_a": port["sharpe_a"],
        "top100_max_dd": max_drawdown(port_r)["max_dd"],
        "bench_ew_ret_a": ew["mean_a"], "bench_ew_sharpe_a": ew["sharpe_a"],
        "bench_vw_ret_a": vw["mean_a"], "bench_vw_sharpe_a": vw["sharpe_a"],
    })


def drawdown(monthly: pd.Series) -> pd.Series:
    """Drawdown in every month: drop of the cumulative value from its previous peak (<= 0)."""
    value = (1 + monthly).cumprod()
    return value / value.cummax() - 1


def max_drawdown(monthly: pd.Series) -> dict:
    """Largest peak-to-trough drop, with the month of the peak and of the trough."""
    dd = drawdown(monthly)
    trough = dd.idxmin()
    peak = (1 + monthly).cumprod().loc[:trough].idxmax()
    return {"max_dd": dd.min(), "peak": peak, "trough": trough}


def rolling_sharpe(monthly: pd.Series, window: int = 12) -> pd.Series:
    """Rolling Sharpe ratio (annualized, no risk-free rate) over `window` months."""
    r = monthly.rolling(window)
    return np.sqrt(12) * r.mean() / r.std()


def plot_cumulative(series: dict[str, pd.Series], title: str = "Growth of $1",
                    path: str | None = None):
    """Cumulative return ("growth of $1") of several monthly return series.
    Dots mark the peak and trough of each series' maximum drawdown.

    series: {"label": monthly returns}, e.g.
        {"Linear": top_n_portfolio(test_lin), "Tree": top_n_portfolio(test_tree),
         "Equal-weighted": benchmark(test), "Value-weighted": benchmark_vw(test)}
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, r in series.items():
        value = (1 + r).cumprod()
        line, = ax.plot(value, label=f"{label} (max DD {max_drawdown(r)['max_dd']:.0%})")
        mdd = max_drawdown(r)
        ax.plot([mdd["peak"], mdd["trough"]], [value[mdd["peak"]], value[mdd["trough"]]],
                "o", color=line.get_color(), markersize=4)
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value of $1 invested (log scale)")
    ax.set_title(title)
    ax.legend()
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_rolling_sharpe(series: dict[str, pd.Series], window: int = 12,
                        title: str = "Rolling 12-month Sharpe ratio", path: str | None = None):
    """Rolling Sharpe ratio of several monthly return series, same input as plot_cumulative."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, r in series.items():
        ax.plot(rolling_sharpe(r, window), label=label)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe ratio (annualized)")
    ax.set_title(title)
    ax.legend()
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig, ax
