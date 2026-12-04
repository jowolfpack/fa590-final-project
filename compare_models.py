"""Compare all models out-of-sample: growth of $1 and rolling 12-month Sharpe ratio.

Loads every output/<model>/pred_<model>_<year>.parquet it finds, adds an
equal-weight ensemble of the tree and the neural network (average of their
monthly percentile ranks, fixed 50/50 weights, not tuned), and plots them
against the equal- and value-weighted benchmarks. Run from the repo root:  python compare_models.py
"""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from src import evaluation as ev

OUT = Path("output/comparison")
OUT.mkdir(parents=True, exist_ok=True)

# model folder -> label; models without prediction files are skipped
MODELS = {"linear": "Linear", "tree": "XGBoost", "nn": "Neural net"}
COLORS = {"Linear": "#6a4ce2", "XGBoost": "#00b894", "Neural net": "#257de0",
          "Ensemble": "#f47230"}
BENCH_STYLE = {"Equal-weighted": dict(color="#666666", ls="-"),
               "Value-weighted": dict(color="#666666", ls="--")}


def load(model):
    files = sorted(glob.glob(f"output/{model}/pred_{model}_*.parquet"))
    if not files:
        return None
    return pd.concat(map(pd.read_parquet, files), ignore_index=True)


preds = {label: df for m, label in MODELS.items() if (df := load(m)) is not None}
print("models found:", list(preds))

# common panel of (permno, DATE) so all models are compared on the same stocks
base = None
for label, df in preds.items():
    part = df[["permno", "DATE", "RET", "mvel1_raw", "pred"]].rename(columns={"pred": label})
    base = part if base is None else base.merge(part[["permno", "DATE", label]],
                                                on=["permno", "DATE"])

# ensemble of the two nonlinear models only (decided before adding the linear model)
ENSEMBLE_OF = ["XGBoost", "Neural net"]
labels = list(preds)
if all(m in labels for m in ENSEMBLE_OF):
    ranks = base.groupby("DATE")[ENSEMBLE_OF].rank(pct=True)
    base["Ensemble"] = ranks.mean(axis=1)
    labels.append("Ensemble")

series = {lab: ev.top_n_portfolio(base, pred_col=lab) for lab in labels}
series["Equal-weighted"] = ev.benchmark(base)
series["Value-weighted"] = ev.benchmark_vw(base)

# summary table
rows = {}
for lab, r in series.items():
    s = ev.portfolio_stats(r)
    row = {"ret_a": s["mean_a"], "vol_a": s["vol_a"], "sharpe_a": s["sharpe_a"],
           "max_dd": ev.max_drawdown(r)["max_dd"]}
    if lab in labels:
        row["rank_IC"] = ev.rank_ic(base, pred_col=lab).mean()
    rows[lab] = row
table = pd.DataFrame(rows).T
table.to_csv(OUT / "comparison_oos.csv")
print(table.round(3))

# figure: two stacked panels, shared x-axis
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})

# two separate figures with identical width, margins and x-range, so they line up
# when placed above each other in the report; no titles (the caption says it)
XLIM = (pd.Timestamp("2014-12-01"), pd.Timestamp("2022-01-31"))
MARGINS = dict(left=0.11, right=0.90)


def style(lab):
    if lab in BENCH_STYLE:
        return dict(**BENCH_STYLE[lab], lw=1.5)
    return dict(color=COLORS[lab], ls="-", lw=2)


def finish(fig, ax, name):
    ax.set_xlim(*XLIM)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_xlabel("Date")
    ax.legend(frameon=False, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=13, handlelength=1.8, columnspacing=1.2)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    print("saved", OUT / f"{name}.png")


# growth of $1
fig, ax = plt.subplots(figsize=(9, 4.8))
fig.subplots_adjust(bottom=0.12, top=0.85, **MARGINS)
ends = {}
for lab, r in series.items():
    value = (1 + r).cumprod()
    ax.plot(value.index, value, label=lab, **style(lab))
    ends[lab] = (value.index[-1], value.iloc[-1])

# end-value labels, pushed apart (in log space) where they would overlap
MIN_GAP = 0.05                       # minimum distance in log10 units
order = sorted(ends, key=lambda k: ends[k][1])
pos = {}
for k in order:
    y = np.log10(ends[k][1])
    if pos and y - max(pos.values()) < MIN_GAP:
        y = max(pos.values()) + MIN_GAP
    pos[k] = y
for k, (x, v) in ends.items():
    ax.annotate(f"${v:.2f}", (x, v), xytext=(x + pd.Timedelta(days=20), 10 ** pos[k]), textcoords="data",
                ha="left", va="center", fontsize=10, color="#191919")
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.75, 1, 1.5, 2, 3, 4, 6, 8]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
ax.yaxis.set_minor_locator(NullLocator())
ax.axhline(1, color="#bbbbbb", lw=0.8, zorder=0)
ax.set_ylabel("Value of $1 (log scale)")
finish(fig, ax, "all_models_cumulative")

# rolling 12-month Sharpe ratio
fig, ax = plt.subplots(figsize=(9, 3.8))
fig.subplots_adjust(bottom=0.15, top=0.81, **MARGINS)
for lab, r in series.items():
    ax.plot(r.index, ev.rolling_sharpe(r), label=lab, **style(lab))
ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
ax.set_ylabel("Rolling 12-month Sharpe\n(annualized)")
finish(fig, ax, "all_models_rolling_sharpe")
