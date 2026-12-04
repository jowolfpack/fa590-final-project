"""Readable TreeSHAP bar chart for the report: full feature names with the
abbreviation in brackets, macro variables shown in gray.

Reads output/tree/shap_top100_<yyyymm>.csv (written by melody_tree.ipynb) and
saves output/tree/shap_top100_<yyyymm>_named.png. Run from the repo root:
    python plot_shap.py
"""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

N_SHOW = 20
NAMES = {  # short versions of the descriptions in data/Feature Dictionary.xlsx
    "macro_tms": "Term spread",
    "retvol": "Return volatility",
    "idiovol": "Idiosyncratic volatility",
    "baspread": "Bid-ask spread",
    "mom12m": "12-month momentum",
    "mom1m": "1-month momentum",
    "macro_svar": "S&P 500 stock variance",
    "maxret": "Maximum daily return",
    "beta": "Beta",
    "macro_tbl": "3-month T-bill rate",
    "chmom": "Change in 6-month momentum",
    "std_turn": "Volatility of share turnover",
    "betasq": "Beta squared",
    "turn": "Share turnover",
    "zerotrade": "Zero trading days",
    "sp": "Sales to price",
    "sin": "Sin stocks",
    "ill": "Illiquidity",
    "macro_dp": "S&P 500 dividend-price ratio",
    "roic": "Return on invested capital",
}
COLOR_CHAR, COLOR_MACRO, COLOR_REST = "#00a07f", "#9a9a9a", "#d0d0d0"

path = sorted(glob.glob("output/tree/shap_top100_*.csv"))[-1]
shap = pd.read_csv(path)
imp = (shap.drop(columns=["permno", "DATE", "pred"]).abs().mean()
       .sort_values(ascending=False))
top, rest = imp.iloc[:N_SHOW], imp.iloc[N_SHOW:]

labels = [f"{NAMES.get(f, f)} ({f})" for f in top.index]
labels.append(f"Sum of {len(rest)} other features")
values = list(top.values) + [rest.sum()]
colors = [COLOR_MACRO if f.startswith("macro_") else COLOR_CHAR for f in top.index]
colors.append(COLOR_REST)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 7))
y = range(len(values))[::-1]
ax.barh(list(y), values, color=colors, height=0.7)
ax.set_yticks(list(y), labels)
for yi, v in zip(y, values):
    ax.annotate(f"{v:.4f}", (v, yi), xytext=(3, 0), textcoords="offset points",
                va="center", fontsize=8, color="#191919")
ax.set_xlabel("Mean |SHAP value| (contribution to the predicted rank)")
ax.set_xlim(0, max(values) * 1.12)
ax.grid(axis="x", color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(color=COLOR_CHAR, label="Firm characteristic"),
                   Patch(color=COLOR_MACRO, label="Macro variable (same for all stocks in a month)")],
          frameon=False, loc="center right")

out = Path(path).with_name(Path(path).stem + "_named.png")
fig.tight_layout()
fig.savefig(out, dpi=300)
print("saved", out)
