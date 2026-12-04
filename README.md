# FA590 Final Project

Stock return prediction with linear models, tree-based models and neural networks.
Report: Overleaf (shared separately).

All notebooks and scripts are in the repo root and are run from there, so all paths are
relative to the repo root (e.g. `data/model.parquet`, `output/nn/`).

## Setup

**1. Clone the repo**

```
git clone https://github.com/jowolfpack/fa590-final-project.git
cd fa590-final-project
```

**2. Create the data folder and download the data**

The data is not on GitHub (too large). Download it from the link in the Final Project
statement on Canvas and put the files into a `data/` folder in the repo:

```
fa590-final-project/
└── data/
    ├── Feature Dictionary.xlsx
    ├── return_predictability_data.csv
    └── return_predictability_data_2009to2021.csv
```

`data/` is in `.gitignore`, so it is never uploaded.

**3. Create the Python environment**

```
conda create -n fa590 python=3.11
conda activate fa590
pip install -r requirements.txt
```

In VS Code, select `fa590` as the kernel for notebooks and as the Python interpreter for
`.py` scripts (Ctrl+Shift+P → *Python: Select Interpreter*).

## Reproducing the results

Run the steps in this order. Notebooks: Restart + Run All. Scripts: `python <script>.py`
in a terminal with `conda activate fa590`.

| Step | File | Output |
|------|------|--------|
| 1 | `01_data_cleaning.ipynb` | `data/clean.parquet`, `data/model.parquet` |
| 2 | `02_eda.ipynb` (plus `johannes_eda.ipynb`, `ruben_eda.ipynb`) | EDA figures in `output/` |
| 3 | `ruben_linear_models.ipynb` | `output/linear/` (OLS, Ridge, Lasso, Elastic Net) |
| 4 | `melody_tree.ipynb` | `output/tree/` (XGBoost, TreeSHAP) |
| 5 | `johannes_nn.ipynb` | `output/nn/` (neural network) |
| 6 | `compare_models.py` | `output/comparison/`: comparison table and figures of all models |
| 7 | `plot_shap.py` | `output/tree/shap_top100_<month>_named.png` |

Steps 3–5 are independent of each other; step 6 needs all three.
Each model notebook writes, per test year, `pred_<model>_<year>.parquet` (out-of-sample) and
`insample_<model>_<year>.parquet` (last 12 training months), plus `tuning.csv` and
`results_<model>.csv`.

Approximate runtimes on a laptop CPU: linear models a few minutes, tree about 45 minutes,
neural network about 1.5 hours. The model notebooks have `QUICK_TEST = True` for a fast dry
run on 10% of the firms.

## Datasets

`01_data_cleaning.ipynb` reads the full CSV and writes two files:

| File | Content | Use for |
|------|---------|---------|
| `data/clean.parquet` | cleaned, **raw** values | EDA only |
| `data/model.parquet` | smallest 20% of stocks by market cap dropped each month, characteristics rank-normalized per month, plus `target` and `mvel1_raw` | **all models** |

**Models always load `model.parquet`**, never `clean.parquet`:

```python
data = pd.read_parquet("data/model.parquet")
```

## Target variable

`model.parquet` contains these return-related columns:

| Column   | Use |
|----------|-----|
| `target` | Monthly percentile of `RET` (0 to 1). **Training target** if `TARGET = "rank"` |
| `RET_w`  | `RET` capped at the per-month 99th percentile. Training target if `TARGET = "RET_w"` |
| `RET`    | Raw next-month return. Used for **evaluation** only (IC, portfolio) |
| `mvel1_raw` | Raw market cap. Only the weight for the value-weighted benchmark, never a feature |

Which target is used is set once in `src/config.py`. Never include any of these in
`features` (`feature_cols()` excludes them automatically).

## Shared code (`src/`)

All models use the same settings and functions, so results are comparable.
Never hard-code these in a notebook.

| File | Content |
|------|---------|
| `config.py` | `VALID_START`, `TEST_START`, `TARGET`, `TOP_N`, `MIN_SIZE_Q`: change values only here |
| `preprocessing.py` | `filter_universe`, `rank_normalize`, `rank_target`, `winsorize_upper`, `feature_cols`, `tuning_split`, `yearly_refits` |
| `evaluation.py` | `evaluate` (R², MSE, rank IC, top-100 portfolio, EW/VW benchmarks), `rank_ic`, `top_n_portfolio`, `plot_cumulative`, `plot_rolling_sharpe` |

Typical model notebook (same setup for all models):

```python
from src.config import TARGET
from src.preprocessing import feature_cols, tuning_split, yearly_refits
from src import evaluation as ev

data = pd.read_parquet("data/model.parquet")   # already rank-normalized
y_col = "target" if TARGET == "rank" else "RET_w"
features = feature_cols(data)

train, valid = tuning_split(data)   # tune once: train < 2010, validate 2010-2014 (rank IC)
for year, train, test in yearly_refits(data):   # refit every year 2015-2021
    model.fit(train[features], train[y_col])
    ...
ev.evaluate(oos, target_col=y_col, naive=0.5 if TARGET == "rank" else 0.0)
```

## Folder structure

| Folder / file | Content                                        |
|---------------|------------------------------------------------|
| `data/`       | Data files (local only, not in git)            |
| `*.ipynb`     | Notebooks, one per person/task (repo root)     |
| `*.py`        | Scripts for the model comparison and figures (repo root) |
| `src/`        | Shared Python functions                        |
| `output/`     | Figures, tables and predictions for the report, one subfolder per model |

## Working together

- Always **pull** before you start working.
- Work in your **own notebook**. Two people editing the same notebook leads to merge
  conflicts that are hard to resolve.
- Code that others need goes into `src/` as a `.py` file.
- Never commit data files or test runs (`QUICK_TEST = True`).
