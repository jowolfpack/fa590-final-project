# FA590 Final Project

Stock return prediction with linear models, tree-based models and neural networks.
Report: Overleaf (shared separately).

always use the model.parquet for training the model
-> run the 01_data_cleaning
-> prior: download data and put in data folder
and the clean.parquet is just for EDA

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

**4. Create the datasets**

Run `notebooks/01_data_cleaning.ipynb` once (Restart + Run All). It reads the full CSV and
writes two files:

| File | Content | Use for |
|------|---------|---------|
| `data/clean.parquet` | cleaned, **raw** values | EDA only |
| `data/model.parquet` | smallest 20% of stocks by market cap dropped each month, characteristics rank-normalized per month, plus `target` and `mvel1_raw` | **all models** |

**Models always load `model.parquet`**, never `clean.parquet`:

```python
data = pd.read_parquet("../data/model.parquet")
```

## Target variable

`model.parquet` contains three return-related columns:

| Column   | Use |
|----------|-----|
| `target` | Monthly percentile of `RET` (0 to 1). **Training target** if `TARGET = "rank"` |
| `RET_w`  | `RET` capped at the per-month 99th percentile. Training target if `TARGET = "RET_w"` |
| `RET`    | Raw next-month return. Used for **evaluation** only (IC, portfolio) |
| `mvel1_raw` | Raw market cap. Only the weight for the value-weighted benchmark, never a feature |

Which target is used is set once in `src/config.py`. Never include any of the three in
`features` (`feature_cols()` excludes them automatically).

## Shared code (`src/`)

All models use the same settings and functions, so results are comparable.
Never hard-code these in a notebook.

| File | Content |
|------|---------|
| `config.py` | `TEST_START`, `TARGET`, `TOP_N`: change values only here |
| `preprocessing.py` | `filter_universe`, `rank_normalize`, `rank_target`, `split_test`, `feature_cols`, `winsorize_upper` |
| `evaluation.py` | `evaluate` (R², MSE, rank IC, top-100 portfolio, EW/VW benchmarks), `plot_cumulative` |

Typical model notebook:

```python
import sys; sys.path.insert(0, "..")
from src.config import TARGET
from src.preprocessing import split_test, feature_cols
from src.evaluation import evaluate

data = pd.read_parquet("../data/model.parquet")   # already rank-normalized
y_col = "target" if TARGET == "rank" else "RET_w"
features = feature_cols(data)

pre_test, test = split_test(data)          # pre_test: free for train/validation
# ... fit on pre_test[features] -> pre_test[y_col], tune on validation rank IC ...
test["pred"] = model.predict(test[features])
evaluate(test, target_col=y_col, naive=0.5 if TARGET == "rank" else 0.0)
```

## Folder structure

| Folder       | Content                                        |
|--------------|------------------------------------------------|
| `data/`      | Data files (local only, not in git)            |
| `notebooks/` | Jupyter notebooks, one per person/task         |
| `src/`       | Shared Python functions (`.py`)                |
| `output/`    | Figures and tables for the report              |

## Working together

- Always **pull** before you start working.
- Work in your **own notebook**, e.g. `notebooks/melody_eda.ipynb`. Two people editing the
  same notebook leads to merge conflicts that are hard to resolve.
- Code that others need goes into `src/` as a `.py` file.
- Never commit data files.
