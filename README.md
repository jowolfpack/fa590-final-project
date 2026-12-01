# FA590 Final Project

Stock return prediction with linear models, tree-based models and neural networks.
Report: Overleaf (shared separately).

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

**4. Create the cleaned dataset**

Run `notebooks/01_data_cleaning.ipynb` once (Restart + Run All). It reads the full CSV and
writes `data/clean.parquet`. All other notebooks load this file:

```python
data = pd.read_parquet("../data/clean.parquet")
```

## Target variable

`clean.parquet` contains two return columns:

| Column  | Use                                                              |
|---------|------------------------------------------------------------------|
| `RET`   | Raw next-month return. Use for **evaluation** (R², IC, portfolio) |
| `RET_w` | `RET` capped at the per-month 99th percentile (upper tail only). Use **only as `y` in training** |

```python
X_train, y_train = train[features], train["RET_w"]   # fit on winsorized
X_test,  y_test  = test[features],  test["RET"]      # evaluate on raw
```

Never include `RET` or `RET_w` in `features`. `RET_w` is created in `01_data_cleaning.ipynb`
with `src.preprocessing.winsorize_upper`.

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
