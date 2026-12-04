"""Shared settings for all models. Change values HERE only, never in notebooks."""

# Experiment setup (report Section 3.3): expanding window.
# Tuning (once): train on all data before VALID_START, validate VALID_START..TEST_START.
# Test: TEST_START..end of data, refit every year on all data before that year.
VALID_START = "2010-01-01"
TEST_START = "2015-01-01"

# Training target: "rank" (monthly percentile of RET, see preprocessing.rank_target)
# or "RET_w" (winsorized raw return).
TARGET = "rank"

# Type of returns to be predicted by the linear models: "RET" (raw returns) or "RET_w" (winsorized returns).
RETURNS = "RET"

# Number of stocks in the long-only portfolio (project statement).
TOP_N = 100

# Investable universe: each month, the smallest MIN_SIZE_Q share of stocks by (raw) market
# cap is dropped BEFORE ranking, so models only learn rankings among tradable stocks.
MIN_SIZE_Q = 0.2

ID_COLS = ["permno", "DATE"]
RETURN_COLS = ["RET", "RET_w"]
HELPER_COLS = ["target", "pred", "mvel1_raw"]   # never features
# mvel1_raw: raw market cap (thousands of $), kept in model.parquet as weight for the
# value-weighted benchmark, since mvel1 itself is rank-normalized there.
WEIGHT_COL = "mvel1_raw"
