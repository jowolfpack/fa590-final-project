"""Shared settings for all models. Change values HERE only, never in notebooks."""

# First month of the common test period. Never train, tune or look at results before this
# date's final evaluation. Placeholder until confirmed by the lecturer.
TEST_START = "2010-01-01"

# Training target: "rank" (monthly percentile of RET, see preprocessing.rank_target)
# or "RET_w" (winsorized raw return). Placeholder until confirmed by the lecturer.
TARGET = "rank"

# Number of stocks in the long-only portfolio (project statement).
TOP_N = 100

ID_COLS = ["permno", "DATE"]
RETURN_COLS = ["RET", "RET_w"]
