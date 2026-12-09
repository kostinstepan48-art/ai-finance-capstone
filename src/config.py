"""Project-wide settings. Change dates/paths here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

SEED = 42

# --- Sample design --------------------------------------------------------
# Only 36-month loans issued up to the end of 2015 have all matured by the
# end of the LendingClub file (2018Q4). Using later vintages would keep only
# loans that finished early, which over-represents defaults (censoring bias).
TERM_MONTHS = 36
START_DATE = "2009-01-01"   # 2007-08 vintages are tiny and pre-date the current credit policy
TRAIN_END = "2013-12-31"    # train: 2009-2013
VAL_END = "2014-12-31"      # validation: 2014 (early stopping, bandit warm start)
TEST_END = "2015-12-31"     # test: 2015 (out-of-time, never touched during fitting)

# Approval rates at which the investment strategies are compared
APPROVAL_RATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
HEADLINE_RATE = 0.5          # approval rate used for the headline number and bootstrap
CAPITAL = 100_000_000        # "per $100m lent" for the economic-value statement

# --- Costs -------------------------------------------------------------------
# LendingClub charged investors a servicing fee of 1% of every borrower payment received.
# All portfolio returns are reported net of it (this is the investor's transaction cost).
SERVICE_FEE = 0.01

# --- Generative AI ---------------------------------------------------------
LLM_MODEL = "claude-opus-5-5"
LLM_MAX_WORKERS = 8
