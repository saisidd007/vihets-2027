"""Project-wide paths and constants.

Every number that affects results lives here so it is easy to find and report.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

# ---- raw files (METR-LA, as distributed by DCRNN / Graph-WaveNet) ----
METR_LA_H5 = DATA_RAW / "metr-la.h5"
ADJ_PKL = DATA_RAW / "adj_mx.pkl"
DISTANCES_CSV = DATA_RAW / "distances_la_2012.csv"

# ---- time ----
STEP_MINUTES = 5
STEPS_PER_HOUR = 60 // STEP_MINUTES          # 12
STEPS_PER_DAY = 24 * STEPS_PER_HOUR          # 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY           # 2016

# ---- chronological split (DECISIONS D5 / D12) ----
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}

# ---- physical validity ----
# METR-LA encodes missing readings as 0. Speeds are in mph.
MISSING_VALUE = 0.0
MAX_PLAUSIBLE_SPEED = 90.0   # anything above is treated as invalid
