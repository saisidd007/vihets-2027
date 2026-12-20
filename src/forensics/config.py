"""Project-wide paths and constants.

Every number that affects results lives here so it is easy to find and report.

Dataset switch: set the environment variable FORENSICS_DATASET to "metr-la" (default) or
"pems-bay". Every script then reads that dataset's raw files and writes to its own folders:
  metr-la : data/processed/seed{N}/,          outputs/<...>            (the original layout)
  pems-bay: data/processed/pems-bay/seed{N}/, outputs/pems-bay/<...>
All method and benchmark settings below are the same for both datasets.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"

DATASETS = ("metr-la", "pems-bay")
DATASET = os.environ.get("FORENSICS_DATASET", "metr-la").strip().lower()
if DATASET not in DATASETS:
    raise ValueError(f"FORENSICS_DATASET must be one of {DATASETS}, got {DATASET!r}")

# ---- raw files (as distributed by DCRNN / Graph-WaveNet) ----
METR_LA_H5 = DATA_RAW / "metr-la.h5"
ADJ_PKL = DATA_RAW / "adj_mx.pkl"
DISTANCES_CSV = DATA_RAW / "distances_la_2012.csv"
PEMS_BAY_H5 = DATA_RAW / "pems-bay.h5"
DISTANCES_BAY_CSV = DATA_RAW / "distances_bay_2017.csv"   # no header: from,to,cost(metres)
# PEMS-BAY adjacency is rebuilt from DISTANCES_BAY_CSV with DCRNN's gen_adj_mx rule
# (Gaussian kernel, sigma = std of finite distances, weights < 0.1 set to 0); this matches
# DCRNN's adj_mx_bay.pkl to 1e-7 (checked 20 Dec 2026).
ADJ_KERNEL_THRESHOLD = 0.1

if DATASET == "metr-la":
    DATA_PROCESSED = ROOT / "data" / "processed"
    OUTPUTS = ROOT / "outputs"
else:
    DATA_PROCESSED = ROOT / "data" / "processed" / DATASET
    OUTPUTS = ROOT / "outputs" / DATASET

DATASET_LABEL = {"metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}[DATASET]

# The LLM call cache is shared by both datasets (calls are keyed by their full prompt).
LLM_CACHE_DB = ROOT / "outputs" / "llm_cache.sqlite"

# ---- time ----
STEP_MINUTES = 5
STEPS_PER_HOUR = 60 // STEP_MINUTES          # 12
STEPS_PER_DAY = 24 * STEPS_PER_HOUR          # 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY           # 2016

# ---- chronological split (DECISIONS D5 / D12) ----
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}

# ---- physical validity ----
# Both datasets encode missing readings as 0. Speeds are in mph.
MISSING_VALUE = 0.0
MAX_PLAUSIBLE_SPEED = 90.0   # anything above is treated as invalid
