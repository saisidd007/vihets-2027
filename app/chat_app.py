"""Traffic Sensor Forensics: stand-alone chat with the agent.

Run:  streamlit run app/chat_app.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from forensics import config as C  # noqa: E402
from forensics.data import load_dataset  # noqa: E402
from ask_page import page  # noqa: E402

st.set_page_config(page_title="Traffic Sensor Forensics", page_icon="🚦", layout="centered",
                   initial_sidebar_state="collapsed")
SEED = 0
D = C.DATA_PROCESSED / f"seed{SEED}"


@st.cache_resource
def load_all():
    ds = load_dataset()
    Xc = np.load(D / "corrupted.npy")
    log = pd.read_csv(D / "answer_log.csv")
    ep = pd.read_csv(D / "episodes.csv")
    with open(D / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    return ds, Xc, log, ep, ref


ds, Xc, log, EP, ref = load_all()
page(ds, Xc, ref, log, EP, seed=SEED)
