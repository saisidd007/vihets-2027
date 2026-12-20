"""Chat front-end logic: turn a question like "status of sensor 42 at 10 am on 5 June" into an
investigation by the same agent, at that moment, using only data up to that moment.

No extra LLM call is used to read the question (simple, predictable parsing).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .episodes import detector_flags
from .agents import DETECTOR_TEXT

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                                      "oct", "nov", "dec"], 1)}
LOOKBACK = 12            # monitor flags are looked for in the last hour (12 x 5 min)


@dataclass
class Query:
    sensor: int | None = None          # column index 0..206
    time: pd.Timestamp | None = None
    episode_id: int | None = None
    problems: list = None


def _sensor(text: str, sensor_ids: list[str]) -> int | None:
    m = re.search(r"sensor\s*(?:id\s*)?#?\s*(\d+)", text, re.I)
    if not m:
        return None
    v = m.group(1)
    if v in sensor_ids:                                 # a METR-LA sensor id such as 773869
        return sensor_ids.index(v)
    k = int(v)
    return k if 0 <= k < len(sensor_ids) else None


def _clock(text: str):
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text, re.I)
    if m:
        h, mi = int(m.group(1)) % 12, int(m.group(2) or 0)
        return h + (12 if m.group(3).lower() == "pm" else 0), mi
    m = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    if re.search(r"\bnoon\b", text, re.I):
        return 12, 0
    if re.search(r"\bmidnight\b", text, re.I):
        return 0, 0
    return None


def _date(text: str, year: int):
    m = re.search(r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    mon = "|".join(MONTHS)
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({mon})[a-z]*\b", text, re.I)
    if m:
        return year, MONTHS[m.group(2).lower()[:3]], int(m.group(1))
    m = re.search(rf"\b({mon})[a-z]*\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", text, re.I)
    if m:
        return year, MONTHS[m.group(1).lower()[:3]], int(m.group(2))
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text)      # month/day[/year]
    if m:
        return year, int(m.group(1)), int(m.group(2))
    return None


def parse_query(text: str, sensor_ids: list[str], timestamps: pd.DatetimeIndex,
                default_day: pd.Timestamp) -> Query:
    q = Query(problems=[])
    m = re.search(r"\b(?:episode|case)\s*#?\s*(\d+)", text, re.I)
    if m:
        q.episode_id = int(m.group(1))
        return q
    q.sensor = _sensor(text, sensor_ids)
    if q.sensor is None:
        q.problems.append("which sensor? (e.g. 'sensor 42', index 0-206, or a METR-LA id like 773869)")
    clock = _clock(text)
    day = _date(text, timestamps[0].year)
    if clock is None:
        q.problems.append("what time? (e.g. '10 am' or '17:30')")
    else:
        y, mo, d = day if day else (default_day.year, default_day.month, default_day.day)
        try:
            t = pd.Timestamp(year=y, month=mo, day=d, hour=clock[0], minute=clock[1] - clock[1] % 5)
        except ValueError:
            q.problems.append("that date does not exist")
            return q
        if not (timestamps[0] <= t <= timestamps[-1]):
            q.problems.append(f"the data covers {timestamps[0]:%d %b %Y} to {timestamps[-1]:%d %b %Y}")
        else:
            q.time = t
    return q


def make_case(Xc, ts, ref, sensor: int, t: int):
    """An 'episode' for an arbitrary (sensor, time): monitor flags of the last hour, as the agent expects."""
    lo = max(1, t - LOOKBACK + 1)
    flags = detector_flags(Xc, ts, ref, lo, t + 1)[:, sensor]
    bits = int(np.bitwise_or.reduce(flags)) if flags.size else 0
    first = lo + int(np.flatnonzero(flags)[0]) if bits else t
    ep = SimpleNamespace(episode_id=-1, sensor=sensor, t_alert=first, t_decide=t, detectors=bits)
    when = f"{ts[t]:%Y-%m-%d %H:%M}"
    if bits:
        det = ", ".join(v for b, v in DETECTOR_TEXT.items() if bits & b)
        text = (f"A user asks about sensor {sensor} at {when}. In the last hour the monitor flagged: {det}; "
                f"the first flag was {(t - first) * 5} minutes ago. Explain what caused it; you are deciding now.")
    else:
        text = (f"A user asks about sensor {sensor} at {when}. The monitor raised no alarm in the last hour. "
                "Check whether the sensor is healthy (C0) or shows a fault the monitor missed; you are deciding now.")
    return ep, text


def truth_for(log: pd.DataFrame, sensor: int, t: int) -> list[dict]:
    """Benchmark answer-log rows covering (sensor, time) in the last hour: shown only as a demo check."""
    m = (log.sensor == sensor) & (log.start <= t) & (log.end >= t - LOOKBACK)
    return log[m].to_dict("records")
