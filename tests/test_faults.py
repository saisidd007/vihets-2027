import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.data import load_dataset  # noqa: E402
from forensics.faults import build_benchmark, SPEED_FLOOR, SPEED_CEIL, LOOKBACK  # noqa: E402


@pytest.fixture(scope="module")
def bench():
    ds = load_dataset()
    X0 = ds.X.copy()
    Xc, log, clean = build_benchmark(ds.X, ds.net, ds.splits, seed=0)
    return ds, X0, Xc, log, clean


def test_original_untouched(bench):
    ds, X0, *_ = bench
    assert np.array_equal(ds.X, X0)


def test_reproducible(bench):
    ds, _, Xc, log, _ = bench
    Xc2, log2, _ = build_benchmark(ds.X, ds.net, ds.splits, seed=0)
    assert np.array_equal(Xc, Xc2) and log.equals(log2)


def test_changes_only_inside_logged_windows(bench):
    ds, X0, Xc, log, _ = bench
    allowed = np.zeros_like(X0, dtype=bool)
    for r in log.itertuples():
        allowed[r.start:r.end, r.sensor] = True
    assert not ((Xc != X0) & ~allowed).any()


def test_faults_inside_own_split_and_on_clean_data(bench):
    ds, X0, Xc, log, clean = bench
    for r in log.itertuples():
        lo, hi = ds.splits[r.split]
        assert lo <= r.start - LOOKBACK and r.end <= hi
        assert clean[r.start - LOOKBACK:r.end, r.sensor].all()


def test_value_range(bench):
    _, X0, Xc, log, _ = bench
    for r in log.itertuples():
        seg = Xc[r.start:r.end, r.sensor]
        if r.kind == "dropout":
            assert (seg == 0).all()
        else:
            assert seg.min() >= SPEED_FLOOR - 1e-9 and seg.max() <= SPEED_CEIL + 1e-9


def test_no_overlapping_injections_per_sensor(bench):
    _, X0, _, log, _ = bench
    cover = np.zeros_like(X0, dtype=int)
    for r in log.itertuples():
        cover[r.start:r.end, r.sensor] += 1
    assert cover.max() == 1


def test_stuck_is_constant(bench):
    _, _, Xc, log, _ = bench
    for r in log[log.kind == "stuck"].itertuples():
        assert np.ptp(Xc[r.start:r.end, r.sensor]) == 0


def test_jam_spreads_upstream_with_delay(bench):
    ds, _, _, log, _ = bench
    jams = log[log.kind == "jam"]
    for (_, _), ev in jams.groupby(["split", "event_id"]):
        assert len(ev) >= 2
        seed = ev.params.iloc[0]["seed"]
        seed_start = ev[ev.sensor == seed].start.iloc[0]
        for r in ev.itertuples():
            assert r.start >= seed_start                      # nobody slows before the seed
            assert np.isfinite(ds.net.dist[r.sensor, seed])   # every member is upstream of the seed
        d = ev.params.map(lambda p: p["dist_to_seed_m"]).to_numpy()
        delay = ev.params.map(lambda p: p["delay_steps"]).to_numpy()
        order = np.argsort(d)
        assert np.all(np.diff(delay[order]) >= 0)             # farther -> later


def test_drift_not_erased_by_speed_cap(bench):
    """A drift must keep most of its intended size: the 70 mph cap must not turn it into a flat run."""
    import ast
    _, X0, Xc, log, _ = bench
    for _, r in log[log.kind == "drift"].iterrows():
        s, e, i = int(r.start), int(r.end), int(r.sensor)
        p = r.params if isinstance(r.params, dict) else ast.literal_eval(r.params)
        want = abs(p["final_bias_mph"])
        assert np.abs(Xc[s:e, i] - X0[s:e, i]).max() >= 0.7 * want
