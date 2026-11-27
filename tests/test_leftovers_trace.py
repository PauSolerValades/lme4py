"""Track U: the devfun-call trace hook (driver.TRACE, DESIGN D10 C5) is per thread /
context (contextvars), with the module-attribute API unchanged. The trace itself is
checked against R in tests/test_lmer_sleepstudy.py; here: isolation between threads.
"""
from __future__ import annotations

import contextvars
import csv
import threading
from pathlib import Path

import numpy as np

from lme4python import driver, lmer

HERE = Path(__file__).parent


def data():
    rows = list(csv.DictReader(open(HERE / "data" / "sleepstudy.csv")))
    return {"Reaction": np.array([float(r["Reaction"]) for r in rows]),
            "Days": np.array([float(r["Days"]) for r in rows]),
            "Subject": np.array([r["Subject"] for r in rows])}


def traced(formula: str, REML: bool) -> list:
    driver.TRACE = []
    try:
        lmer(formula, data(), REML=REML)
        return driver.TRACE
    finally:
        driver.TRACE = None


def key(trace: list) -> list:
    return [(ph, th.tobytes(), np.float64(d).tobytes()) for ph, th, d in trace]


def run_thread(target) -> None:
    t = threading.Thread(target=target)
    t.start()
    t.join()


def test_api_unchanged() -> None:
    assert driver.TRACE is None
    t = traced("Reaction ~ Days + (Days|Subject)", False)
    assert len(t) == 76 and t[0][0] == "init" and driver.TRACE is None   # R: 76 calls (D10)


def test_other_threads_do_not_append() -> None:
    driver.TRACE = []
    try:
        mine = driver.TRACE
        run_thread(lambda: lmer("Reaction ~ Days + (1|Subject)", data()))
        assert mine == [] and driver.TRACE is mine
    finally:
        driver.TRACE = None


def test_control_shared_context_does_append() -> None:
    """Control: the same thread fit run in this context (as module globals behaved)
    appends to this trace, so the check above can see appends."""
    driver.TRACE = []
    try:
        ctx = contextvars.copy_context()
        run_thread(lambda: ctx.run(lmer, "Reaction ~ Days + (1|Subject)", data()))
        assert len(driver.TRACE) > 0
    finally:
        driver.TRACE = None


def test_concurrent_traces_are_each_fits_own() -> None:
    """Two traced fits in two threads at once: each trace equals its sequential trace
    (phases, thetas and deviances bit for bit)."""
    specs = [("Reaction ~ Days + (Days|Subject)", False), ("Reaction ~ Days + (1|Subject)", True)]
    want = [key(traced(*s)) for s in specs]
    got: dict = {}
    barrier = threading.Barrier(2)

    def work(k):
        barrier.wait()
        got[k] = key(traced(*specs[k]))
    threads = [threading.Thread(target=work, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got[0] == want[0] and got[1] == want[1] and want[0] != want[1]
