"""#279 için sentetik kabul örnekleri."""
import pandas as pd

from nobet_core import build_gun_detaylari
from nobet_adalet import schedule_metrics, weighted_score


def december():
    info = build_gun_detaylari(2026, 12, 31, set())
    frame = pd.DataFrame(False, index=["A", "B"], columns=list(info))
    for person, days in {"A": [1, 6, 10, 14, 20, 28], "B": [3, 8, 12, 17, 23]}.items():
        for d in days:
            frame.at[person, frame.columns[d-1]] = True
    return frame, info


def measure(frame, info, **kwargs):
    return schedule_metrics(frame, list(frame.index), list(info), info, 1, 1, **kwargs)


def test_december_20_23():
    frame, info = december()
    before = measure(frame, info)
    frame.iloc[:, [19, 22]] = frame.iloc[:, [22, 19]].to_numpy()
    after = measure(frame, info)
    assert before["special"] == after["special"] == 1
    assert weighted_score(after) < weighted_score(before)


def test_history_cannot_change_this_month():
    frame, info = december()
    frame.iloc[0, 19] = False
    assert measure(frame, info, history_special={"A": 1, "B": -1})["special"] == 0


def test_progressive_chain():
    frame, info = december()
    costs = []
    for n in range(2, 6):
        frame[:] = False
        frame.iloc[0, :2*n:2] = True
        metrics = measure(frame, info)
        costs.append(weighted_score({k: v for k, v in metrics.items() if "chain" in k}))
    a, b, c, d = costs
    assert a == 0 and 0 < b < c-b < d-c
