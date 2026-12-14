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


def test_solver_december_and_lock():
    from nobet_iyilestir import improve_schedule
    frame, info = december()
    days = list(info)
    blocked = ~frame
    blocked.iloc[:, [19, 22]] = False
    fixed = {(p, c) for p in frame.index for c in days if frame.at[p, c] and c not in (days[19], days[22])}
    result, before, after = improve_schedule(frame, list(frame.index), days, blocked, info, 1, 1,
                                             fixed_assignments=fixed, time_limit=1)
    assert result is not None and result.iloc[1, 19] and result.iloc[0, 22]
    assert before["load"] == 2 and after["load"] == 0
    assert all(result.at[p, c] for p, c in fixed)


def test_no_10_7_to_break_a_chain():
    assert weighted_score({"total": 1, "alt_chain": 3, "chain_extra": 18}) < weighted_score({"total": 3})


def test_manual_leave_and_unavailable():
    from nobet_tablo import apply_grid_taps
    frame, info = december()
    frame[:] = False
    prefs = frame.astype(int)
    col = list(info)[0]
    state = dict(schedule_bool=frame, pref_df=prefs, edit_mode="atama", loaded_period=[2026, 12])
    undo = []
    def tap(i, confirmed):
        event = dict(id=str(i), p="A", c=col, mode="atama", period=[2026, 12], confirmed=confirmed)
        return apply_grid_taps(state, [event], lambda: undo.append(1))
    prefs.at["A", col] = 3
    assert not tap(1, True)
    prefs.at["A", col] = 4
    assert not tap(2, False)
    assert not undo and not frame.at["A", col]
    assert tap(3, True) and frame.at["A", col]
    assert tap(4, False) and not frame.at["A", col]
    assert len(undo) == 2
