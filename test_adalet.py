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


def test_cycle_needs_three_people_and_respects_lock():
    from time import monotonic
    from nobet_iyilestir import improve_cycles
    info = build_gun_detaylari(2026, 12, 3, [])
    cols = list(info)
    people = list("ABC")
    frame = pd.DataFrame(False, index=people, columns=cols)
    for i, p in enumerate(people):
        frame.iloc[i, i] = True
    prefs = frame.astype(int).shift(1, axis=1, fill_value=0)
    prefs.iloc[2, 0] = 1
    blocked = ~(frame | prefs.astype(bool))
    args = (frame, people, cols, blocked, info, 1, 1)
    def run(fixed):
        return improve_cycles(*args, dict(df_preferred=prefs), fixed, set(), {}, (), monotonic()+1)
    assert run(set()).equals(prefs.astype(bool))
    assert run({("A", cols[0])}).equals(frame)
    assert frame.iloc[0, 0]


def test_cycle_two_people_and_time_limit():
    from time import monotonic
    from nobet_iyilestir import improve_cycles
    frame, info = december()
    args = (frame, list(frame.index), list(info), frame & False, info, 1, 1, {}, set(), set(), {}, ())
    assert improve_cycles(*args, monotonic()-1).equals(frame)
    result = improve_cycles(*args, monotonic()+0.3)
    assert measure(result, info)["load"] == 0


def test_fill_only_available_person_before_leaving_empty():
    from nobet_iyilestir import improve_schedule
    info = build_gun_detaylari(2026, 12, 3, [])
    names = list("AB")
    cols = list(info)
    current = pd.DataFrame([[True, False, False], [False, False, False]], index=names, columns=cols)
    blocked = ~current
    blocked.iloc[0, 2] = False
    new, _, _ = improve_schedule(current, names, cols, blocked, info, 1, 1, time_limit=1)
    assert new is not None and new.iloc[0, 2] and not new.iloc[1].any()


def test_total_first_when_weekend_only_transfer_can_equalize():
    from nobet_iyilestir import improve_schedule
    info = build_gun_detaylari(2026, 12, 6, [])
    cols = list(info)
    names = list("AB")
    current = pd.DataFrame([[True, False, True, False, True, False],
                            [False, False, False, False, False, True]], index=names, columns=cols)
    blocked = ~current
    blocked.iloc[1, 4] = False
    new, _, after = improve_schedule(current, names, cols, blocked, info, 0, 1, time_limit=1)
    assert new is not None and after["total"] == 0 and after["weekend"] == 2


def test_cycle_respects_place_and_special_limit():
    from time import monotonic
    from nobet_iyilestir import improve_cycles
    frame, info = december()
    cols = list(info)
    blocked = ~frame
    blocked.iloc[:, [19, 22]] = False
    args = (frame, list(frame.index), cols, blocked, info, 1, 1)
    for metrics, places in [({}, {20: {"B": {"Servis"}}}),
                            ({"person_limits": {"B": {"max_special": 1}}}, {})]:
        result = improve_cycles(*args, metrics, set(), set(), places, [("Acil", ["Acil"])], monotonic()+1)
        assert result.equals(frame)


def test_automatic_never_assigns_blocked_staff():
    from nobet_core import run_scheduling_core
    from nobet_iyilestir import improve_schedule
    info = build_gun_detaylari(2026, 12, 3, [])
    cols = list(info)
    names = list("ABC")
    blocked = pd.DataFrame(True, index=names, columns=cols)
    blocked.iloc[0, [0, 2]] = False
    args = (names, cols, blocked, info, 1, 1)
    result, _ = run_scheduling_core(*args)
    assert result.equals(~blocked)
    better, _, _ = improve_schedule(result, *args, time_limit=1)
    assert better is None or better.equals(~blocked)


def test_history_absent_from_initial_choices(monkeypatch):
    import random
    import nobet_algoritma as algo
    info = build_gun_detaylari(2026, 12, 8, [3])
    names = list("ABCD")
    blocked = pd.DataFrame(False, index=names, columns=list(info))
    pick = algo._pick_varied_group
    seen = []
    def capture(candidates, needed, scores, *args):
        seen.append(scores.copy())
        return pick(candidates, needed, scores, *args)
    monkeypatch.setattr(algo, "_pick_varied_group", capture)
    for past in ({}, {"A": 2, "B": -2}):
        random.seed(19)
        algo.run_scheduling_core(names, list(info), blocked, info, 1, 1, simulation_count=1,
                                 history_total=past, history_special=past, history_holiday=past)
    assert len(seen) == 16 and seen[:8] == seen[8:]


def test_equal_month_has_no_history_penalty():
    info = build_gun_detaylari(2026, 12, 16, [1, 2])
    frame = pd.DataFrame(False, index=["A", "B"], columns=list(info))
    frame.iloc[0, ::2] = True
    frame.iloc[1, 1::2] = True
    past = {"A": 1, "B": -1}
    m = measure(frame, info, history_total=past, history_special=past, history_holiday=past)
    assert m["total"] == m["special"] == m["holiday"] == 0
    assert m["total_history"] == m["special_history"] == m["holiday_history"] == 0


def test_planner_does_not_reverse_past_9_7():
    from datetime import date
    from nobet_planlama import solve
    info = build_gun_detaylari(2026, 12, 16, [])
    frame = pd.DataFrame(False, index=["A", "B"], columns=list(info))
    out, _ = solve(frame, "Denge", details=info, blocked=frame, preferences=frame.astype(int),
                   gap=0, count=1, locks=set(), limits={}, pairs=[], previous={}, fixed={}, groups=[],
                   today=date.min, period=(2026, 12), history={"A": 1, "B": -1})
    assert list(out.sum(axis=1)) == [8, 8]


def test_history_preserves_distribution_and_fixed_shift():
    import random
    from nobet_core import run_scheduling_core
    info = build_gun_detaylari(2026, 12, 31, [25])
    names = list("ABCDEFG")
    cols = list(info)
    blocked = pd.DataFrame(False, index=names, columns=cols)
    blocked.iloc[1, 9] = True
    weekends = [c for c in cols if info[c]["weekend"]]
    def run(past):
        random.seed(9)
        frame, _ = run_scheduling_core(names, cols, blocked, info, 1, 2,
                                       history_total=past, history_special=past, history_holiday=past,
                                       fixed_assignments={("A", cols[0])}, forbidden_pairs={("C", "D")})
        assert frame.iloc[0, 0] and not frame.iloc[1, 9]
        assert not (frame.loc["C"] & frame.loc["D"]).any()
        totals, wk = frame.sum(axis=1), frame[weekends].sum(axis=1)
        return sorted(totals), sorted(wk), sorted(totals + wk)
    assert run({}) == run({"A": 2, "C": 1, "E": -2, "F": 1})
