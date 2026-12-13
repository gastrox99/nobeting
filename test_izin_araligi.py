import json
import os
import uuid

import pandas as pd
import pytest

from nobet_core import leave_buffers, apply_app_settings, collect_app_settings
from nobet_gunler import build_gun_detaylari, personal_daily_work_hours


def month():
    details = build_gun_detaylari(2027, 1, 31, [])
    prefs = pd.DataFrame(0, index=["A", "B"], columns=list(details))
    return details, prefs, {"A": {"before_leave": 1, "after_leave": 2}}


def test_izin_cevresi_ucreti_ve_tercihleri_degistirmez():
    details, prefs, rules = month()
    prefs.iloc[0, 5:8] = 3
    prefs.iloc[0, 13] = 4
    prefs.iloc[1, 20] = 3
    original = prefs.copy()
    hours = personal_daily_work_hours(details, [], prefs, list(prefs.index))
    cells, errors = leave_buffers(rules, prefs, details, [], {}, {}, {})
    assert not errors
    assert cells == {("A", prefs.columns[i]): "izin öncesi" if i == 4 else "izin sonrası" for i in [4, 8, 9]}
    assert original.equals(prefs)
    assert hours == personal_daily_work_hours(details, [], prefs, list(prefs.index))
    state = {}
    apply_app_settings(state, {"work_rules": rules})
    assert collect_app_settings(state)["work_rules"] == rules


def test_komsu_aylar_ve_ad_degisimleri():
    details, prefs, rules = month()
    adjacent = [(-31, 31, json.dumps({"31 Per": {"Eski": 3}})),
                (31, 28, json.dumps({"1 Pzt": {"A": 3}}))]
    cells, errors = leave_buffers(rules, prefs, details, adjacent, {"Eski": "A"}, {}, {})
    assert not errors
    assert set(cells) == {("A", prefs.columns[i]) for i in [0, 1, 30]}
    prefs.iloc[0, [0, 30]] = 3
    cells, errors = leave_buffers(rules, prefs, details, [], {}, {"A": 0}, {"A": 2})
    assert len(errors) == 2
    assert not leave_buffers(rules, prefs, details, [], {}, {"A": -1}, {"A": 3})[1]
    assert leave_buffers(rules, prefs, details, [(-31, 31, "bozuk")], {}, {}, {})[1]
    assert leave_buffers({}, prefs, details, adjacent, {}, {}, {}) == ({}, [])


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="PostgreSQL gerekli")
def test_yayindaki_izin_taslakta_silinince_korunur(monkeypatch):
    import db
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    assert db.init_db()
    owner = uuid.uuid4().hex
    details, prefs, rules = month()
    leaves = pd.DataFrame({"31 Per": [3, 0]}, index=["A", "B"])
    def save():
        assert db.save_schedule("Otomatik_2026_12", 2026, 12, ["A", "B"], leaves == 0, pref_df=leaves,
                                owner=owner, expected_version=db.FORCE)
    save()
    assert db.set_month_published(owner, 2026, 12, True)
    leaves.iat[0, 0] = 0
    save()
    period = (2026, 12)
    frames, current = db.load_auto_saved_assignments([period], owner=owner, include_preferences=True)
    adjacent = [(-31, 31, raw) for raw in (current[period], frames[period].attrs["published_preferences"])]
    assert not leave_buffers(rules, prefs, details, adjacent[:1], {}, {}, {})[0]
    assert len(leave_buffers(rules, prefs, details, adjacent, {}, {}, {})[0]) == 2


def test_tampon_gun_kilitle_dahi_atanamaz():
    from datetime import date
    from nobet_planlama import solve
    details, prefs, rules = month()
    prefs.iat[0, 3] = 3
    cells, errors = leave_buffers(rules, prefs, details, [], {}, {}, {})
    assert not errors
    f = prefs == 1
    c = prefs.columns[2]
    f.at["A", c] = True
    args = dict(details=details, blocked=prefs == 3, preferences=prefs, gap=0,
                count=1, locks={("A", c)}, limits={"A": {"leave_blocked": tuple(day for _, day in cells)}},
                pairs=[], previous={}, fixed={}, groups=[], today=date.min, period=(2027, 1))
    assert solve(f, "Onar", **args)[0] is None
    new, _ = solve(f, "Onar", **{**args, "locks": set()})
    assert new is not None and not any(new.at[p, d] for p, d in cells)
