from datetime import date

import pandas as pd
import pytest

from nobet_algoritma import full_weekends, work_rule_issues
from nobet_core import apply_app_settings, collect_app_settings, explain_missing_day
from nobet_gunler import build_gun_detaylari
from nobet_planlama import solve, checked_swap


def inputs():
    details = build_gun_detaylari(2027, 1, 31, [1])
    frame = pd.DataFrame(False, index=list("ABCD"), columns=list(details))
    rule = dict(max_fridays=0, free_weekends=3, rest_days=3, next_first=1)
    return frame, dict(details=details, blocked=frame.copy(), preferences=frame.astype(int), gap=1,
                       count=1, locks=set(), limits={"A": {**rule, "min": 3}}, pairs=[],
                       previous={"A": 0}, fixed={}, groups=[], today=date.min, period=(2027, 1))


def test_ay_siniri_ve_tatil_cumasi():
    f, a = inputs()
    rule = a["limits"]["A"]
    details = a["details"]
    assert len(full_weekends(details)) == 5
    assert len(full_weekends(build_gun_detaylari(2026, 2, 28, []))) == 3
    assert work_rule_issues({f.columns[0]}, details, rule)[0].startswith("1 cuma")
    assert work_rule_issues({f.columns[2]}, details, rule, previous=0)
    assert work_rule_issues({f.columns[-1]}, details, rule, following=1)
    assert not work_rule_issues({f.columns[3], f.columns[27]}, details, rule, 0, 1)
    # Two shifts on a single weekend count only once.
    assert not work_rule_issues(set(f.columns[1:3]), details, {"free_weekends": 4})
    assert work_rule_issues({f.columns[1], f.columns[8]}, details, {"free_weekends": 4})


@pytest.mark.parametrize("mode", ["Dengeli", "Dinlenme", "Tercih", "Onar"])
def test_ortak_sinirlar(mode):
    f, a = inputs()
    new, message = solve(f, mode, **a)
    assert new is not None, message
    assert (new.sum() == 1).all()
    days = set(new.columns[new.loc["A"]])
    assert len(days) >= 3
    assert not work_rule_issues(days, a["details"], a["limits"]["A"], 0, 1)
    assert not f.values.any()


def test_kilit_ve_becayis_istisna_degildir():
    f, a = inputs()
    f.iat[0, 0] = True
    assert solve(f, "Onar", **{**a, "locks": {("A", f.columns[0])}})[0] is None
    assert f.iat[0, 0]
    f.iloc[:, :] = False
    a.update(limits={}, gap=0, previous={})
    for i in range(len(f.columns)):
        f.iat[0 if i == 3 else 1, i] = True
    cells = [("A", f.columns[3]), ("B", f.columns[0])]
    assert checked_swap(f, cells, a) is not None
    a["limits"] = {"A": {"max_fridays": 0}}
    assert checked_swap(f, cells, a) is None


def test_gecersiz_kayit_ve_sifir_siniri():
    state = {}
    apply_app_settings(state, {"work_rules": {"A": {"max_fridays": 0, "rest_days": 99},
                                              "B": {"free_weekends": True}, "C": "x"}})
    assert collect_app_settings(state)["work_rules"] == {"A": {"max_fridays": 0}}
    f, a = inputs()
    reasons = explain_missing_day(f, f.columns[0], a["details"], a["blocked"], 1, a["limits"])
    assert "cuma" in str(reasons)


def test_form_ve_isim_degistirme():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
import streamlit as st
from nobet_tablo import _personal_panel
from nobet_durum import apply_renames
from nobet_gunler import build_gun_detaylari
if st.button("Adı düzelt"):
    apply_renames({"A": "Ayşe"})
_personal_panel(["A", "B", "Ayşe"], build_gun_detaylari(2027, 1, 31, []))
""").run()
    at.toggle[0].set_value(True).run()
    at.selectbox[1].select(0)
    at.selectbox[2].select(2)
    at.selectbox[3].select(3)
    at.selectbox[4].select(1)
    at.selectbox[5].select(2)
    at.button[1].click().run()
    assert not at.exception
    rule = {"max_fridays": 0, "free_weekends": 2, "rest_days": 3}
    rule.update(before_leave=1, after_leave=2)
    assert at.session_state["work_rules"] == {"A": rule}
    at.button[0].click().run()
    assert at.session_state["work_rules"] == {"Ayşe": rule}
    at.selectbox[0].select("Ayşe").run()
    at.button[2].click().run()
    assert not at.exception and at.session_state["work_rules"] == {}


def test_uygulama_uretim_ve_yayin_engeli():
    from pathlib import Path
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest
    import db

    rule = {"max_fridays": 0, "free_weekends": 2, "rest_days": 3}
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(
        db, init_db=lambda: True, get_last_error=lambda: None, is_database_configured=lambda: False,
        load_app_settings=lambda **k: None, save_app_settings=lambda *a, **k: True,
        load_schedule=lambda *a, **k: None, save_schedule=lambda *a, **k: True,
        load_auto_saved_assignments=lambda *a, **k: ({}, {}), list_backup_snapshots=lambda **k: [],
        get_schedule_version=lambda *a, **k: None, get_settings_version=lambda *a, **k: None,
        get_share_link=lambda *a: None, ping_db=lambda: True,
    ):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=120)
        at.session_state["isimler_text"] = "Ali, Ayşe, Can, Deniz, Ece, Fırat, Banu, Arda"
        at.session_state["storage_init"] = {}
        at.session_state["yil_val"], at.session_state["ay_val"] = 2027, 1
        at.session_state["work_rules"] = {"Ali": rule}
        at.run()
        next(b for b in at.button if b.label == "Liste oluştur").click().run()
        assert not at.exception
        frame = at.session_state["schedule_bool"]
        assert (frame.sum() == 2).all()
        assert not work_rule_issues(set(frame.columns[frame.loc["Ali"]]), build_gun_detaylari(2027, 1, 31, []), rule)
        at.session_state["work_rules"] = {p: {"max_fridays": 0} for p in frame.index}
        at.run()
        assert any("cuma nöbeti" in w.value for w in at.warning)
        assert at.button(key="listeyi_yayinla").disabled
        next(b for b in at.button if b.label == "Liste oluştur").click().run()
        assert not at.exception and at.session_state["schedule_bool"].equals(frame)


def test_iyilestir_kisisel_siniri_korumali():
    from nobet_iyilestir import improve_schedule
    f, a = inputs()
    new, _, _ = improve_schedule(f, list(f.index), list(f), a["blocked"], a["details"], 1, 1,
                                 person_limits=a["limits"], initial_last_shift=a["previous"], time_limit=2)
    assert new is not None
    assert not work_rule_issues(set(new.columns[new.loc["A"]]), a["details"], a["limits"]["A"], 0, 1)


def test_onkontrol_yetersiz_cuma_ve_hafta_sonu():
    from nobet_onkontrol import rule_conflicts
    f, a = inputs()
    rules = {p: {"max_fridays": 1} for p in f.index}
    problems = rule_conflicts(f, list(f), 1, 1, rules, a["details"], [], {})
    assert any("Cuma günleri" in w for w in problems)
    feb = build_gun_detaylari(2026, 2, 28, [])
    blocked = pd.DataFrame(False, index=f.index, columns=list(feb))
    problems = rule_conflicts(blocked, list(feb), 1, 1, {"A": {"free_weekends": 4}}, feb, [], {})
    assert any("3 tam hafta sonu" in w for w in problems)
