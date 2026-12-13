from datetime import date
import pandas as pd
import pytest
from nobet_core import (apply_app_settings, collect_app_settings, dated_places,
                        fit_place_row, place_errors, build_gun_detaylari)
from nobet_planlama import solve, checked_swap

GROUPS = [("AYB", ["AYB 1", "AYB 2"]), ("GYB", ["GYB"]), ("Servis", ["Servis"])]
RULE = dict(person="Ali", start="2026-12-31", end="2027-01-02", places=["AYB", "GYB"])


def test_persistence_boundaries_intersection():
    state = {}
    apply_app_settings(state, {"place_rules": [RULE, dict(RULE, end="2026-01-01"),
                                              dict(RULE, start="xx"), dict(RULE, places=[])]})
    assert collect_app_settings(state)["place_rules"] == [RULE]
    rules = [RULE, dict(RULE, start="2027-01-02", places=["GYB", "Servis"])]
    assert dated_places(rules, 2027, 1, ["Ali"], GROUPS, {}) == {
        1: {"Ali": {"AYB", "GYB"}}, 2: {"Ali": {"GYB"}}}
    assert dated_places(rules, 2026, 12, ["Ali"], GROUPS, {"Ali": "AYB"}) == {31: {"Ali": {"AYB"}}}
    assert dated_places(rules, 2027, 1, ["Ali"], GROUPS, {"Ali": "Servis"})[1]["Ali"] == set()
    assert not dated_places(rules, 2027, 2, ["Ali"], GROUPS, {})
    assert not dated_places(rules, 2027, 1, ["Başka"], GROUPS, {})
    assert dated_places([RULE], 2027, 1, ["Ali"], [GROUPS[-1]], {})[1]["Ali"] == set()


def test_matching_reassigns_without_dropping_anyone():
    row = {"Tarih": "01.01.2027", "AYB 1": "Ali", "AYB 2": "Can", "GYB": "Ece", "Servis": "Sena"}
    allowed = {"Ali": {"GYB", "Servis"}, "Sena": {"Servis"}, "Ece": {"AYB"}}
    assert place_errors(row, GROUPS, allowed, 1)
    changed = fit_place_row(row, GROUPS, allowed)
    assert not place_errors(changed, GROUPS, allowed, 1)
    assert changed["GYB"] == "Ali" and changed["Servis"] == "Sena"
    assert sorted(changed.values()) == sorted(row.values())
    assert fit_place_row(changed, GROUPS, allowed) == changed
    assert fit_place_row(row, GROUPS, {p: {"AYB"} for p in ("Ali", "Ece", "Can")}) is None
    assert row["GYB"] == "Ece"


@pytest.mark.parametrize("mode", ["Onar", "Dengeli", "Tercih", "Dinlenme"])
def test_capacity_and_locks(mode):
    details = build_gun_detaylari(2027, 1, 2, [])
    f = pd.DataFrame(False, index=list("ABCDE"), columns=list(details))
    f.iloc[:4] = True
    limits = {1: {p: {"AYB"} for p in "ABC"}}
    args = dict(details=details, blocked=f & False, preferences=f.astype(int), gap=0, count=4,
                locks=set(), limits={}, pairs=[], previous={}, fixed={}, groups=GROUPS,
                today=date.min, period=(2027, 1), allowed=limits)
    new, msg = solve(f, mode, **args)
    assert new is not None, msg
    assert new.iloc[:3, 0].sum() == 2 and new.iloc[:, 0].sum() == 4
    args["locks"] = {(p, f.columns[0]) for p in "ABC"}
    assert solve(f, mode, **args)[0] is None
    args["locks"] = set()
    f.iloc[2, 0], f.iloc[4, 0] = False, True
    cells = [("E", f.columns[0]), ("C", f.columns[1])]
    assert checked_swap(f, cells, {**args, "allowed": {}}) is not None
    assert checked_swap(f, cells, args) is None


def test_form_ve_isim_degistirme():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
import streamlit as st
from nobet_ekip import render_place_rules
from nobet_durum import apply_renames
if st.button("Adı düzelt"):
    apply_renames({"Ali": "Can"})
render_place_rules(["Ali", "Ece"], [("AYB", ["AYB"]), ("GYB", ["GYB"])], 2027, 1)
""").run()
    at.toggle[0].set_value(True).run()
    at.button[1].click().run()
    assert at.error and not at.exception
    at.multiselect[0].select("GYB")
    at.date_input[0].set_value(date(2026, 12, 30))
    at.button[1].click().run()
    assert not at.exception
    assert at.session_state["place_rules"] == [dict(person="Ali", places=["GYB"], start="2026-12-30", end="2027-01-31")]
    at.button[0].click().run()
    assert at.session_state["place_rules"][0]["person"] == "Can"
    at.button[2].click().run()
    assert not at.exception and not at.session_state["place_rules"]


def test_yayin_oncesi_duzeltme_ve_takvim():
    from test_bozuk_kayit import _app, _stop
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True,
                       team="Ali, Ayşe, Can, Ece, Deniz, Arda, Banu, Oya")
    try:
        at.session_state["role_names_text"] = "AYB, GYB"
        at.session_state["place_rules"] = [dict(person="Ali", start="2026-10-01", end="2026-10-31", places=["AYB"])]
        at.run()
        next(b for b in at.button if b.label == "Liste oluştur").click().run()
        assert not at.exception
        rows = at.session_state["cached_rows_liste"]
        assert all(r["GYB"] != "Ali" for r in rows)
        day = next(i for i, row in enumerate(rows) if row["AYB"] == "Ali")
        at.session_state["cal_swap_day"] = day + 1
        at.run()
        assert at.session_state["cached_rows_liste"][day]["AYB"] == "Ali"
        at.session_state["place_rules"] = [dict(person="Ali", start="2026-10-01", end="2026-10-31", places=["GYB"])]
        at.run()
        assert at.button(key="listeyi_yayinla").disabled
        assert at.session_state["cached_rows_liste"][day]["AYB"] == "Ali"
        before = at.session_state["schedule_bool"].copy()
        next(b for b in at.button if b.label.endswith("günün görev yerlerini düzelt")).click().run()
        assert not at.exception and at.session_state["schedule_bool"].equals(before)
        assert at.session_state["cached_rows_liste"][day]["GYB"] == "Ali"
        assert not any("Görev yeri kısıtları" in error.value for error in at.error)
    finally:
        _stop(patches)


def test_uygunlukta_dolu_birim():
    from nobet_onkontrol import gun_uygunlari
    details = build_gun_detaylari(2027, 1, 1, [])
    frame = pd.DataFrame([[True], [False], [False]], index=list("ABC"), columns=list(details))
    _, eligible, blocked = gun_uygunlari(frame, frame.columns[0], details, frame & False, 0,
                                         day_places={1: {"A": {"GYB"}, "B": {"GYB"}}}, place_groups=GROUPS)
    assert eligible == ["C"]
    assert ("uygun görev yeri yok", ["B"]) in blocked


def test_excel_kurala_aykiri_yeri_uygulamaz(monkeypatch):
    import nobet_disa_aktar as ui
    from test_excel_sisirme import _Durum, _Yuklenen, _normal_excel
    details = build_gun_detaylari(2026, 12, 1, [])
    groups = [("AYB", ["AYB"]), ("GYB", ["GYB"])]
    people = ["Ali", "Ece"]
    state = _Durum(schedule_bool=pd.DataFrame(False, index=people, columns=list(details)),
                   rol_gruplari=groups, day_places={1: {"Ali": {"GYB"}}})
    monkeypatch.setattr(ui.st, "session_state", state)
    monkeypatch.setattr(ui.st, "file_uploader", lambda *a, **kw: _Yuklenen(_normal_excel()))
    for method in ("caption", "dataframe", "info"):
        monkeypatch.setattr(ui.st, method, lambda *a, **kw: None)
    errors, disabled = [], {}
    monkeypatch.setattr(ui.st, "error", errors.append)
    def button(label, key, **kwargs):
        disabled[key] = kwargs.get("disabled", False)
        return False
    monkeypatch.setattr(ui.st, "button", button)
    ui.render_excel_import(2026, 12, details, people, list(details), ["AYB", "GYB"], lambda: pytest.fail("undo"))
    assert disabled["excel_apply"] and "Ali" in errors[0]
    assert not state.schedule_bool.values.any()


def test_iyilestir_yer_kapasitesini_korur():
    from nobet_iyilestir import improve_schedule
    details = build_gun_detaylari(2027, 1, 5, [])
    f = pd.DataFrame(False, index=list("ABCDE"), columns=list(details))
    new, _, _ = improve_schedule(f, list(f.index), list(f), f.copy(), details, 0, 4,
                                 allowed={1: {p: {"AYB"} for p in "ABC"}}, place_groups=GROUPS, time_limit=2)
    assert new is not None and new.iloc[:3, 0].sum() <= 2 and new.iloc[:, 0].sum() == 4
