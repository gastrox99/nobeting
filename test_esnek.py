from ortools.sat.python import cp_model
import pytest

from nobet_algoritma import work_rule_issues, add_work_constraints
from nobet_core import apply_app_settings, collect_app_settings
from nobet_planlama import solve
from test_kisisel_sinirlar import inputs


def test_kayit():
    state = {}
    apply_app_settings(state, {"work_rules": {"A": {"half": 2, "soft_half": 1, "soft_rest_days": 4,
        "soft_before_leave": 8, "max_fridays": 0}, "B": {"half": 0, "soft_half": True}}})
    assert collect_app_settings(state)["work_rules"] == {"A": {"half": 2, "soft_rest_days": 4, "max_fridays": 0}}


def test_yari_siniri_ve_kilit():
    f, a = inputs()
    c = list(f)
    assert work_rule_issues({c[15]}, a["details"], {"half": 1})
    assert not work_rule_issues({c[14]}, a["details"], {"half": 1})
    assert work_rule_issues({c[14]}, a["details"], {"half": 2})
    f.iat[0, 15] = True
    a.update(locks={("A", c[15])}, limits={"A": {"half": 1}})
    assert solve(f, "Onar", **a)[0] is None
    a["limits"]["A"] = {"soft_half": 1, "min": 3}
    plan, _ = solve(f, "Tercih", **a)
    assert plan.iat[0, 15] and plan.iloc[0, 15:].sum() == 1
    a["blocked"].iat[0, 15] = True
    assert solve(f, "Tercih", **a)[0] is None


@pytest.mark.parametrize("days", [[], [1, 2, 3, 8, 15, 16, 30, 31], [3, 5, 7, 29], [16]])
def test_ceza_ve_aciklama_ayni(days):
    from nobet_algoritma import soft_issues
    f, a = inputs()
    rule = dict(soft_max_fridays=0, soft_rest_days=3, soft_free_weekends=5, soft_half=2,
                soft_leave_blocked=((f.columns[2], "izin sonrası"),), next_first=1)
    assigned = {f.columns[d - 1] for d in days}
    model = cp_model.CpModel()
    x = {("A", c): model.new_constant(int(c in assigned)) for c in f}
    terms = add_work_constraints(model, x, "A", a["details"], rule, 0)
    solver = cp_model.CpSolver()
    assert solver.solve(model) == cp_model.OPTIMAL
    issues = soft_issues(assigned, a["details"], rule, 0)
    assert len(issues) == sum(solver.value(t) for t in terms)
    assert not work_rule_issues(assigned, a["details"], rule, 0, 1)
    if 3 in days:
        assert any("izin sonrası" in msg for msg in issues)


def test_form_esnek_hedefler():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
from nobet_tablo import _personal_panel
from nobet_gunler import build_gun_detaylari
_personal_panel(["A"], build_gun_detaylari(2027, 1, 31, []))
""").run()
    at.toggle[0].set_value(True).run()
    at.selectbox[1].select(0)
    at.selectbox[4].select(2)
    at.selectbox[6].select("İlk yarı (1–15)")
    at.multiselect[0].select("İzin öncesi")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["work_rules"]["A"] == {"soft_half": 1, "max_fridays": 0, "soft_before_leave": 2}
    at.multiselect[0].unselect("Ayın yarısı")
    at.button[0].click().run()
    assert at.session_state["work_rules"]["A"] == {"half": 1, "max_fridays": 0, "soft_before_leave": 2}


def test_esnek_hedef_yayin_engeli_degil():
    from test_bozuk_kayit import _app, _stop
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True,
                       team="Ali, Ayşe, Can, Deniz, Ece, Fırat, Banu, Arda")
    try:
        at.run()
        next(b for b in at.button if b.label == "Liste oluştur").click().run()
        frame = at.session_state["schedule_bool"]
        at.session_state["work_rules"] = {p: {"soft_half": 1} for p in frame.index}
        at.run()
        assert not at.exception
        n = frame.iloc[:, 15:].sum().sum()
        assert n and not any(f"{n} sapma" in e.label for e in at.expander)
        assert not any("yarının dışında" in w.value for w in at.warning)
        at.session_state["work_rules"] = {p: {"half": 1} for p in frame.index}
        at.run()
        assert not any("yarının dışında" in w.value for w in at.warning)
        assert at.session_state["schedule_bool"].equals(frame)
    finally:
        _stop(patches)


def test_otomatik_iyilestir_esnek_hedef_ve_ekip_dinlenmesi():
    from nobet_iyilestir import improve_if_needed
    f, a = inputs()
    for i in range(len(f.columns)):
        f.iat[i % 4, i] = True
    new, changed = improve_if_needed(f, list(f.index), list(f), a["blocked"], a["details"], 1, 1,
                                     person_limits={"A": {"soft_half": 1}}, time_limit=2)
    assert changed and new.iloc[0, 15:].sum() < f.iloc[0, 15:].sum()
    assert (new.sum() == 1).all()
    assert not (new & new.shift(1, axis=1, fill_value=False)).any().any()
    f.iat[0, 1] = True
    a.update(previous={}, limits={"A": {"soft_rest_days": 4}}, locks={("A", c) for c in f.columns[:2]})
    assert solve(f, "Onar", **a)[0] is None
