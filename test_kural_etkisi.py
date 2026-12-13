from test_kisisel_sinirlar import inputs
from nobet_core import explain_missing_day, MISSING_DAY_FREE_LABEL


def test_izin_tampon_donem_ve_ay_gecisi():
    f, a = inputs()
    c = f.columns[-1]
    a["blocked"][c] = True
    a["preferences"].at["C", c] = 3
    rules = {"A": {"half": 1, "leave_blocked": (c,)}, "B": {"rest_days": 3}}
    result = dict(explain_missing_day(f, c, a["details"], a["blocked"], 1, rules,
                                      preferences=a["preferences"], following={"B": 2, "D": 1}))
    assert "yarının dışında" in str(result) and "izin çevresi" in str(result)
    assert result["izinli"] == ["C"]
    assert len(result["dinlenmede"]) == 2
    assert MISSING_DAY_FREE_LABEL not in result


def test_esnek_uygunlugu_degistirmez():
    from nobet_core import flexible_notes
    f, a = inputs()
    c = f.columns[0]
    rules = {"A": {"soft_max_fridays": 0, "soft_half": 2, "soft_rest_days": 4}}
    reasons = dict(explain_missing_day(f, c, a["details"], a["blocked"], 1, rules))
    free = reasons[MISSING_DAY_FREE_LABEL]
    assert free == list(f.index)
    notes = flexible_notes(f, c, a["details"], free, rules, {"A": -2})
    assert len(notes) == 3 and all(t.startswith("A ·") for t in notes)
    assert not f.values.any()


def test_adalet_taslagi_degistirmeden_kurallari_sayar():
    from nobet_analiz import explain_load
    f, a = inputs()
    f.iat[0, 0] = True
    old = f.copy()
    lines = explain_load(f, "A", {"A": {"soft_max_fridays": 0, "half": 1}}, set(),
                         a["preferences"], {}, lambda *_: [], a["details"], {})
    assert any("16 tanesine" in line for line in lines)
    assert any("1 sapma" in line and "cuma" in line for line in lines)
    assert f.equals(old)


def test_birden_fazla_esnek_hedef_ayri_sayilir():
    from nobet_core import flexible_notes
    f, a = inputs()
    f.iat[0, 1] = True
    rules = {"A": {"soft_free_weekends": 5, "soft_rest_days": 7}}
    notes = flexible_notes(f, f.columns[8], a["details"], ["A"], rules, {})
    assert len(notes) == 2
    assert "hafta sonu" in str(notes) and "dinlenme" in str(notes)
