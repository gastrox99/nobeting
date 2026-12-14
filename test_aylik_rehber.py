import pandas as pd

from nobet_gunler import build_gun_detaylari
from nobet_onkontrol import rule_conflicts
from nobet_planlama import differences, publication_impact


def test_dinlenme_penceresi_ve_yasak_ikili():
    frame = pd.DataFrame(False, index=["Ali", "Ece", "Can", "Nur"], columns=["1 Pzt", "2 Sal"])
    def check(gap=1, limits=None, previous=None):
        return rule_conflicts(frame, frame.columns, 2, gap, limits or {}, {}, {("Ali", "Ece")}, previous or {})
    assert not check()
    frame.loc["Can"] = True
    assert "4 farklı kişi" in check()[0]
    assert not check(0)
    frame.at["Nur", "1 Pzt"] = True
    assert "yasak ikili" in check(0)[0]
    assert "ay geçişi" in check(previous={"Ali": 0})[0]
    assert any("alt sınır" in x for x in check(limits={"Can": {"min": 1}}))


def test_etki_ucret_gizliligi_ve_yer_degisimi():
    before = [{"Tarih": "01.12.2026", "AYB": "Ali", "GYB": "Can"}]
    after = [{"Tarih": "01.12.2026", "GYB": "Ali", "AYB": "Ece"}]
    changes = differences(before, after)
    hidden = publication_impact(before, after, changes)
    assert [r["Nöbet farkı"] for r in hidden] == [0, -1, 1]
    assert not any("Ücret farkı (TL)" in r for r in hidden)
    details = build_gun_detaylari(2026, 12, 31, set())
    summary = publication_impact(before, after, changes, (details, {"Ali": {}, "Ece": {}}, 100, set()))
    assert [r["Ücret farkı (TL)"] for r in summary] == [0, None, 2400]


from streamlit.testing.v1 import AppTest


def _title(published, pending=0):
    at = AppTest.from_string(f"""
from nobet_onkontrol import monthly_guide
monthly_guide(2027, 1, {pending}, [], 62, 62, [], {published}, True)
""").run()
    assert not at.exception
    return at.expander[0].label


def test_rehber_yayindaki_ayda_tamam_der():
    # Eskiden yayında ve eksiksiz ayda da "Önerilen adım 4 · Yayın" yazıyordu.
    assert _title(True) == "Hazırlık · Ocak 2027 · ✓ Yayında"
    assert _title(False) == "Hazırlık · Ocak 2027 · Sıradaki: Yayın"
    assert _title(True, pending=2) == "Hazırlık · Ocak 2027 · Sıradaki: Talepler"
