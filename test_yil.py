# -*- coding: utf-8 -*-
"""Analiz > Yıl özeti (nobet_yil.py)."""
import json

import pandas as pd

import nobet_core
from nobet_yil import yil_ozeti


def _ay(year, month, atamalar):
    """atamalar: {kişi: [gün, ...]}; sütunlar nobet_core ile aynı biçimde."""
    gd = nobet_core.build_gun_detaylari(year, month, nobet_core.calendar.monthrange(year, month)[1], set())
    columns = list(gd)
    frame = pd.DataFrame(False, index=list(atamalar), columns=columns)
    for person, days in atamalar.items():
        for day in days:
            frame.at[person, columns[day - 1]] = True
    return frame, columns


def test_yil_ozeti_gun_turlerini_ve_tercih_karsilanmayi_sayar():
    # Ekim 2026: 2 Cum, 3 ve 10 Cmt, 4 Paz; Kasım 2026: 6 ve 13 Cum.
    ekim, ek_cols = _ay(2026, 10, {"Ali": [2, 3, 10], "Ayşe": [4]})
    kasim, ks_cols = _ay(2026, 11, {"Ali": [13], "Ayşe": [6]})
    prefs = {(2026, 10): json.dumps({ek_cols[2]: {"Ali": 1}, ek_cols[8]: {"Ali": 1}, ek_cols[3]: {"Ayşe": 2}})}
    tablo, aylar = yil_ozeti(
        {(2026, 10): ekim, (2026, 11): kasim, (2025, 12): ekim}, prefs, 2026, {}, ["Ali", "Ayşe"], {},
    )
    assert aylar == 2                                    # başka yılın kaydı sayılmaz
    ali, ayse = (tablo.set_index("Kişi").loc[p] for p in ("Ali", "Ayşe"))
    assert (ali["Nöbet"], ali["Cumartesi"], ali["Pazar"], ali["Cuma"]) == (4, 2, 0, 2)
    assert (ayse["Nöbet"], ayse["Cumartesi"], ayse["Pazar"], ayse["Cuma"]) == (2, 0, 1, 1)
    assert ali["Tercih karşılandı"] == "1/2"            # 3. gün istedi ve aldı, 9. gün istedi ve almadı
    assert ayse["Tercih karşılandı"] == "—"             # kaçın işareti tercih sayılmaz


def test_yil_ozeti_eski_ad_guncel_ada_cevrilir_ve_bos_yil_bos_tablo_verir():
    ekim, _ = _ay(2026, 10, {"Eski": [5]})
    tablo, aylar = yil_ozeti({(2026, 10): ekim}, {}, 2026, {"Eski": "Yeni"}, ["Yeni"], {})
    assert list(tablo["Kişi"]) == ["Yeni"] and aylar == 1
    bos, aylar = yil_ozeti({}, {}, 2026, {}, ["Yeni"], {})
    assert bos.empty and aylar == 0


def test_kisi_ve_ortalama_yalniz_kendi_satirini_verir():
    from nobet_yil import kisi_ve_ortalama
    ekim, _ = _ay(2026, 10, {"Ali": [2, 3], "Ayşe": [4]})
    tablo, _ = yil_ozeti({(2026, 10): ekim}, {}, 2026, {}, ["Ali", "Ayşe"], {})
    benim, ortalama = kisi_ve_ortalama(tablo, "Ali")
    assert benim["Nöbet"] == 2 and ortalama["Nöbet"] == 1.5
    assert "Kişi" not in benim and "Ayşe" not in str(benim)
    assert kisi_ve_ortalama(tablo, "Yok") is None


def test_paylasim_yilim_ad_degisikligini_bilir(monkeypatch):
    import nobet_paylasim
    ocak, _ = _ay(2026, 1, {"Eski": [2, 3]})
    subat, _ = _ay(2026, 2, {"Yeni": [4]})
    monkeypatch.setattr(nobet_paylasim, "load_auto_saved_assignments",
                        lambda *a, **k: ({(2026, 1): ocak, (2026, 2): subat}, {}))
    monkeypatch.setattr(nobet_paylasim, "load_app_settings", lambda **k: {"name_aliases": {"Eski": "Yeni"}})
    monkeypatch.setattr(nobet_paylasim, "_team_of", lambda owner: ["Yeni"])
    benim, _ortalama, aylar = nobet_paylasim._my_year("sahip", 2026, "Yeni")
    assert benim["Nöbet"] == 3 and aylar == 2


def test_yil_kartlari_ocak_subatta_gecen_yili_de_gosterir():
    import datetime
    import nobet_paylasim
    assert nobet_paylasim._yil_kartlari(datetime.date(2027, 1, 5)) == [2027, 2026]
    assert nobet_paylasim._yil_kartlari(datetime.date(2027, 2, 28)) == [2027, 2026]
    assert nobet_paylasim._yil_kartlari(datetime.date(2027, 3, 1)) == [2027]
    assert nobet_paylasim._yil_kartlari(datetime.date(2026, 12, 31)) == [2026]


def test_ocak_katsayi_notu_yalniz_katsayisiz_ayda_ve_ayar_varken():
    import nobet_paylasim
    not_ = nobet_paylasim._katsayi_notu({"title": "Tabip"}, 2035, 1)
    assert "Ocak katsayısı henüz açıklanmadı" in not_
    assert nobet_paylasim._katsayi_notu({"title": "Tabip"}, 2026, 10) is None
    assert nobet_paylasim._katsayi_notu({"title": "Elle gir"}, 2035, 1) is None
    assert nobet_paylasim._katsayi_notu({}, 2035, 1) is None

def test_paylasim_ay_satirlari_ad_degisikligini_uygular(monkeypatch):
    """K2: eski adla kayıtlı ayda, adı değişen kişinin nöbeti paylaşım listesinde güncel adla görünür."""
    import nobet_paylasim
    sema = pd.DataFrame({"1 Pzt": [True, False], "2 Sal": [False, True]}, index=["Eski", "Veli"])
    tercih = pd.DataFrame({"1": ["", ""]}, index=["Eski", "Veli"])
    satirlar = [{"Tarih": "1 Pzt", "AYB": "Eski"}, {"Tarih": "2 Sal", "AYB": "Veli"}]
    monkeypatch.setattr(nobet_paylasim, "load_schedule",
                        lambda *a, **k: (None, sema, tercih, None, satirlar))
    monkeypatch.setattr(nobet_paylasim, "_cached_settings",
                        lambda owner: {"team": "Yeni, Veli", "name_aliases": {"Eski": "Yeni"}})
    rows, roles, schedule, prefs = nobet_paylasim._shared_rows("sahip", 2026, 6)
    assert rows[0]["AYB"] == "Yeni" and rows[1]["AYB"] == "Veli"
    assert "Yeni" in schedule.index and "Eski" not in schedule.index
    assert "Yeni" in prefs.index


def test_bos_gunun_tercihi_ve_devir_aciklamasi():
    from nobet_analiz import explain_load
    frame, cols = _ay(2026, 10, {"Ali": [1, 5], "Ece": []})
    prefs = pd.DataFrame(0, index=frame.index, columns=cols)
    prefs.loc["Ali", cols[:2]] = 1
    period = (2026, 10)
    table, _ = yil_ozeti({period: frame[[cols[0], cols[4]]]}, {period: prefs.to_json()},
                         2026, {}, ["Ali", "Ece"], {})
    assert table.iloc[0]["Tercih karşılandı"] == "1/2"
    lines = explain_load(frame, "Ali", {}, {("Ali", cols[0])}, prefs, {},
                         lambda trial, c: [(nobet_core.MISSING_DAY_FREE_LABEL, ["Ece"])])
    assert cols[4] in lines[-1] and "Ece" in lines[-1] and cols[0] not in lines[-1]


def test_son_nobet_hafta_ici_olsa_da_hafta_sonu_hatirlanir():
    from nobet_algoritma import prior_weekend_weeks

    class Shifts(dict):
        weekends = {"Ali": -3}  # 27 Eylül Pazar

    days = nobet_core.build_gun_detaylari(2026, 10, 31, set())
    assert prior_weekend_weeks(days, Shifts(Ali=0)) == prior_weekend_weeks(days, {"Ali": -3})
    assert "Ali" in prior_weekend_weeks(days, Shifts(Ali=0))
