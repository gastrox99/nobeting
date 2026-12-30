# -*- coding: utf-8 -*-
"""Ekip aya özeldir (30 Aralık 2026): Ocak'tan çıkarılan kişi Aralık'taki nöbetleriyle kalır.

Tek ekip listesi bütün aylara uygulanıyordu; bir aydan çıkarılan kişinin önceki aylardaki
nöbetleri veritabanında durduğu hâlde ekranda kayboluyordu.
Gerçek PostgreSQL gerektirenler TEST_DATABASE_URL yoksa atlanır.
"""
import uuid
from calendar import monthrange
from datetime import date, datetime

import pandas as pd
import pytest

import db
import nobet_abonelik
import nobet_core
import nobet_paylasim
from nobet_core import build_gun_detaylari, merge_app_settings, month_team_now, own_alias_names, with_active_people
from nobet_ekip import ayin_ekibini_yukle, constraints_for_period
from nobet_yil import yil_ozeti
from test_koruma_db import TEST_DB, _session, _trouble, app_db  # noqa: F401 (fixture)

needs_db = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL tanımlı değil")
ARALIK_EKIBI = ["Ali", "Ayşe", "Can", "Derya"]
OCAK_EKIBI = ["Ali", "Ayşe", "Can"]


def _kaydet(yil, ay, ekip, nobetler, owner=""):
    """nobetler: {gün: (AYB, GYB)}"""
    sutunlar = list(build_gun_detaylari(yil, ay, monthrange(yil, ay)[1], set()))
    cizelge = pd.DataFrame(False, index=ekip, columns=sutunlar)
    satirlar = []
    for gun, sutun in enumerate(sutunlar, start=1):
        cift = nobetler.get(gun, ("-", "-"))
        for kisi in cift:
            if kisi != "-":
                cizelge.at[kisi, sutun] = True
        satirlar.append({"Tarih": f"{gun:02d}.{ay:02d}.{yil}", "AYB": cift[0], "GYB": cift[1]})
    assert db.save_schedule(f"Otomatik_{yil}_{ay:02d}", yil, ay, ekip, cizelge, owner=owner,
                            rows_liste=satirlar, settings_dict={"locked": [], "hidden": {}},
                            expected_version=db.FORCE)


def _ayarlar(ekip, owner="", yil=2027, ay=1, **ek):
    assert db.save_app_settings({"team": ", ".join(ekip), "year": yil, "month": ay,
                                 "role_names": "AYB, GYB", **ek}, owner, expected_version=db.FORCE)


def _tohum():
    assert db.init_db()
    _kaydet(2026, 12, ARALIK_EKIBI, {17: ("Ali", "Derya"), 19: ("Derya", "Can"), 20: ("Ali", "Ayşe")})
    _kaydet(2027, 1, OCAK_EKIBI, {5: ("Ali", "Can")})
    _ayarlar(OCAK_EKIBI)


def _ac(yil, ay):
    at = _session()
    at.session_state["yil_val"], at.session_state["ay_val"] = yil, ay
    at.run()
    assert [e.value for e in at.exception] == [] and _trouble(at) == []
    return at


def _bas(at, key):
    at.button(key=key).click()
    at.run()
    assert [e.value for e in at.exception] == [] and _trouble(at) == []


def _ekip(at):
    assert list(at.session_state["schedule_bool"].index) == at.session_state["isimler_cache"]
    return at.session_state["isimler_cache"]


def _gunler(at, kisi):
    satir = at.session_state["schedule_bool"].loc[kisi]
    return [int(sutun.split()[0]) for sutun in satir.index[satir]]


@needs_db
def test_ocaktan_cikarilan_kisi_aralikta_nobetleriyle_gorunur(app_db):  # noqa: F811
    _tohum()
    once = db.load_schedule("Otomatik_2026_12", 2026, 12)[4]
    at = _ac(2027, 1)
    assert _ekip(at) == OCAK_EKIBI
    _bas(at, "month_prev")
    assert _ekip(at) == ARALIK_EKIBI
    assert _gunler(at, "Derya") == [17, 19]
    assert at.session_state["hidden_people"] == {}
    satirlar = at.session_state["cached_rows_liste"]
    assert (satirlar[16]["GYB"], satirlar[18]["AYB"]) == ("Derya", "Derya")
    # Ocak'a dönünce kişi oraya geri gelmez; ad değişikliği sorusu da çıkmaz.
    _bas(at, "month_next")
    assert _ekip(at) == OCAK_EKIBI and "pending_rename" not in at.session_state
    assert db.load_schedule("Otomatik_2026_12", 2026, 12)[4] == once


@needs_db
def test_uygulama_dogrudan_aralikta_acilinca_da_gorunur(app_db):  # noqa: F811
    _tohum()
    _ayarlar(OCAK_EKIBI, yil=2026, ay=12)
    assert _gunler(_ac(2026, 12), "Derya") == [17, 19]


@needs_db
def test_ekrandan_cikarilan_kisi_yalniz_o_aydan_cikar(app_db):  # noqa: F811
    _tohum()
    _kaydet(2027, 1, ARALIK_EKIBI, {5: ("Ali", "Derya")})
    at = _ac(2027, 1)
    at.session_state["isimler_text"] = ", ".join(OCAK_EKIBI)
    at.run()
    assert _ekip(at) == OCAK_EKIBI
    _bas(at, "month_prev")
    assert _gunler(at, "Derya") == [17, 19]
    _bas(at, "month_next")
    assert _ekip(at) == OCAK_EKIBI
    assert _ekip(_ac(2027, 1)) == OCAK_EKIBI                          # sayfa yenilenince de
    assert db.load_schedule("Otomatik_2027_01", 2027, 1)[3]["hidden"]["Derya"]["shifts"] == [5]


@needs_db
def test_yerine_gelen_kisi_ad_degisikligi_sayilmaz(app_db):  # noqa: F811
    _tohum()
    _kaydet(2027, 1, OCAK_EKIBI + ["Yeni"], {5: ("Ali", "Yeni")})
    at = _ac(2027, 1)
    _bas(at, "month_prev")
    _bas(at, "month_next")
    assert _ekip(at) == OCAK_EKIBI + ["Yeni"]
    assert "pending_rename" not in at.session_state
    assert not (db.load_app_settings() or {}).get("name_aliases")


@needs_db
def test_kaydi_olmayan_ay_onceki_ayin_ekibiyle_baslar(app_db):  # noqa: F811
    _tohum()
    # Son bakılan ay Aralık; Şubat yine Ocak'ın ekibiyle açılır, ayrılan kişi dönmez.
    _ayarlar(ARALIK_EKIBI, yil=2027, ay=2)
    assert _ekip(_ac(2027, 2)) == OCAK_EKIBI


@needs_db
def test_adi_degisen_kisi_eski_ayda_guncel_adiyla_gelir(app_db):  # noqa: F811
    _tohum()
    _ayarlar(["Ali Can", "Ayşe", "Can"], name_aliases={"Ali": "Ali Can"})
    _kaydet(2027, 1, ["Ali Can", "Ayşe", "Can"], {5: ("Ali Can", "Can")})
    at = _ac(2027, 1)
    _bas(at, "month_prev")
    assert _ekip(at) == ["Ali Can", "Ayşe", "Can", "Derya"]
    assert _gunler(at, "Ali Can") == [17, 20]


@needs_db
def test_cikilan_ay_kaydedilemezse_ekibi_de_geri_gelir(app_db, monkeypatch):  # noqa: F811
    _tohum()
    at = _ac(2027, 1)
    cizelge = at.session_state["schedule_bool"].copy()
    cizelge.iloc[1, 9] = True
    at.session_state["schedule_bool"] = cizelge
    gercek = db.save_schedule
    monkeypatch.setattr(db, "save_schedule", lambda *a, **k: False)
    at.button(key="month_prev").click()
    at.run()
    monkeypatch.setattr(db, "save_schedule", gercek)
    assert (at.session_state["yil_val"], at.session_state["ay_val"]) == (2027, 1)
    assert _ekip(at) == OCAK_EKIBI and 10 in _gunler(at, "Ayşe")


@needs_db
def test_takvim_aboneligi_ve_paylasim_bakilan_aya_bagli_degil(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    assert db.init_db()
    owner = uuid.uuid4().hex
    _kaydet(2026, 11, ["Eski"], {5: ("Eski", "-")}, owner)
    _kaydet(2026, 12, ARALIK_EKIBI, {17: ("Ali", "Derya")}, owner)
    _kaydet(2027, 1, OCAK_EKIBI + ["Yeni"], {5: ("Ali", "Yeni")}, owner)
    monkeypatch.setattr(db, "_today", lambda: date(2026, 12, 30))
    link = db.create_share_link(owner, 0, 0)
    for bakilan in (ARALIK_EKIBI, OCAK_EKIBI + ["Yeni"]):
        _ayarlar(bakilan, owner)
        ekipler = []
        ayarlar = db.load_app_settings(owner=owner, active_teams_out=ekipler)
        kisiler = with_active_people(ayarlar, ekipler)["team"].split(", ")
        assert sorted(kisiler) == sorted(ARALIK_EKIBI + ["Yeni"])     # Kasım'dan ayrılan "Eski" yok
        for kisi in ("Derya", "Yeni"):
            jeton, _ = nobet_abonelik.create_feed(owner, kisi, link)
            assert "yenileyin" not in nobet_abonelik._calendar(jeton)
        assert not nobet_abonelik.create_feed(owner, "Eski", link)


def test_eski_ad_guncel_kisiyle_iki_kez_sayilmaz():
    ayarlar = {"team": "Ece", "name_aliases": {"Ali": "Ali Can"}}
    for ekipler in ([(["Ali", "Ece"], {}), (["Ali Can", "Can"], {})], [(["Ali Can", "Can"], {}), (["Ali", "Ece"], {})]):
        assert set(with_active_people(ayarlar, ekipler)["team"].split(", ")) == {"Ali Can", "Can", "Ece"}
    # Yeni ad hiçbir kayıtta yoksa da güncel ad gösterilir (ücret PIN'i ve abonelik ona bağlı).
    assert with_active_people(ayarlar, [(["Ali", "Ece"], {})])["team"] == "Ece, Ali Can"
    # Aynı ayda ikisi de varsa ya da ay kaydı öyle diyorsa eski adı alan başka biridir.
    assert with_active_people(ayarlar, [(["Ali", "Ali Can"], {})])["team"] == "Ece, Ali, Ali Can"
    assert with_active_people(
        ayarlar, [(["Ali Can", "Ece"], {}), (["Ali", "Ece"], {"Ali": "Ali Can"})])["team"] == "Ece, Ali Can, Ali"
    assert ayarlar["team"] == "Ece"


def test_gecmis_aya_bakilirken_ayrilan_kisiye_erisim_geri_gelmez(monkeypatch):
    ayarlar = {"team": "Ali, Eski", "year": 2026, "month": 11}
    monkeypatch.setattr(nobet_core, "now_tr", lambda: datetime(2026, 12, 30))
    assert with_active_people(ayarlar, [(["Ali", "Can"], {})])["team"] == "Ali, Can"
    # Bakılan ay bu ay ya da sonrasıysa oradaki ekip de geçerlidir.
    assert with_active_people({**ayarlar, "month": 12}, [(["Can"], {})])["team"] == "Ali, Eski, Can"
    assert with_active_people(ayarlar, [])["team"] == "Ali, Eski"     # bu ay ve sonrası hiç kayıtlı değil


def test_eski_ad_ekrandaki_aya_bakmadan_cozulur():
    adlar = {"Ali": "Ali Can"}
    assert month_team_now(["Ali", "Ece"], adlar) == ["Ali Can", "Ece"]
    assert month_team_now(["Ali", "Ali Can"], adlar) == ["Ali", "Ali Can"]
    # Eski adı sonradan alan yeni kişi: ayın kaydındaki işaret onu ayırır.
    kendi = own_alias_names(["Ali", "Ece"], adlar)
    assert kendi == {"Ali": "Ali Can"} and own_alias_names(["Ali Can"], adlar) == {}
    assert month_team_now(["Ali", "Ece"], adlar, kendi) == ["Ali", "Ece"]
    # Öbür kişinin adı yine değişse de işaret geçerlidir; yeni kişinin kendi adı değişirse uygulanır.
    assert month_team_now(["Ali"], {"Ali": "A. Can", "Ali Can": "A. Can"}, kendi) == ["Ali"]
    assert month_team_now(["Ali"], {"Ali": "Ali Kaya"}, kendi) == ["Ali Kaya"]


@needs_db
def test_adi_degisip_ayrilan_kisi_eski_ayda_guncel_adiyla_gelir(app_db):  # noqa: F811
    _tohum()
    _ayarlar(["Ayşe", "Can"], name_aliases={"Ali": "Ali Can"})
    _kaydet(2027, 1, ["Ayşe", "Can"], {5: ("Ayşe", "Can")})
    at = _ac(2027, 1)
    _bas(at, "month_prev")
    assert _ekip(at) == ["Ali Can", "Ayşe", "Can", "Derya"]
    assert _gunler(at, "Ali Can") == [17, 20]


@needs_db
def test_eski_adi_alan_yeni_kisi_kendi_adiyla_kalir(app_db):  # noqa: F811
    _tohum()
    _ayarlar(OCAK_EKIBI, name_aliases={"Yeni": "Ali"})
    at = _ac(2027, 1)
    for ekip in ("Ali, Ayşe, Can, Yeni", "Ayşe, Can, Yeni"):           # önce gelir, sonra Ali ayrılır
        at.session_state["isimler_text"] = ekip
        at.run()
    assert _ekip(at) == ["Ayşe", "Can", "Yeni"]
    _bas(at, "month_prev")
    assert _ekip(at) == ARALIK_EKIBI
    _bas(at, "month_next")
    assert _ekip(at) == ["Ayşe", "Can", "Yeni"]


@needs_db
def test_ay_degisimi_yarida_kesilip_donulurse_ekip_geri_gelir(app_db):  # noqa: F811
    _tohum()
    at = _ac(2027, 1)
    _bas(at, "month_prev")
    # › çalışması ekip yazıldıktan hemen sonra kesilmiş, ardından ‹ basılmış gibi.
    at.session_state["isimler_text"] = ", ".join(OCAK_EKIBI)
    at.session_state["isimler_cache"] = list(OCAK_EKIBI)
    at.session_state["ekip_donemi"] = (2027, 1)
    at.run()
    assert _ekip(at) == ARALIK_EKIBI and _gunler(at, "Derya") == [17, 19]
    assert at.session_state["hidden_people"] == {}


@needs_db
def test_ekip_bosaltilinca_diger_ayin_ekibi_bosalmaz(app_db):  # noqa: F811
    _tohum()
    at = _ac(2027, 1)
    at.session_state["isimler_text"] = ""
    at.run()
    _bas(at, "month_prev")
    assert _ekip(at) == ARALIK_EKIBI and _gunler(at, "Derya") == [17, 19]
    assert db.load_schedule("Otomatik_2026_12", 2026, 12)[0] == ARALIK_EKIBI


@needs_db
@pytest.mark.parametrize("dugme, hedef", [("month_prev", ARALIK_EKIBI), ("month_next", OCAK_EKIBI + ["Derya"])])
def test_kutuya_yazip_hemen_ay_degisince_duzenleme_kaybolmaz(app_db, dugme, hedef):  # noqa: F811
    _tohum()
    at = _session()
    at.session_state["yil_val"], at.session_state["ay_val"] = 2027, 1
    at.session_state["settings_expanded"] = True
    at.run()
    at.text_input(key="w_ekip_ad_3").set_value("Derya")               # sondaki boş satır
    _bas(at, dugme)
    assert (at.session_state["yil_val"], at.session_state["ay_val"]) == ((2026, 12) if dugme == "month_prev" else (2027, 2))
    assert _ekip(at) == hedef
    assert db.load_schedule("Otomatik_2027_01", 2027, 1)[0] == OCAK_EKIBI + ["Derya"]


@needs_db
def test_kutuda_ad_degisip_hemen_ay_degisince_once_soru_sorulur(app_db):  # noqa: F811
    _tohum()
    at = _session()
    at.session_state["yil_val"], at.session_state["ay_val"] = 2027, 1
    at.session_state["settings_expanded"] = True
    at.run()
    at.text_input(key="w_ekip_ad_2").set_value("Canan")
    _bas(at, "month_prev")
    assert (at.session_state["yil_val"], at.session_state["ay_val"]) == (2027, 1)
    assert at.session_state["pending_rename"]["renames"] == {"Can": "Canan"}
    _bas(at, "ad_ayni_kisi")
    _bas(at, "month_prev")
    assert _ekip(at) == ["Ali", "Ayşe", "Canan", "Derya"]


def test_kaydi_olmayan_ayin_kisitlari_ekiple_ayni_aydan_gelir():
    ss = {"limits_text": "Ali:0-4:1", "limits_by_period": {"2027-02": "Derya:0-9:3"}, "limits_period": "2026-12"}
    constraints_for_period(ss, "2027-03", "2027-02")
    assert ss["limits_text"] == "Derya:0-9:3"
    assert ss["limits_by_period"]["2026-12"] == "Ali:0-4:1"


@needs_db
def test_ay_atlaninca_ekip_ve_sinirlar_ayni_aydan(app_db):  # noqa: F811
    _tohum()
    _ayarlar(ARALIK_EKIBI, yil=2026, ay=12, limits_text="Derya:0-4:1",
             limits_by_period={"2026-12": "Derya:0-4:1", "2027-01": "Ali:0-9:3"})
    at = _ac(2026, 12)
    at.session_state["yil_val"], at.session_state["ay_val"] = 2027, 2
    at.run()
    assert _ekip(at) == OCAK_EKIBI and at.session_state["limits_text"] == "Ali:0-9:3"


@needs_db
def test_ekip_bosken_yazilan_yeni_ekip_kayittakiyle_degismez(app_db):  # noqa: F811
    _tohum()
    _ayarlar([])
    at = _ac(2027, 1)
    at.session_state["isimler_text"] = "Yeni, Kişi"
    at.run()
    assert _ekip(at) == ["Yeni", "Kişi"]
    _bas(at, "month_prev")
    assert _ekip(at) == ARALIK_EKIBI
    _bas(at, "month_next")
    assert _ekip(at) == ["Yeni", "Kişi"]


def test_ay_zaten_yukluyse_ya_da_ekip_bossa_okunmaz():
    def okuma(*_a):
        raise AssertionError("okunmamalı")
    assert ayin_ekibini_yukle({"isimler_text": " "}, (2027, 1), okuma) is None
    assert ayin_ekibini_yukle(
        {"isimler_text": "Ali", "schedule_bool": 1, "loaded_period": (2027, 1)}, (2027, 1), okuma) is None


def test_ayri_aylara_bakan_iki_cihazda_ekip_farki_cakisma_degil():
    taban = {"team": "Ali, Derya", "year": 2026, "month": 12, "title": "x"}
    benim = {**taban, "team": "Ali", "month": 1, "year": 2027}
    onlarin = {**taban, "team": "Ali, Derya, Can"}
    birlesik, alinacak = merge_app_settings(taban, benim, onlarin)
    assert birlesik["team"] == "Ali" and alinacak == {}
    # Yalnız öbür cihaz başka aya geçtiyse bu oturumun ekibi değişmez.
    assert merge_app_settings(taban, {**taban, "title": "y"}, benim)[1] == {}
    # Aynı aya bakıp ekibi farklı değiştirdilerse gerçek çakışmadır.
    assert merge_app_settings(taban, {**taban, "team": "Ali"}, onlarin) is None


@needs_db
def test_ay_acilirken_kayit_bir_kez_okunur(app_db, monkeypatch):  # noqa: F811
    _tohum()
    okunan = []
    gercek = db.load_schedule
    monkeypatch.setattr(db, "load_schedule", lambda *a, **k: okunan.append(a[1:3]) or gercek(*a, **k))
    at = _ac(2027, 1)
    _bas(at, "month_prev")
    assert okunan == [(2027, 1), (2026, 12)]


@needs_db
def test_ad_sorusu_baska_ayda_cevaplanamaz(app_db):  # noqa: F811
    _tohum()
    at = _session()
    at.session_state["settings_expanded"] = True
    at.run()
    at.text_input(key="w_ekip_ad_2").set_value("Canan")
    at.run()
    assert "pending_rename" in at.session_state
    _bas(at, "month_next")                                            # Şubat aynı ekiple açılır
    assert _ekip(at) == OCAK_EKIBI and "pending_rename" not in at.session_state


@needs_db
def test_geri_yazilan_kisinin_nobeti_hemen_ay_degisince_de_kaydedilir(app_db):  # noqa: F811
    _tohum()
    _kaydet(2027, 1, ARALIK_EKIBI, {31: ("Ali", "Derya")})
    at = _ac(2027, 1)
    at.session_state["isimler_text"] = ", ".join(OCAK_EKIBI)
    at.run()
    at.session_state["settings_expanded"] = True
    at.run()
    at.text_input(key="w_ekip_ad_3").set_value("Derya")
    _bas(at, "month_next")
    assert at.session_state["ay_val"] == 2
    ekip, cizelge, _, ayarlar, _ = db.load_schedule("Otomatik_2027_01", 2027, 1)
    satir = cizelge.loc["Derya"]
    assert ekip == ARALIK_EKIBI and [int(c.split()[0]) for c in satir.index[satir]] == [31]
    assert ayarlar["hidden"] == {}


@needs_db
def test_eski_adi_tasiyan_yeni_kisi_diger_aylarin_hesabinda_karismaz(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    assert db.init_db()
    owner = uuid.uuid4().hex
    _kaydet(2026, 12, ["Ali", "Ece"], {5: ("Ali", "Ece")}, owner)
    _kaydet(2027, 1, ["Ali", "Ece"], {1: ("Ali", "Ece"), 2: ("Ali", "-")}, owner)
    kayit = db.load_schedule("Otomatik_2027_01", 2027, 1, owner=owner)
    assert db.save_schedule("Otomatik_2027_01", 2027, 1, kayit[0], kayit[1], owner=owner, rows_liste=kayit[4],
                            settings_dict={"own_names": {"Ali": "Ali Can"}}, expected_version=db.FORCE)
    cizelgeler, tercihler = db.load_auto_saved_assignments([(2026, 12), (2027, 1)], owner=owner, include_preferences=True)
    adlar, ekip = {"Ali": "Ali Can"}, ["Ali Can", "Ece"]
    assert set(yil_ozeti(cizelgeler, tercihler, 2026, adlar, ekip, {})[0]["Kişi"]) == {"Ali Can", "Ece"}
    tablo = yil_ozeti(cizelgeler, tercihler, 2027, adlar, ekip, {})[0].set_index("Kişi")
    assert tablo["Nöbet"].to_dict() == {"Ece": 1, "Ali": 2}


@needs_db
def test_tireli_adli_yasak_cift_ad_degisince_diger_ayda_bozulmaz(app_db):  # noqa: F811
    assert db.init_db()
    _kaydet(2026, 12, ["Ayşe-Nur", "Can", "Ece"], {5: ("Can", "Ece")})
    _kaydet(2027, 1, ["Can", "Ece"], {5: ("Can", "Ece")})
    _ayarlar(["Can", "Ece"], forbidden_by_period={"2026-12": "Ayşe-Nur-Can", "2027-01": ""})
    at = _session()
    at.session_state["settings_expanded"] = True
    at.run()
    at.text_input(key="w_ekip_ad_0").set_value("Canan")
    at.run()
    _bas(at, "ad_ayni_kisi")
    _bas(at, "month_prev")
    assert _ekip(at) == ["Ayşe-Nur", "Canan", "Ece"]
    assert at.session_state["forbidden_pairs"] == {("Ayşe-Nur", "Canan")}


def test_yil_ozeti_acik_ayin_ekibine_bagli_degil():
    """Adı değişen kişi, ekibinde olmadığı ay açıkken de tek satırdır."""
    cizelgeler = {
        (2026, 1): pd.DataFrame({"5 Pzt": [True]}, index=["Ali"]),
        (2026, 2): pd.DataFrame({"5 Per": [True]}, index=["Ali Can"]),
    }
    tablo = yil_ozeti(cizelgeler, {}, 2026, {"Ali": "Ali Can"}, ["Ece"], {})[0].set_index("Kişi")
    assert tablo["Nöbet"].to_dict() == {"Ali Can": 2}


def test_yayinda_eski_adi_alan_yeni_kisi_karismaz(monkeypatch):
    satirlar = [{"Tarih": "05.12.2026", "AYB": "Ali", "GYB": "Ece"}]
    cizelge = pd.DataFrame({"5 Cmt": [True, True]}, index=["Ali", "Ece"])
    monkeypatch.setattr(nobet_paylasim, "_cached_settings",
                        lambda _o: {"team": "Ali Can, Ali, Ece", "name_aliases": {"Ali": "Ali Can"}})
    for ayarlar, beklenen in (({}, "Ali Can"), ({"own_names": {"Ali": "Ali Can"}}, "Ali")):
        monkeypatch.setattr(nobet_paylasim, "load_schedule",
                            lambda *a, _s=ayarlar, **k: (["Ali", "Ece"], cizelge, None, _s, satirlar))
        assert nobet_paylasim._shared_rows("", 2026, 12)[0][0]["AYB"] == beklenen


def test_veritabani_yokken_bos_gorunen_ekip_kayittakini_engellemez():
    ss = {"isimler_text": ""}
    assert ayin_ekibini_yukle(ss, (2027, 1), None) is None
    ss["app_settings_load_failed"] = True
    kayit = (["Ali", "Can"], None, None, {}, None)
    assert ayin_ekibini_yukle(ss, (2027, 1), lambda *a: kayit)["kayit"] is kayit
    assert ss["isimler_text"] == "Ali, Can" and "ekip_bos_donem" not in ss


def test_cakismada_atilan_ekip_yeni_aya_tasinmaz():
    def okuma(sonuc, _bozuk):
        sonuc["previous"] = ((2027, 1), ["Ali", "Yeni"], {})
    ss = {"isimler_text": "Ali", "ekip_donemi": (2027, 1), "loaded_period": (2027, 1),
          "schedule_bool": pd.DataFrame(index=["Ali"])}
    kopya = dict(ss)
    ayin_ekibini_yukle(kopya, (2027, 2), okuma)
    assert kopya["isimler_text"] == "Ali"                             # çakışma yok: ekrandaki en güncel
    ss["autosave_blocked_period"] = (2027, 1)
    ayin_ekibini_yukle(ss, (2027, 2), okuma)
    assert ss["isimler_text"] == "Ali, Yeni"


@needs_db
def test_baska_ayda_adi_degisen_cikarilmis_kisi_geri_yazilinca_nobeti_doner(app_db):  # noqa: F811
    _tohum()
    _kaydet(2027, 1, ARALIK_EKIBI, {5: ("Ali", "Derya")})
    at = _ac(2027, 1)
    at.session_state["isimler_text"] = ", ".join(OCAK_EKIBI)
    at.run()
    at.session_state["settings_expanded"] = True
    _bas(at, "month_prev")
    at.text_input(key="w_ekip_ad_3").set_value("Derya K")
    at.run()
    _bas(at, "ad_ayni_kisi")
    _bas(at, "month_next")
    at.text_input(key="w_ekip_ad_3").set_value("Derya K")
    at.run()
    assert _ekip(at) == OCAK_EKIBI + ["Derya K"] and _gunler(at, "Derya K") == [5]
