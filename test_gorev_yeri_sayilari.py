# -*- coding: utf-8 -*-
"""Görev yeri başına kişi sayısı: "AYB:5, GYB:2" yazımı."""
import pandas as pd

from nobet_core import (
    apply_app_settings, build_gun_detaylari, distribute_roles, normalize_role_places,
    run_scheduling_core,
)


def test_yer_sayi_yazimi_yerleri_ve_toplami_verir():
    r = normalize_role_places("AYB:5, GYB:2")
    assert r["total"] == 7
    assert r["names"] == ["AYB 1", "AYB 2", "AYB 3", "AYB 4", "AYB 5", "GYB 1", "GYB 2"]
    assert r["groups"] == [("AYB", ["AYB 1", "AYB 2", "AYB 3", "AYB 4", "AYB 5"]), ("GYB", ["GYB 1", "GYB 2"])]


def test_tek_kisilik_yer_adini_aynen_korur_sayisiz_yer_bir_kisidir():
    r = normalize_role_places("Servis:1, Poliklinik:2, Acil")
    assert r["names"] == ["Servis", "Poliklinik 1", "Poliklinik 2", "Acil"]
    assert r["total"] == 4


def test_iki_nokta_yoksa_eski_yazim_degismez():
    assert normalize_role_places("AYB, GYB") is None
    assert normalize_role_places("") is None
    assert normalize_role_places(":") is None


def test_toplam_en_fazla_12_olur_ve_not_dusulur():
    r = normalize_role_places("A:10, B:5")
    assert r["total"] == 12
    assert [len(s) for _, s in r["groups"]] == [10, 2]
    assert r["notes"]


def test_ayni_yer_adi_iki_kez_yazilirsa_numaralanir_kimse_kaybolmaz():
    r = normalize_role_places("AYB:2, AYB:2")
    assert len(set(r["names"])) == 4 == r["total"]


def test_gecersiz_sayi_bir_kisi_sayilir_ve_not_dusulur():
    r = normalize_role_places("A:x, B:2")
    assert r["total"] == 3
    assert r["notes"]


def test_yedi_kisilik_gun_yer_sayilarina_gore_dolar():
    isimler = [f"K{i}" for i in range(14)]
    r = normalize_role_places("AYB:5, GYB:2")
    gd = build_gun_detaylari(2026, 12, 31, [])
    sut = list(gd.keys())
    un = pd.DataFrame(0, index=isimler, columns=sut)
    s, _ = run_scheduling_core(isimler, sut, un, gd, min_bosluk=1, kisi_sayisi=r["total"], simulation_count=3)
    assert set(s.sum(axis=0)) == {7}
    gunler = [[p for p in isimler if s.loc[p, c]] for c in sut]
    rows, _ = distribute_roles(sut, gunler, r["names"])
    for row in rows:
        adlar = [row[n] for n in r["names"]]
        assert "-" not in adlar and len(set(adlar)) == 7


def test_ayar_kaydi_yediyi_kabul_eder():
    ss = {}
    apply_app_settings(ss, {"people_per_shift": 7, "role_names": "AYB:5, GYB:2"})
    assert ss["kisi_sayisi_val"] == 7
    assert ss["role_names_text"] == "AYB:5, GYB:2"
