# -*- coding: utf-8 -*-
"""Sabit görev yeri yer bazında (9 Ara 2026, PR C): "AYB" seçilir, yuva ("AYB 1") değil."""
import random

import pandas as pd

from nobet_core import (active_fixed_roles, apply_fixed_roles, distribute_roles, fixed_role_conflicts,
                        normalize_role_places)

YER = normalize_role_places("AYB:3, GYB:1")
GRUPLAR, ROLLER = YER["groups"], YER["names"]  # AYB 1, AYB 2, AYB 3, GYB


def test_iki_kisi_ayni_yere_sabit_hep_o_yerde():
    gunler = [["K1", "K2", "K3", "K4"] for _ in range(60)]
    satirlar, _ = distribute_roles([f"g{i}" for i in range(60)], gunler, ROLLER,
                                   {"K1": "AYB", "K2": "AYB"}, rng=random.Random(1), groups=GRUPLAR)
    for satir in satirlar:
        assert satir["GYB"] not in ("K1", "K2")
        assert {"K1", "K2"} <= {satir["AYB 1"], satir["AYB 2"], satir["AYB 3"]}


def test_yer_kapasitesinden_fazla_sabit_kisi_hata_vermez():
    gunler = [["K1", "K2", "K3", "K4"]]
    satirlar, _ = distribute_roles(["g"], gunler, ROLLER, {p: "GYB" for p in gunler[0]},
                                   rng=random.Random(1), groups=GRUPLAR)
    assert sorted(v for k, v in satirlar[0].items() if k != "Tarih") == ["K1", "K2", "K3", "K4"]


def test_eski_yuva_kaydi_yere_cevrilir():
    ham = {"K1": "AYB 2", "K2": "GYB", "K3": "AYB", "Eski": "AYB 1", "K4": "Yok"}
    assert active_fixed_roles(ham, ["K1", "K2", "K3", "K4"], ROLLER, GRUPLAR) == {"K1": "AYB", "K2": "GYB", "K3": "AYB"}


def test_tek_yerde_sabit_gorev_etkisiz():
    gr = normalize_role_places("AYB:5")["groups"]
    assert active_fixed_roles({"K1": "AYB 2"}, ["K1"], normalize_role_places("AYB:5")["names"], gr) == {}


def test_cakisma_yer_kapasitesine_gore():
    cizelge = pd.DataFrame({"d1": [True] * 4}, index=["K1", "K2", "K3", "K4"])
    tumu = {p: "AYB" for p in cizelge.index}
    assert fixed_role_conflicts(cizelge, ["d1"], {p: "AYB" for p in ["K1", "K2", "K3"]}, GRUPLAR) == []
    assert fixed_role_conflicts(cizelge, ["d1"], tumu, GRUPLAR) == [("d1", "AYB", ["K1", "K2", "K3", "K4"])]


def test_mevcut_satir_yere_tasinir_yerindekiler_kalir():
    satir = {"Tarih": "g", "AYB 1": "K1", "AYB 2": "K3", "AYB 3": "K4", "GYB": "K2"}
    yeni = apply_fixed_roles(satir, ROLLER, {"K1": "AYB", "K2": "AYB"}, GRUPLAR)
    assert yeni["AYB 1"] == "K1"          # zaten AYB'de: yeri değişmez
    assert yeni["GYB"] != "K2"
    assert "K2" in (yeni["AYB 1"], yeni["AYB 2"], yeni["AYB 3"])
    assert sorted(v for k, v in yeni.items() if k != "Tarih") == ["K1", "K2", "K3", "K4"]


def test_gruplarsiz_eski_davranis():
    satir = {"Tarih": "g", "AYB": "Can", "GYB": "Ali"}
    assert apply_fixed_roles(satir, ["AYB", "GYB"], {"Ali": "AYB"}) == {"Tarih": "g", "AYB": "Ali", "GYB": "Can"}
