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


def _uygulama(fixed=None):
    from pathlib import Path
    from unittest.mock import patch

    import db
    from streamlit.testing.v1 import AppTest
    fakes = dict(
        init_db=lambda: True, get_last_error=lambda: None, is_database_configured=lambda: False, SCHEMA_VERSION="test",
        load_app_settings=lambda **k: None, save_app_settings=lambda *a, **k: True,
        load_schedule=lambda *a, **k: None, save_schedule=lambda *a, **k: True,
        load_auto_saved_assignments=lambda *a, **k: ({}, {}), list_backup_snapshots=lambda **k: [],
        get_share_link=lambda *a: None, ping_db=lambda: True,
        get_schedule_version=lambda *a, **k: None, get_settings_version=lambda *a, **k: None,
    )
    patcher = patch.multiple(db, **fakes)
    env = patch.dict("os.environ", {"DATABASE_URL": ""})
    env.start(); patcher.start()
    at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=180)
    at.session_state["isimler_text"] = ", ".join(f"A{i}" for i in range(1, 10))
    at.session_state["role_names_text"] = "AYB:3, GYB:1"
    at.session_state["storage_init"] = {}
    at.session_state["yil_val"], at.session_state["ay_val"] = 2026, 10
    at.session_state["settings_expanded"] = True
    if fixed:
        at.session_state["fixed_roles"] = fixed
    return at, (env, patcher)


def test_ayarlarda_yer_secenegi_ve_eski_kayit_yere_cevrilir():
    at, (env, patcher) = _uygulama({"A1": "AYB 2"})
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        at.button(key="bolum_ac_sabit").click().run()  # bölüm kapalı başlar
        assert at.multiselect(key="w_sabit_gorev::AYB").value == ["A1"]   # eski "AYB 2" kaydı AYB'de görünür
        assert "w_sabit_gorev::AYB 1" not in [m.key for m in at.multiselect]
        at.multiselect(key="w_sabit_gorev::AYB").select("A2").run()
        assert [e.value for e in at.exception] == []
        assert at.session_state["fixed_roles"] == {"A1": "AYB", "A2": "AYB"}
    finally:
        patcher.stop(); env.stop()


def test_listede_ayni_yere_sabit_iki_kisi_hep_o_yerde():
    at, (env, patcher) = _uygulama({"A1": "AYB", "A2": "AYB"})
    try:
        at.run()
        sb = at.session_state["schedule_bool"].copy()
        sb.iloc[:, :] = False
        for j in range(sb.shape[1]):
            for k in (0, 1, 2, 3):   # A1, A2 her gün + iki kişi daha
                sb.iloc[k if k < 2 else (j + k) % 7 + 2, j] = True
        at.session_state["schedule_bool"] = sb
        at.session_state["should_regenerate_assignments"] = True
        at.run()
        assert [e.value for e in at.exception] == []
        for satir in at.session_state["cached_rows_liste"]:
            assert satir["GYB"] not in ("A1", "A2")
    finally:
        patcher.stop(); env.stop()
