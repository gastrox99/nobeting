# -*- coding: utf-8 -*-
"""Tek görev yeri küçük düzeltmeleri (9 Ara 2026, PR B): Excel'de yinelenen sütun, eski öğüt, Sabit görev yeri kutusu."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import openpyxl
import pandas as pd

import db
from nobet_core import validate_inputs
from nobet_disa_aktar import convert_df_to_excel


def test_excel_nobet_yuku_tek_yerde_toplamla_ayni_sutunu_tekrarlamaz():
    liste = pd.DataFrame({"Tarih": ["01.10.2026 Per"], "AYB": ["Ali, Can"]})
    yuk = pd.DataFrame({"AYB": [3, 2], "Toplam": [3, 2], "Hafta sonu": [1, 0]}, index=["Ali", "Can"])
    xl = convert_df_to_excel(liste, yuk, pd.DataFrame({"Ücret": [1, 2]}, index=["Ali", "Can"]),
                             gruplar=[("AYB", ["AYB 1", "AYB 2"])])
    basliklar = [c.value for c in openpyxl.load_workbook(BytesIO(xl))["Nöbet Yükü"][1]]
    assert "AYB" not in basliklar and "Toplam" in basliklar


def test_excel_iki_yerde_yer_sutunlari_kalir():
    liste = pd.DataFrame({"Tarih": ["01.10.2026 Per"], "AYB": ["Ali"], "GYB": ["Can"]})
    yuk = pd.DataFrame({"AYB": [3, 2], "GYB": [0, 1], "Toplam": [3, 3]}, index=["Ali", "Can"])
    xl = convert_df_to_excel(liste, yuk, pd.DataFrame({"Ücret": [1, 2]}, index=["Ali", "Can"]),
                             gruplar=[("AYB", ["AYB"]), ("GYB", ["GYB"])])
    basliklar = [c.value for c in openpyxl.load_workbook(BytesIO(xl))["Nöbet Yükü"][1]]
    assert "AYB" in basliklar and "GYB" in basliklar


def test_kapasite_uyarisi_olmayan_ayari_onermez():
    isimler = [f"K{i}" for i in range(8)]
    _, _, uyarilar = validate_inputs(isimler, 2026, 12, 31, [], 340.07, 1, 5)
    metin = " ".join(uyarilar)
    assert "bazı günler eksik kalacak" in metin
    assert "Dinlenmeyi azaltın" not in metin
    assert "günlük kişi sayısını azaltın" in metin


def _ayar_ac(yer_metni):
    from streamlit.testing.v1 import AppTest
    fakes = dict(
        init_db=lambda: True, get_last_error=lambda: None, is_database_configured=lambda: False, SCHEMA_VERSION="test",
        load_app_settings=lambda **k: None, save_app_settings=lambda *a, **k: True,
        load_schedule=lambda *a, **k: None, save_schedule=lambda *a, **k: True,
        load_auto_saved_assignments=lambda *a, **k: ({}, {}), list_backup_snapshots=lambda **k: [],
        get_share_link=lambda *a: None, ping_db=lambda: True,
        get_schedule_version=lambda *a, **k: None, get_settings_version=lambda *a, **k: None,
    )
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, **fakes):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=180)
        at.session_state["isimler_text"] = ", ".join(f"A{i}" for i in range(1, 10))
        at.session_state["role_names_text"] = yer_metni
        at.session_state["storage_init"] = {}
        at.session_state["yil_val"], at.session_state["ay_val"] = 2026, 10
        at.session_state["settings_expanded"] = True
        at.run()
        assert [e.value for e in at.exception] == []
        # Sabit görev yeri artık başlık düğmesi; yazılar ve düğme adları birlikte aranır.
        return " ".join([m.value for m in at.markdown] + [b.label for b in at.button])


def test_sabit_gorev_yeri_kutusu_tek_yerde_gizli_iki_yerde_var():
    assert "Sabit görev yeri" not in _ayar_ac("AYB:5")
    assert "Sabit görev yeri" in _ayar_ac("AYB:3, GYB:2")
