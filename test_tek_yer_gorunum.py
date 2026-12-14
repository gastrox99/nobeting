# -*- coding: utf-8 -*-
"""Çok kişilik görev yerinde "AYB 1…AYB 5" yuva numaraları kullanıcıya görünmemeli (9 Ara 2026, PR A)."""
from datetime import date

from nobet_core import (build_person_ics, build_share_text, infer_place_groups, normalize_role_places,
                        on_duty_summary, place_of_role, place_values)

YER = normalize_role_places("AYB:3, GYB:1")
GRUPLAR = YER["groups"]
ROLLER = YER["names"]  # AYB 1, AYB 2, AYB 3, GYB
ROWS = [{"Tarih": "01.10.2026 Per", "AYB 1": "Ali", "AYB 2": "Can", "AYB 3": "Eda", "GYB": "Su"}]


def test_yer_adi_ve_degerler():
    assert place_of_role("AYB 2", GRUPLAR) == "AYB"
    assert place_of_role("GYB", GRUPLAR) == "GYB"
    assert place_of_role("Ek 1", GRUPLAR) == "Ek 1"
    assert place_values(ROWS[0], GRUPLAR) == [("AYB", ["Ali", "Can", "Eda"]), ("GYB", ["Su"])]


def test_yer_gruplarini_adlardan_cikar():
    assert infer_place_groups(ROLLER) == GRUPLAR
    assert infer_place_groups(["AYB", "GYB"]) == [("AYB", ["AYB"]), ("GYB", ["GYB"])]
    assert infer_place_groups(["Nöbetçiler"]) == [("Nöbetçiler", ["Nöbetçiler"])]


def test_whatsapp_yuva_numarasi_yazmaz():
    text = build_share_text(ROWS, ROLLER, 2026, 10, gruplar=GRUPLAR)
    assert "AYB: Ali, Can, Eda · GYB: Su" in text
    assert "AYB 1" not in text


def test_whatsapp_gruplarsiz_eskisi_gibi():
    assert "AYB 1: Ali" in build_share_text(ROWS, ROLLER, 2026, 10)


def test_nobetci_ozeti_yer_adi_yazar():
    out = on_duty_summary(ROWS, ROLLER, 2026, 10, date(2026, 10, 1), gruplar=GRUPLAR)
    assert out == [("Bugün", "Ali (AYB) · Can (AYB) · Eda (AYB) · Su (GYB)")]


def test_ics_yer_adi_yazar():
    ics = build_person_ics("Ali", ROWS, ROLLER, 2026, 10, gruplar=GRUPLAR)
    assert "AYB 1" not in ics and "Nöbet (AYB)" in ics
    assert "Can (AYB)" in ics


def test_paylasim_tablosu_yerde_birlesir():
    from nobet_core import place_table_row
    assert place_table_row(ROWS[0], GRUPLAR) == {"AYB": "Ali, Can, Eda", "GYB": "Su"}
    assert place_table_row({"AYB 1": "-", "AYB 2": "-", "GYB": "-"}, [("AYB", ["AYB 1", "AYB 2"]), ("GYB", ["GYB"])]) == {"AYB": "-", "GYB": "-"}


def test_siradaki_nobet_yer_adi_yazar():
    from nobet_core import next_shift, next_shift_text
    sonuc = next_shift([((2026, 10), ROWS, ROLLER)], "Can", date(2026, 10, 1))
    assert sonuc["roles"] == ["AYB"]
    assert "AYB 2" not in next_shift_text(sonuc, date(2026, 10, 1))


def _takvim_ac(yer_metni, kisi=None):
    """Uygulamayı 9 kişiyle açar, her güne 4 nöbetçi koyar; (düğme adları, sayfa metni) döner."""
    import re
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
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, **fakes):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=180)
        at.session_state["isimler_text"] = ", ".join(f"A{i}" for i in range(1, 10))
        at.session_state["role_names_text"] = yer_metni
        if kisi:
            at.session_state["kisi_sayisi_val"] = kisi
        at.session_state["storage_init"] = {}
        at.session_state["yil_val"], at.session_state["ay_val"] = 2026, 10
        at.run()
        sb = at.session_state["schedule_bool"].copy()
        sb.iloc[:, :] = False
        for j in range(sb.shape[1]):
            for k in range(4):
                sb.iloc[(j + k) % 9, j] = True
        at.session_state["schedule_bool"] = sb
        at.session_state["should_regenerate_assignments"] = True
        at.run()
        assert [e.value for e in at.exception] == []
        metin = " ".join(m.value for m in at.markdown)
        return [b.label for b in at.button], metin, re.findall(r"AYB \d", metin)


def test_takvim_iki_yerde_yuva_numarasi_yok_degistir_duymesi_var():
    dugmeler, metin, sizan = _takvim_ac("AYB:3, GYB:1")
    assert sizan == []
    assert "AYB" in metin and "🔄" in dugmeler


def test_takvim_tek_yerde_etiket_ve_degistir_duymesi_yok():
    dugmeler, metin, sizan = _takvim_ac("AYB:4")
    assert sizan == [] and "AYB" not in metin
    assert "🔄" not in dugmeler


def test_tek_yer_adi_ve_kisi_sayisi_tek_yer_gibi_gorunur():
    # "AYB" yazıp günde 4 kişi seçmek "AYB:4" ile aynı olmalı ("Görev1" gibi yerler çıkmamalı).
    dugmeler, metin, sizan = _takvim_ac("AYB", kisi=4)
    import re
    assert sizan == [] and "AYB" not in metin and not re.search(r"Görev\d", metin)
    assert "🔄" not in dugmeler


def test_whatsapp_fazla_nobetci_sutunu_kaybolmaz():
    rows = [{**ROWS[0], "Ek 1": "Fatma"}]
    text = build_share_text(rows, ROLLER + ["Ek 1"], 2026, 10, gruplar=GRUPLAR)
    assert "GYB: Su · Ek 1: Fatma" in text
