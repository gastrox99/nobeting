# -*- coding: utf-8 -*-
"""Görev yeri başına kişi sayısı: "AYB:5, GYB:2" yazımı."""
import pandas as pd

from nobet_core import (
    apply_app_settings, build_gun_detaylari, distribute_roles, normalize_role_places,
    single_place_with_count,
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


def test_tek_yer_ve_kisi_sayisi_tek_yer_sayilir():
    # "AYB" yazıp kaydırıcıyı 3 yapınca "AYB, Görev1, Görev2" değil, 3 kişilik tek AYB olmalı.
    r = single_place_with_count("AYB", 3)
    assert r["groups"] == [("AYB", ["AYB 1", "AYB 2", "AYB 3"])]
    assert r["total"] == 3
    assert single_place_with_count("  AYB , ", 2)["names"] == ["AYB 1", "AYB 2"]


def test_tek_yer_donusumu_diger_yazimlara_dokunmaz():
    assert single_place_with_count("AYB", 1) is None
    assert single_place_with_count("AYB, GYB", 3) is None
    assert single_place_with_count("AYB:2", 3) is None
    assert single_place_with_count("", 3) is None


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


# --- Çıktılar: yer başlığı altında ayrı sütunlar ---
import io

import openpyxl


GRUPLAR = [("AYB", ["AYB 1", "AYB 2", "AYB 3"]), ("Acil", ["Acil"])]


def _liste():
    return pd.DataFrame({
        "Tarih": ["01.12.2026 Sal", "02.12.2026 Çar"],
        "AYB 1": ["Ali", "Can"], "AYB 2": ["Ayşe", "Deniz"], "AYB 3": ["Can", "Ali"], "Acil": ["Deniz", "Ayşe"],
    })


def test_yer_gruplari_sutun_sirasina_gore_ek_sutunlar_tek_basina_kalir():
    from nobet_disa_aktar import yer_gruplari
    df = _liste().assign(**{"Ek 1": ["-", "-"]})
    assert yer_gruplari(df.columns, GRUPLAR) == [
        ("AYB", ["AYB 1", "AYB 2", "AYB 3"]), ("Acil", ["Acil"]), ("Ek 1", ["Ek 1"]),
    ]


def test_nobet_yuku_yuva_sutunlari_yer_toplamina_iner():
    from nobet_core import collapse_place_columns
    yuk = pd.DataFrame({"Toplam": [4, 2], "AYB 1": [1, 0], "AYB 2": [1, 1], "AYB 3": [1, 0], "Acil": [1, 1]},
                       index=["Ali", "Can"])
    r = collapse_place_columns(yuk, GRUPLAR)
    assert list(r.columns) == ["Toplam", "AYB", "Acil"]
    assert r["AYB"].tolist() == [3, 1] and r["Acil"].tolist() == [1, 1]


def test_excel_cok_kisilik_yer_varsa_yer_baslikli_sayfa_eklenir_ilk_sayfa_ayni_kalir():
    from nobet_disa_aktar import convert_df_to_excel
    bos = pd.DataFrame({"Toplam": [1]}, index=["Ali"])
    veri = convert_df_to_excel(_liste(), bos, bos, yil=2026, gruplar=GRUPLAR)
    wb = openpyxl.load_workbook(io.BytesIO(veri))
    assert wb.sheetnames[0] == "Günlük Liste" and "Yer Başlıklı Liste" in wb.sheetnames
    assert [c.value for c in wb["Günlük Liste"][1]] == ["Tarih", "AYB 1", "AYB 2", "AYB 3", "Acil"]
    ws = wb["Yer Başlıklı Liste"]
    assert ws["B1"].value == "AYB" and ws["E1"].value == "Acil"
    assert "B1:D1" in {str(r) for r in ws.merged_cells.ranges}
    assert [ws.cell(2, c).value for c in (2, 3, 4)] == [1, 2, 3]
    assert [ws.cell(3, c).value for c in range(2, 6)] == ["Ali", "Ayşe", "Can", "Deniz"]


def test_excel_her_yer_tek_kisiyse_ek_sayfa_yok():
    from nobet_disa_aktar import convert_df_to_excel
    bos = pd.DataFrame({"Toplam": [1]}, index=["Ali"])
    liste = pd.DataFrame({"Tarih": ["01.12.2026 Sal"], "AYB": ["Ali"], "GYB": ["Can"]})
    veri = convert_df_to_excel(liste, bos, bos, yil=2026, gruplar=[("AYB", ["AYB"]), ("GYB", ["GYB"])])
    assert openpyxl.load_workbook(io.BytesIO(veri)).sheetnames == ["Günlük Liste", "Nöbet Yükü", "Ücret Özeti"]


def test_png_yer_basligi_ile_uretilir_ve_basliksiz_olandan_uzundur():
    from PIL import Image
    from nobet_disa_aktar import convert_df_to_png
    duz = Image.open(io.BytesIO(convert_df_to_png(_liste())))
    yerli = Image.open(io.BytesIO(convert_df_to_png(_liste(), gruplar=GRUPLAR)))
    assert yerli.size[1] > duz.size[1]


def test_nobet_yuku_sutun_adlariyla_cakisan_yer_adi_degisir():
    for ad in ("Cuma", "Toplam", "Hafta sonu", "Tatil", "Limit", "Uygun"):
        r = normalize_role_places(f"{ad}:2, GYB:1")
        assert r["groups"][0][0] == f"{ad} 2", ad
        assert any("benzersiz" in n for n in r["notes"])
        tek = normalize_role_places(f"{ad}, GYB:1")
        assert tek["groups"][0][0] == f"{ad} 2", ad


def test_noktali_virgul_ve_satir_sonu_virgul_gibi_ayirir():
    for metin in ("AYB:2; GYB:3", "AYB:2\nGYB:3"):
        assert normalize_role_places(metin)["total"] == 5, metin


def test_sifir_ya_da_eksi_kisi_uyari_notu_verir():
    for sayi in ("0", "-3"):
        r = normalize_role_places(f"AYB:{sayi}, GYB:2")
        assert r["total"] == 3
        assert any("kişi olamaz" in n for n in r["notes"])


def test_yer_adi_baska_yerin_yuvasiyla_cakismaz():
    for yazim in ("AYB 2:2, AYB:2", "AYB:2, AYB 2:2"):
        r = normalize_role_places(yazim)
        yerler = [p for p, _ in r["groups"]]
        assert len(set(yerler)) == 2, yazim
        assert len(set(r["names"])) == r["total"] == 4, yazim
        assert not set(yerler) & set(r["names"]), yazim
        assert r["notes"], yazim
