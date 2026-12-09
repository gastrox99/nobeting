# -*- coding: utf-8 -*-
"""Excel ve PNG çıktısında uzun kişi adları sığmalı."""
from io import BytesIO

import matplotlib.pyplot as plt
import openpyxl
import pandas as pd

import nobet_disa_aktar as da

UZUN = "Prof. Dr. Abdurrahman Mehmetçioğlu"


def _liste():
    return pd.DataFrame({"Tarih": ["1 Ara Sal", "2 Ara Çar"], "AYB": [UZUN, "Ali"], "GYB": ["Su", UZUN]})


def test_excel_sutunlari_uzun_adi_gosterecek_kadar_genis():
    liste = _liste()
    yuk = pd.DataFrame({"Toplam": [1, 1]}, index=[UZUN, "Ali"])
    veri = da.convert_df_to_excel(liste, yuk, yuk.copy())
    wb = openpyxl.load_workbook(BytesIO(veri))
    ws = wb["Günlük Liste"]
    assert ws.column_dimensions["B"].width >= len(UZUN) * 0.9
    assert ws.column_dimensions["B"].max >= 3  # openpyxl aynı genişlikteki B:C'yi tek kayıtta verir
    assert wb["Nöbet Yükü"].column_dimensions["A"].width >= len(UZUN) * 0.9


def test_png_hucre_metinleri_hucreye_sigar(monkeypatch):
    figler = []
    monkeypatch.setattr(da.plt, "close", lambda f: figler.append(f))
    cok = pd.DataFrame({"Tarih": ["1 Ara Sal"], **{f"AYB {i}": [UZUN] for i in range(1, 6)}, "GYB 1": [UZUN]})
    grup = [("AYB", [f"AYB {i}" for i in range(1, 6)]), ("GYB", ["GYB 1"])]
    da.convert_df_to_png(cok, gruplar=grup)
    fig = figler[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tablo = [c for c in fig.axes[0].get_children() if c.__class__.__name__ == "Table"][0]
    for hucre in tablo.get_celld().values():
        if hucre.get_text().get_text():
            assert hucre.get_text().get_window_extent(r).width <= hucre.get_window_extent(r).width + 1
    plt.close(fig)
