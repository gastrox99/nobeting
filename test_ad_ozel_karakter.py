# -*- coding: utf-8 -*-
"""Adlarda "$" ve Markdown işaretleri: PNG düşmemeli, uyarılarda düz yazı kalmalı."""
import pandas as pd
import pytest

import nobet_disa_aktar as da

GUNLER = {1: {"day_num": 1, "full_date": "01.01.2027", "weekend": False, "holiday": False}}


@pytest.mark.parametrize("ad", [r"Ali $\x$ Veli", "Ali $5 Veli $3", "$Can$"])
def test_ortak_liste_png_dolar_isareti_adda_dusmez(ad):
    png = da.ortak_liste_png([{"AYB": ad, "GYB": "Su"}], ["AYB", "GYB"], {1: ("U1", "U2")}, GUNLER)
    assert png[:4] == b"\x89PNG"


@pytest.mark.parametrize("ad", [r"Ali $\x$ Veli", "$Can$"])
def test_liste_png_dolar_isareti_adda_dusmez(ad):
    df = pd.DataFrame({"Tarih": ["1 Oca Cum"], "AYB": [ad], "GYB": ["Su"]})
    assert da.convert_df_to_png(df)[:4] == b"\x89PNG"


def test_dolar_isareti_resimde_formul_olmaz(monkeypatch):
    figler = []
    monkeypatch.setattr(da.plt, "close", lambda f: figler.append(f))
    da.ortak_liste_png([{"AYB": "Ali $5 Veli $3", "GYB": "Su"}], ["AYB", "GYB"], {1: ("U1", "U2")}, GUNLER)
    tablo = [c for c in figler[0].axes[0].get_children() if c.__class__.__name__ == "Table"][0]
    assert all(not h.get_text().get_parse_math() for h in tablo.get_celld().values())


def test_adda_iki_nokta_ve_virgul_temizlenir_limit_adla_birlikte_kalir():
    from nobet_core import parse_person_limits_with_issues, team_settings_texts
    adlar, limit = team_settings_texts([{"name": "Ali: gece", "min": 1, "max": 3}, {"name": "Ece, Su", "min": 0, "max": 5}])
    assert adlar == "Ali gece, Ece Su"
    limitler, gecersiz, hata = parse_person_limits_with_issues(limit)
    assert limitler["Ali gece"]["max"] == 3 and limitler["Ece Su"]["max"] == 5 and not gecersiz
