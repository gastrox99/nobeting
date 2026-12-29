from streamlit.testing.v1 import AppTest


def test_excel_ve_yedek_ayri():
    at = AppTest.from_string("""
import streamlit as st
from nobet_yedek import render_backup_section, render_excel_section
st.session_state.backup_snapshots = []
render_backup_section("test", 2027, 1, ["Ali"], st.session_state.online)
render_excel_section(lambda: st.text("Excel giriş alanı"))
""")
    for online in (False, True):
        at.session_state["online"] = online
        at.run()
        assert not at.exception
        excel = [e for e in at.expander if e.label == "📥 Excel’den yükle"]
        assert len(excel) == 1 and excel[0].text[0].value == "Excel giriş alanı"
        assert any(e.label.startswith("💾 Yedek") for e in at.expander) == online


def test_uzman_paneli_istege_bagli():
    from test_bozuk_kayit import _app, _stop
    reads = []
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True,
                       load_uzman_list=lambda *args: reads.append(args))
    try:
        at.run()
        assert not at.exception and not reads
        assert any(e.label == "Gelişmiş eşleşme analizi" for e in at.expander)
        # Personel listesi idare şablonundaki tam adları da belirler: ortak liste anahtarı kapalıyken de görünür.
        assert len([e for e in at.expander if e.label.startswith("📇 Personel listesi")]) == 1
        at.toggle(key="uzman_birlestir").set_value(True).run()
        assert not at.exception and len(reads) == 1
        assert len([e for e in at.expander if e.label.startswith("📇 Personel listesi")]) == 1
        assert any(e.label.startswith("👥 Uzman listesi") for e in at.expander)
        at.toggle(key="uzman_birlestir").set_value(False).run()
        assert not at.exception and not any(e.label.startswith("👥 Uzman listesi") for e in at.expander)
    finally:
        _stop(patches)
