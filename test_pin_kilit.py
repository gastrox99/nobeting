# -*- coding: utf-8 -*-
"""Paylaşım sayfasında PIN: "bu cihazda kilitle" ve yanlış denemelerin sayılması (K14)."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nobet_pin import pin_ozeti

BETIK = '''
import streamlit as st
import nobet_paylasim as p
OZET = {ozet!r}
st.context = type("C", (), {{"cookies": {{}}}})()  # AppTest'te çerez yok
if p._ucret_kilidi_acik("sahip", "Ali", OZET):
    st.write("ÜCRET AÇIK")
    p._cihazda_kilitle("Ali")
'''


@pytest.fixture(autouse=True)
def _temiz_sayac():
    st.cache_resource.clear()  # sunucu sayacı testler arasında taşınmasın
    yield
    st.cache_resource.clear()


def _uygulama():
    return AppTest.from_string(BETIK.format(ozet=pin_ozeti("4321")), default_timeout=30).run()


def _pin_gir(at, pin):
    at.text_input(key="pin_giris_Ali").set_value(pin)
    at.button[0].click()
    return at.run()


def test_dogru_pin_acar_kilitle_geri_kapatir_pin_yeniden_acar():
    at = _uygulama()
    at = _pin_gir(at, "4321")
    assert any("ÜCRET AÇIK" in m.value for m in at.markdown)
    at.button[0].click()
    at.run()
    assert not any("ÜCRET AÇIK" in m.value for m in at.markdown)
    assert at.text_input(key="pin_giris_Ali")
    at = _pin_gir(at, "4321")
    assert any("ÜCRET AÇIK" in m.value for m in at.markdown)


def test_yanlis_denemeler_sayilir_besinci_kilitler():
    at = _uygulama()
    for _ in range(4):
        at = _pin_gir(at, "0000")
        assert at.error
    at = _pin_gir(at, "0000")
    assert any("Çok fazla yanlış deneme" in w.value for w in at.warning)
    # Kilitliyken doğru PIN de denenmez.
    at = _uygulama()
    assert any("Çok fazla yanlış deneme" in w.value for w in at.warning)
