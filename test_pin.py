# -*- coding: utf-8 -*-
"""Paylaşım sayfasında ücret ve yıl özeti PIN'i (nobet_pin.py)."""
import re

import nobet_core
from nobet_pin import PinSiniri, cihaz_jetonu, pin_dogru, pin_ozeti, yeni_pin


def test_yeni_pin_dort_hanelidir():
    for _ in range(50):
        assert re.fullmatch(r"\d{4}", yeni_pin())


def test_pin_duz_metin_saklanmaz_ve_dogrulanir():
    ozet = pin_ozeti("0427")
    # Kayıt yalnız tuz$özet biçiminde (rastgele özette "0427" tesadüfen geçebilir; bu yoklanmaz).
    assert re.fullmatch(r"[0-9a-f]{32}\$[0-9a-f]{64}", ozet)
    assert pin_dogru("0427", ozet)
    assert not pin_dogru("0428", ozet)
    # Aynı PIN iki kişide farklı özet verir (tuzlu).
    assert pin_ozeti("0427") != ozet


def test_pin_bicimi_bozuksa_kabul_edilmez():
    ozet = pin_ozeti("1234")
    for kotu in ("", "123", "12345", "abcd", "1234 ", None):
        assert not pin_dogru(kotu, ozet)
    # Kayıt bozuk ya da yoksa hiçbir PIN geçmez.
    for bozuk in (None, "", "x", "a$b"):
        assert not pin_dogru("1234", bozuk)


def test_cihaz_jetonu_pin_degisince_degisir():
    assert cihaz_jetonu(pin_ozeti("1111")) != cihaz_jetonu(pin_ozeti("1111"))
    ozet = pin_ozeti("1111")
    assert cihaz_jetonu(ozet) == cihaz_jetonu(ozet)
    assert "1111" not in cihaz_jetonu(ozet)


def test_yanlis_giris_sinirlanir_ve_sure_dolunca_acilir():
    s = PinSiniri(limit=3, bekleme=300)
    anahtar = ("sahip", "Ali")
    assert s.kalan(anahtar, 1000) == 0
    s.dene(anahtar, 1000)
    s.dene(anahtar, 1001)
    assert s.kalan(anahtar, 1002) == 0
    s.dene(anahtar, 1002)
    assert s.kalan(anahtar, 1003) > 0
    # Başka kişi etkilenmez.
    assert s.kalan(("sahip", "Ayşe"), 1003) == 0
    assert s.kalan(anahtar, 1002 + 301) == 0
    # Süre dolunca sayaç sıfırlanır: yine 3 hak var.
    s.dene(anahtar, 1400)
    assert s.kalan(anahtar, 1401) == 0


def test_her_kilitte_bekleme_uzar_dogru_giriste_basa_doner():
    # Deneme yanılmayı yavaşlatmak için her yeni kilit bir öncekinden uzun; en son süre tekrarlar.
    s = PinSiniri(limit=2, bekleme=(300, 1800, 7200))
    a = ("o", "Ali")

    def kilitle(t):
        s.dene(a, t)
        s.dene(a, t)
        return s.kalan(a, t)

    assert kilitle(0) == 300
    assert kilitle(300) == 1800
    assert kilitle(2100) == 7200
    assert kilitle(9300) == 7200
    s.basarili(a)
    assert kilitle(20000) == 300


def test_eszamanli_denemeler_kilidi_ilk_surede_tutar():
    # K14: doğrulama yavaşken aynı anda gelen denemeler sayılmadan geçip kilidi 2 saate çıkarıyordu.
    import threading
    s = PinSiniri(limit=5, bekleme=(300, 1800, 7200))
    a = ("o", "Ali")
    gecen = []

    def dene():
        if not s.dene(a, 100):
            gecen.append(1)  # doğrulamaya geçti

    ts = [threading.Thread(target=dene) for _ in range(24)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(gecen) == 5  # ilk 5 deneme doğrulanır, kalanı doğrulanmadan reddedilir
    assert s.kalan(a, 100) == 300  # ikinci kilit (30 dk/2 sa) değil


def test_dogru_giris_sayaci_sifirlar():
    s = PinSiniri(limit=3, bekleme=300)
    a = ("o", "Ali")
    s.dene(a, 1)
    s.dene(a, 2)
    s.basarili(a)
    s.dene(a, 3)
    s.dene(a, 4)
    assert s.kalan(a, 5) == 0


def test_ayarlarda_pin_ozetleri_dogrulanarak_yuklenir():
    ozet = pin_ozeti("4321")
    state = {}
    nobet_core.apply_app_settings(state, {"share_pins": {"Ali": ozet, "Ayşe": "düz 1234", "": ozet, "Can": 1234}})
    assert state["share_pins"] == {"Ali": ozet}
    state = {"share_pins": {"Ali": ozet}}
    assert nobet_core.collect_app_settings(state)["share_pins"] == {"Ali": ozet}


def test_ayni_pin_baskasinda_varsa_bulunur():
    from nobet_pin import pin_kimde, benzersiz_pin
    pins = {"Ali": pin_ozeti("1111"), "Ayşe": pin_ozeti("2222")}
    assert pin_kimde("1111", pins, haric="Can") == "Ali"
    assert pin_kimde("1111", pins, haric="Ali") is None  # kendi PIN'ini yenilemek serbest
    assert pin_kimde("3333", pins, haric="Can") is None
    # Rastgele üretim, başkasında olan PIN'i vermez.
    for _ in range(30):
        assert pin_kimde(benzersiz_pin(pins, haric="Can"), pins, haric="Can") is None
