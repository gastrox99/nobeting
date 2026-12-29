# -*- coding: utf-8 -*-
"""Ayarlar'ın katlanan bölümleri: başlık içindekini söyler, kapalıyken özet verir, değer korunur."""
from pathlib import Path
from unittest.mock import patch

import pytest

import db

TEAM = "Ali, Ayşe, Can, Deniz"
FAKES = dict(
    init_db=lambda: True, get_last_error=lambda: None, is_database_configured=lambda: False,
    load_app_settings=lambda **k: None, save_app_settings=lambda *a, **k: True,
    load_schedule=lambda *a, **k: None, save_schedule=lambda *a, **k: True,
    load_auto_saved_assignments=lambda *a, **k: ({}, {}), list_backup_snapshots=lambda **k: [],
    get_schedule_version=lambda *a, **k: None, get_settings_version=lambda *a, **k: None,
    get_share_link=lambda *a: None, ping_db=lambda: True,
)


@pytest.fixture
def uygulama():
    """Ayarlar açık, ekip dolu bir uygulama; durum ``**ek`` ile hazırlanır."""
    from streamlit.testing.v1 import AppTest
    import streamlit

    def kur(**ek):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=120)
        at.session_state["storage_init"] = {}
        at.session_state["isimler_text"] = TEAM
        at.session_state["settings_expanded"] = True
        at.session_state["yil_val"], at.session_state["ay_val"] = 2027, 1
        for anahtar, deger in ek.items():
            at.session_state[anahtar] = deger
        at.run()
        assert [e.value for e in at.exception] == []
        return at

    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, **FAKES):
        yield kur
    streamlit.cache_resource.clear()


def _dugme(at, anahtar):
    return next((b for b in at.button if b.key == f"bolum_ac_{anahtar}"), None)


def _yazilar(at):
    return " | ".join([c.value for c in at.caption] + [m.value for m in at.markdown])


def test_basliklar_icerigi_soyler_ve_kapali_baslar(uygulama):
    at = uygulama()
    beklenen = {
        "ucret": ("Ücret", "ünvan", "saat ücreti"),
        "yerler": ("Görev yerleri", "kişi sayıları"),
        "yasak": ("Birlikte çalışamayanlar",),
        "birlikte": ("Birlikte çalışmak isteyenler",),
        "tarihli": ("Tarihli görev yeri",),
    }
    for anahtar, parcalar in beklenen.items():
        dugme = _dugme(at, anahtar)
        assert dugme is not None, anahtar
        for parca in parcalar:
            assert parca in dugme.label, (anahtar, dugme.label)
    # Kapalıyken içindeki kutular çizilmez.
    assert not [s for s in at.selectbox if s.key == "w_unvan_val"]
    assert not [t for t in at.text_input if t.key == "w_role_names_text"]
    assert not [s for s in at.selectbox if s.key == "w_yasak_a"]
    # İç içe katlama yok: Ayarlar'da katlanan kutu (expander) kalmadı.
    assert not [e for e in at.expander if "Ücret" in e.label or "Katsayı" in e.label or "Teknik" in e.label]


def test_acilinca_kutular_gelir_kapaninca_deger_ve_ozet_kalir(uygulama):
    at = uygulama()
    _dugme(at, "yerler").click().run()
    kutu = next(t for t in at.text_input if t.key == "w_role_names_text")
    kutu.set_value("AYB, GYB").run()
    assert at.session_state["role_names_text"] == "AYB, GYB"
    _dugme(at, "yerler").click().run()  # kapat
    assert [e.value for e in at.exception] == []
    assert not [t for t in at.text_input if t.key == "w_role_names_text"]
    assert at.session_state["role_names_text"] == "AYB, GYB"
    assert "AYB, GYB" in _yazilar(at)  # kapalı başlığın özeti
    _dugme(at, "yerler").click().run()  # yeniden aç
    assert next(t for t in at.text_input if t.key == "w_role_names_text").value == "AYB, GYB"


def test_kapali_baslikta_dolu_ayar_ozette_gorunur(uygulama):
    at = uygulama(forbidden_pairs_text="Ali-Ayşe", together_pairs_text="Can-Deniz, Can-Zeynep",
                  role_names_text="AYB, GYB")
    yazi = _yazilar(at)
    assert "Ali + Ayşe" in yazi
    assert "Can + Deniz" in yazi
    # Listede olmayan isim (Zeynep) kapalıyken de ⚠️ ile fark edilir.
    assert "⚠️" in next(c.value for c in at.caption if "Can + Deniz" in c.value)


def test_bos_ayar_ozette_ayarli_degil_der(uygulama):
    at = uygulama()
    yazi = _yazilar(at)
    assert yazi.count("eklenmedi") >= 3  # yasak, birlikte ve tarihli kural


def test_sabit_gorev_yeri_basligi_yalniz_iki_yer_varsa_gelir(uygulama):
    # Tek görev yerinde (AYB:3) yere sabitlemenin anlamı yok.
    assert _dugme(uygulama(role_names_text="AYB:3"), "sabit") is None
    at = uygulama(role_names_text="AYB, GYB", fixed_roles={"Ali": "AYB"})
    assert _dugme(at, "sabit") is not None
    assert "Ali" in _yazilar(at) and "AYB" in _yazilar(at)


def test_ucret_ozeti_ve_ayrinti_acik_yazi(uygulama):
    from nobet_core import NOBET_UNVANLARI
    at = uygulama()
    _dugme(at, "ucret").click().run()
    unvan = list(NOBET_UNVANLARI)[0]
    next(s for s in at.selectbox if s.key == "w_unvan_val").set_value(unvan).run()
    assert [e.value for e in at.exception] == []
    # Eski "Katsayı ve saat ücreti ayrıntıları" kutusu yok; bilgi açık yazı.
    assert not [e for e in at.expander if "Katsayı" in e.label]
    assert "damga vergisi" in _yazilar(at)
    _dugme(at, "ucret").click().run()
    assert at.session_state["unvan_val"] == unvan
    assert unvan in _yazilar(at)


def test_ayarlar_kapanip_acilinca_bolum_durumu_ve_degerler_korunur(uygulama):
    at = uygulama()
    _dugme(at, "yerler").click().run()
    next(t for t in at.text_input if t.key == "w_role_names_text").set_value("AYB, GYB").run()
    at.button(key="ayarlar_ac_kapa").click().run()  # Ayarlar kapanır
    assert at.session_state["role_names_text"] == "AYB, GYB"
    at.button(key="ayarlar_ac_kapa").click().run()  # yeniden açılır
    assert [e.value for e in at.exception] == []
    assert next(t for t in at.text_input if t.key == "w_role_names_text").value == "AYB, GYB"


def test_ikili_ekle_kapaninca_liste_kalir(uygulama):
    at = uygulama()
    _dugme(at, "yasak").click().run()
    at.selectbox(key="w_yasak_a").set_value("Ali").run()
    at.selectbox(key="w_yasak_b").set_value("Ayşe").run()
    next(b for b in at.button if b.key == "w_yasak_ekle").click().run()
    assert "Ali" in at.session_state["forbidden_pairs_text"]
    _dugme(at, "yasak").click().run()
    assert "Ali + Ayşe" in _yazilar(at)
    assert [e.value for e in at.exception] == []


def test_tarihli_kural_basligi_acilinca_form_gelir(uygulama):
    at = uygulama(role_names_text="AYB, GYB")
    assert not [s for s in at.selectbox if s.label == "Kısıt uygulanacak kişi"]
    _dugme(at, "tarihli").click().run()
    assert [s for s in at.selectbox if s.label == "Kısıt uygulanacak kişi"]
    # Başlığın altında kuralın ne yaptığını anlatan açıklama durur.
    assert "yalnız seçilen yerlerde" in _yazilar(at)


def test_son_hatalar_kapaliyken_veritabanindan_okunmaz(uygulama):
    okumalar = []

    def hatalar():
        okumalar.append(1)
        return []

    with patch.object(db, "list_recent_errors", hatalar):
        at = uygulama()
        baslik = _dugme(at, "hatalar")
        assert baslik is not None and "Son hatalar" in baslik.label and "yazılımcıya" in baslik.label
        assert okumalar == []  # kapalı başlık: açılış hızı etkilenmez
        baslik.click().run()
        assert okumalar and "Kayıtlı hata yok." in _yazilar(at)
    # İç içe anahtar kalmadı: başlığın içinde ayrıca "göster" anahtarı yok.
    assert not [t for t in at.toggle if t.key == "son_hatalar_ac"]


def test_personel_listesi_ayarlarda_kendi_basligi_altinda(uygulama):
    at = uygulama(personel_text="Taha Orcan;Sporcu;Pratisyen;ORCAN")
    dugme = _dugme(at, "personel")
    assert dugme is not None and "Personel listesi" in dugme.label and "tam ad" in dugme.label
    assert "ORCAN" in _yazilar(at)  # kapalı başlığın özeti
    assert not [e for e in at.expander if "Personel listesi" in e.label]
    assert not [f for f in at.get("form") if "personel_toplu_ekle" in str(f.key)]  # kapalıyken çizilmez
    dugme.click().run()
    assert [e.value for e in at.exception] == []
    assert [f for f in at.get("form") if "personel_toplu_ekle" in str(f.key)]
    assert at.session_state["personel_text"] == "Taha Orcan;Sporcu;Pratisyen;ORCAN"
    _dugme(at, "personel").click().run()  # kapat: kayıt kalır
    assert at.session_state["personel_text"] == "Taha Orcan;Sporcu;Pratisyen;ORCAN"
