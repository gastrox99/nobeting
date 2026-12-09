# -*- coding: utf-8 -*-
"""Paylaşım sayfasında ücret ve yıllık özeti koruyan kişi başı 4 haneli PIN.

PIN düz metin saklanmaz: ayarlarda "tuz$özet" olarak durur. Yanlış girişler
sınırlanır; doğru girişi telefon çerezle hatırlar (çerezde PIN değil, özetten
türeyen bir jeton olur; PIN değişince eski jeton geçmez).
"""
import hashlib
import hmac
import re
import secrets
import threading

import streamlit as st

_TUR = 100_000


def yeni_pin():
    return f"{secrets.randbelow(10000):04d}"


def pin_ozeti(pin):
    tuz = secrets.token_hex(16)
    return f"{tuz}${hashlib.pbkdf2_hmac('sha256', pin.encode(), bytes.fromhex(tuz), _TUR).hex()}"


def pin_dogru(pin, ozet):
    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin):
        return False
    if not isinstance(ozet, str) or not re.fullmatch(r"[0-9a-f]{32}\$[0-9a-f]{64}", ozet):
        return False
    tuz, beklenen = ozet.split("$")
    bulunan = hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(tuz), _TUR).hex()
    return hmac.compare_digest(bulunan, beklenen)


def pin_kimde(pin, pins, haric):
    """``pin`` ``haric`` dışında birinde varsa onun adı, yoksa None (aynı PIN başkasının ücretini açardı)."""
    return next((kisi for kisi, ozet in pins.items() if kisi != haric and pin_dogru(pin, ozet)), None)


def benzersiz_pin(pins, haric):
    while True:
        pin = yeni_pin()
        if pin_kimde(pin, pins, haric) is None:
            return pin


def cihaz_jetonu(ozet):
    return hashlib.sha256(("cihaz:" + ozet).encode()).hexdigest()[:32]


class PinSiniri:
    """Art arda ``limit`` yanlış girişten sonra kilitler.

    ``bekleme`` tek süre ya da süreler dizisidir (saniye): her yeni kilit sıradaki
    süreyi kullanır, dizi bitince son süre tekrarlar. Doğru giriş başa döndürür.
    Deneme doğrulanmadan ÖNCE ``dene`` ile sayılır: aynı anda gelen denemeler
    doğrulamayı beklemeden sayılır, kilit sınırı aşılmaz.
    """

    def __init__(self, limit=5, bekleme=300):
        self.limit = limit
        self.beklemeler = tuple(bekleme) if isinstance(bekleme, (tuple, list)) else (bekleme,)
        self._durum = {}
        self._kilit = threading.Lock()

    def _kalan(self, anahtar, simdi):
        yanlis, kilit_bitis, kilit_sayisi = self._durum.get(anahtar, (0, 0, 0))
        if kilit_bitis and simdi >= kilit_bitis:
            # Kilit bitti: deneme hakları yenilenir, kaçıncı kilit olduğu unutulmaz.
            self._durum[anahtar] = (0, 0, kilit_sayisi)
            return 0
        return max(0, int(kilit_bitis - simdi + 0.999)) if kilit_bitis else 0

    def kalan(self, anahtar, simdi):
        """Kilit varsa kalan saniye, yoksa 0."""
        with self._kilit:
            return self._kalan(anahtar, simdi)

    def dene(self, anahtar, simdi):
        """Kilitliyse kalan saniyeyi verir (deneme sayılmaz). Değilse denemeyi sayar ve 0 verir;
        doğruysa ``basarili`` çağrılır, değilse sayılmış kalır."""
        with self._kilit:
            if bekle := self._kalan(anahtar, simdi):
                return bekle
            yanlis, _, kilit_sayisi = self._durum.get(anahtar, (0, 0, 0))
            yanlis += 1
            if yanlis >= self.limit:
                sure = self.beklemeler[min(kilit_sayisi, len(self.beklemeler) - 1)]
                self._durum[anahtar] = (yanlis, simdi + sure, kilit_sayisi + 1)
            else:
                self._durum[anahtar] = (yanlis, 0, kilit_sayisi)
            return 0

    def basarili(self, anahtar):
        with self._kilit:
            self._durum.pop(anahtar, None)


def render_pin_yonetimi(isimler):
    """Paylaş penceresinde: ekip üyelerinin ücret PIN'lerini belirler. PIN yalnız üretildiği anda görünür."""
    pins = dict(st.session_state.get("share_pins") or {})
    with st.expander("🔐 Ücret PIN'leri"):
        st.caption(
            "Paylaşım linkinde nöbet listesini herkes görür; her kişinin ücreti ve yıllık özeti ise "
            "kendi 4 haneli PIN'iyle açılır. PIN'i olmayan kişi ücret göremez. PIN yalnız burada, üretildiği "
            "anda görünür (kaydedilmez); unutulursa yenisini üretin."
        )
        st.dataframe(
            [{"Ad": n, "PIN": "var" if n in pins else "yok"} for n in isimler],
            hide_index=True, width="stretch",
        )
        yeni = st.session_state.get("pin_yeni") or {}
        if yeni:
            st.success("Yeni PIN'ler (bu pencereyi kapatınca görünmez, kişilere şimdi iletin):\n\n"
                       + "\n\n".join(f"**{n}**: `{p}`" for n, p in yeni.items()))
        if not isimler:
            return

        def _ata(kisi_pin):
            for kisi, pin in kisi_pin.items():
                pins[kisi] = pin_ozeti(pin)
            st.session_state.share_pins = pins
            st.session_state.pin_yeni = {**(st.session_state.get("pin_yeni") or {}), **kisi_pin}

        kisi = st.selectbox("Kişi", isimler, key="pin_kisi")
        elle = st.text_input("PIN (boşsa rastgele üretilir)", max_chars=4, key="pin_elle")
        if st.button("🔑 PIN ata", width="stretch", key="pin_ata"):
            if elle and not re.fullmatch(r"\d{4}", elle):
                st.error("PIN 4 rakamdan oluşmalı.")
            elif elle and pin_kimde(elle, pins, kisi):
                st.error(f"Bu PIN {pin_kimde(elle, pins, kisi)} adlı kişide var. Aynı PIN'le biri diğerinin "
                         "ücretini açabilir; başka bir PIN yazın.")
            else:
                _ata({kisi: elle or benzersiz_pin(pins, kisi)})
                st.rerun()
        eksik = [n for n in isimler if n not in pins]
        if eksik and st.button(f"🔑 PIN'i olmayan {len(eksik)} kişiye üret", width="stretch", key="pin_eksik"):
            _yeniler = {}
            for n in eksik:
                _yeniler[n] = benzersiz_pin({**pins, **{k: pin_ozeti(v) for k, v in _yeniler.items()}}, n)
            _ata(_yeniler)
            st.rerun()
        if yeni and st.button("🙈 PIN'leri gizle", width="stretch", key="pin_gizle"):
            st.session_state.pin_yeni = {}
            st.rerun()
