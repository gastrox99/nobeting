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
    """

    def __init__(self, limit=5, bekleme=300):
        self.limit = limit
        self.beklemeler = tuple(bekleme) if isinstance(bekleme, (tuple, list)) else (bekleme,)
        self._durum = {}

    def kalan(self, anahtar, simdi):
        """Kilit varsa kalan saniye, yoksa 0."""
        yanlis, kilit_bitis, kilit_sayisi = self._durum.get(anahtar, (0, 0, 0))
        if kilit_bitis and simdi >= kilit_bitis:
            # Kilit bitti: deneme hakları yenilenir, kaçıncı kilit olduğu unutulmaz.
            self._durum[anahtar] = (0, 0, kilit_sayisi)
            return 0
        return max(0, int(kilit_bitis - simdi + 0.999)) if kilit_bitis else 0

    def basarisiz(self, anahtar, simdi):
        self.kalan(anahtar, simdi)  # süresi dolmuş kilit önce kapanır
        yanlis, _, kilit_sayisi = self._durum.get(anahtar, (0, 0, 0))
        yanlis += 1
        if yanlis >= self.limit:
            sure = self.beklemeler[min(kilit_sayisi, len(self.beklemeler) - 1)]
            self._durum[anahtar] = (yanlis, simdi + sure, kilit_sayisi + 1)
        else:
            self._durum[anahtar] = (yanlis, 0, kilit_sayisi)

    def basarili(self, anahtar):
        self._durum.pop(anahtar, None)
