# -*- coding: utf-8 -*-
"""Ayarlar'ın katlanan bölümleri.

Her bölümün başlığı içindekini söyler (ör. "Ücret: ünvan, saat ücreti, riskli birim").
Kapalıyken başlığın altında tek satır özet durur; böylece dolu bir ayar bölümü açmadan
görülür. Bölümler iç içe katlanmaz. Başlık bir düğmedir (``st.expander`` kapalıyken de içini
çizerdi, bu yüzden Ayarlar'ın kendisi de düğmeyle yapılmıştı): kapalı bölümün kutuları
çizilmez, değerler oturumdaki ``*_val`` / ``*_text`` kayıtlarında kalır.
"""
import contextlib

import streamlit as st

from nobet_core import ELLE_UNVAN, md_kacis, parse_forbidden_pairs, place_of_role, tr_sayi, unknown_names
from nobet_ekip import (
    PAIR_TABLES,
    render_fixed_roles,
    render_pair_matrix,
    render_place_rules,
    sabit_yer_secilebilir,
)

BASLIK_UCRET = "💰 Ücret: ünvan, saat ücreti, riskli birim"
BASLIK_YERLER = "🏷️ Görev yerleri: adları ve kişi sayıları"
BASLIK_SABIT = "📌 Sabit görev yeri: kişiyi hep aynı göreve yaz"
BASLIK_TARIHLI = "📅 Tarihli görev yeri kısıtı: belirli günlerde kişiyi yalnız seçili yerlere ver"
BASLIK_PERSONEL = "📇 Personel listesi: tam adlar ve kısa adlar (idare şablonu, ortak liste)"
BASLIK_HATALAR = "🩺 Son hatalar: sorun olunca yazılımcıya gösterilecek kayıtlar"


def _degistir(anahtar):
    """Başlık düğmesinin geri çağrısı: bölümü açar ya da kapatır (çalışmanın başında işler)."""
    acik = st.session_state.setdefault("_bolum_acik", {})
    yeni = not acik.get(anahtar, False)
    acik[anahtar] = yeni
    kapaniyor = st.session_state.setdefault("_bolum_kapaniyor", set())
    if yeni:
        kapaniyor.discard(anahtar)
    else:
        # Kapanma çalışmasında, Enter/Tab'a basılmadan yazılıp başlığa tıklanınca gelen
        # kutu değerleri çizimsiz işlenir.
        kapaniyor.add(anahtar)


def bolum_acik(anahtar):
    return bool(st.session_state.get("_bolum_acik", {}).get(anahtar, False))


def bolum_kapaniyor(anahtar):
    return anahtar in st.session_state.get("_bolum_kapaniyor", ()) and not bolum_acik(anahtar)


def bolum_kapaniyor_temizle():
    st.session_state.pop("_bolum_kapaniyor", None)


def bolum(anahtar, baslik, ayarlar_acik):
    """Başlık düğmesini çizer. Döner: ``(açık mı, özet yeri, içerik kabı)``.

    Ayarlar kapalıysa hiçbir şey çizilmez. Bölüm kapalıysa özet yeri ``st.empty()``
    (değerler hesaplandıktan sonra ``.caption`` ile doldurulur), içerik kabı boştur;
    açıksa özet yeri ``None``, içerik kabı gerçek bir kaptır (birden çok kez ``with`` yapılabilir).
    """
    if not ayarlar_acik:
        return False, None, contextlib.nullcontext()
    acik = bolum_acik(anahtar)
    with st.container(key=f"bolum-{anahtar}"):
        st.button(
            baslik, key=f"bolum_ac_{anahtar}", on_click=_degistir, args=(anahtar,), type="tertiary",
            width="stretch", icon=":material/expand_more:" if acik else ":material/chevron_right:",
        )
        ozet = None if acik else st.empty()
        icerik = st.container() if acik else contextlib.nullcontext()
    return acik, ozet, icerik


# --- Özet satırları (kapalı başlığın altında) -------------------------------------------------

def cift_ozeti(pairs, isimler):
    if not pairs:
        return "Henüz ikili eklenmedi."
    ilk = ", ".join(f"{md_kacis(a)} + {md_kacis(b)}" for a, b in sorted(pairs)[:3])
    if len(pairs) > 3:
        ilk += f" ve {len(pairs) - 3} ikili daha"
    uyari = "⚠️ Ekipte olmayan isim var · " if any(unknown_names(p, isimler) for p in pairs) else ""
    return uyari + ilk


def sabit_ozeti(fixed, groups):
    if not fixed:
        return "Kimse sabit değil."
    parcalar = [f"{md_kacis(p)} → {md_kacis(place_of_role(r, groups))}" for p, r in sorted(fixed.items())]
    return ", ".join(parcalar[:3]) + (f" ve {len(parcalar) - 3} kişi daha" if len(parcalar) > 3 else "")


def tarihli_ozeti(rules):
    return f"{len(rules)} kural kayıtlı." if rules else "Henüz kural eklenmedi."


def yer_ozeti(metin, role_names):
    if (metin or "").strip():
        return md_kacis(metin.strip())
    return "Ayarlı değil · " + ", ".join(md_kacis(r) for r in role_names)


def ucret_ozeti(unvan, riskli, saat_ucreti, gizli):
    uyari = "⚠️ Bu dönemin katsayısı açıklanmadı, tutar hesaplanmıyor · " if gizli else ""
    if unvan == ELLE_UNVAN:
        return f"{uyari}Ünvan seçilmedi · saat ücreti {tr_sayi(saat_ucreti)} TL"
    return f"{uyari}{md_kacis(unvan)}{' · riskli birim' if riskli else ''} · {tr_sayi(saat_ucreti)} TL/sa"


# --- Kişi kuralları ---------------------------------------------------------------------------

def render_kisi_kurallari(isimler, role_names, yil, ay, ayarlar_acik, ayarlar_kapaniyor):
    """Birlikte çalışamayan, birlikte isteyen, sabit görev yeri ve tarihli kısıt: her biri ayrı başlık.

    ``ayarlar_kapaniyor``: Ayarlar bu çalışmada kapandı; kutu değerleri çizimsiz işlenir.
    """
    state = st.session_state
    for kind in ("yasak", "birlikte"):
        pairs = parse_forbidden_pairs(state.get(PAIR_TABLES[kind]["text"], ""), isimler)
        acik, ozet, icerik = bolum(kind, PAIR_TABLES[kind]["baslik"], ayarlar_acik)
        if acik:
            with icerik:
                render_pair_matrix(isimler, kind)
            continue
        if ayarlar_kapaniyor or bolum_kapaniyor(kind):
            render_pair_matrix(isimler, kind, draw=False)
        if ozet is not None:
            ozet.caption(cift_ozeti(pairs, isimler))

    if sabit_yer_secilebilir(role_names):
        acik, ozet, icerik = bolum("sabit", BASLIK_SABIT, ayarlar_acik)
        if acik:
            with icerik:
                render_fixed_roles(isimler, role_names)
        else:
            if ayarlar_kapaniyor or bolum_kapaniyor("sabit"):
                render_fixed_roles(isimler, role_names, draw=False)
            if ozet is not None:
                ozet.caption(sabit_ozeti(state.get("fixed_roles") or {}, state.get("rol_gruplari")))

    acik, ozet, icerik = bolum("tarihli", BASLIK_TARIHLI, ayarlar_acik)
    if acik:
        with icerik:
            render_place_rules(isimler, state.rol_gruplari, yil, ay)
    elif ozet is not None:
        ozet.caption(tarihli_ozeti(state.get("place_rules") or []))


# --- Personel listesi -------------------------------------------------------------------------

def personel_ozeti(metin):
    from nobet_disa_aktar import personel_oku
    kisiler = personel_oku(metin)
    if not kisiler:
        return "Henüz kişi eklenmedi."
    ilk = ", ".join(md_kacis(_k[3] or f"{_k[0]} {_k[1]}") for _k in kisiler[:3])
    return f"{len(kisiler)} kişi · " + ilk + (f" ve {len(kisiler) - 3} kişi daha" if len(kisiler) > 3 else "")


def render_personel(ayarlar_acik):
    """Personel listesi: idare şablonundaki tam adlar ve ortak listedeki kısa adlar buradan gelir."""
    acik, ozet, icerik = bolum("personel", BASLIK_PERSONEL, ayarlar_acik)
    if acik:
        from nobet_disa_aktar import render_personel_listesi
        with icerik:
            render_personel_listesi()
    elif ozet is not None:
        ozet.caption(personel_ozeti(st.session_state.get("personel_text", "")))
