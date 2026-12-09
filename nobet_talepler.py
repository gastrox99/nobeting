# -*- coding: utf-8 -*-
"""Ekip talepleri: paylaşım linkinden gelen tercih/izin istekleri.

Link girişsiz olduğu için talepler çizelgeye doğrudan yazılmaz; liste sahibi
burada onaylar (tercihlere işlenir) ya da reddeder; sonuç talep sahibine paylaşım linkinde görünür.
"""
import re
import time

import streamlit as st

from db import decide_team_request, get_share_link, list_team_requests
from nobet_core import (
    TR_AY_ADLARI,
    apply_team_request,
    escape_html,
    resolve_alias,
    team_request_summary,
)
from nobet_disa_aktar import app_base_url, whatsapp_url

_CACHE_SECONDS = 60
# Onaylanıp tercihlere işlenen, ay kaydedilince onaylandı olarak işaretlenecek talepler: [(id, yıl, ay)].
_APPROVED_KEY = "team_requests_approved"
_ALL_CACHE_KEY = "team_requests_all_cache"
# Liste kapalı açılır (tablo ilk ekranda kalsın); kullanıcı açıp onay/ret yaptıysa açık kalır.
_OPEN_KEY = "team_requests_open"


def _requests(owner):
    """Bekleyen talepler; tüm taleplerle aynı okumadan süzülür (açılışta bir bağlantı az)."""
    return [_r for _r in _all_requests(owner) if _r["status"] == "pending"]


def md_kacis(metin):
    """Kişi adındaki Markdown işaretleri (**, [..](..), $..$ vb.) düz yazı kalsın."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~<>$&])", r"\\\1", str(metin))


def talep_durumu(isimler, requests, yil, ay, aliases=None):
    """Ay için talep göndermiş ve göndermemiş kişiler: (gönderen, göndermeyen), ekip sırasıyla.

    ``requests`` bekleyen ve karara bağlanmış tüm talepleri içerir; reddedilenler sayılmaz."""
    _sent = {
        resolve_alias(_r["person"], aliases, isimler)
        for _r in requests if (_r["year"], _r["month"]) == (yil, ay) and _r["status"] != "rejected"
    }
    return [_p for _p in isimler if _p in _sent], [_p for _p in isimler if _p not in _sent]


def hatirlatma_metni(eksik, yil, ay, link):
    """Talep göndermeyenlere WhatsApp hatırlatması (metin)."""
    return (
        f"{TR_AY_ADLARI[ay]} {yil} nöbet listesi hazırlanıyor. İzin ve tercihlerini bu bağlantıdan "
        f"gönder (adını seçip \"Talep Gönder\" sekmesinden): {link}"
        + (f"\nHenüz göndermeyenler: {', '.join(eksik)}" if eksik else "")
    )


def _all_requests(owner):
    _cached = st.session_state.get(_ALL_CACHE_KEY)
    if not _cached or time.monotonic() - _cached[0] > _CACHE_SECONDS:
        _cached = (time.monotonic(), list_team_requests(owner, include_decided=True))
        st.session_state[_ALL_CACHE_KEY] = _cached
    return _cached[1]


def render_request_status(owner, yil, ay, isimler):
    """Bu ay talep gönderenleri ve göndermeyenleri gösterir; göndermeyenlere hatırlatma bağlantısı verir."""
    if not isimler:
        return
    _sent, _missing = talep_durumu(
        isimler, _all_requests(owner), yil, ay, st.session_state.get("name_aliases"),
    )
    with st.expander(
        f"📋 Talep durumu ({len(_sent)}/{len(isimler)} gönderdi) · {TR_AY_ADLARI[ay]} {yil}", expanded=False):
        st.markdown(
            f"**Gönderdi:** {', '.join(md_kacis(_p) for _p in _sent) if _sent else '—'}  \n"
            f"**Göndermedi:** {', '.join(md_kacis(_p) for _p in _missing) if _missing else '—'}"
        )
        if not _missing:
            return
        # Paylaş düğmesiyle aynı önbellek: oturumda bir kez okunur.
        _share_cache = st.session_state.setdefault("share_token_cache", {})
        if "all" not in _share_cache:
            _share_cache["published"] = set()
            _share_cache["all"] = get_share_link(owner, 0, 0, _share_cache["published"])
        _token = _share_cache["all"]
        if not _token:
            st.caption("Hatırlatma için önce alttaki 🔗 Paylaş ile ekip bağlantısını oluşturun.")
            return
        st.link_button(
            "💬 Göndermeyenlere hatırlat (WhatsApp)",
            whatsapp_url(hatirlatma_metni(_missing, yil, ay, f"{app_base_url()}?paylas={_token}")),
            width="stretch",
        )


def _changed_since_shown(owner, request):
    """Talep ekran çizildikten sonra güncellendi ya da karara bağlandıysa True (liste yenilenir)."""
    st.session_state.pop(_ALL_CACHE_KEY, None)
    _now = next((_r for _r in _all_requests(owner) if _r["id"] == request["id"]), None)
    if _now is not None and _now["status"] == "pending" and _now["days"] == request["days"]:
        return False
    st.toast(f"{request['person']} talebini az önce değiştirdi; listedeki yeni hâline bakın.", icon="⚠️")
    return True


def _approve(owner, request, person, save_undo_state):
    st.session_state[_OPEN_KEY] = True
    if _changed_since_shown(owner, request):
        return
    save_undo_state()
    st.session_state.pref_df, _changed = apply_team_request(
        st.session_state.pref_df, person, request["days"]
    )
    if _changed:
        # Tercih Belirle modunda da bekletmeden kaydedilsin. Talep, ay gerçekten
        # kaydedilince onaylandı olarak işaretlenir (finish_approved_requests); kayıt başka yerdeki
        # bir değişiklik yüzünden durursa talep kaybolmaz, yeniden onaylanabilir.
        st.session_state.save_preferences_now = True
        st.session_state.setdefault(_APPROVED_KEY, []).append(
            (request["id"], request["year"], request["month"], request["days"])
        )
    else:
        # Tercihler zaten talep gibiymiş; kaydedilecek bir şey yok.
        decide_team_request(owner, request["id"], "approved", days=request["days"])
        st.session_state.pop(_ALL_CACHE_KEY, None)
    st.toast(f"{person} talebi onaylandı ({_changed} gün işlendi).", icon="✅")


def _approve_all(owner, items, save_undo_state):
    """Bu ayın tüm bekleyen taleplerini tek adımda onaylar (tek geri alma noktası, tek kayıt).
    Ekran çizildikten sonra değişen talep atlanır; kalanlar onaylanır."""
    st.session_state[_OPEN_KEY] = True
    st.session_state.pop(_ALL_CACHE_KEY, None)
    _now = {_r["id"]: _r for _r in _all_requests(owner)}
    _fresh = [(_r, _p) for _r, _p in items
              if _now.get(_r["id"], {}).get("status") == "pending" and _now[_r["id"]]["days"] == _r["days"]]
    if len(_fresh) < len(items):
        st.toast("Bazı talepler az önce değişti; listedeki yeni hâllerine bakın.", icon="⚠️")
    if not _fresh:
        return
    save_undo_state()
    _applied = 0
    for _r, _p in _fresh:
        st.session_state.pref_df, _changed = apply_team_request(st.session_state.pref_df, _p, _r["days"])
        if _changed:
            _applied += _changed
            st.session_state.save_preferences_now = True
            st.session_state.setdefault(_APPROVED_KEY, []).append((_r["id"], _r["year"], _r["month"], _r["days"]))
        else:
            decide_team_request(owner, _r["id"], "approved", days=_r["days"])
    st.session_state.pop(_ALL_CACHE_KEY, None)
    st.toast(f"{len(_fresh)} talep onaylandı ({_applied} gün işlendi).", icon="✅")


def _reject(owner, request):
    st.session_state[_OPEN_KEY] = True
    if not decide_team_request(owner, request["id"], "rejected", days=request["days"]):
        _changed_since_shown(owner, request)
        return
    st.session_state.pop(_ALL_CACHE_KEY, None)
    st.toast(f"{request['person']} talebi reddedildi.", icon="🗑️")


def finish_approved_requests(owner, yil, ay, saved):
    """Kayıt denendikten sonra çağrılır: kaydedildiyse onaylanan talepleri işaretler,
    kaydedilemediyse talepler listede yeniden görünür."""
    _approved = st.session_state.pop(_APPROVED_KEY, None)
    if not _approved:
        return
    st.session_state.pop(_ALL_CACHE_KEY, None)
    if saved:
        for _id, _y, _m, _days in _approved:
            if (_y, _m) == (yil, ay) and not decide_team_request(owner, _id, "approved", days=_days):
                # Üye tam bu arada talebini değiştirdi: yeni hâli listede yeniden onaya düşer.
                st.toast("Bir talep onaylanırken güncellendi; listedeki yeni hâline bakın.", icon="⚠️")
    else:
        # Liste bu çalışmada talep gizlenerek çizildi; yeniden çiz ki görünsün.
        st.rerun()


def pending_count(owner):
    """Onay bekleyen (bu oturumda onaylananlar hariç) talep sayısı."""
    _approved_ids = {_id for _id, *_ in st.session_state.get(_APPROVED_KEY) or []}
    return len([_r for _r in _requests(owner) if _r["id"] not in _approved_ids])


def pending_months_text(requests, yil, ay):
    """Bekleyen talepler bakılan aydan başka aylara da aitse "Ocak 2027: 1, Aralık 2026: 2" gibi dağılım; yoksa boş."""
    _by_month = {}
    for _r in requests:
        _by_month[(_r["year"], _r["month"])] = _by_month.get((_r["year"], _r["month"]), 0) + 1
    if not _by_month or set(_by_month) == {(yil, ay)}:
        return ""
    return ", ".join(
        f"{TR_AY_ADLARI[_m]} {_y}: {_n}" for (_y, _m), _n in sorted(_by_month.items())
    )


def render_pending_badge(owner, yil, ay):
    """Ay çubuğunun altında onay bekleyen talep sayısı; Ayarlar açıkken de görünür.

    Talepler başka aya aitse hangi aylar olduğu da yazılır (yönetici başka aya bakıyor olabilir)."""
    _approved_ids = {_id for _id, *_ in st.session_state.get(_APPROVED_KEY) or []}
    _pending = [_r for _r in _requests(owner) if _r["id"] not in _approved_ids]
    if _pending:
        _months = pending_months_text(_pending, yil, ay)
        st.caption(f"🔔 {len(_pending)} ekip talebi onay bekliyor" + (f" ({_months})" if _months else ""))


def render_team_requests(owner, yil, ay, isimler, save_undo_state):
    # Onaylanıp kaydı beklenenler listede ikinci kez görünmesin.
    _approved_ids = {_id for _id, *_ in st.session_state.get(_APPROVED_KEY) or []}
    _all = [_r for _r in _requests(owner) if _r["id"] not in _approved_ids]
    if not _all:
        return
    _here = [_r for _r in _all if (_r["year"], _r["month"]) == (yil, ay)]
    _others = {}
    for _r in _all:
        if (_r["year"], _r["month"]) != (yil, ay):
            _others[(_r["year"], _r["month"])] = _others.get((_r["year"], _r["month"]), 0) + 1
    with st.expander(f"📥 Ekip talepleri ({len(_all)})", expanded=bool(st.session_state.get(_OPEN_KEY))):
        # Ay kaydedilemiyorsa (başka yerde değişmiş ya da okunamamış) onaylanan
        # talep yalnızca bu sekmede kalıp silinirdi; onay o zaman kapalı.
        _blocked = st.session_state.get("autosave_blocked_period") == (yil, ay) or bool(st.session_state.get("ay_kilitli"))
        if not _here:
            st.caption("Bu ay için bekleyen talep yok.")
        _onaylanabilir = [(_r, resolve_alias(_r["person"], st.session_state.get("name_aliases"), isimler)) for _r in _here]
        _onaylanabilir = [(_r, _p) for _r, _p in _onaylanabilir if _p in isimler]
        if len(_onaylanabilir) > 1:
            st.button(f"✅ Hepsini onayla ({len(_onaylanabilir)})", key="talep_hepsini_onayla", disabled=_blocked,
                      width="stretch", on_click=_approve_all, args=(owner, _onaylanabilir, save_undo_state))
        for _r in _here:
            _person = resolve_alias(_r["person"], st.session_state.get("name_aliases"), isimler)
            _known = _person in isimler
            _lines = " · ".join(
                f"<b>{escape_html(_label)}:</b> {escape_html(_text)}"
                for _label, _text in team_request_summary(_r["days"])
            )
            _when = _r["created_tr"].strftime("%d.%m %H:%M") if _r.get("created_tr") else ""
            _cols = st.columns([5, 2, 2], vertical_alignment="center")
            with _cols[0]:
                st.markdown(
                    f"<div><b>{escape_html(_person)}</b> "
                    f"<span style='opacity:.6;font-size:12px;'>{escape_html(_when)}</span></div>"
                    f"<div style='font-size:14px;'>{_lines}</div>",
                    unsafe_allow_html=True,
                )
                if _r["days"].get("onceki"):
                    _old = " · ".join(f"{_label}: {_text}" for _label, _text in team_request_summary(_r["days"]["onceki"]))
                    st.caption(f"Önceki onaylı talebin yerine geçer ({_old}); onaylanınca yeni talepte olmayan eski günler kaldırılır.")
                if not _known:
                    st.caption("Bu isim ekipte yok; yalnızca reddedilebilir.")
                elif st.session_state.get("ay_kilitli"):
                    st.caption("Bu ay kilitli; onaylamak için önce ayın üstünden kilidi açın.")
                elif _blocked:
                    st.caption("Bu ay şu an kaydedilemiyor; sayfayı yenileyip tekrar onaylayın.")
            with _cols[1]:
                st.button("✅ Onayla", key=f"talep_onay_{_r['id']}", disabled=not _known or _blocked, width="stretch",
                          on_click=_approve, args=(owner, _r, _person, save_undo_state))
            with _cols[2]:
                st.button("❌ Reddet", key=f"talep_ret_{_r['id']}", width="stretch",
                          on_click=_reject, args=(owner, _r))
        if _others:
            st.caption(
                "Diğer aylarda bekleyen talepler: "
                + ", ".join(f"{TR_AY_ADLARI[_m]} {_y} ({_n})" for (_y, _m), _n in sorted(_others.items()))
                + ". O aya geçince burada görünür."
            )
        st.button("🔄 Talepleri yenile", key="talep_yenile",
                  on_click=lambda: st.session_state.pop(_ALL_CACHE_KEY, None))
