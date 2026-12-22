# -*- coding: utf-8 -*-
"""Ekip talepleri: paylaşım linkinden gelen tercih/izin istekleri.

Link girişsiz olduğu için talepler çizelgeye doğrudan yazılmaz; liste sahibi
burada onaylar (tercihlere işlenir) ya da reddeder; sonuç talep sahibine paylaşım linkinde görünür.
"""
import time
from datetime import date, timedelta

import db

import streamlit as st

from db import decide_team_request, get_share_link, list_team_requests
from nobet_core import (
    TR_AY_ADLARI,
    apply_team_request,
    escape_html,
    md_kacis,
    now_tr,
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


def _period_controls(owner, yil, ay, isimler):
    key = f"talep_donemi_{owner}_{yil}_{ay}"
    st.caption("Ekibin talep gönderebileceği tarih aralığını belirler; listeyi kimlerin okuduğunu gösterir.")
    if not st.toggle("Talep takvimi ve okundu bilgisi", key=key):
        return
    today = now_tr().date()
    try:
        window = db.request_window(owner, yil, ay)
        if window:
            st.caption(f"Kayıtlı dönem {window[0]:%d.%m.%Y} – {window[1]:%d.%m.%Y} · Son gün dahil")
        else:
            st.caption("Bu ay için ek tarih kısıtlaması yok.")
        start, end = window or (today, max(today, date(yil, ay, 1) - timedelta(days=1)))
        with st.form(key + "_form"):
            first = st.date_input("İlk talep günü", start, format="DD.MM.YYYY")
            last = st.date_input("Son talep günü", end, format="DD.MM.YYYY")
            save = st.form_submit_button("Talep tarihlerini kaydet")
            clear = st.form_submit_button("Tarih kısıtlamasını kaldır") if window else False
        if clear or save:
            if clear or (first and last and first <= last):
                db.set_request_window(owner, yil, ay, None if clear else first, None if clear else last)
                st.rerun()
            else:
                st.error("Geçerli bir başlangıç ve bitiş tarihi seçin.")
        stamp, seen = db.publication_receipts(owner, yil, ay)
        if stamp:
            st.markdown("**Son yayını okuyanlar**")
            st.caption("Ad seçimine dayalı beyan. Kimlik doğrulanmaz. Yeni yayında kayıtlar sıfırlanır.")
            st.caption("  \n".join(md_kacis(f"{name} · {seen[name]}") for name in isimler if name in seen)
                       or "Henüz bildirim yok.")
            st.caption("Okumayanlar: " + (", ".join(md_kacis(n) for n in isimler if n not in seen) or "—"))
        else:
            st.caption("Okundu bilgisi liste yayınlandığında açılır.")
    except Exception as error:
        db.log_unexpected("Talep dönemi ve okundu bilgisi", error)
        st.warning("Talep takvimi veya okundu bilgisi işlenemedi. Tekrar deneyin.")


def render_request_status(owner, yil, ay, isimler):
    """Bu ay talep gönderenleri ve göndermeyenleri gösterir; göndermeyenlere hatırlatma bağlantısı verir."""
    if not isimler:
        return
    _requests_all = _all_requests(owner)
    _aliases = st.session_state.get("name_aliases")
    _sent, _missing = talep_durumu(isimler, _requests_all, yil, ay, _aliases)
    _answers = {resolve_alias(r["person"], _aliases, isimler): r for r in _requests_all
                if (r["year"], r["month"]) == (yil, ay) and r["status"] != "rejected"}
    _none = [p for p in _sent if _answers[p]["status"] == "no_request"]
    _done = [p for p in _sent if _answers[p]["days"].get("_done")]
    _waiting = [p for p in _sent if p not in _none and p not in _done]
    with st.expander(
        f"📋 Talep durumu ({len(_sent)}/{len(isimler)} gönderdi) · {TR_AY_ADLARI[ay]} {yil}", expanded=False):
        for label, names in [("Talebim yok", _none), ("Tamamladım", _done), ("Talep gönderdi", _waiting),
                             ("Yanıt bekleniyor", _missing)]:
            st.markdown(f"**{label}:** " + (", ".join(md_kacis(p) for p in names) or "—"))
        _period_controls(owner, yil, ay, isimler)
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
            "💬 Talep göndermeyenlere hatırlat (WhatsApp)",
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
    st.session_state["before_approval"] = st.session_state.pref_df.copy()
    save_undo_state("Talep onayı")
    st.session_state.pref_df, _changed = apply_team_request(
        st.session_state.pref_df, person, request["days"]
    )
    st.session_state.save_preferences_now = True
    st.session_state.setdefault(_APPROVED_KEY, []).append(
        (request["id"], request["year"], request["month"], request["days"])
    )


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
    st.session_state["before_approval"] = st.session_state.pref_df.copy()
    save_undo_state("Talep onayı")
    for _r, _p in _fresh:
        st.session_state.pref_df, _ = apply_team_request(st.session_state.pref_df, _p, _r["days"])
        st.session_state.setdefault(_APPROVED_KEY, []).append((_r["id"], _r["year"], _r["month"], _r["days"]))
    st.session_state.save_preferences_now = True
    st.session_state.pop(_ALL_CACHE_KEY, None)


def _reject(owner, request):
    st.session_state[_OPEN_KEY] = True
    if not decide_team_request(owner, request["id"], "rejected", days=request["days"]):
        _changed_since_shown(owner, request)
        return
    st.session_state.pop(_ALL_CACHE_KEY, None)
    st.toast(f"{request['person']} talebi reddedildi.", icon="🗑️")


def finish_approved_requests(owner, yil, ay, saved):
    """İşlem tamamlanmadıysa ekrandaki geçici tercihleri geri al."""
    previous = st.session_state.pop("before_approval", None)
    if st.session_state.pop(_APPROVED_KEY, None):
        st.session_state.pop(_ALL_CACHE_KEY, None)
        if previous is not None:
            st.session_state.pref_df = previous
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


def render_team_requests(owner, yil, ay, isimler, save_undo_state, go_to_period=None):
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
        if _others and go_to_period:
            # Ay değişimi ‹ › okuyla aynı yoldan gider; çıkılan ayın kaydedilmemiş değişiklikleri önce yazılır.
            for (_y, _m), _n in sorted(_others.items()):
                st.button(f"📅 {TR_AY_ADLARI[_m]} {_y} ayına git ({_n} talep)", key=f"talep_git_{_y}_{_m}",
                          width="stretch", on_click=go_to_period, args=(_y, _m))
        elif _others:
            st.caption(
                "Diğer aylarda bekleyen talepler: "
                + ", ".join(f"{TR_AY_ADLARI[_m]} {_y} ({_n})" for (_y, _m), _n in sorted(_others.items()))
                + ". O aya geçince burada görünür."
            )
        st.button("🔄 Talepleri yenile", key="talep_yenile",
                  on_click=lambda: st.session_state.pop(_ALL_CACHE_KEY, None))
