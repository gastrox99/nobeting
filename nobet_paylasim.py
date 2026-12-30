# -*- coding: utf-8 -*-
"""Paylaşım sayfası (?paylas=...).

Ekip arkadaşları giriş yapmadan listeyi görür; yalnızca paylaşım bağlantısının
sahibine ait liste okunur. "Talep Gönder" sekmesinden tercih/izin günlerini
yazarlar; talepler çizelgeye doğrudan yazılmaz, liste sahibi onaylar.
"""
import hashlib
import hmac
import time
from datetime import date, timedelta

import pandas as pd
import json
from urllib.parse import unquote

import streamlit as st

from nobet_pin import PinSiniri, cihaz_jetonu, pin_dogru
import db
from db import (
    list_shared_months,
    log_unexpected,
    list_team_requests,
    load_app_settings,
    load_auto_saved_assignments,
    load_schedule,
    resolve_share_token,
    submit_team_request,
)
from nobet_yil import kisi_ve_ortalama, yil_ozeti
from nobet_kalicilik import otomatik_kayit_adi
from nobet_core import (
    TALEP_METIN_SINIRI,
    TALEP_TURLERI,
    TR_AY_ADLARI,
    TR_GUN_KISA,
    add_overflow_roles,
    _alias_map,
    as_bool_frame,
    build_person_ics,
    infer_place_groups,
    place_table_row,
    escape_html,
    now_tr,
    on_duty_summary,
    format_day_ranges,
    UCRET_TURLERI,
    UCRET_TURU_ADI,
    donem_adi,
    ELLE_UNVAN,
    katsayi_uyarisi,
    kisi_ucret_dokumu,
    parse_schedule_import_date,
    parse_team_request,
    rename_people_in_rows,
    tr_sayi,
    request_open_months,
    shared_day_states,
    shared_default_month,
    shared_updated_text,
    shared_visible_months,
    month_aliases,
    with_active_people,
    shared_date_label,
    shared_day_kinds,
    next_shift,
    next_shift_text,
    team_request_summary,
)


def _rows_from_schedule(schedule, year, month):
    _rows = []
    _days = {}
    for _col in schedule.columns:
        try:
            _days[int(str(_col).split()[0])] = _col
        except (ValueError, IndexError):
            continue
    for _day in sorted(_days):
        _assigned = schedule.index[schedule[_days[_day]]].tolist()
        _weekday = TR_GUN_KISA[date(year, month, _day).weekday()]
        _rows.append({
            "Tarih": f"{_day:02d}.{month:02d}.{year} {_weekday}",
            "Nöbetçiler": ", ".join(_assigned) or "-",
        })
    return _rows


# Paylaşım sayfası girişsizdir; aynı listeyi art arda isteyenler veritabanını yormasın
# diye ay listesi ve ay satırları kısa süre önbellekte tutulur (jeton her seferinde sorulur).
@st.cache_data(ttl=10, show_spinner=False)
def _cached_shared_months(owner):
    return list_shared_months(owner, with_published=True)


@st.cache_data(ttl=10, show_spinner=False)
def _cached_month(owner, year, month):
    return _shared_rows(owner, year, month)


def _cached_shared_rows(owner, year, month):
    """Ayın (satırlar, görevler) çifti; ücret hesabıyla aynı tek okumadan gelir."""
    return _cached_month(owner, year, month)[:2]


# Ekip listesi de 10 sn önbellekte. Parametre adı "_" ile başlamamalı: Streamlit
# öyle parametreleri önbellek anahtarına katmaz, sahipler karışırdı.
@st.cache_data(ttl=10, show_spinner=False)
def _cached_team(owner):
    return _team_of(owner)


# Ayarlar ekip listesi ve ücret hesabı için tek okumayla gelir (hata önbelleğe yazılmaz).
@st.cache_data(ttl=10, show_spinner=False)
def _cached_settings(owner):
    _teams = []
    _settings = load_app_settings(owner=owner, raise_on_error=True, active_teams_out=_teams)
    return with_active_people(_settings, _teams) if _settings else {}


@st.cache_data(ttl=10, show_spinner=False)
def _cached_person_pay(owner, year, month, person, list_days):
    return _person_pay(owner, year, month, person, list_days)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_my_year(owner, year, person, published=None):
    return _my_year(owner, year, person, published)


# Yanlış PIN denemeleri oturumdan bağımsız, sunucuda tutulur (yeni sekme açmak sayacı sıfırlamaz).
# Her yeni kilit uzar (5 dk → 30 dk → 2 saat): 4 haneli PIN deneme yanılmayla aylarca bulunamaz.
@st.cache_resource
def _pin_siniri():
    return PinSiniri(limit=5, bekleme=(300, 1800, 7200))


def _kilit_mesaji(saniye):
    dakika = -(-saniye // 60)
    sure = f"{-(-dakika // 60)} saat" if dakika > 60 else f"{dakika} dakika"
    return f"Çok fazla yanlış deneme. {sure} sonra tekrar deneyin."


def _pin_ozeti_of(_owner, _person):
    """Kişinin PIN özeti; ayarlar okunamazsa None (ücret gösterilmez)."""
    try:
        return (_cached_settings(_owner).get("share_pins") or {}).get(_person)
    except Exception as _error:
        log_unexpected("Paylaşım PIN", _error)
        return None


def _ucret_kilidi_acik(_owner, _person, _digest):
    """Ücret ve yıl özeti için kişinin PIN'i; doğru girilmişse (ya da cihaz hatırlıyorsa) True."""
    _token = cihaz_jetonu(_digest) if _digest else None
    _acik = st.session_state.setdefault("paylasim_pin_acik", {})
    _cookie = "nobet_pin_" + hashlib.sha256(_person.encode()).hexdigest()[:10]
    try:
        _hatirlanan = st.context.cookies.get(_cookie)
    except Exception:
        _hatirlanan = None
    # "Bu cihazda kilitle" sonrası çerez (bağlantı açılışında okunmuş) bu oturumda geçmez.
    _kilitli = st.session_state.setdefault("paylasim_pin_kilitli", set())
    if _person not in _kilitli and _token and (
        _acik.get(_person) == _token or (isinstance(_hatirlanan, str) and hmac.compare_digest(_hatirlanan, _token))
    ):
        _acik[_person] = _token
        return True
    if _person in _kilitli:
        st.html(
            "<script>document.cookie = " + json.dumps(_cookie + "=")
            + " + '; path=/; max-age=0; SameSite=Lax';</script>",
            unsafe_allow_javascript=True,
        )
    _yer = st.empty()
    with _yer.expander("🔒 Ücretim ve yıllık özetim", expanded=False):
        if not _digest:
            st.info("Ücret ve yıllık özet için liste sahibinden PIN isteyin.")
            return False
        _siniri, _anahtar = _pin_siniri(), (_owner, _person)
        _bekle = _siniri.kalan(_anahtar, time.time())
        if _bekle:
            st.warning(_kilit_mesaji(_bekle))
            return False
        # Kutudaki İngilizce "Press Enter to submit form" ipucu gizlenir.
        st.html('<style>[data-testid="InputInstructions"]{display:none}</style>')
        with st.form(f"pin_{_person}", border=False):
            _pin = st.text_input("PIN (4 hane):", type="password", max_chars=4, key=f"pin_giris_{_person}")
            _gonder = st.form_submit_button("Aç", width="stretch")
        if not _gonder:
            return False
        # Deneme doğrulamadan ÖNCE sayılır: aynı anda gelen denemeler kilidi aşamaz.
        if _bekle := _siniri.dene(_anahtar, time.time()):
            st.warning(_kilit_mesaji(_bekle))
            return False
        if not pin_dogru(_pin, _digest):
            if _kalan := _siniri.kalan(_anahtar, time.time()):
                st.warning(_kilit_mesaji(_kalan))
            else:
                st.error("PIN yanlış. 4 rakamı yeniden yazın; PIN'inizi bilmiyorsanız listeyi hazırlayandan isteyin.")
            return False
        _siniri.basarili(_anahtar)
        _acik[_person] = _token
        _kilitli.discard(_person)
    # PIN kutusu doğru girişten hemen sonra kaybolur; çerez betiği ayrıca yazılır.
    _yer.empty()
    st.html(
        "<script>document.cookie = " + json.dumps(_cookie + "=" + _token)
        + " + '; path=/; max-age=31536000; SameSite=Lax';</script>",
        unsafe_allow_javascript=True,
    )
    return True


def render_subscription(owner, person, share):
    """Kalıcı ekip bağlantısından, ücret kilidinden bağımsız abonelik."""
    import nobet_abonelik as feed
    from nobet_disa_aktar import app_base_url
    if not st.toggle("Telefon takvimime ekle (abonelik)", key="subscription_" + person):
        return
    st.caption("Önceki, mevcut ve sonraki ayın yayınlanan nöbetleri otomatik güncellenir. "
               "Yenileme sıklığını takvim uygulaman belirler. Her cihaz için ayrı bağlantı oluşturabilirsin.")
    st.warning("Bağlantıyı bilen herkes seçilen kişinin nöbet günlerini, görev yerlerini ve o günlerde birlikte nöbet tutanları görebilir. "
               "Ekip bağlantısı yenilenirse yeniden abone ol.")
    with st.form("feed_" + person):
        create = st.form_submit_button("Yeni abonelik bağlantısı oluştur")
    if not create:
        return
    base = app_base_url()
    if not base.startswith(("https://", "http://localhost:", "http://127.0.0.1:")):
        st.error("Güvenli uygulama adresi alınamadı.")
        return
    if not feed.active and base.rstrip("/") not in (feed.CLOUD, feed.CLOUD + "/~/+"):
        st.error("Bu sunucuda abonelik etkin değil.")
        return
    base = feed.subscription_base(base)
    if not base:
        st.error("Takvim adresi şu an doğrulanamadı. Daha sonra tekrar dene veya takvim dosyasını indir.")
        return
    try:
        result = feed.create_feed(owner, person, share)
    except Exception:
        st.error("Abonelik işlemi tamamlanamadı.")
        return
    if not result:
        st.warning("Güncel ekip bağlantısından adını tekrar seç.")
        return
    token, number = result
    st.caption(f"Abonelik #{number} · Bu adres yalnız şimdi gösterilir. Takvim uygulamanda abonelik "
               "adresi olarak ekle. Aynı nöbetleri dosyadan da aktarırsan çift görünebilir.")
    st.code(f"{base}/takvim/{token}.ics", language=None)


def _manage_subscriptions(owner, person, digest):
    import nobet_abonelik as feed
    if not st.toggle("Aboneliklerimi yönet", key="manage_" + person):
        return
    try:
        numbers = feed.manage_feeds(owner, person, digest)
        if numbers is None:
            st.warning("Güncel PIN ile tekrar giriş yap.")
            return
        if not numbers:
            st.caption("Etkin abonelik yok.")
            return
        panel = st.empty()
        with panel.form("revoke_" + person):
            number = st.selectbox("Kapatılacak abonelik", numbers, format_func=lambda n: f"Abonelik #{n}")
            revoke = st.form_submit_button("Abonelik bağlantısını iptal et")
        if revoke:
            if feed.manage_feeds(owner, person, digest, number):
                panel.success("Bağlantı kapatıldı. Eski kayıtları kaldırmak için cihazdan da aboneliği sil.")
            else:
                st.warning("Bağlantı kapatılamadı. Sayfayı yenile.")
    except Exception:
        st.error("Abonelik işlemi tamamlanamadı.")


def _cihazda_kilitle(_person):
    """Ortak telefon/bilgisayarda ücret bir yıl açık kalmasın: bu oturumda ve çerezde kilitler."""
    with st.form("pin_cihazda_kilitle", border=False):
        _kilitle = st.form_submit_button("🔒 Ücreti bu cihazda kilitle", width="stretch")
    if _kilitle:
        st.session_state.paylasim_pin_acik.pop(_person, None)
        st.session_state.paylasim_pin_kilitli.add(_person)
        st.rerun()


def render_shared_view(token, db_ready):
    # Sekme adı "Nöbet Listesi" olduğu için başlık uygulamanın adı.
    st.markdown("<h1 style='text-align: center; font-size: 2rem;'>Adil Nöbet</h1>", unsafe_allow_html=True)
    # Veritabanına ulaşılamıyorsa (Neon uyanmadı) bağlantı "geçersiz" sanılmasın.
    _unreachable = (
        "⏳ Veritabanına şu an ulaşılamıyor. Bağlantınız geçerli olabilir; "
        "biraz sonra sayfayı yenileyin."
    )
    if not db_ready:
        st.warning(_unreachable)
        return
    try:
        _target = resolve_share_token(token, raise_on_error=True)
    except Exception as _error:
        log_unexpected("Paylaşım bağlantısı", _error)
        st.warning(_unreachable)
        return
    if not _target:
        st.error("Bu paylaşım bağlantısı geçersiz ya da kapatılmış.")
        return
    _owner, _year, _month = _target
    try:
        _team = _cached_team(_owner)
    except Exception as _error:
        log_unexpected("Paylaşım ekip listesi", _error)
        _team = []
    if not _team:
        # Ekip girilmemişse eskisi gibi yalnızca liste (talep gönderilemez).
        _render_list(_owner, _year, _month, None)
        return
    # Önce ad sorulur; liste ve talep sekmeleri o kişiye göre açılır. Seçilen
    # ad telefonda bu link için çerezde saklanır, sonraki açılışta hazır gelir.
    # (localStorage bileşeni açılışta sayfayı bir kez daha çalıştırıp formu bozuyordu.)
    _cookie = "nobet_ad_" + "".join(_c for _c in str(token) if _c.isalnum())[:16]
    if "paylasim_ad_kayitli" not in st.session_state:
        try:
            st.session_state.paylasim_ad_kayitli = unquote(st.context.cookies.get(_cookie) or "")
        except Exception:
            st.session_state.paylasim_ad_kayitli = ""
        if st.session_state.paylasim_ad_kayitli in _team:
            st.session_state.paylasim_kisi = st.session_state.paylasim_ad_kayitli
    _person = st.selectbox("Adın:", _team, index=None, placeholder="Adını seç", key="paylasim_kisi")
    if not _person:
        st.info("Nöbetlerini görmek ve talep göndermek için adını seç.")
        return
    # Talep sekmesi önce açılır: link çoğunlukla talep göndermek için açılıyor.
    _tab_request, _tab_list = st.tabs(["📝 Talep Gönder", "📋 Nöbet Listesi"])
    with _tab_request:
        _render_request_form(_owner, _person)
    with _tab_list:
        _render_list(_owner, _year, _month, _person, _pin_ozeti_of(_owner, _person),
                     token if (_year, _month) == (0, 0) else None)
    # Sekmelerden sonra yazılır: üstte geçici bir öğe sekmeleri ilk sekmeye döndürürdü.
    if _person and _person != st.session_state.paylasim_ad_kayitli:
        st.session_state.paylasim_ad_kayitli = _person
        st.html(
            "<script>document.cookie = " + json.dumps(_cookie + "=")
            + " + encodeURIComponent(" + json.dumps(_person).replace("<", "\\u003c")
            + ") + '; path=/; max-age=31536000; SameSite=Lax';</script>",
            unsafe_allow_javascript=True,
        )


def _team_of(_owner):
    # Okuma hatası yükseltilir: önbelleğe boş ekip yazılmasın (çağıran yakalar).
    _settings = _cached_settings(_owner)
    return list(dict.fromkeys(
        _name.strip() for _name in str(_settings.get("team") or "").split(",") if _name.strip()
    ))


def _render_list(_owner, _year, _month, _person, _pin_digest=None, _share=None):
    _months = _cached_shared_months(_owner)
    # Yalnız liste sahibinin yayınladığı aylar görünür (liste hazırlanırken yarım nöbetler gizli kalır).
    _updated = {(_y, _m): _t for _y, _m, _t, _pub in _months if _pub}
    _hidden = {(_y, _m) for _y, _m, _t, _pub in _months if not _pub}
    _today = now_tr().date()
    if _person:
        _render_next_shift(_owner, _person, _updated, _today)
    _notice = (_today.year, _today.month) in _hidden
    if _notice:
        st.info("Bu ayın listesi henüz yayınlanmadı.")
    if (_year, _month) == (0, 0):
        # Kalıcı bağlantı: geçmiş aylar, bu ay ve sonraki ay gösterilir (daha
        # ileri aylar taslaktır); bu ay önce açılır.
        _periods = shared_visible_months(list(_updated), _today)
        if not _periods:
            if not _notice:
                st.info("Henüz paylaşılan bir nöbet listesi yok.")
            return
        _year, _month = st.selectbox(
            "Ay:", _periods,
            index=shared_default_month(_periods, _today),
            format_func=lambda _p: f"{TR_AY_ADLARI[_p[1]]} {_p[0]}",
        )
    else:
        st.subheader(f"{TR_AY_ADLARI[_month]} {_year}")
        if (_year, _month) not in _updated:
            if not _notice:
                st.info("Bu ayın listesi henüz yayınlanmadı.")
            return
    _rows, _roles, _frame, _ = _cached_month(_owner, _year, _month)
    if not _rows:
        st.info("Bu ay için henüz çizelge yok.")
        return
    _updated_text = shared_updated_text(_updated.get((_year, _month)))
    if _updated_text:
        st.caption(f"Son güncelleme: {_updated_text}")
    _groups = infer_place_groups(_roles)  # "AYB 1…AYB 5" yuvaları tek yer "AYB" olarak gösterilir
    _on_duty = on_duty_summary(_rows, _roles, _year, _month, _today, gruplar=_groups)
    _tomorrow = _today + timedelta(days=1)
    if (
        (_today.year, _today.month) == (_year, _month)
        and _tomorrow.month != _month
        and (_tomorrow.year, _tomorrow.month) in _updated
    ):
        # Ayın son günü: yarının nöbetçisi sonraki ayın listesinde.
        _next_rows, _next_roles = _cached_shared_rows(_owner, _tomorrow.year, _tomorrow.month)
        if _next_rows:
            _on_duty += on_duty_summary(_next_rows, _next_roles, _tomorrow.year, _tomorrow.month, _today,
                                        gruplar=infer_place_groups(_next_roles))
    if _on_duty:
        for _col, (_label, _text) in zip(st.columns(len(_on_duty)), _on_duty):
            with _col:
                st.markdown(
                    f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:8px 12px;'>"
                    f"<div style='font-size:12px;opacity:.7;'>{escape_html(_label)} nöbetçi</div>"
                    f"<div style='font-weight:600;'>{escape_html(_text)}</div></div>",
                    unsafe_allow_html=True,
                )
        st.write("")
    _people = sorted({
        _row.get(_role) for _row in _rows for _role in _roles
        if _row.get(_role) not in (None, "", "-") and _role != "Nöbetçiler"
    })
    if _person and _frame is not None and swap_waiting(_frame.attrs.get("swap_offer"), _person, _year, _month):
        # Teklif PIN'li bölümde, sayfanın altında kalıyordu; burada yalnız varlığı söylenir.
        st.info("🔁 Senin için bekleyen bir becayiş teklifi var. Yanıtlamak için aşağıdaki "
                "Ücretim ve yıllık özetim bölümünü ücret PIN’inle aç.")
    if _person:
        if st.toggle("Son yayında ne değişti?", key=f"my_changes_{_year}_{_month}"):
            from nobet_planlama import show_diff
            show_diff(_owner,_year,_month,person=_person)
        _selected = "Tümü" if st.toggle("Tüm listeyi göster", key="paylasim_tumu") else _person
    else:
        _selected = st.selectbox("Kendi nöbetlerini görmek için adını seç:", ["Tümü"] + _people) if _people else "Tümü"
    _states = shared_day_states(_rows, _year, _month, _today)
    _shown = [
        (_row, _state) for _row, _state in zip(_rows, _states)
        if _selected == "Tümü" or any(_row.get(_role) == _selected for _role in _roles)
    ]
    if not _shown:
        st.info(f"{TR_AY_ADLARI[_month]} {_year} listesinde nöbetin yok.")
    _table = pd.DataFrame(
        [{"Tarih": shared_date_label(_row, _year, _month), **place_table_row(_row, _groups)}
         for _row, _ in _shown],
        columns=["Tarih"] + [_place for _place, _ in _groups],
    )
    # Geçmiş günler soluk, bugün vurgulu; hafta sonu mavi, resmi tatil kırmızı zeminli.
    _row_styles = {
        # Soluk ama okunur (4,8:1); eskisi beyaz zeminde 2:1 idi.
        "past": "color: #6b7280;",
        "today": "font-weight: 700; background-color: rgba(255,200,0,.18);",
        "future": "",
    }
    _kind_styles = {
        "weekend": "background-color: rgba(59,130,246,.10);",
        "holiday": "background-color: rgba(239,68,68,.12);",
        "": "",
    }
    _shown_states = [_state for _, _state in _shown]
    _shown_kinds = shared_day_kinds([_row for _row, _ in _shown], _year, _month)

    def _row_style(_r):
        _state = _shown_states[_r.name]
        _style = _row_styles[_state] if _state != "future" else ""
        if _state != "today":
            _style += _kind_styles[_shown_kinds[_r.name]]
        return [_style] * len(_r)

    st.dataframe(_table.style.apply(_row_style, axis=1), hide_index=True, width="stretch")
    _stamp = _frame.attrs.get("publication_stamp") if _frame is not None else None
    if _person and _stamp:
        _key = f"okudum_{_owner}_{_year}_{_month}_{_stamp}_{_person}"
        if st.session_state.get(_key + "_done"):
            st.caption("Bu yayın için okundu bildirimin kaydedildi.")
        elif st.button("Bu yayını okudum", key=_key,
                       help="Seçtiğin ad ve bildirim saati liste sahibine gösterilir."):
            try:
                if db.acknowledge(_owner, _year, _month, _stamp, _person):
                    st.session_state[_key + "_done"] = True
                    st.success("Okundu bildirimin kaydedildi.")
                else:
                    st.warning("Yayın değişti. Güncel listeyi görmek için sayfayı yenile.")
            except Exception as _error:
                log_unexpected("Okundu bildirimi", _error)
                st.warning("Bildirim kaydedilemedi. Tekrar dene.")
    if _selected != "Tümü":
        st.download_button(
            "📅 Bu ayı indir (.ics) · Tek seferlik",
            build_person_ics(_selected, _rows, _roles, _year, _month, gruplar=_groups).encode("utf-8"),
            f"nobet_{_year}_{_month:02d}.ics", "text/calendar",
            on_click="ignore", width="stretch",
        )
    if _person and _share:
        render_subscription(_owner, _person, _share)
    _calendar_hint = st.empty()
    if _person and _ucret_kilidi_acik(_owner, _person, _pin_digest):
        if _pin_digest and _share:
            _manage_subscriptions(_owner, _person, _pin_digest)
        if _stamp and _pin_digest:
            _swap_reply(_owner, _year, _month, _stamp, _person, _pin_digest)
        _render_pay(_owner, _year, _month, _person, _rows, _roles)
        _render_my_year(_owner, _person, tuple(sorted(_updated)))
        _cihazda_kilitle(_person)
    elif _person and _share:
        _calendar_hint.caption("Abonelik oluşturmak için PIN gerekmez. İptal ve becayiş için "
                               "Ücretim ve yıllık özetim bölümünü ücret PIN’inle aç. PIN’in yoksa yöneticinden iste.")
    st.caption("Son yayınlanan liste gösteriliyor.")


def _render_next_shift(_owner, _person, _updated, _today):
    """"Sıradaki nöbetin" kartı: bu ayın ve (paylaşılmışsa) sonraki ayın listesinden."""
    _following = (_today.year + 1, 1) if _today.month == 12 else (_today.year, _today.month + 1)
    _periods = []
    for _period in ((_today.year, _today.month), _following):
        if _period in _updated:
            _rows, _roles = _cached_shared_rows(_owner, *_period)
            _periods.append((_period, _rows, _roles))
    _shift = next_shift(_periods, _person, _today)
    if _shift is None:
        return
    st.markdown(
        "<div style='border:2px solid #0d9488;border-radius:12px;padding:10px 14px;margin:4px 0 12px;"
        "background:rgba(13,148,136,.08);'>"
        "<div style='font-size:12px;opacity:.75;'>Sıradaki nöbetin</div>"
        f"<div style='font-weight:700;font-size:17px;'>{escape_html(next_shift_text(_shift, _today))}</div></div>",
        unsafe_allow_html=True,
    )


def _katsayi_notu(_settings, _year, _month):
    """Katsayısı açıklanmamış ayda ücret kartının yerine kısa açıklama; ücret ayarı yoksa None."""
    if (_settings or {}).get("title") in (None, "", ELLE_UNVAN) or katsayi_uyarisi(_year, _month) is None:
        return None
    return f"{TR_AY_ADLARI[_month]} katsayısı henüz açıklanmadı; ücret açıklanınca görünür."


def _render_pay(_owner, _year, _month, _person, _rows, _roles):
    """Seçilen kişinin yalnızca kendi tahmini nöbet ücreti (Analiz > Ücret Özeti ile aynı hesap)."""
    # Çizelge yoksa (yalnız liste kayıtlıysa) nöbet günleri listeden sayılır.
    _list_days = tuple(
        _parsed["day"] for _row in _rows
        if any(_row.get(_role) == _person for _role in _roles)
        for _parsed in [parse_schedule_import_date(_row.get("Tarih"))] if _parsed
    )
    _pay = _cached_person_pay(_owner, _year, _month, _person, _list_days)
    if _pay is None:
        _not = _katsayi_notu(_cached_settings(_owner), _year, _month) if _list_days else None
        if _not:
            st.caption(f"💰 {_not}")
        return
    if not _pay["nobet"]:
        return
    with st.expander(f"💰 Tahmini nöbet ücretim: {tr_sayi(_pay['toplam'])} ₺", expanded=False):
        _lines = [
            {
                "Tür": UCRET_TURU_ADI[_tur],
                "Saat": int(_pay["satirlar"][_tur][0]),
                "Saat ücreti": f"{tr_sayi(_pay['satirlar'][_tur][1])} ₺",
                "Tutar": f"{tr_sayi(_pay['satirlar'][_tur][2])} ₺",
            }
            for _tur in UCRET_TURLERI
            if _pay["satirlar"][_tur][0] > 0
        ]
        _lines.append({"Tür": "Toplam", "Saat": int(_pay["fazla_mesai"]), "Saat ücreti": "",
                       "Tutar": f"{tr_sayi(_pay['toplam'])} ₺"})
        _bayram = f", {_pay['bayram_nobet']} bayram" if _pay["bayram_nobet"] else ""
        _izin = _pay["zorunlu"] - _pay["mesai"]
        _izin_text = f" (izinli günlerin {_izin} saati düşüldü)" if _izin else ""
        st.markdown(
            f"{_pay['nobet']} nöbet{_bayram} = **{int(_pay['saat'])} saat** · "
            f"zorunlu mesai **{int(_pay['mesai'])} saat**{_izin_text} · "
            f"fazla mesai **{int(_pay['fazla_mesai'])} saat**"
        )
        if _lines[:-1]:
            st.dataframe(pd.DataFrame(_lines), hide_index=True, width="stretch")
        else:
            st.info("Nöbet saatin zorunlu mesaiyi aşmıyor; bu ay fazla mesai ücreti çıkmıyor.")
        if _pay["unvan"]:
            _basis = _pay["unvan"] + (", riskli birim (%50)" if _pay["riskli"] else "")
            _basis += f", {donem_adi(_pay['donem'])} katsayısı"
            if not _pay["tam"]:
                _basis += " (bu dönemin katsayısı henüz açıklanmadı)"
            if _pay["elle"]:
                _basis += "; gündüz ücreti liste sahibince elle girildi"
        else:
            _basis = "liste sahibinin girdiği saat ücreti, her saat aynı (gece/bayram farkı yok)"
        st.caption(
            f"Hesap: {_basis}. Yalnız fazla mesai saatleri ödenir; gece ücreti en fazla gece "
            "saatin kadar saate uygulanır. %25 yalnız resmi ve dini bayramlarda. Damga vergisi "
            "düşülmüş nettir; tahminidir, liste değişirse değişir."
        )


def _my_year(_owner, year, person, published=None):
    """Kişinin yıl özeti ve ekip ortalaması (başkasının satırı sayfaya gelmez); veri yoksa None.

    ``published`` verilirse yalnız o aylar sayılır (yayınlanmamış ay özete sızmasın)."""
    _periods = [(year, _m) for _m in range(1, 13) if published is None or (year, _m) in published]
    _schedules, _prefs = load_auto_saved_assignments(_periods, owner=_owner, include_preferences=True, published_only=True)
    _settings = load_app_settings(owner=_owner) or {}
    _team = _team_of(_owner)
    _table, _months = yil_ozeti(_schedules, _prefs, year, _settings.get("name_aliases"), _team, _settings.get("holidays_by_period"))
    _found = kisi_ve_ortalama(_table, person)
    return (*_found, _months) if _found else None


def _yil_kartlari(_today):
    """Özet kartı yılları: içinde bulunulan yıl; Ocak–Şubat'ta geçen yıl da."""
    return [_today.year, _today.year - 1] if _today.month <= 2 else [_today.year]


def _render_my_year(_owner, _person, _published):
    for _year in _yil_kartlari(now_tr()):
        _render_my_year_card(_owner, _person, _published, _year)


def _render_my_year_card(_owner, _person, _published, _year):
    """Kişinin kendi yıllık nöbet dağılımı, ekip ortalamasıyla yan yana."""
    with st.expander(f"📆 {_year} yılım", expanded=False):
        if not st.toggle("Yıllık özetimi göster", key=f"paylasim_yilim_{_year}"):
            return
        try:
            _result = _cached_my_year(_owner, _year, _person, _published)
        except Exception as _error:
            log_unexpected("Paylaşım yıl özeti", _error)
            st.warning("⚠️ Yıl özeti okunamadı. Birazdan tekrar deneyin.")
            return
        if not _result:
            st.info(f"{_year} için kayıtlı nöbetin yok.")
            return
        _mine, _avg, _months = _result
        st.dataframe(pd.DataFrame(
            [{"": "Ben", **_mine},
             {"": "Ekip ortalaması", **{_k: f"{_v:g}" for _k, _v in _avg.items()}, "Tercih karşılandı": "—"}]
        ), hide_index=True, width="stretch")
        st.caption(f"{_months} kayıtlı ay. Tercih karşılandı = istediğin günlerin kaçında nöbet yazıldı.")


# Kutu başlıkları: ekibin anlayacağı dille, parantezde uygulamadaki adı.
_REQUEST_LABELS = {
    "tercih": "👍 Nöbet istediğim günler (Tercih)",
    "kacin": "🤏 Verilebilir ama kaçınılsın (Kaçın)",
    "izin": "🏖️ İzinli olduğum günler (İzin)",
    "musait_degil": "🚫 Nöbet tutamadığım günler (Müsait Değil)",
}


def _render_request_form(_owner, _person):
    st.caption(
        "Günleri virgülle ayırın, aralık için tire kullanın: 3,5,10-14. "
        "Talebin liste sahibine gider; onaylanınca çizelgeye işlenir."
    )
    _today = now_tr().date()
    _periods = request_open_months(_today)
    # Çoğunlukla gelecek ayın listesi hazırlanır; o ay önce seçili gelir.
    _year, _month = st.selectbox(
        "Hangi ay:", _periods, index=1 if len(_periods) > 1 else 0,
        format_func=lambda _p: f"{TR_AY_ADLARI[_p[1]]} {_p[0]}", key="talep_ay",
    )
    try:
        _window = db.request_window(_owner, _year, _month) if db.is_database_configured() else None
    except Exception as _error:
        log_unexpected("Talep takvimi", _error)
        st.warning("Talep takvimi alınamadı. Tekrar dene.")
        return
    _closed = _window and not _window[0] <= _today <= _window[1]
    if _window:
        _first, _last = _window
        st.caption(f"Talep dönemi {_first:%d.%m.%Y} – {_last:%d.%m.%Y} (Türkiye saatiyle son gün dahil)")
        if _closed:
            st.info("Talep dönemi henüz başlamadı." if _today < _first else "Talep dönemi sona erdi.")
        else:
            _days_left = (_last - _today).days
            st.info(f"Son güne {_days_left} gün kaldı." if _days_left else "Bugün son gün.")
    _done = st.session_state.pop("talep_gonderildi", None)
    if not _closed and _done == (_person, _year, _month):
        st.success("✅ Talebin iletildi. Liste sahibi onaylayınca çizelgeye işlenir; "
                   "o zamana kadar buradan güncelleyebilirsin.")
    _mine = next((
        _r for _r in list_team_requests(_owner, include_decided=True)
        if (_r["person"], _r["year"], _r["month"]) == (_person, _year, _month)
    ), None)
    _status = (_mine or {}).get("status")
    _pending = _mine if _status == "pending" else None
    _period_text = f"{TR_AY_ADLARI[_month]} {_year}"
    if _pending and _closed:
        st.info("Onay bekleyen talebin · " + " · ".join(
            f"{label}: {value}" for label, value in team_request_summary(_pending["days"])))
    elif _pending and _done != (_person, _year, _month):
        st.info("Bu ay için onay bekleyen talebin aşağıda. Değiştirip güncellersen eskisinin yerine geçer.")
    elif _status in ("approved", "rejected"):
        _when = _mine["decided_tr"].strftime(" (%d.%m %H:%M)") if _mine.get("decided_tr") else ""
        _summary = " · ".join(f"{_label}: {_text}" for _label, _text in team_request_summary(_mine["days"]))
        if _status == "approved":
            st.success(f"✅ {_period_text} talebin onaylandı{_when}: {_summary}. "
                       + ("" if _closed else "Yeni talep gönderirsen yeniden onaya düşer."))
        else:
            st.warning(f"❌ {_period_text} talebin reddedildi{_when}: {_summary}. "
                       + ("Liste sahibiyle konuşabilirsin." if _closed else
                          "Liste sahibiyle konuşabilir ya da yeni talep gönderebilirsin."))
    _prefill = (_mine or {}).get("days") or {}
    if _status == "no_request":
        st.success("Talebim yok yanıtın kaydedildi.")
    elif _pending and _prefill.get("_done"):
        st.caption("Tamamladım olarak işaretledin. Yönetici onayı bekleniyor.")
    if _closed:
        return
    st.caption("Tamamladım seçeneği günlerini onaya gönderir. Talebini güncellersen tamamlandı işareti kalkar.")
    _version = hash(str((_status, _prefill)))
    with st.form(f"talep_{_person}_{_year}_{_month}_{_version}", border=False):
        _texts = {
            _key: st.text_input(
                _REQUEST_LABELS[_key],
                value=format_day_ranges(_prefill.get(_key) or []).replace(" ", ""),
                max_chars=TALEP_METIN_SINIRI,
                placeholder="Örn: 3,5,10-14",
                key=f"talep_{_key}_{_person}_{_year}_{_month}_{_version}",
            )
            for _key, _, _ in TALEP_TURLERI
        }
        # Bekleyen talep varsa yenisi onun yerine geçer (iki talep oluşmaz).
        _sent = st.form_submit_button(
            "🔄 Talebi güncelle" if _pending else "📨 Talebi gönder",
            type="primary", width="stretch",
        )
        _completed = st.form_submit_button("Tamamladım", width="stretch")
        _none = not _mine and st.form_submit_button("Talebim yok", width="stretch")
    if not (_sent or _completed or _none):
        return
    if _none and any(v.strip() for v in _texts.values()):
        st.error("Talebim yok demek için önce girdiğin günleri temizle.")
        return
    _days, _errors = ({}, []) if _none else parse_team_request(_texts, _year, _month, now_tr().date())
    if _errors:
        st.error("Talep gönderilmedi:\n\n" + "\n\n".join(f"- {_e}" for _e in _errors))
        return
    _result = submit_team_request(_owner, _year, _month, _person, _days, completed=_completed, no_request=_none)
    if _result == "ok":
        if not _none:
            st.session_state.talep_gonderildi = (_person, _year, _month)
        st.rerun()
    elif _result == "changed":
        st.warning("Yanıtın başka bir ekranda değişti. Sayfayı yenile.")
    elif _result == "closed":
        st.warning("Talep dönemi kapalı. Talebin kaydedilmedi.")
    elif _result == "limit":
        st.error("Bekleyen talep sayısı doldu; liste sahibi eski talepleri onaylayınca tekrar deneyin.")
    elif _result == "wait":
        st.error("Kısa sürede çok talep gönderildi; birkaç dakika bekleyip tekrar deneyin.")
    else:
        st.error("Talep kaydedilemedi. Biraz sonra tekrar deneyin.")


def _person_pay(_owner, year, month, person, list_days):
    """Kişinin nöbet günleri ve İzin günleriyle ücret dökümü; ücret ayarı yoksa None.

    Günler çizelgeden okunur; çizelgede kişi yoksa listedeki günler (list_days) kullanılır.
    """
    _schedule, _all_prefs = _cached_month(_owner, year, month)[2:]
    _days, _prefs = list(list_days), None
    if _schedule is not None and not _schedule.empty and person in _schedule.index:
        _days = []
        for _col in _schedule.columns:
            try:
                _day = int(str(_col).split()[0])
            except (ValueError, IndexError):
                continue
            if bool(_schedule.at[person, _col]):
                _days.append(_day)
        # Yalnız kişinin kendi tercih satırı kullanılır (İzin günleri mesaiden düşer).
        if _all_prefs is not None and person in _all_prefs.index:
            _prefs = _all_prefs.loc[[person]]
    try:
        _settings = _cached_settings(_owner)
    except Exception as _error:
        log_unexpected("Paylaşım ücret ayarları", _error)
        _settings = {}
    return kisi_ucret_dokumu(_days, year, month, _settings, _prefs, person)


def _shared_rows(_owner, year, month):
    """Paylaşım sayfası için ayın tek okumasından: (satırlar, görevler, çizelge, tercihler); yoksa dördü de None.

    Çizelge ve tercihler yalnızca kişinin ücret hesabı içindir; sayfaya başkasının satırı gelmez."""
    _loaded = load_schedule(otomatik_kayit_adi(year, month), year, month, owner=_owner, published_only=True)
    _prefs = _loaded[2] if _loaded else None
    _rows = _loaded[4] if _loaded and len(_loaded) > 4 and _loaded[4] else None
    _schedule = _loaded[1] if _loaded else None
    if _schedule is not None:
        _schedule = as_bool_frame(_schedule)
    # Eski adla kaydedilmiş ay: adı değişen kişi güncel adıyla görünsün.
    _settings = _cached_settings(_owner)
    _aliases = month_aliases(_settings.get("name_aliases"), (_loaded[3] or {}).get("own_names") if _loaded else None)
    if _aliases:
        _names = []
        for _row in _rows or []:
            _names += [_v for _k, _v in _row.items() if _k != "Tarih"]
        if _schedule is not None:
            _names += list(_schedule.index)
        if _prefs is not None:
            _names += list(_prefs.index)
        _renames = _alias_map(dict.fromkeys(_names), _aliases, set(_aliases.values()))
        if _renames:
            _rows = rename_people_in_rows(_rows, _renames)
            if _schedule is not None:
                _schedule = _schedule.rename(index=_renames)
            if _prefs is not None:
                _prefs = _prefs.rename(index=_renames)
    if _rows:
        _roles = []
        for _row in _rows:
            for _key in _row:
                if _key != "Tarih" and _key not in _roles:
                    _roles.append(_key)
        if _schedule is not None and not _schedule.empty:
            # Görev sayısından fazla atanan kişiler de listede görünsün.
            _day_columns = {}
            for _col in _schedule.columns:
                try:
                    _day_columns[int(str(_col).split()[0])] = _col
                except (ValueError, IndexError):
                    continue
            _row_columns = []
            for _row in _rows:
                _parsed = parse_schedule_import_date(_row.get("Tarih"))
                _row_columns.append(_day_columns.get(_parsed["day"]) if _parsed else None)
            _rows, _roles = add_overflow_roles(_rows, _roles, _schedule, _row_columns)
        return _rows, _roles, _schedule, _prefs
    if _schedule is not None and not _schedule.empty:
        return _rows_from_schedule(_schedule, year, month), ["Nöbetçiler"], _schedule, _prefs
    return None, None, _schedule, _prefs


def swap_waiting(offer, person, year, month, today=None):
    """Kişinin yanıt vermediği, reddedilmemiş ve süresi dolmamış becayiş teklifi var mı?"""
    if not offer or person not in [p for p, _ in offer.get("cells") or []]:
        return False
    votes = offer.get("votes") or {}
    if person in votes or "no" in votes.values():
        return False
    first = min(int(str(c).split()[0]) for _, c in offer["cells"])
    return date(year, month, first) > (today or now_tr().date())


def _swap_day(cell, year, month):
    """"17 Per" → "17 Aralık Per"."""
    day, _, weekday = str(cell).partition(" ")
    return f"{day} {TR_AY_ADLARI[month]} {weekday}".strip()


def _swap_reply(owner, year, month, stamp, person, digest):
    key = owner, year, month
    try:
        offer = db.swap_offer(*key, stamp=stamp)
        if not offer:
            return
        cells = offer["cells"]
        people = [p for p, _ in cells]
        if person not in people:
            return
        i = people.index(person)
        other, new = cells[1-i]
        st.text(f"Becayiş · {other} ile değişim · senin {_swap_day(cells[i][1], year, month)} nöbetin "
                f"→ {_swap_day(new, year, month)}")
        votes = offer["votes"]
        if "no" in votes.values():
            st.info("Teklif reddedildi. Yayın değişmedi.")
        elif person in votes:
            st.info("Kabul ettin. Yönetici yeni listeyi yayınlayana kadar mevcut nöbetin geçerli.")
        elif date(year, month, min(int(c.split()[0]) for _, c in cells)) <= now_tr().date():
            st.info("Teklifin süresi doldu.")
        else:
            st.caption("Yanıt verdikten sonra değiştirilemez. Becayiş, yönetici yeni listeyi yayınlayınca geçerli olur.")
            with st.form("swap_" + offer["id"] + person):
                _yes_col, _no_col = st.columns(2)
                yes = _yes_col.form_submit_button("✅ Kabul et", type="primary", width="stretch")
                no = _no_col.form_submit_button("❌ Reddet", width="stretch")
            if yes or no:
                if db.swap_action(*key, "yes" if yes else "no", offer["id"], person, digest):
                    _cached_month.clear()  # üstteki "bekleyen teklif" kutusu hemen kalksın
                    st.rerun()
                else:
                    st.warning("Teklif veya PIN değişti. Yanıt kaydedilmedi.")
    except Exception as error:
        log_unexpected("Becayiş yanıtı", error)
        st.warning("Becayiş durumu alınamadı.")
