# -*- coding: utf-8 -*-
"""Yedek: tüm aylar ve ayarlar tek dosyada; aynı dosyadan geri yükleme.

Uygulamadaki yedekler her ay için tektir; geri yüklemeden önce mevcut hâlin
kopyası alınır. Ayrıca günün ilk açılışında tüm verinin kopyası alınır (son 7 gün).
"""
import json
import threading
from datetime import datetime, timedelta
import db
from functools import partial

import streamlit as st

from db import (
    export_owner_data,
    list_backup_snapshots,
    load_backup_snapshot,
    log_unexpected,
    restore_owner_data,
    save_backup_snapshot,
)
from nobet_core import (
    BACKUP_MAX_BYTES,
    SNAPSHOT_BEFORE_RESTORE,
    SNAPSHOT_DAILY,
    SNAPSHOT_MANUAL,
    TR_AY_ADLARI,
    backup_reminder,
    backup_summary,
    backup_to_bytes,
    build_backup,
    daily_snapshot_due,
    month_backup,
    now_tr,
    parse_backup,
    snapshot_label,
    snapshot_time_text,
)


_LOCKED_HELP = (
    "İşaretsizken biten (kilitli) aylar atlanır. Her şeyi kaybettiyseniz ve yedekten "
    "tamamen kurmak istiyorsanız işaretleyin; aylar yüklendikten sonra kilitli kalır."
)
_PUBLICATION_HELP = (
    "İşaretsizken şu an ekibe yayında olan aylarda yalnız taslak yedekten döner; ekip "
    "yayındaki listeyi görmeye devam eder. İşaretlerseniz o ayların yayını da yedekteki hâline döner."
)


def _snapshot_bytes(snapshot_id, owner):
    """Uygulamadaki yedeğin dosyası; okunamazsa hata (indirme tuşu kendi uyarısını gösterir).

    İndirme tuşunda tıklanınca ayrı iş parçacığında çalışır: session_state'e bakmaz."""
    data = load_backup_snapshot(snapshot_id, owner=owner)
    if data is None:
        raise RuntimeError("Yedek okunamadı")
    return data.encode("utf-8")


def mark_backup_downloaded():
    st.session_state.last_backup_at = now_tr().strftime("%Y-%m-%d %H:%M")
    st.session_state.pop("backup_bytes", None)


def _save_snapshot(reason, current_owner, period, slot):
    """take_snapshot'ın veritabanı kısmı (session_state'e dokunmaz; arka planda da çalışır)."""
    _settings_sn, _schedules_sn = export_owner_data(owner=current_owner)
    _bk = build_backup(_settings_sn, _schedules_sn)
    if period is not None:
        _bk = month_backup(_bk, *period)
    if not _bk["schedules"] and not _bk.get("settings"):
        return None
    _summary_sn = backup_summary(_bk)
    _year_sn, _month_sn = period if period is not None else slot
    save_backup_snapshot(
        current_owner, _year_sn, _month_sn, now_tr().strftime("%Y-%m-%d %H:%M"), reason,
        _summary_sn, backup_to_bytes(_bk).decode("utf-8"),
    )
    return _summary_sn


def take_snapshot(reason, current_owner, period=None, slot=(0, 0)):
    """Veritabanındaki veriyi uygulamada saklar; özet döner, veri yoksa None.

    ``period`` (yıl, ay) verilirse yalnızca o ayın çizelgesi o ayın tek
    yedeği olarak saklanır; verilmezse tüm veri ``slot`` (yıl, ay) yerine
    saklanır (geri yükleme öncesi kopya, günlük kopya).
    """
    _summary_sn = _save_snapshot(reason, current_owner, period, slot)
    if _summary_sn is None:
        return None
    # Günlük kopya bir tıklamayla aynı çalışmada alınabilir: seçili yedek
    # sıfırlanıp "Bu yedeğe dön" başka bir yedeği yüklemesin.
    _stale = ("backup_snapshots",) if reason == SNAPSHOT_DAILY else (
        "backup_snapshots", "snapshot_select",
    )
    for _key in _stale:
        st.session_state.pop(_key, None)
    return _summary_sn


def take_daily_snapshot(current_owner):
    """Günün ilk açılışında tüm verinin kopyasını arka planda alır; haftanın her
    günü için tek kopya olduğundan son 7 gün saklanır.

    Sayfa kopyayı beklemez; sayfada sonradan hata çıksa da kopya alınır.
    Başlayan iş parçacığını döner (yoksa None); sayfa sonunda
    finish_daily_snapshot'a verilir. Alınamazsa kullanıcıyı rahatsız etmez
    (hata kaydına yazılır), sonraki açılışta yeniden dener. Okunamayan kayıt
    yalnızca ekrandaki ay ve ayarlar için bilinir; başka bir aydaki bozuk alan
    kopyada boş görünür.
    """
    _today = now_tr().date()
    if st.session_state.get("daily_snapshot_checked") == _today:
        return None
    if st.session_state.get("schedule_corrupt") or st.session_state.get("settings_corrupt"):
        # Okunamayan kayıt düzeltilmeden sağlam bir günün kopyasının yerine geçmesin.
        return None
    st.session_state.daily_snapshot_checked = _today
    _snaps = st.session_state.get("backup_snapshots")

    def _work():
        try:
            _list = _snaps if _snaps is not None else list_backup_snapshots(owner=current_owner)
            if daily_snapshot_due(_list, _today):
                _thread.saved = _save_snapshot(SNAPSHOT_DAILY, current_owner, None, (0, _today.isoweekday())) is not None
        except Exception as _error:
            log_unexpected("Günlük yedek", _error)

    _thread = threading.Thread(target=_work, name="gunluk-yedek", daemon=True)
    _thread.saved = False
    _thread.start()
    return _thread


def finish_daily_snapshot(thread):
    """Sayfa sonu: kopya alındıysa yedek listesi sonraki çalışmada yeniden okunur."""
    if thread is None:
        return
    thread.join(timeout=30)
    if thread.saved:
        st.session_state.pop("backup_snapshots", None)


def run_requested_snapshot(current_owner, yil, ay):
    """Yedekle tuşu: otomatik kayıt bittikten sonra çağrılır."""
    if not st.session_state.pop("snapshot_requested", False):
        return
    if st.session_state.get("persistence_error"):
        st.error("❌ Son değişiklik kaydedilemediği için yedek alınmadı. Tekrar deneyin.")
        return
    _period_sn = (yil, ay)
    if (st.session_state.get("schedule_corrupt") or {}).get("period") == _period_sn:
        # Ayın tek yedeği var: bozuk kayıt sağlam yedeğin yerine geçmesin.
        _has_snapshot = any(
            _i.get("reason") == SNAPSHOT_MANUAL and (_i.get("year"), _i.get("month")) == _period_sn
            for _i in (st.session_state.get("backup_snapshots") or [])
        )
        st.error(
            "❌ Bu ayın kaydında okunamayan bir bölüm olduğu için yedek alınmadı"
            + ("; bu ayın önceki yedeği geri yükleme için saklı kalır." if _has_snapshot else ".")
        )
        return
    try:
        _summary_sn = take_snapshot(SNAPSHOT_MANUAL, current_owner, _period_sn)
    except Exception as _error:
        log_unexpected("Elle yedek", _error)
        st.error("❌ Yedek alınamadı (veritabanına ulaşılamadı). Tekrar deneyin.")
        return
    _month_text = f"{TR_AY_ADLARI[ay]} {yil}"
    st.session_state.snapshot_notice = (
        f"{_month_text} yedeklendi; bu ayın önceki yedeğinin yerine geçti."
        if _summary_sn else f"{_month_text} için henüz kaydedilmiş çizelge yok."
    )
    st.rerun()


def restore_backup(parsed, summary, current_owner, include_locked=False, include_publication=False):
    """Geri yüklemeden önce mevcut hâlin kopyasını alır, sonra yedeği yükler.

    ``include_locked``: kilitli geçmiş aylar da yazılır (kilitleri açılmaz).
    ``include_publication``: şu an yayında olan ayların yayını da yedekteki hâline döner."""
    try:
        take_snapshot(SNAPSHOT_BEFORE_RESTORE, current_owner)
    except Exception as _error:
        log_unexpected("Geri yükleme öncesi kopya", _error)
        st.error("❌ Mevcut hâlin kopyası alınamadığı için geri yükleme yapılmadı. Tekrar deneyin.")
        return
    _skipped = []
    _kept = []
    try:
        restore_owner_data(parsed, owner=current_owner, skipped_out=_skipped, include_locked=include_locked,
                           include_publication=include_publication, published_kept_out=_kept)
    except Exception as _error:
        log_unexpected("Geri yükleme", _error)
        st.error("❌ Geri yükleme başarısız oldu; hiçbir kayıt değişmedi. Tekrar deneyin.")
        return
    # Ekrandaki eski durum yedeğin üzerine otomatik kaydedilmesin:
    # her şeyi veritabanından baştan yükle.
    _kept_backup_at = st.session_state.get("last_backup_at")
    st.session_state.clear()
    st.session_state.backup_restored_notice = summary
    st.session_state.backup_restored_skipped = sorted(set(_skipped))
    st.session_state.backup_restored_kept = sorted(set(_kept))
    st.session_state.backup_restored_last_at = _kept_backup_at
    st.rerun()


def _history_label(revision, when, actor):
    """Seçim kutusu metni: önce işlem adı (biliniyorsa), sonra cihaz."""
    device, _, action = str(actor).partition(" · işlem: ")
    return " · ".join(part for part in (f"#{revision}", f"{when:%d.%m.%Y %H:%M:%S}", action, device) if part)


def _drive_panel(owner):
    if not st.toggle("☁️ Drive yedeği durumu", key="drive_status_open"):
        return
    try:
        health = db.drive_health(owner)
        st.caption("Drive zamanlaması varsayılan olarak kapalıdır. Son başarılı aktarım aşağıda gösterilir.")
        if health:
            sent, source = health[0]
            st.caption(f"Son başarılı Drive aktarımı {sent:%d.%m.%Y %H:%M} · Kopya {source} (TSİ)")
            if now_tr().replace(tzinfo=None) - datetime.strptime(source, "%Y-%m-%d %H:%M") > timedelta(hours=48):
                st.warning("Drive’daki kopya 48 saatten eski. Yeni bir yedek alın.")
        else:
            st.info("Doğrulanmış Drive aktarımı yok. Uygulama içindeki yedekler ayrı tutulur.")
    except Exception as exc:
        log_unexpected("Drive durumu", exc)
        st.warning("Drive durumu okunamadı.")


def _version_panel(owner, year, month):
    _restored = st.session_state.pop("revision_restored_notice", None)
    if _restored:
        st.toast(f"#{_restored} sürümü taslağa geri alındı.", icon="↩️")
    if not st.toggle("🕓 Çizelge sürüm geçmişi (taslağı eski hâline al)", key=f"history_{year}_{month}"):
        return
    try:
        versions = db.month_history(owner, year, month)
        if not versions:
            st.caption("Henüz kayıtlı sürüm yok.")
            return
        labels = {i: _history_label(i, when, actor) for i, when, actor in versions}
        v = st.selectbox("Kayıtlı çizelge sürümü", list(labels), format_func=labels.get)
        data = db.month_history(owner, year, month, v)[0][0]
        rows = json.loads(data.get("rows_liste_json") or "[]")
        if rows:
            st.dataframe(rows, hide_index=True)
        current_cells = st.session_state.schedule_bool
        current_set = {(p, c) for p in current_cells.index for c in current_cells.columns if current_cells.at[p, c]}
        previous_set = {(p, c) for p, c, assigned in data.get("data_rows") or [] if assigned}
        st.caption(f"Geri alındığında {len(previous_set-current_set)} nöbet eklenir, "
                   f"{len(current_set-previous_set)} nöbet kaldırılır.")
        st.caption("Çizelge, tercihler, görevler, kilitler ve bu ayın ekibi o sürümdeki hâline döner. "
                   "Yayın, sınırlar ve diğer ayarlar değişmez.")
        current = st.session_state.get("schedule_version", {}).get("version")
        disabled = bool(not current or st.session_state.get("ay_kilitli") or st.session_state.get("persistence_error")
                        or st.session_state.get("autosave_blocked_period") == (year, month)
                        or st.session_state.get("history_dirty"))
        if disabled:
            st.caption("Önce değişiklikleri kaydedin veya ayın kilidini kontrol edin.")
        confirm = st.checkbox("Bu sürümü taslağa geri al", key=f"rev_confirm_{v}_{current}")
        if st.button("Sürümü geri yükle", disabled=disabled or not confirm):
            if db.restore_revision(owner, year, month, v, current, "Sürüm geçmişi"):
                st.session_state.clear()
                st.session_state.revision_restored_notice = v
                st.rerun()
            st.error("Sürüm geri yüklenemedi.")
    except Exception as exc:
        log_unexpected("Sürüm geçmişi", exc)
        st.warning("Sürüm okunamadı veya kayıt değişti. Sayfayı yenileyin.")


def render_excel_section(excel_import):
    """Excel aktarımı: listenin altındaki düğme satırının hemen altında, yedeklerden bağımsız."""
    with st.expander("📥 Excel’den yükle"):
        st.caption("Seçili ayın taslağına nöbet listesi aktarın. Uygulamadan önce değişiklikleri inceleyebilirsiniz.")
        excel_import()


def render_backup_section(current_owner, yil, ay, isimler, db_ready=True):
    """Sürüm geçmişi, Drive durumu ve veritabanı yedekleri."""
    if db_ready:
        _version_panel(current_owner, yil, ay)
        _drive_panel(current_owner)
        _render_backups(current_owner, yil, ay, isimler)


def _render_backups(current_owner, yil, ay, isimler):
    _restored_notice = st.session_state.pop("backup_restored_notice", None)
    _restored_skipped = st.session_state.pop("backup_restored_skipped", None)
    _restored_kept = st.session_state.pop("backup_restored_kept", None)
    # Yedekteki "son indirme" tarihi, bu yedeği indirmeden önceki tarihtir.
    _kept_backup_at = st.session_state.pop("backup_restored_last_at", None)
    if _kept_backup_at and _kept_backup_at > str(st.session_state.get("last_backup_at") or ""):
        st.session_state.last_backup_at = _kept_backup_at
    # Bildirimler her zaman var olan bir kabın içinde: bildirim bir sonraki
    # tıklamada kaybolunca Yedek bölümü yer değiştirip kapanmasın.
    with st.container():
        if _restored_notice:
            # Onay kutuları işaretli kalmasın; ikinci bir geri yükleme kazara yapılmasın.
            st.session_state.snapshot_restore_confirm = False
            st.session_state.backup_restore_confirm = False
            st.session_state.snapshot_restore_locked = False
            st.session_state.backup_restore_locked = False
            st.session_state.snapshot_restore_publication = False
            st.session_state.backup_restore_publication = False
            st.success(
                f"✅ Yedek geri yüklendi: {_restored_notice}. "
                "Önceki hâl Yedek bölümünde \"Son geri yüklemeden önceki hâl\" olarak saklandı."
            )
            if _restored_skipped:
                st.warning(
                    "🔒 Kilitli olduğu için geri yüklenmeyen aylar: "
                    + ", ".join(f"{TR_AY_ADLARI[_m]} {_y}" for _y, _m in _restored_skipped)
                    + ". Bunları da yüklemek için yedeği «🔓 Kilitli geçmiş ayları da geri yükle» kutusu işaretliyken yeniden yükleyin."
                )
            if _restored_kept:
                st.warning(
                    "📣 Ekip bu aylarda hâlâ yayındaki listeyi görüyor (yayın yedekteki hâline dönmedi): "
                    + ", ".join(f"{TR_AY_ADLARI[_m]} {_y}" for _y, _m in _restored_kept)
                    + ". Geri yüklenen listeyi ekibe göstermek için o ayı yeniden yayınlayın."
                )
        _snapshot_notice = st.session_state.pop("snapshot_notice", None)
        if _snapshot_notice:
            # Bölüm Yedekle tuşunun hemen altında; ayrıca bildirim gerekmez.
            st.success(f"✅ {_snapshot_notice}")
    _backup_hint = backup_reminder(st.session_state.get("last_backup_at"))
    _backup_label = "💾 Yedekler: indir ve geri yükle" + (
        f" — {_backup_hint} Bilgisayara indirmeniz önerilir." if _backup_hint else ""
    )
    with st.expander(_backup_label, expanded=False):
        st.markdown("**Uygulamadaki yedekler**")
        st.caption(
            "Çizelge her değişiklikte zaten kaydediliyor. Ayı bitirince listenin üstündeki "
            "💾 Ayı yedekle düğmesine basın: o ayın hâli saklanır. Her ayın tek yedeği olur; tekrar basarsanız eskisinin yerine geçer. "
            "Ayrıca uygulama her gün ilk açılışta tüm verinin kopyasını kendisi alır; son 7 günün kopyası saklanır."
        )
        if "backup_snapshots" not in st.session_state:
            try:
                st.session_state.backup_snapshots = list_backup_snapshots(owner=current_owner)
            except Exception:
                st.session_state.backup_snapshots = None
        _snaps = st.session_state.backup_snapshots
        _month_snaps = [_i for _i in (_snaps or []) if _i.get("reason") == SNAPSHOT_MANUAL]
        _daily_snaps = sorted(
            (_i for _i in (_snaps or []) if _i.get("reason") == SNAPSHOT_DAILY),
            key=lambda _i: str(_i.get("created_tr", "")), reverse=True,
        )
        _undo_snap = next((_i for _i in (_snaps or []) if _i.get("reason") == SNAPSHOT_BEFORE_RESTORE), None)
        _this_month_snap = next(
            (_i for _i in _month_snaps if (_i.get("year"), _i.get("month")) == (yil, ay)), None,
        )
        if not isimler:
            # Ekip boşsa sayfa aşağıda duruyor ve listenin üstündeki tuş
            # görünmüyor; yedek tuşu burada kalır ve yedeği hemen alır.
            if st.button(f"💾 {TR_AY_ADLARI[ay]} {yil} ayını yedekle", type="primary", key="snapshot_take_btn"):
                st.session_state.snapshot_requested = True
                run_requested_snapshot(current_owner, yil, ay)
        if _this_month_snap:
            st.caption(f"Bu ayın son yedeği: {snapshot_time_text(_this_month_snap)}")
        if _snaps is None:
            st.warning("Uygulamadaki yedekler okunamadı (veritabanına ulaşılamadı).")
            if st.button("Tekrar dene", key="snapshot_list_retry"):
                st.session_state.pop("backup_snapshots", None)
                st.rerun()
        elif _month_snaps or _daily_snaps or _undo_snap:
            _snap_by_id = {_item["id"]: _item for _item in _month_snaps + _daily_snaps}
            if _undo_snap:
                _snap_by_id[_undo_snap["id"]] = _undo_snap
            _snap_id = st.selectbox(
                "Yedek seçin", list(_snap_by_id), key="snapshot_select",
                format_func=lambda _i: (
                    f"Son geri yüklemeden önceki hâl · {snapshot_time_text(_snap_by_id[_i])}"
                    if _snap_by_id[_i].get("reason") == SNAPSHOT_BEFORE_RESTORE
                    else f"Günlük otomatik kopya (tüm aylar) · {snapshot_time_text(_snap_by_id[_i])}"
                    if _snap_by_id[_i].get("reason") == SNAPSHOT_DAILY
                    else snapshot_label(_snap_by_id[_i])
                ),
            )
            # Yedeğin kendisi (tüm veri) açılışta değil, indir/geri dön tuşuna basınca okunur.
            _snap_item = _snap_by_id[_snap_id]
            if _snap_item.get("reason") == SNAPSHOT_MANUAL:
                _snap_file = f"nobet_yedek_{int(_snap_item['year'])}_{int(_snap_item['month']):02d}.json"
            elif _snap_item.get("reason") == SNAPSHOT_DAILY:
                _snap_file = f"nobet_yedek_gunluk_{str(_snap_item.get('created_tr', ''))[:10]}.json"
            else:
                _snap_file = f"nobet_yedek_geri_yukleme_oncesi_{now_tr():%Y-%m-%d}.json"
            st.download_button(
                "⬇️ Bu yedeği indir (.json)", partial(_snapshot_bytes, _snap_id, current_owner),
                _snap_file, "application/json",
                key="snapshot_download_btn", width="stretch",
            )
            with st.container(border=True, key="snapshot-restore-box"):
                st.markdown(":red[**⚠️ Eski yedeğe dön**] · mevcut kayıtların üzerine yazar")
                _snap_confirm = st.checkbox(
                    "Mevcut kayıtların üzerine yazılsın", key="snapshot_restore_confirm",
                )
                _snap_locked = st.checkbox(
                    "🔓 Kilitli geçmiş ayları da geri yükle", key="snapshot_restore_locked",
                    help=_LOCKED_HELP,
                )
                _snap_publication = st.checkbox(
                    "📣 Yayındaki ayların yayınını da geri döndür", key="snapshot_restore_publication",
                    help=_PUBLICATION_HELP,
                )
                if st.button(
                    "♻️ Bu yedeğe dön", disabled=not _snap_confirm,
                    key="snapshot_restore_btn", width="stretch",
                ):
                    try:
                        _snap_bytes = _snapshot_bytes(_snap_id, current_owner)
                    except Exception:
                        _snap_bytes = None
                    if _snap_bytes is None:
                        st.warning("Bu yedek okunamadı. Sayfayı yenileyip tekrar deneyin.")
                    else:
                        _parsed_snap, _snap_errors = parse_backup(_snap_bytes)
                        if _snap_errors:
                            st.error("❌ Bu yedek geri yüklenemedi:\n" + "\n".join(f"- {_e}" for _e in _snap_errors))
                        else:
                            restore_backup(_parsed_snap, backup_summary(_parsed_snap), current_owner, _snap_locked,
                                           _snap_publication)
            if _undo_snap:
                st.caption(
                    "Geri yüklemeden önce mevcut hâlin kopyası otomatik alınır "
                    "(\"Son geri yüklemeden önceki hâl\"); yanlışlıkla geri yüklerseniz ona dönebilirsiniz."
                )
        else:
            st.caption("Henüz uygulamada yedek yok.")

        st.divider()
        with st.container():
            st.markdown("**Bilgisayara indir (tüm veri)**")
            st.caption(
                "Bütün aylar (nöbetler, tercihler, görev yerleri) ve ekip/ayarlar tek dosyada. "
                "Ayda bir indirip bilgisayarınızda ya da Drive'da saklayın."
            )
            if st.session_state.get("last_backup_at"):
                st.caption(f"Son indirme: {st.session_state.last_backup_at}")
            if st.session_state.get("backup_bytes") is None:
                if st.button("📦 Yedeği hazırla", width="stretch"):
                    try:
                        _settings_bk, _schedules_bk = export_owner_data(owner=current_owner)
                    except Exception as _error:
                        log_unexpected("Yedeği hazırla", _error)
                        st.error("❌ Yedek hazırlanamadı (veritabanına ulaşılamadı). Tekrar deneyin.")
                    else:
                        st.session_state.backup_bytes = backup_to_bytes(build_backup(_settings_bk, _schedules_bk))
                        st.session_state.backup_prepared_at = now_tr().strftime("%H:%M")
                        st.rerun()
            else:
                st.caption(
                    f"Hazırlandı: {st.session_state.get('backup_prepared_at', '')}. "
                    "Sonra bir değişiklik yaparsanız yedek yeniden hazırlanır."
                )
                st.download_button(
                    "⬇️ Yedeği indir (.json)", st.session_state.backup_bytes,
                    f"nobet_yedek_{now_tr():%Y-%m-%d}.json", "application/json",
                    on_click=mark_backup_downloaded, width="stretch",
                )
        with st.container(border=True, key="file-restore-box"):
            st.markdown(":red[**⚠️ Dosyadan geri yükle**]")
            st.caption("Yedekteki aylar mevcut kayıtların yerine geçer; yedekte olmayan aylara dokunulmaz.")
            _backup_file = st.file_uploader(
                "Yedek dosyası (.json)", type=["json"], key="backup_uploader", label_visibility="collapsed",
            )
            if _backup_file is not None:
                if _backup_file.size > BACKUP_MAX_BYTES:
                    _parsed_backup, _backup_errors = None, ["Dosya çok büyük (en fazla 20 MB)."]
                else:
                    _parsed_backup, _backup_errors = parse_backup(_backup_file.getvalue())
                if _backup_errors:
                    st.error("❌ Yedek yüklenemedi:\n" + "\n".join(f"- {_e}" for _e in _backup_errors))
                else:
                    _summary = backup_summary(_parsed_backup)
                    _created = _parsed_backup.get("created_at")
                    st.info(f"Yedek: {_summary}" + (f" · oluşturulma {_created}" if _created else ""))
                    if _parsed_backup.get("skipped"):
                        st.caption(
                            f"Uygulamanın kullanmadığı {_parsed_backup['skipped']} eski kayıt "
                            "geri yüklenmeyecek."
                        )
                    _confirm = st.checkbox("Mevcut kayıtların üzerine yazılsın", key="backup_restore_confirm")
                    _restore_locked = st.checkbox(
                        "🔓 Kilitli geçmiş ayları da geri yükle", key="backup_restore_locked", help=_LOCKED_HELP,
                    )
                    _restore_publication = st.checkbox(
                        "📣 Yayındaki ayların yayınını da geri döndür", key="backup_restore_publication",
                        help=_PUBLICATION_HELP,
                    )
                    if st.button("♻️ Geri yükle", type="primary", disabled=not _confirm, width="stretch"):
                        restore_backup(_parsed_backup, _summary, current_owner, _restore_locked, _restore_publication)
