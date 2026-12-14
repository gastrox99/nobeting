# -*- coding: utf-8 -*-
"""Simülasyondan önce: girilen izin ve limitlerle liste çıkabilir mi? (yalnız sayar, hiçbir şeyi değiştirmez)"""
import streamlit as st

from nobet_algoritma import _is_special_day, is_friday_column, full_weekends
from nobet_core import MISSING_DAY_FREE_LABEL, TR_AY_ADLARI, explain_missing_day, flexible_notes, md_kacis
from nobet_gunler import _column_day

_EN_FAZLA_GUN = 8


def onkontrol_uyarilari(df_unwanted, columns, kisi_sayisi, min_bosluk, person_limits=None, gun_detaylari=None):
    """Olası sorunların metin listesi; sorun yoksa boş.

    Dolaylı engeller (dinlenme zinciri, yasak çift) yakalanmaz; bu yüzden "olası" denir."""
    limits = person_limits or {}
    warnings = []
    short = []
    for column in columns:
        free = sum(1 for p in df_unwanted.index if not bool(df_unwanted.at[p, column]))
        if free < kisi_sayisi:
            short.append(f"{_column_day(column)}. gün ({free} müsait)")
    if short:
        shown = ", ".join(short[:_EN_FAZLA_GUN]) + (f" ve {len(short) - _EN_FAZLA_GUN} gün daha" if len(short) > _EN_FAZLA_GUN else "")
        warnings.append(f"Her güne {kisi_sayisi} kişi gerekiyor ama müsait kişi yetmiyor: {shown}.")
    # Bir kişi en fazla: limiti, müsait günü ve dinlenme aralığının izin verdiği kadar nöbet tutabilir.
    rest_cap = -(-len(columns) // (min_bosluk + 1))
    capacity = 0
    for person in df_unwanted.index:
        free_days = sum(1 for c in columns if not bool(df_unwanted.at[person, c]))
        capacity += min(limits.get(person, {}).get("max", 999), free_days, rest_cap)
    needed = kisi_sayisi * len(columns)
    if capacity < needed:
        warnings.append(
            f"Ekibin bu ayki toplam kapasitesi {capacity} nöbet, gereken {needed}; "
            f"en az {needed - capacity} nöbet açıkta kalır."
        )
    # Aynı hesap hafta sonu/tatil günleri için: kişi en fazla hafta sonu sınırı kadar tutabilir.
    special = [c for c in columns if gun_detaylari and c in gun_detaylari and _is_special_day(gun_detaylari[c])]
    if special:
        special_capacity = 0
        for person in df_unwanted.index:
            free_special = sum(1 for c in special if not bool(df_unwanted.at[person, c]))
            person_limit = limits.get(person, {})
            special_capacity += min(person_limit.get("max_special", 999), person_limit.get("max", 999), free_special)
        special_needed = kisi_sayisi * len(special)
        if special_capacity < special_needed:
            warnings.append(
                f"Hafta sonu/tatil günlerine {special_needed} nöbet gerekiyor; hafta sonu sınırlarıyla en fazla "
                f"{special_capacity} tutulabilir, en az {special_needed - special_capacity} nöbet açıkta kalır."
            )
    return warnings


def precheck_messages(df_unwanted, columns, kisi_sayisi, min_bosluk, person_limits, gun_detaylari=None, pairs=(), previous=None):
    """Ön kontrol sonuçlarını yayın engellerinden ayrı hesapla."""
    warnings = onkontrol_uyarilari(df_unwanted, columns, kisi_sayisi, min_bosluk, person_limits, gun_detaylari)
    warnings.extend(rule_conflicts(df_unwanted, columns, kisi_sayisi, min_bosluk, person_limits or {},
                                   gun_detaylari, pairs, previous or {}))
    return list(dict.fromkeys(warnings))


def render_checks(errors, warnings, notes, reasons, flexible, empty):
    """Show publication blockers first. Suggestions never affect publication."""
    st.markdown('<div id="liste-kontrol"></div>', unsafe_allow_html=True)
    if empty:
        st.info("Liste boş. İzin ve tercihleri işaretleyin, sonra “Liste oluştur” düğmesine basın.")
    if errors or warnings:
        with st.expander("Yayın engelleri", expanded=True):
            for msg in errors:
                st.error(msg)
            for msg in warnings:
                st.warning(msg)
            if reasons:
                with st.expander(f"Eksik günlerin nedenleri ({len(reasons)})"):
                    for msg in reasons:
                        st.caption(msg)
    if notes:
        st.warning("Ön kontrol\n\n" + "\n\n".join(f"- {md_kacis(m)}" for m in notes[:8]))
        if len(notes) > 8:
            with st.expander(f"Diğer {len(notes) - 8} ön kontrol uyarısı"):
                st.text("\n".join(notes[8:]))
    if flexible:
        with st.expander(f"Esnek hedeflerden {len(flexible)} sapma · yayını engellemez"):
            st.text("\n".join(flexible))


def paylasim_kontrolleri(bekleyen, eksik_gunler, katsayi_metni):
    """Paylaşmadan önce gösterilecek kısa uyarılar; hepsi yeşilse boş liste."""
    items = []
    if bekleyen:
        items.append(f"{bekleyen} ekip talebi onay bekliyor.")
    if eksik_gunler:
        items.append(f"{len(eksik_gunler)} günün nöbetçisi eksik: {', '.join(str(d) for d in eksik_gunler[:_EN_FAZLA_GUN])}"
                     + (" …" if len(eksik_gunler) > _EN_FAZLA_GUN else "."))
    if katsayi_metni:
        items.append(katsayi_metni)
    return items


def render_share_check(items):
    """Paylaş / WhatsApp açılırken; sorun yoksa hiçbir şey göstermez."""
    if items:
        st.warning("🔎 Göndermeden önce:\n\n" + "\n\n".join(f"- {i}" for i in items))


def _uygunluk_sirasi(schedule, col, gun_detaylari, kisiler):
    """Kişileri o gün için en uygundan başlayarak sıralar (hafta sonu/Cuma nöbeti az olan, sonra toplamı az olan)."""
    info = gun_detaylari[col]
    ayni_tur = _is_special_day if _is_special_day(info) else (is_friday_column if is_friday_column(info) else None)

    def yuk(person):
        n = 0 if ayni_tur is None else sum(
            1 for c in schedule.columns if c in gun_detaylari and ayni_tur(gun_detaylari[c]) and bool(schedule.at[person, c]))
        return (n, int(schedule.loc[person].sum()), list(schedule.index).index(person))

    return sorted(kisiler, key=yuk)


def gun_uygunlari(schedule, col, gun_detaylari, df_unwanted, min_bosluk,
                  person_limits=None, forbidden_pairs=None, initial_last_shift=None, day_places=None, place_groups=(),
                  preferences=None, following=None):
    """Takvimde bir güne basınca: o günün nöbetçileri, o güne yazılabilecek kişiler (en uygundan başlayarak)
    ve diğerlerinin neden uygun olmadığı. Çizelgeyi değiştirmez."""
    nobetciler = [p for p in schedule.index if bool(schedule.at[p, col])]
    nedenler = explain_missing_day(schedule, col, gun_detaylari, df_unwanted, min_bosluk,
                                   person_limits, forbidden_pairs, initial_last_shift, day_places, place_groups,
                                   preferences, following)
    uygun = next((names for label, names in nedenler if label == MISSING_DAY_FREE_LABEL), [])
    return (nobetciler, _uygunluk_sirasi(schedule, col, gun_detaylari, uygun),
            [(label, names) for label, names in nedenler if label != MISSING_DAY_FREE_LABEL])


def render_day_availability(gun, sutun, gun_adi, schedule, gun_detaylari, df_unwanted, min_bosluk,
                            person_limits, forbidden_pairs, initial_last_shift, day_places=None, place_groups=(),
                            preferences=None, following=None):
    """Takvimde güne basılınca açılan pencere: o gün kim uygun, kim neden değil (yalnız gösterir)."""
    @st.dialog(f"{gun}. gün {gun_adi}: kim uygun?")
    def _pencere():
        nobetciler, uygun, nedenler = gun_uygunlari(schedule, sutun, gun_detaylari, df_unwanted, min_bosluk,
                                                    person_limits, forbidden_pairs, initial_last_shift, day_places, place_groups,
                                                    preferences, following)
        st.markdown("**Nöbetçi:** " + (", ".join(nobetciler) if nobetciler else "yok"))
        if uygun:
            st.markdown("**Yazılabilir (en uygundan başlayarak):** " + ", ".join(uygun))
        else:
            st.markdown("**Yazılabilir:** kimse yok")
        notes = flexible_notes(schedule, sutun, gun_detaylari, uygun, person_limits, initial_last_shift)
        if notes:
            st.caption("Atamaya engel olmayan ek esnek hedef sapmaları")
            st.text("\n".join(notes))
        for label, names in nedenler:
            st.markdown(f"- {label}: {', '.join(md_kacis(_n) for _n in names)}")
        st.caption("Şu anki listeye ve ayarlara göre; yalnız gösterir, hiçbir şeyi değiştirmez. "
                   "Birini yazmak için tabloyu kullanın.")
    _pencere()


def ilk_nobet_gunleri(frame):
    """Kaydedilmiş ayın kişi başına ilk nöbet günü (nöbeti olmayan yer almaz)."""
    first = {}
    for person in frame.index:
        days = [_column_day(c) for c in frame.columns if bool(frame.at[person, c]) and _column_day(c) is not None]
        if days:
            first[person] = min(days)
    return first


def ay_sonu_cakismalari(last_days, next_first, days_in_month, min_bosluk):
    """Bu ayın son nöbeti ile sonraki ayın ilk nöbeti arası dinlenme kuralına uymayanlar için uyarı metinleri."""
    messages = []
    for person, last in last_days.items():
        first = next_first.get(person)
        if last > 0 and first is not None and (days_in_month - last) + first <= min_bosluk:
            messages.append(f"⚠️ **{person}**: {last}. gün nöbeti ile sonraki ayın {first}. günü dinlenme kuralına uymuyor.")
    return messages


def dinlenme_uyarilari(ihlaller):
    """{kişi: [gün, ...]} için kişi başına tek uyarı satırı (16 benzer kutu yerine)."""
    return [
        f"⚠️ **{person}**: {', '.join(str(d) for d in days)}. "
        f"{'günler' if len(days) > 1 else 'gün'} dinlenme kuralına uymuyor."
        for person, days in ihlaller.items()
    ]


def rule_conflicts(blocked, columns, count, gap, limits, details, pairs, previous):
    """Only report necessary conditions that fail. Never relax a rule."""
    available = []
    warnings = []
    if details:
        weekends = full_weekends(details)
        for p in blocked.index:
            required = limits.get(p, {}).get("free_weekends", 0)
            if required > len(weekends):
                warnings.append(f"{p} için {required} boş hafta sonu isteniyor ama ayda yalnız "
                                f"{len(weekends)} tam hafta sonu var. Kişisel nöbet sınırlarını kontrol edin.")
        fridays = [c for c in columns if details[c].get("weekday") == 4]
        if any("max_fridays" in v for v in limits.values()):
            capacity = sum(min(limits.get(p, {}).get("max_fridays", 5),
                               sum(not blocked.at[p, c] for c in fridays)) for p in blocked.index)
            if capacity < count * len(fridays):
                warnings.append(f"Cuma günleri için {count * len(fridays)} nöbet gerekiyor. Uygun günler "
                                f"ve cuma sınırlarıyla en fazla {capacity} nöbet karşılanabilir.")
    for col in columns:
        day = _column_day(col)
        special = details and col in details and _is_special_day(details[col])
        free = set()
        for p in blocked.index:
            cap = limits.get(p, {})
            if (blocked.at[p, col] or cap.get("max", 999) == 0
                    or (special and cap.get("max_special", 999) == 0)
                    or (details and details[col].get("weekday") == 4 and cap.get("max_fridays") == 0)
                    or (previous.get(p) is not None and day - previous[p] <= max(gap, cap.get("rest_days", 0)))):
                continue
            free.add(p)
        available.append(free)
        if len(free) < count and (~blocked[col]).sum() >= count:
            warnings.append(f"{day}. gün için ay geçişi dinlenmesi ve üst sınırlar sonrası "
                            f"{len(free)}/{count} kişi uygun. Önceki ayı ve kişi limitlerini kontrol edin.")
        if len(free) == count:
            for a, b in sorted(pairs):
                if a in free and b in free:
                    warnings.append(f"{day}. gün yalnız {count} kişi uygun ama {a} ile {b} yasak ikili. "
                                    "O gün için başka bir uygun kişi gerekiyor.")
                    break
    size = min(gap + 1, len(columns))
    if size > 1:
        for i in range(len(columns) - size + 1):
            window = available[i:i + size]
            pool = set.union(*window)
            if min(map(len, window)) >= count and len(pool) < size * count:
                warnings.append(f"{_column_day(columns[i])}–{_column_day(columns[i+size-1])}. günlerde "
                                f"{gap} tam gün dinlenme için {size * count} farklı kişi gerekli, "
                                f"{len(pool)} kişi uygun. Bu aralık için ek personel planlayın.")
                break
    for p in blocked.index:
        minimum = limits.get(p, {}).get("min", 0)
        if minimum:
            personal_gap = max(gap, limits[p].get("rest_days", 0))
            last = -personal_gap
            total = 0
            for col, free in zip(columns, available):
                day = _column_day(col)
                if p in free and day - last > personal_gap:
                    total += 1
                    last = day
            total = min(total, limits[p].get("max", 999))
            if total < minimum:
                warnings.append(f"{p} için alt sınır {minimum}, uygun günler ve dinlenmeyle en fazla "
                                f"{total} nöbet mümkün. Kişi limitlerini ve izinleri kontrol edin.")
    return warnings


def monthly_guide(year, month, pending, warnings, assigned, required, errors, published, online):
    steps = ["1 · Talepler", "2 · Kurallar", "3 · Çizelge", "4 · Yayın"]
    next_step = 0 if pending else 1 if warnings else 2 if assigned != required or errors else 3
    # Yayında ve bekleyen iş yoksa "tamam" der; eskiden her ay "yeniden yayınlayın" diyordu.
    status = "✓ Yayında" if published and next_step == 3 else f"Sıradaki: {steps[next_step].split(' · ')[1]}"
    with st.expander(f"Hazırlık · {TR_AY_ADLARI[month]} {year} · {status}"):
        choice = st.radio("Hazırlık adımı", steps, horizontal=True, index=next_step,
                          key=f"guide_{year}_{month}_{next_step}", label_visibility="collapsed")
        if choice == steps[0]:
            st.write(f"Bu ay {pending} bekleyen talep var." if online else "Talepler çevrimdışı kontrol edilemiyor.")
            st.caption("Ekip listesini kontrol edin. Talepleri sayfanın üstündeki 📥 Ekip talepleri bölümünden "
                       "onaylayın ya da reddedin.")
        elif choice == steps[1]:
            if warnings:
                st.caption(f"{len(warnings)} olası engel var. Ön kontroldeki günleri ve kişi limitlerini inceleyin.")
            else:
                st.caption("Ön kontrolde belirgin çakışma yok. Liste oluşturup tüm kuralları birlikte kontrol edin.")
        elif choice == steps[2]:
            st.write(f"{assigned}/{required} atama")
            st.caption("Tablo sekmesinde “Liste oluştur” düğmesine basın." if not assigned else
                       "Tablo ve görev yerlerini kontrol edin. Eksikler için aşağıdan En az değişiklikle onar aracını seçin.")
        elif not online:
            st.warning("Yayın için veritabanı bağlantısı gerekli.")
        elif errors:
            st.warning(f"{len(errors)} yayın engeli var. Ayrıntılar için Paylaş bölümünü açın.")
        else:
            st.caption("Liste yayında. Yayından sonra taslağı değiştirdiyseniz Paylaş bölümünde yayındaki listeyle "
                       "karşılaştırıp yeniden yayınlayın." if published else "Analiz sekmesinde dağılımı inceleyin. Ardından Paylaş bölümünden listeyi yayınlayın.")
