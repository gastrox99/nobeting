# -*- coding: utf-8 -*-
"""Analiz sekmesi: nöbet yükü, kişisel detay, ücret özeti, eşleşme ve tercih özeti."""
import pandas as pd
import streamlit as st

from nobet_core import (
    ELLE_UNVAN, MISSING_DAY_FREE_LABEL, TR_AY_ADLARI, active_fixed_roles, build_person_ics, distribute_roles, escape_html,
    katsayi_uyarisi, most_paired, place_of_role, preference_summary, tr_sayi,
)
from nobet_algoritma import soft_issues, work_rule_issues
from nobet_durum import save_undo_state
from nobet_gunler import ARIFE_MESAI_SAATI


# Açık ve koyu temada okunur yarı saydam zeminler.
_EN_COK_ZEMIN = "background-color: rgba(245,158,11,0.28)"
_EN_AZ_ZEMIN = "background-color: rgba(59,130,246,0.22)"


def _highlight_extremes(column):
    """Sütunun en çoğunu ve en azını boyar; fark 2'den azsa (dengeli) boyamaz."""
    _high, _low = column.max(), column.min()
    if _high - _low < 2:
        return [""] * len(column)
    return [
        _EN_COK_ZEMIN if _v == _high else _EN_AZ_ZEMIN if _v == _low else ""
        for _v in column
    ]


def explain_load(schedule, person, limits, locked, preferences, history, reasons, details=None, previous=None):
    """Son çizelgede sınanabilir, tek nöbetlik değişiklikleri sayar."""
    totals = schedule.sum(axis=1)
    base, extra = divmod(int(totals.sum()), len(totals))
    count = int(totals[person])
    lower = {p for p in totals.index if totals[p] < count}
    minimum = limits.get(person, {}).get("min", 0)
    fixed = requested = 0
    options = []
    barriers = {}
    for col in schedule.columns:
        if not schedule.at[person, col]:
            continue
        requested += int(preferences.at[person, col] == 1)
        if (person, col) in locked:
            fixed += 1
            continue
        if count <= minimum or not lower:
            continue
        trial = schedule.copy()
        trial.at[person, col] = False
        for label, names in reasons(trial, col):
            if label != MISSING_DAY_FREE_LABEL:
                blocked = sum(any(n == p or n.startswith(p + " (") for p in lower) for n in names)
                if blocked:
                    barriers[label] = barriers.get(label, 0) + blocked
                continue
            candidates = [p for p in names if p in lower]
            if candidates:
                options.append(f"{col} → {', '.join(candidates)}")
    lines = [f"{person} için {count} nöbet. {int(totals.sum())} görev {len(totals)} kişiye eşit bölünürse "
             f"kişi başına {base} nöbet düşer, {extra} görev artar.",
             f"{fixed} kilitli nöbet · {requested} tercih edilen gün · kişisel alt sınır {minimum}."]
    rule = limits.get(person, {})
    if details and rule:
        assigned = {c for c in schedule if schedule.at[person, c]}
        prev = (previous or {}).get(person)
        violations = work_rule_issues(assigned, details, rule, prev, rule.get("next_first"))
        violations.extend(f"{c} izin çevresinde." for c in rule.get("leave_blocked", ()) if c in assigned)
        misses = soft_issues(assigned, details, rule, prev)
        if violations:
            lines.append("Zorunlu kişisel kural ihlalleri · " + " ".join(violations))
        if misses:
            lines.append(f"Esnek hedeflerden {len(misses)} sapma · " + " ".join(misses))
        if any(k in rule for k in ("half", "leave_blocked", "max_fridays", "rest_days", "free_weekends")):
            blocked = 0
            for c in schedule:
                if c in assigned:
                    continue
                trial = work_rule_issues(assigned | {c}, details, rule, prev, rule.get("next_first"))
                blocked += int(c in rule.get("leave_blocked", ()) or any(m not in violations for m in trial))
            lines.append(f"Boş günlerin {blocked} tanesine nöbet eklemek zorunlu kişisel sınırla çakışır. "
                         "Aynı günlerde başka engeller de olabilir.")
    if person in history:
        lines.append(f"Geçmiş yükün beklenen paydan farkı {history[person]:+.2f}. Negatif değer ek nöbet önceliğini artırır.")
    if lower:
        if barriers:
            lines.append("Daha az nöbetli kişilerde devir engelleri (kişi × gün) · " +
                         " / ".join(f"{label} {n}" for label, n in barriers.items()))
        if count <= minimum:
            lines.append("Bir nöbet azaltmak kişisel alt sınırı ihlal eder.")
        elif options:
            lines.append("Daha az nöbetli kişilere olası devirler (ilk 3) · " + " / ".join(options[:3]))
        else:
            lines.append("Kilitler ve uygunluk kurallarıyla daha az nöbetli birine doğrudan devir bulunamadı.")
    return lines


def render_analysis_tab(isimler, role_names, prev_ctx, history_special, history_total, history_holiday,
                        df_stats_load, df_stats_finance, pair_display, df_liste, liste_rows, liste_roles,
                        yil, ay, zorunlu_saat, arife_gunleri, edited_df, reasons=None, details=None, previous=None):
    # ── Analiz — yatay dağılım ───────────────────────────────────────────────────

    # Satır 1: Nöbet Yükü  |  Kişisel Detay
    an1, an2 = st.columns(2)

    with an1:
        st.markdown("**Nöbet Yükü**")
        if reasons and isimler:
            st.caption("Bir kişinin nöbet sayısının neden diğerlerinden farklı olduğunu gösterir.")
        if reasons and isimler and st.toggle("Nöbet farkını açıkla", key="explain_load"):
            selected = st.selectbox("Yükü incelenecek kişi", isimler, key="load_person")
            for line in explain_load(edited_df, selected, st.session_state.get("person_limits", {}),
                                     st.session_state.get("locked_cells") or set(), st.session_state.pref_df,
                                     history_total, reasons, details, previous):
                st.text(line)
            st.caption("Liste oluşturulurken nöbet yükü, tercihler, hafta sonları ve dinlenme birlikte değerlendirilir. Bu açıklama son çizelgeyi inceler. Olası devirlerde görev yeri ve diğer denge ölçülerini ayrıca kontrol edin.")
        if history_special:
            _hist_text = " · ".join(
                f"{_p} {prev_ctx['history_counts'].get(_p, 0)}" for _p in isimler
            )
            st.caption(
                f"⚖️ Önceki {prev_ctx['months']} ayın hafta sonu/tatil nöbetleri dengelemede "
                f"hesaba katılıyor: {_hist_text}"
            )
        if history_total:
            _total_text = " · ".join(
                f"{_p} {'+' if _v > 0 else ''}{_v:g}"
                for _p, _v in sorted(history_total.items(), key=lambda _item: -_item[1])
            )
            st.caption(
                f"⚖️ Önceki {prev_ctx['months']} ayın toplam nöbetleri (ortalamaya göre fark): "
                f"{_total_text}. Fazlası olan bu ay \"1 fazla\" alanlardan olmaz."
            )
        if history_holiday:
            _holiday_text = " · ".join(
                f"{_p} {prev_ctx['holiday_counts'].get(_p, 0)}" for _p in isimler
            )
            st.caption(
                f"🎉 Son 12 aydaki bayram/tatil nöbetleri: {_holiday_text}. "
                "Bu ayın tatil günleri azı olana verilir."
            )
        # Günde tek nöbetçi varsa görev sütunu Toplam'ın aynısıdır; gösterilmez.
        # Çok kişilik yerlerde yuva sütunları yerin toplamına inmiştir (nobet.py).
        _yerler = [_yer for _yer, _ in st.session_state.get("rol_gruplari") or [(r, [r]) for r in role_names]]
        _single_role = len(_yerler) < 2
        _load_table = df_stats_load.drop(
            columns=[r for r in _yerler if r in df_stats_load.columns]) if _single_role else df_stats_load
        st.dataframe(
            _load_table.style.apply(
                _highlight_extremes,
                subset=["Toplam", "Hafta sonu", "Cuma", "Tatil"] + ([] if _single_role else _yerler),
            ),
            width="stretch"
        )
        st.caption("Hafta sonuna tatiller de dahildir. Renkli hücreler sütunun en çoğu (turuncu) "
                   "ve en azıdır (mavi); fark 2'den azsa renk yoktur.")
    with an2:
        st.markdown("**Kişisel Detay**")
        kisi_sec = st.selectbox("Kişi:", isimler, label_visibility="collapsed")
        st.download_button(
            f"📅 {kisi_sec} — takvime ekle (.ics)",
            lambda _p=kisi_sec, _rows=list(liste_rows), _roles=list(liste_roles), _y=yil, _m=ay,
                _g=st.session_state.get("rol_gruplari"):
                build_person_ics(_p, _rows, _roles, _y, _m, gruplar=_g).encode("utf-8"),
            f"nobet_{yil}_{ay:02d}.ics", "text/calendar",
            on_click="ignore", width="stretch",
            help="Telefonda açınca nöbetler takvime eklenir; başlıkta görev yeri (birim) yazar.",
        )
        kisi_rows = []
        for _, row in df_liste.iterrows():
            roller = []
            partners_set = set()
            for role_idx, role_name in enumerate(liste_roles):
                if role_name in row and row.get(role_name) == kisi_sec:
                    roller.append(role_name)
                    for other_idx, other_role in enumerate(liste_roles):
                        if other_idx != role_idx and other_role in row and row.get(other_role) and row[other_role] != '-':
                            partners_set.add(row[other_role])
            if roller:
                partner_str = ', '.join(sorted(partners_set)) if partners_set else 'Tek'
                _yer_gruplari = st.session_state.get("rol_gruplari")
                _kisi_yerleri = dict.fromkeys(place_of_role(r, _yer_gruplari) for r in roller)
                kisi_rows.append({"Tarih": row['Tarih'], "Partner": partner_str, "Rol": ', '.join(_kisi_yerleri)})
        df_kisi = pd.DataFrame(kisi_rows)
        if not df_kisi.empty:
            h_kisi = min(len(df_kisi) * 35 + 38, 400)
            st.dataframe(df_kisi, height=h_kisi, width="stretch", hide_index=True)
        else:
            st.info("Nöbet yok.")

    st.divider()

    # Satır 2: Ücret Özeti  |  Eşleşme Matrisi
    an3, an4 = st.columns(2)

    with an3:
        st.markdown("**Ücret Özeti**")
        _katsayi_uyarisi = katsayi_uyarisi(yil, ay) if st.session_state.get("unvan_val", ELLE_UNVAN) != ELLE_UNVAN else None
        if _katsayi_uyarisi and st.session_state.get("ucret_gizli"):
            st.warning(_katsayi_uyarisi, icon="⚠️")
        elif _katsayi_uyarisi:
            # Saat ücreti elle girilmiş: hesap yapılır, "hesaplanmadı" denmez.
            st.info("Bu ayın memur katsayısı henüz açıklanmadı; tutarlar sizin girdiğiniz saat ücretine göre hesaplandı.", icon="ℹ️")
        _mesai_text = f"Zorunlu mesai {zorunlu_saat} saat: hafta içi iş günü 8 saat"
        if arife_gunleri:
            _mesai_text += ", " + ", ".join(
                f"{_day} {TR_AY_ADLARI[ay]} {_name}" for _day, _name in arife_gunleri
            ) + f" yarım gün ({ARIFE_MESAI_SAATI} saat)"
        st.caption(_mesai_text + ". İzin işaretli iş günleri kişinin mesaisinden düşer; "
                   "Müsait Değil düşmez. Fazla mesai haftalık (Pzt–Paz) hesaplanır: haftayı aşan saatler "
                   "önce geceye yazılır, eksik haftalar aynı aydan düşülür; bayram saat saat sayılır "
                   "(arife 13.00'ten, bayram 24.00'e kadar).")
        st.dataframe(
            df_stats_finance.style.format({"Ücret (TL)": lambda value: value if isinstance(value, str) else f"{tr_sayi(value)} ₺"}),
            width="stretch"
        )

    with an4:
        st.markdown("**En çok birlikte tutanlar**")
        _pairs = most_paired(st.session_state.schedule_bool, isimler, list(st.session_state.schedule_bool.columns))
        if _pairs and _pairs[0][2] <= 1:
            st.caption("Hiçbir ikili bu ay birden fazla birlikte nöbet tutmuyor.")
        elif _pairs:
            st.markdown(
                "".join(f"<div>{escape_html(_a)} – {escape_html(_b)}: <b>{_n}</b> nöbet</div>"
                        for _a, _b, _n in _pairs),
                unsafe_allow_html=True,
            )
        else:
            st.caption("Henüz birlikte nöbet yok.")
        with st.expander("Gelişmiş eşleşme analizi"):
            st.caption("Eşleşme matrisi her ikilinin bu ay birlikte tuttuğu nöbet sayısını gösterir.")
            st.dataframe(pair_display, width="stretch")

    # Satır 3: Ekip tercih özeti (tercih/kaçın/izin işaretlerinin sonucu)
    st.markdown("**Tercih Özeti**")
    _pref_summary = preference_summary(edited_df, st.session_state.pref_df, isimler)
    if _pref_summary is None:
        st.caption("Tabloda işaretli tercih, kaçınma, izin ya da müsait değil günü yok.")
    else:
        st.caption(
            "Her kişinin yeşil (tercih) günlerinin kaçında nöbet tuttuğu, sarı (kaçın) günlerine "
            "kaç nöbet düştüğü ve izinli ya da müsait olmadığı güne nöbet yazılıp yazılmadığı."
        )
        st.dataframe(_pref_summary, width="stretch")


def render_role_balance(isimler, role_names):
    """Planlama sekmesinde yalnızca görev yerlerini yeniden dağıtır."""
    _yerler = [_yer for _yer, _ in st.session_state.get("rol_gruplari") or [(r, [r]) for r in role_names]]
    _single_role = len(_yerler) < 2
    # Düğme görev adlarını kullanır (ör. "AYB / GYB sayılarını eşitle").
    if not _single_role and st.button(f"🤖 {' / '.join(_yerler)} sayılarını eşitle", width="stretch",
                 disabled=bool(st.session_state.get("ay_kilitli")),
                 help="Nöbetçileri değiştirmeden yalnızca kimin hangi görev yerinde olduğunu "
                      "herkese eşit dağıtır."):
        if 'cached_rows_liste' in st.session_state and st.session_state.cached_rows_liste:
            rows_liste_to_redist = st.session_state.cached_rows_liste
            # Sabit görev yeri olanlar kendi görevinde kalır, diğerleri eşitlenir.
            new_rows_liste, _ = distribute_roles(
                [row["Tarih"] for row in rows_liste_to_redist],
                [[row.get(rn, "-") for rn in role_names if row.get(rn, "-") in isimler]
                 for row in rows_liste_to_redist],
                role_names,
                active_fixed_roles(st.session_state.get("fixed_roles"), isimler, role_names,
                                   st.session_state.get("rol_gruplari")),
                groups=st.session_state.get("rol_gruplari"),
            )
            from nobet_core import fit_place_row
            allowed = st.session_state.get("day_places", {})
            for i, row in enumerate(new_rows_liste):
                match = fit_place_row(row, st.session_state.get("rol_gruplari"), allowed.get(i + 1))
                if match is None:
                    st.error(f"{i+1}. gün için uygun görev dağılımı yok. Mevcut liste korundu.")
                    return
                new_rows_liste[i] = match
            save_undo_state()
            st.session_state.cached_rows_liste = new_rows_liste
            # Nöbetçiler değişmez; çizelge yeniden kurulmaz (görev sayısından
            # fazla atanmış kişiler sessizce siliniyordu).
            st.session_state.should_regenerate_assignments = False
            st.toast("Görev yerleri yeniden dağıtıldı!", icon="🤖")
            # Üstteki takvim yeni rolleri hemen göstersin.
            st.rerun()
