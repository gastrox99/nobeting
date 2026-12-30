# -*- coding: utf-8 -*-
"""Analiz > Yıl özeti: kayıtlı aylardan kişi başı yıllık nöbet dağılımı ve tercih karşılanma oranı."""
import calendar
import json
from datetime import date

import pandas as pd
import streamlit as st

from db import load_auto_saved_assignments, log_unexpected
from nobet_core import as_bool_frame, month_aliases, resolve_alias
from nobet_gunler import _column_day, holiday_text_for_period, parse_holiday_days

SUTUNLAR = ["Nöbet", "Cumartesi", "Pazar", "Cuma", "Tatil", "Tercih karşılandı"]


def _tercihler(pref_json):
    """Kayıtlı tercih JSON'undan {(gün sütunu, kişi): değer}; okunamazsa boş."""
    try:
        data = json.loads(pref_json) if pref_json else None
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    result = {}
    for column, people in data.items():
        if isinstance(people, dict):
            for person, value in people.items():
                try:
                    result[(str(column), str(person))] = int(value)
                except (TypeError, ValueError):
                    continue
    return result


def yil_ozeti(schedules, prefs, year, aliases, team, holidays_by_period):
    """Kayıtlı aylardan kişi başı yıl özeti: (DataFrame, ay_sayısı).

    ``schedules``: {(yıl, ay): bool çizelge}, ``prefs``: {(yıl, ay): tercih JSON'u}.
    Tercih karşılandı: yeşil (tercih) günlerin kaçında nöbet yazıldı.
    Eski adla kayıtlı aylar güncel ada çevrilir; ekipte olmayan ama nöbeti olan kişi de listelenir."""
    totals = {}
    months = 0
    for (y, m), frame in sorted(schedules.items()):
        if y != year or frame is None or (frame.empty and not _tercihler(prefs.get((y, m)))):
            continue
        months += 1
        own = month_aliases(aliases, frame.attrs.get("own_names"))
        frame = as_bool_frame(frame)
        frame = frame.rename(index={p: resolve_alias(p, own, team) for p in frame.index})
        if frame.index.has_duplicates:
            frame = frame.groupby(level=0).any()
        holidays, _ = parse_holiday_days(holiday_text_for_period(holidays_by_period, y, m),
                                         calendar.monthrange(y, m)[1])
        wanted = {(c, resolve_alias(p, own, team)): v for (c, p), v in _tercihler(prefs.get((y, m))).items()}
        for person in frame.index:
            row = totals.setdefault(person, dict.fromkeys(SUTUNLAR[:-1], 0) | {"istenen": 0, "karsilanan": 0})
            # Boş kalan günlerin tercihleri de paydaya dahil.
            row["istenen"] += sum(v == 1 for (_, p), v in wanted.items() if p == person)
            for column in frame.columns:
                day = _column_day(column)
                worked = bool(frame.at[person, column])
                if worked and day is not None:
                    row["Nöbet"] += 1
                    try:
                        weekday = date(y, m, day).weekday()
                    except ValueError:
                        weekday = None
                    row["Cumartesi"] += weekday == 5
                    row["Pazar"] += weekday == 6
                    row["Cuma"] += weekday == 4
                    row["Tatil"] += day in holidays
                if wanted.get((str(column), person)) == 1:
                    row["karsilanan"] += worked
    ordered = [p for p in team if p in totals] + [p for p in totals if p not in team]
    rows = []
    for person in ordered:
        t = totals[person]
        rows.append({
            "Kişi": person, **{c: int(t[c]) for c in SUTUNLAR[:-1]},
            "Tercih karşılandı": f"{t['karsilanan']}/{t['istenen']}" if t["istenen"] else "—",
        })
    return pd.DataFrame(rows, columns=["Kişi", *SUTUNLAR]), months


def kisi_ve_ortalama(table, person):
    """Paylaşım sayfası için: kişinin kendi satırı ve ekip ortalaması; başkasının satırı döndürülmez.

    Kişi tabloda yoksa None. Ortalama, nöbeti olan herkesin (kişi dahil) ortalamasıdır."""
    sayilar = table.set_index("Kişi")
    if person not in sayilar.index:
        return None
    ortalama = sayilar[SUTUNLAR[:-1]].mean().round(1)
    return sayilar.loc[person].to_dict(), ortalama.to_dict()


def render_year_summary(owner, yil, isimler, holidays_by_period):
    """Açılınca yılın on iki ayını bir sorguyla okur; kapalıyken veritabanına gitmez."""
    st.markdown("**📆 Yıl özeti**")
    st.caption("Seçili yılın aylarında kimin kaç nöbet tuttuğunu toplar.")
    if not st.toggle(f"{yil} yılının kayıtlı aylarını göster", key="yil_ozeti_ac"):
        return
    try:
        schedules, prefs = load_auto_saved_assignments(
            [(yil, m) for m in range(1, 13)], owner=owner, include_preferences=True,
        )
    except Exception as _error:
        log_unexpected("Yıl özeti", _error)
        st.warning("⚠️ Yıl özeti okunamadı. Birazdan tekrar deneyin.")
        return
    table, months = yil_ozeti(schedules, prefs, yil, st.session_state.get("name_aliases"),
                              isimler, holidays_by_period)
    if table.empty:
        st.info(f"{yil} için kayıtlı ay yok.")
        return
    st.caption(f"{months} kayıtlı ay: {yil}. Tercih oranında atamasız günler de istenen günlere dahildir.")
    st.dataframe(table, hide_index=True, width="stretch")



def rolling_balance(schedules, prefs, aliases, team, holidays):
    """Ay bazında müsait gün oranı kadar beklenen payı hesapla."""
    from nobet_core import history_adjustment, unavailable_day_counts
    totals, weights, rows, weeks = [], [], {}, {}
    for (y,m), frame in sorted(schedules.items()):
        if frame is None or frame.empty:
            continue
        own = month_aliases(aliases, frame.attrs.get("own_names"))
        def name(p):
            return resolve_alias(p, own, team)
        blocked = {name(p):v for p,v in unavailable_day_counts(prefs.get((y,m))).items()}
        f = as_bool_frame(frame).rename(index=name).groupby(level=0).any()
        days = calendar.monthrange(y,m)[1]
        holidays_m, _ = parse_holiday_days(holiday_text_for_period(holidays,y,m),days)
        weights.append({p: max(0,days-blocked.get(p,0)) for p in f.index})
        totals.append(f.sum(axis=1).to_dict())
        for p in f.index:
            r = rows.setdefault(p,dict.fromkeys(["Ay","Nöbet","Cuma","Cumartesi","Pazar","Tatil"],0))
            r["Ay"] += 1
            r["Nöbet"] += int(f.loc[p].sum())
            weekends = weeks.setdefault(p,set())
            for c in f:
                day = _column_day(c)
                if not day or not 1 <= day <= days or not f.at[p,c]:
                    continue
                d = date(y,m,day)
                if d.weekday()>=4:
                    r[["Cuma","Cumartesi","Pazar"][d.weekday()-4]] += 1
                if d.weekday()>=5:
                    weekends.add(d.toordinal()-d.weekday())
                r["Tatil"] += day in holidays_m
    delta = history_adjustment(totals,list(rows),clip=9999,monthly_available=weights)
    return pd.DataFrame([{"Kişi":p,**rows[p],"Ardışık hafta sonu":sum(w-7 in weeks[p] for w in weeks[p]),
                          "Paydan fark":delta[p]} for p in rows])


def render_balance(owner, year, month, team, holidays):
    from nobet_gunler import previous_period
    st.markdown("**⚖️ Geçmiş aylara göre adalet**")
    st.caption("Seçili aydan önceki 6 veya 12 ayda nöbet yükünün kişiler arasında nasıl dağıldığını gösterir.")
    if not st.toggle("6 ve 12 aylık adalet takibini göster",key="balance_window"):
        return
    size = st.radio("Seçili aydan önceki dönem", [6,12], format_func=lambda n:f"{n} ay",horizontal=True)
    periods = [previous_period(year,month,i) for i in range(1,size+1)]
    try:
        schedules,prefs = load_auto_saved_assignments(periods,owner=owner,include_preferences=True)
        report = rolling_balance(schedules,prefs,st.session_state.get("name_aliases"),team,holidays)
    except Exception as e:
        log_unexpected("Dönem dengesi",e)
        st.warning("Geçmiş aylar okunamadı.")
        return
    if report.empty:
        st.info("Bu dönemde kayıtlı nöbet yok.")
        return
    st.caption(f"{int(report['Ay'].max())} aya kadar kayıtlı taslaklar kullanıldı. Pozitif fark, müsait günlere göre "
               "beklenen payın üzerinde nöbet demektir. Kişisel limitler ve görevin ağırlığı bu hesaba girmez.")
    st.dataframe(report,hide_index=True)
