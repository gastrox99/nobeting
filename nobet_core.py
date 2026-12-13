# -*- coding: utf-8 -*-
"""
nobet_core.py - Streamlit bağımsız, test edilebilir saf fonksiyonlar
nobet.py'deki iş mantığı buraya taşınarak unit test yazılabilir hale getirildi.
"""
import pandas as pd
import numpy as np
import random
import hashlib
import json
import calendar
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from itertools import combinations as _combinations, permutations as _permutations
from html import escape as _escape_html
from numbers import Integral

from nobet_kalicilik import otomatik_kayit_adi
from nobet_gunler import (  # noqa: F401  (eski içe aktarmalar çalışsın diye yeniden dışa aktarılır)
    PREF_LEAVE, PREF_UNAVAILABLE, BLOCKED_PREFS, MAX_PREF_CODE, TR_GUN_KISA, TR_AY_ADLARI, TR_FIXED_HOLIDAYS, TR_RELIGIOUS_HOLIDAYS,
    TR_FIXED_HALF_DAYS, period_key, parse_holiday_days, build_gun_detaylari,
    religious_holidays_known, official_holidays, official_half_days, required_work_hours,
    personal_work_hours, personal_daily_work_hours, official_holidays_summary, default_holiday_text,
    holiday_text_for_period, prune_default_holidays, holidays_to_text, previous_period,
    _column_day,
)
from nobet_ucret import (  # noqa: F401
    NOBET_UNVANLARI, ESKI_UNVAN_ADLARI, ELLE_UNVAN, MEMUR_AYLIK_KATSAYI, DAMGA_VERGISI,
    GECE_ARTIRIMI, GECE_FARKI, RISKLI_BIRIM_ARTIRIMI, TATIL_ARTIRIMI, NOBET_SURESI,
    UCRET_TURLERI, NOBET_UCRET_TABLOSU, UCRET_TURU_ADI, katsayi_donemi,
    donem_adi, katsayi_uyarisi, unvan_saat_ucreti, saat_ucretleri, haftalik_ucret_saatleri,
    ayarlardaki_saat_ucretleri, kisi_ucret_dokumu, _unvan, _DONEM_ADI,
)
from nobet_algoritma import (  # noqa: F401
    work_rule_issues, soft_issues, together_partners, together_split_count, _together_count, special_cap, has_total_limit,
    special_capped_people, _balance_fridays, _balance_holidays, _balance_specials,
    prior_weekend_weeks, _no_new_back_to_back_weekends, _balance_by_swaps, _fill_open_days,
    _is_special_day, is_friday_column, _find_valid_group, _pick_varied_group, pair_repeat_excess,
    pair_repeat_allowed, spread_targets, _balance_totals, SPREAD_WEIGHT, SPREAD_SCORE_WEIGHT,
    LONG_GAP_WEIGHT, LONG_GAP_SCORE_WEIGHT, LONG_GAP_LIMIT, PAIR_WEIGHT, PAIR_SCORE_WEIGHT,
    TOGETHER_WEIGHT, TOGETHER_SCORE_WEIGHT, ALT_CHAIN_WEIGHT, ALT_CHAIN_SCORE_WEIGHT,
    alternate_day_chains, weekend_pair_count, run_scheduling_core,
)


def normalize_owner_email(value):
    """Kullanıcıyı eşleştirmek için e-postayı tek biçime getirir."""
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


_CSV_FORMULA_STARTS = ("=", "+", "@", "\t", "\r")


def csv_safe_text(value):
    """CSV'de Excel'in formül sayacağı metinlerin başına ' koyar ("-" tek başına boş yerdir)."""
    if isinstance(value, str) and value and (
        value.startswith(_CSV_FORMULA_STARTS) or (value.startswith("-") and len(value) > 1)
    ):
        return "'" + value
    return value


def csv_safe_frame(frame):
    """CSV'ye yazılacak tablonun metin hücrelerini formül sızmasına karşı temizler."""
    return frame.map(csv_safe_text)


def escape_html(value):
    """Convert any displayed value to safe HTML text."""
    return _escape_html(str(value), quote=True)


def md_kacis(metin):
    """Kişi adındaki Markdown işaretleri (**, [..](..), $..$ vb.) düz yazı kalsın."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~<>$&])", r"\\\1", str(metin))


def tr_sayi(value, decimals=2):
    """Türkçe sayı biçimi: binlik nokta, ondalık virgül (5985.36 -> "5.985,36")."""
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


# Türkiye 2016'dan beri yaz saati uygulamıyor; sunucu UTC'de çalışsa da
# "bugün" ve yazdırma saati Türkiye saatine göre olsun.
TR_TZ = timezone(timedelta(hours=3))


def now_tr():
    """Türkiye saatiyle şu an."""
    return datetime.now(TR_TZ)


def as_bool_frame(frame):
    """Kayıttan gelen çizelgeyi bool'a çevirir; eksik hücre (NaN) atanmamış sayılır."""
    return frame.map(lambda value: False if pd.isna(value) else bool(value)).astype(bool)


_TR_MONTHS = {
    "oca": 1, "ocak": 1,
    "şub": 2, "sub": 2, "şubat": 2, "subat": 2,
    "mar": 3, "mart": 3,
    "nis": 4, "nisan": 4,
    "may": 5, "mayıs": 5, "mayis": 5,
    "haz": 6, "haziran": 6,
    "tem": 7, "temmuz": 7,
    "ağu": 8, "agu": 8, "ağustos": 8, "agustos": 8,
    "eyl": 9, "eylül": 9, "eylul": 9,
    "eki": 10, "ekim": 10,
    "kas": 11, "kasım": 11, "kasim": 11,
    "ara": 12, "aralık": 12, "aralik": 12,
}

_ASCII_FOLD = str.maketrans("çğıöşü", "cgiosu")


def _tr_lower(text):
    """Türkçe küçük harf: "NİSAN" → "nisan", "KASIM" → "kasım".

    Python'un lower()/casefold() işlevi "İ" harfini "i̇" (noktalı iki karakter)
    yaptığı için büyük harfli NİSAN, HAZİRAN ve EKİM tanınmıyordu.
    """
    return text.replace("İ", "i").replace("I", "ı").lower()


_TR_MONTHS_ASCII = {key.translate(_ASCII_FOLD): month for key, month in _TR_MONTHS.items()}


def _month_from_name(name):
    lowered = _tr_lower(name)
    if lowered in _TR_MONTHS:
        return _TR_MONTHS[lowered]
    # "NISAN" gibi Türkçe karaktersiz yazımlar
    return _TR_MONTHS_ASCII.get(lowered.translate(_ASCII_FOLD))


def _valid_import_date(day, month=None, year=None):
    """Return date components only when an explicitly supplied date is valid."""
    if month is None:
        return {"day": day, "month": None, "year": None} if 1 <= day <= 31 else None
    if year is None:
        return {"day": day, "month": month, "year": None} if 1 <= day <= 31 else None
    try:
        datetime(year, month, day)
    except (TypeError, ValueError):
        return None
    return {"day": day, "month": month, "year": year}


def parse_schedule_import_date(value):
    """Parse dates used by imported schedule spreadsheets.

    The exported schedule historically used ``1 Haz Çar`` (without a year),
    while users may upload real Excel dates or strings such as
    ``01.06.2026``.  The return value keeps missing month/year information as
    ``None`` so the caller can preserve support for the legacy format without
    pretending that its year was verified.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return _valid_import_date(value.day, value.month, value.year)

    if isinstance(value, (Integral, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            numeric_value = math.nan
        if math.isfinite(numeric_value):
            if numeric_value.is_integer() and 1 <= int(numeric_value) <= 31:
                return _valid_import_date(int(numeric_value))
            # Excel's serial date representation (1899-12-30 origin).
            if numeric_value > 31:
                try:
                    timestamp = pd.Timestamp("1899-12-30") + pd.to_timedelta(
                        numeric_value, unit="D"
                    )
                    return _valid_import_date(
                        timestamp.day, timestamp.month, timestamp.year
                    )
                except (TypeError, ValueError, OverflowError):
                    return None

    text = str(value).strip()
    if not text:
        return None

    # Numeric date forms: dd.mm.yyyy, dd/mm/yyyy, yyyy-mm-dd and yyyy/mm/dd.
    match = re.match(r"^(\d{1,2})[./](\d{1,2})[./](\d{4})(?:\s|$)", text)
    if match:
        day, month, year = (int(part) for part in match.groups())
        return _valid_import_date(day, month, year)
    match = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:\s|$)", text)
    if match:
        year, month, day = (int(part) for part in match.groups())
        return _valid_import_date(day, month, year)

    # Localized labels: "1 Haz Çar", "1 Haziran 2026 Çar".
    match = re.match(r"^(\d{1,2})\s+([^\W\d_]+)(?:\s+(\d{4}))?", text, re.IGNORECASE)
    if match:
        day = int(match.group(1))
        month = _month_from_name(match.group(2))
        year = int(match.group(3)) if match.group(3) else None
        if month is not None:
            return _valid_import_date(day, month, year)

    # Keep accepting manually prepared sheets that contain only a day number.
    match = re.match(r"^(\d{1,2})(?:\s|$)", text)
    if match:
        return _valid_import_date(int(match.group(1)))
    return None


# Excel yükleme sınırları: uygulamanın kendi Excel'i birkaç KB ve en fazla
# 31 gün satırı içerir. Büyük dosyalar sunucunun belleğini doldurabiliyordu.
EXCEL_IMPORT_MAX_BYTES = 2 * 1024 * 1024
EXCEL_IMPORT_MAX_ROWS = 40


def import_schedule_table(table, isimler, sutunlar, gun_detaylari, role_names, yil, ay):
    """Excel'den okunan "Tarih + görev sütunları" tablosunu çizelgeye çevirir.

    Session state'e dokunmaz; sonucu sözlük olarak döner:
    format_ok, schedule, rows, matched, skipped_names, date_mismatch,
    unreadable_rows. Tarihlerden biri başka aya/yıla aitse date_mismatch dolu
    olur ve çağıran yüklemeyi iptal etmelidir.
    """
    result = {
        "format_ok": False, "schedule": None, "rows": None, "matched": 0,
        "skipped_names": [], "date_mismatch": None, "unreadable_rows": 0,
        "extra_people": 0, "duplicate_day": None, "double_booked": [],
    }
    role_columns = [column for column in table.columns if column != "Tarih"]
    if "Tarih" not in table.columns or not role_columns:
        return result
    result["format_ok"] = True
    # Başlıklar görev adlarının hepsini içeriyorsa adla, yoksa sıraya göre eşleştir.
    # Görev sayısından fazla sütunlar ("Ek 1" gibi) kişileri çizelgeye ekler.
    if all(role in role_columns for role in role_names):
        mapped_columns = list(role_names)
    else:
        mapped_columns = role_columns[:len(role_names)]
    extra_columns = [column for column in role_columns if column not in mapped_columns]
    day_count = len(sutunlar)
    column_by_day = {gun_detaylari[column]["day_num"]: column for column in sutunlar}
    schedule = pd.DataFrame(False, index=isimler, columns=sutunlar)
    rows_by_day = {}
    skipped = set()
    for _, source_row in table.iterrows():
        parsed = parse_schedule_import_date(source_row.get("Tarih"))
        if parsed is None:
            result["unreadable_rows"] += 1
            continue
        day = parsed["day"]
        if (
            (parsed["month"] is not None and parsed["month"] != ay)
            or (parsed["year"] is not None and parsed["year"] != yil)
            or day > max(column_by_day, default=day_count)
        ):
            if result["date_mismatch"] is None:
                result["date_mismatch"] = parsed
            continue
        column = column_by_day.get(day)
        if column is None:
            continue
        if day in rows_by_day:
            # Aynı gün iki satır: çizelge ile görev listesi ayrışmasın diye yükleme iptal edilir.
            if result["duplicate_day"] is None:
                result["duplicate_day"] = day
            continue
        row = {"Tarih": gun_detaylari[column]["full_date"]}
        for index, role in enumerate(role_names):
            source_column = mapped_columns[index] if index < len(mapped_columns) else None
            person = str(source_row.get(source_column, "-")).strip() if source_column else "-"
            if person and person not in ("-", "nan") and person in schedule.index:
                if schedule.at[person, column]:
                    result["double_booked"].append(f"{person} ({day}. gün)")
                schedule.at[person, column] = True
                row[role] = person
            else:
                if person and person not in ("-", "nan"):
                    skipped.add(person)
                row[role] = "-"
        for source_column in extra_columns:
            person = str(source_row.get(source_column, "-")).strip()
            if not person or person in ("-", "nan"):
                continue
            if person in schedule.index:
                if not schedule.at[person, column]:
                    schedule.at[person, column] = True
                    result["extra_people"] += 1
                else:
                    result["double_booked"].append(f"{person} ({day}. gün)")
            else:
                skipped.add(person)
        rows_by_day[day] = row
    rows = []
    for column in sutunlar:
        day = gun_detaylari[column]["day_num"]
        if day in rows_by_day:
            rows.append(rows_by_day[day])
            result["matched"] += 1
        else:
            empty = {"Tarih": gun_detaylari[column]["full_date"]}
            empty.update({role: "-" for role in role_names})
            rows.append(empty)
    result["matched_days"] = sorted(rows_by_day)
    result["schedule"] = schedule
    result["rows"] = rows
    result["skipped_names"] = sorted(skipped)
    return result


def is_blocked_preference(value):
    """İzin ya da Müsait Değil: o güne nöbet yazılmaz."""
    try:
        return int(value) in BLOCKED_PREFS
    except (TypeError, ValueError):
        return False


PREFERENCE_GRID_STATES = (
    {
        "key": "assigned_neutral",
        "symbol": "✓",
        "color": "#475569",
        "css_class": "preference-state-0",
        "description": "Atandı",
    },
    {
        "key": "assigned_preferred",
        "symbol": "✓",
        "color": "#166534",
        "css_class": "preference-state-1",
        "description": "Atandı + Tercih",
    },
    {
        "key": "assigned_avoid",
        "symbol": "!",
        "color": "#92400e",
        "css_class": "preference-state-2",
        "description": "Atandı + Kaçın",
    },
    {
        "key": "assigned_unavailable",
        "symbol": "×",
        "color": "#991b1b",
        "css_class": "preference-state-3",
        "description": "Atandı + İzin",
    },
    {
        "key": "assigned_not_available",
        "symbol": "×",
        "color": "#6b21a8",
        "css_class": "preference-state-4",
        "description": "Atandı + Müsait Değil",
    },
    {
        "key": "conflict",
        "symbol": "🔺",
        "color": "#7f1d1d",
        "css_class": "preference-state-conflict",
        "description": "Çakışma",
    },
    {
        "key": "neutral",
        "soft": True,
        "symbol": "·",
        "color": "#475569",
        "css_class": "preference-free-0",
        "description": "Nötr",
    },
    {
        "key": "preferred",
        "soft": True,
        "symbol": "T",
        "color": "#166534",
        "css_class": "preference-free-1",
        "description": "Tercih",
    },
    {
        "key": "avoid",
        "soft": True,
        "symbol": "K",
        "color": "#92400e",
        "css_class": "preference-free-2",
        "description": "Kaçın",
    },
    {
        "key": "unavailable",
        "soft": True,
        "symbol": "İ",
        "color": "#991b1b",
        "css_class": "preference-free-3",
        "description": "İzin",
    },
    {
        "key": "not_available",
        "soft": True,
        "symbol": "M",
        "color": "#6b21a8",
        "css_class": "preference-free-4",
        "description": "Müsait Değil",
    },
)

_PREFERENCE_GRID_STATE_BY_KEY = {
    state["key"]: state for state in PREFERENCE_GRID_STATES
}


def get_preference_grid_state(is_assigned, preference_value, has_conflict=False):
    """Return the canonical symbol and styling for one schedule-grid cell."""
    try:
        preference_value = int(preference_value)
    except (TypeError, ValueError):
        preference_value = 0

    if has_conflict:
        state_key = "conflict"
    elif is_assigned:
        state_key = {
            1: "assigned_preferred",
            2: "assigned_avoid",
            3: "assigned_unavailable",
            4: "assigned_not_available",
        }.get(preference_value, "assigned_neutral")
    else:
        state_key = {
            1: "preferred",
            2: "avoid",
            3: "unavailable",
            4: "not_available",
        }.get(preference_value, "neutral")

    return dict(_PREFERENCE_GRID_STATE_BY_KEY[state_key])


def name_column_width(names, char_px=9, minimum=96, maximum=220, badge_px=30):
    """İsim sütunu genişliği (px): renk noktası + en uzun isim + sayı rozeti.

    Çok uzun isimler ``maximum``'da kesilir ve "…" ile kısaltılır.
    """
    longest = max((len(str(name)) for name in names), default=0)
    width = 11 + 4 + longest * char_px + 4 + badge_px + 10  # nokta, boşluk, isim, boşluk, rozet, kenar
    return int(max(minimum, min(maximum, width)))


def get_preference_grid_legend():
    """Return the legend entries in the same order as the cell states."""
    return [dict(state) for state in PREFERENCE_GRID_STATES]


def schedule_fingerprint(schedule):
    """Bir çizelgenin içerik ve eksenlerini kapsayan sabit kimliğini döner."""
    axis = repr((tuple(schedule.index), tuple(schedule.columns))).encode("utf-8")
    values = pd.util.hash_pandas_object(schedule, index=True).values.tobytes()
    return hashlib.sha256(axis + values).hexdigest()


def missing_shift_coverage(schedule, columns, required_people):
    """Gerekli kişi sayısına ulaşmayan günleri (sütun, atanan kişi) olarak döner."""
    missing = []
    for column in columns:
        assigned = int(schedule[column].sum())
        if assigned < required_people:
            missing.append((column, assigned))
    return missing


MISSING_DAY_FREE_LABEL = "uygun, elle atanabilir"


def flexible_notes(schedule, col, details, candidates, limits, previous):
    """Explain marginal changes without changing the actual list of eligible people."""
    notes = []
    for p in candidates:
        rule = (limits or {}).get(p, {})
        if not any(k.startswith("soft_") for k in rule):
            continue
        current = {c for c in schedule if schedule.at[p, c]}
        prev = (previous or {}).get(p)
        for key, value in rule.items():
            if key not in {"soft_half", "soft_leave_blocked", "soft_max_fridays",
                           "soft_free_weekends", "soft_rest_days"}:
                continue
            target = {key: value}
            if "next_first" in rule:
                target["next_first"] = rule["next_first"]
            before = soft_issues(current, details, target, prev)
            after = soft_issues(current | {col}, details, target, prev)
            # One shift can increase each target by at most one, even when it splits a short rest.
            if len(after) > len(before):
                msg = next(m for m in after if m not in before)
                notes.append(f"{p} · {msg}")
    return notes


def explain_missing_day(schedule, col, gun_detaylari, df_unwanted_bool, min_bosluk,
                        person_limits=None, forbidden_pairs=None, initial_last_shift=None,
                        day_places=None, place_groups=(), preferences=None, following=None):
    """Eksik nöbetçili bir gün için atanmamış her kişinin neden uygun olmadığını döner.

    Sonuç sıralı (neden, [açıklamalı isimler]) listesidir. "uygun" grubundaki
    kişiler hiçbir kurala takılmıyor; o güne elle atanabilirler.
    """
    limits = person_limits or {}
    initial = initial_last_shift or {}
    day = gun_detaylari[col]["day_num"]
    assigned = [p for p in schedule.index if bool(schedule.at[p, col])]
    groups = {"leave": [], "unavailable": [], "unwanted": [], "rest": [], "limit": [], "forbidden": [], "place": [], "free": []}
    for person in schedule.index:
        if person in assigned:
            continue
        rule = limits.get(person, {})
        if preferences is not None and person in preferences.index and col in preferences:
            code = preferences.at[person, col]
            if code in (PREF_LEAVE, PREF_UNAVAILABLE):
                groups["leave" if code == PREF_LEAVE else "unavailable"].append(person)
                continue
        reasons = []
        if col in rule.get("leave_blocked", ()):
            reasons.append("izin çevresi")
        if rule.get("half") and (day <= 15) != (rule["half"] == 1):
            reasons.append(f"{rule['half']}. yarının dışında")
        nxt = (following or {}).get(person, rule.get("next_first"))
        gap = max(min_bosluk, rule.get("rest_days", 0))
        group = "limit" if reasons else "rest"
        if nxt is not None and len(gun_detaylari) - day + nxt <= gap:
            reasons.append(f"sonraki ayın {nxt}. günü nöbetli, {gap} gün dinlenme gerekli")
        if reasons:
            groups[group].append(f"{person} ({', '.join(reasons)})")
            continue
        if person in df_unwanted_bool.index and col in df_unwanted_bool.columns and bool(df_unwanted_bool.at[person, col]):
            groups["unwanted"].append(person)
            continue
        if "max_fridays" in rule or rule.get("free_weekends") or rule.get("rest_days"):
            current = {c for c in schedule if schedule.at[person, c]}
            issues = work_rule_issues(current | {col}, gun_detaylari, rule, initial.get(person), rule.get("next_first"))
            existing = work_rule_issues(current, gun_detaylari, rule, initial.get(person), rule.get("next_first"))
            new_issues = [msg for msg in issues if msg not in existing]
            if new_issues:
                groups["limit"].append(f"{person} ({new_issues[0]})")
                continue
        near = [
            gun_detaylari[other]["day_num"] for other in schedule.columns
            if other != col and other in gun_detaylari and bool(schedule.at[person, other])
            and abs(gun_detaylari[other]["day_num"] - day) <= min_bosluk
        ]
        previous = initial.get(person)
        if near:
            groups["rest"].append(f"{person} ({min(near, key=lambda d: abs(d - day))}. gün nöbetli)")
            continue
        if previous is not None and day - previous <= min_bosluk:
            groups["rest"].append(f"{person} (geçen ayın sonunda nöbetli)")
            continue
        max_limit = limits.get(person, {}).get("max", 999)
        if int(schedule.loc[person].sum()) >= max_limit:
            groups["limit"].append(f"{person} (en fazla {max_limit})")
            continue
        sp_cap = special_cap(limits, person)
        if sp_cap < 999 and _is_special_day(gun_detaylari[col]):
            sp_count = sum(
                1 for other in schedule.columns
                if other in gun_detaylari and _is_special_day(gun_detaylari[other])
                and bool(schedule.at[person, other])
            )
            if sp_count >= sp_cap:
                groups["limit"].append(f"{person} (en fazla {sp_cap} hafta sonu)")
                continue
        mates = [m for m in assigned if tuple(sorted((person, m))) in (forbidden_pairs or [])]
        if mates:
            groups["forbidden"].append(f"{person} ({', '.join(mates)} ile)")
            continue
        choices = (day_places or {}).get(day)
        if choices:
            slots = [s for _, names in place_groups for s in names]
            candidates = assigned + [person]
            if len(candidates) > len(slots) or fit_place_row(dict(zip(slots, candidates)), place_groups, choices) is None:
                groups["place"].append(person)
                continue
        groups["free"].append(person)
    labels = [
        ("leave", "izinli"), ("unavailable", "müsait değil"),
        ("unwanted", "izinli / müsait değil"),
        ("rest", "dinlenmede"),
        ("limit", "nöbet limitinde"),
        ("forbidden", "birlikte çalışamaz"),
        ("place", "uygun görev yeri yok"),
        ("free", MISSING_DAY_FREE_LABEL),
    ]
    return [(label, groups[key]) for key, label in labels if groups[key]]


def format_missing_day_reason(reasons):
    """explain_missing_day sonucunu tek satırlık metne çevirir."""
    if not reasons:
        return "Ekipte bu güne atanabilecek başka kimse yok."
    return " · ".join(f"{label}: {', '.join(names)}" for label, names in reasons)


def changed_schedule_columns(previous_schedule, current_schedule):
    """İki çizelge arasındaki değişen gün sütunlarını döner."""
    if (
        previous_schedule is None
        or list(previous_schedule.index) != list(current_schedule.index)
        or list(previous_schedule.columns) != list(current_schedule.columns)
    ):
        return list(current_schedule.columns)
    return [
        column for column in current_schedule.columns
        if not previous_schedule[column].equals(current_schedule[column])
    ]


def _place_rules(value):
    if not isinstance(value, list):
        return None
    result = []
    for entry in value:
        try:
            person, places = entry["person"], entry["places"]
            start, end = date.fromisoformat(entry["start"]), date.fromisoformat(entry["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if (isinstance(person, str) and person.strip() and start <= end and isinstance(places, list)
                and places and all(isinstance(p, str) and p.strip() for p in places)):
            result.append(dict(person=person, start=start.isoformat(), end=end.isoformat(),
                               places=list(dict.fromkeys(places))))
    return result


def dated_places(rules, year, month, people, groups, fixed):
    """Inclusive date ranges intersect. Missing places never expand access."""
    first = date(year, month, 1)
    last = date(year, month, calendar.monthrange(year, month)[1])
    result = {}
    places = {name for name, _ in groups}
    for rule in rules or ():
        p = rule["person"]
        if p not in people:
            continue
        start = max(first, date.fromisoformat(rule["start"]))
        end = min(last, date.fromisoformat(rule["end"]))
        if start > end:
            continue
        for day in range(start.day, end.day + 1):
            choices = result.setdefault(day, {})
            choices[p] = choices.get(p, places).intersection(rule["places"])
    for choices in result.values():
        for p, place in fixed.items():
            choices[p] = choices.get(p, places).intersection({place})
    return result


def place_errors(row, groups, choices, day):
    errors = []
    if choices:
        for place, slots in groups:
            for slot in slots:
                p = row.get(slot)
                if p in choices and place not in choices[p]:
                    options = ", ".join(sorted(choices[p])) or "uygun yer yok"
                    errors.append(f"{day}. gün · {p} için {place} uygun değil. İzin verilen yerler: {options}.")
    return errors


def fit_place_row(row, groups, choices):
    """Find a full matching by augmenting paths. Keep valid rows and never drop a person."""
    if not choices or not place_errors(row, groups, choices, 0):
        return row
    slots = {s: place for place, names in groups for s in names}
    occupied = [s for s in slots if row.get(s) not in (None, "", "-")]
    people = {row[s]: s for s in occupied}
    if len(people) != len(occupied):
        return None
    options = {p: [s for s in slots if p not in choices or slots[s] in choices[p]] for p in people}
    owners = {}

    def assign(p, seen):
        for s in sorted(options[p], key=lambda k: (k != people[p], k in owners)):
            if s in seen:
                continue
            seen.add(s)
            if s not in owners or assign(owners[s], seen):
                owners[s] = p
                return True
        return False

    for p in sorted(people, key=lambda name: len(options[name])):
        if not assign(p, set()):
            return None
    return {**row, **{s: owners.get(s, "-") for s in slots}}


def place_capacity_issues(frame, details, groups, allowed):
    """Check that a day's assigned people fit the allowed places, regardless of slot order."""
    issues = []
    slots = [s for _, names in groups for s in names]
    for c in frame:
        day = details[c]["day_num"]
        if day not in allowed:
            continue
        people = list(frame.index[frame[c]])
        if len(people) > len(slots) or fit_place_row(dict(zip(slots, people)), groups, allowed[day]) is None:
            affected = ", ".join(p for p in people if p in allowed[day])
            issues.append(f"{day}. gün görev yeri kapasitesi yetersiz. Kısıtlı kişiler: {affected}.")
    return issues


def add_place_capacity(model, x, column, groups, choices):
    """Unrestricted staff can fill any remaining slot. Restricted staff must share capacities."""
    if not choices:
        return
    assigned = {place: [] for place, _ in groups}
    for p, places in choices.items():
        if (p, column) not in x:
            continue
        options = []
        for place in sorted(places.intersection(assigned)):
            selected = model.new_bool_var("")
            options.append(selected)
            assigned[place].append(selected)
        model.add(sum(options) == x[p, column])
    for place, slots in groups:
        model.add(sum(assigned[place]) <= len(slots))


def active_fixed_roles(fixed_roles, people, role_names, groups=None):
    """Sabit görev yerlerinden ekipte olan kişileri ve var olan görevleri bırakır.

    ``groups`` ([(yer, [yuvalar])]) verilirse sabit görev yer adıdır ("AYB"); eski kayıtlardaki
    yuva adı ("AYB 2") yere çevrilir. Tek yer varsa sabitlemenin anlamı yoktur: boş döner.
    """
    people = set(people or [])
    roles = list(role_names or [])
    if len(roles) < 2:
        return {}
    if groups:
        if len(groups) < 2:
            return {}
        places = {place for place, _ in groups}
        mapped = {p: place_of_role(r, groups) for p, r in (fixed_roles or {}).items() if p in people}
        return {p: r for p, r in mapped.items() if r in places}
    return {p: r for p, r in (fixed_roles or {}).items() if p in people and r in roles}


def _expand_fixed(people, fixed_roles, groups, row=None):
    """Bir günün nöbetçileri için sabit yerleri yuvaya çevirir: {kişi: yuva}.

    Kişi sabit olduğu yerin yuvasındaysa (``row``) orada kalır; diğerleri yerin boş yuvalarına
    sırayla yerleşir. Yer kapasitesinden fazla sabit kişi yuvasız kalır (başka yerde nöbet tutar).
    """
    slots_of = dict(groups)
    result, by_place = {}, {}
    for person in people:
        target = fixed_roles.get(person)
        if target in slots_of:
            by_place.setdefault(target, []).append(person)
        elif target is not None:
            result[person] = target
    for place, members in by_place.items():
        slots = slots_of[place]
        taken = set()
        for person in members:
            held = next((slot for slot in slots if row and row.get(slot) == person), None)
            if held:
                result[person] = held
                taken.add(held)
        free = [slot for slot in slots if slot not in taken]
        for person in members:
            if person not in result and free:
                result[person] = free.pop(0)
    return result


def apply_fixed_roles(row, role_names, fixed_roles, groups=None):
    """Bir günün görev satırında sabit görevli kişileri kendi görevlerine taşır.

    Kişi başka bir görevdeyse, sabit görevindeki kişiyle yer değiştirir. Aynı
    göreve sabit iki kişi aynı gün nöbetteyse görevde ilk oturan kalır.
    Diğer yerleşimler korunur; yeni bir satır döner.
    """
    new_row = dict(row)
    if not fixed_roles:
        return new_row
    if groups:
        fixed_roles = _expand_fixed(
            [new_row.get(role) for role in role_names if new_row.get(role) not in (None, "", "-")],
            fixed_roles, groups, new_row,
        )
    # Yer değiştiren kişi de başka bir göreve sabit olabilir; değişiklik kalmayana dek tekrarla.
    for _ in range(len(role_names)):
        moved = False
        for role in role_names:
            person = new_row.get(role, "-")
            target = fixed_roles.get(person)
            if target is None or target == role or target not in role_names:
                continue
            holder = new_row.get(target, "-")
            if holder not in (None, "", "-") and fixed_roles.get(holder) == target:
                continue
            new_row[target], new_row[role] = person, holder if holder not in (None, "") else "-"
            moved = True
        if not moved:
            break
    return new_row


def distribute_roles(dates, day_people, role_names, fixed_roles=None, rng=random, groups=None):
    """Nöbetçileri görev yerlerine dağıtır; her kişinin görevleri kendi nöbet sayısına göre eşitlenir.

    ``day_people``: her gün o gün nöbetçi olanların listesi. Sabit görevi
    olan kişi kendi görevine yerleşir. Diğerlerinin her görevdeki sayısı, o ana
    kadar tuttuğu nöbetlerin payıyla karşılaştırılır (2 görevde 4 nöbetin
    yarısı gibi). Böylece ayın bir kısmında hiç nöbeti olmayan kişi, sonradan
    gelince ilk göreve yığılmaz.
    Dönüş: (satırlar, ilk_görev_sayıları).
    """
    fixed_roles = fixed_roles or {}
    first_role_counts = {}
    counts, expected = {}, {}
    rows, day_open_roles = [], []
    for day_date, people in zip(dates, day_people):
        people = list(people)
        rng.shuffle(people)
        row = {"Tarih": day_date}
        row.update({role: "-" for role in role_names})
        rest = []
        day_fixed = _expand_fixed(people, fixed_roles, groups) if groups else fixed_roles
        for person in people:
            target = day_fixed.get(person)
            if target in row and target != "Tarih" and row[target] == "-":
                row[target] = person
            else:
                rest.append(person)
        open_roles = [role for role in role_names if row[role] == "-"][:len(rest)]
        for person in rest:
            counts.setdefault(person, {})
            expected.setdefault(person, {})

        def _gap(person, role):
            # Kişi bu görevi alırsa görevlerindeki sapmaların kare toplamı.
            share = 1 / len(open_roles)
            return sum(
                (counts[person].get(other, 0) + (other == role)
                 - expected[person].get(other, 0.0) - share) ** 2
                for other in open_roles
            )

        if len(rest) <= 6:
            # Görevini en az almış olanlar o göreve; eşitlikte karışık sıradaki ilki.
            chosen = min(
                _permutations(rest, len(open_roles)),
                key=lambda perm: sum(_gap(p, r) for p, r in zip(perm, open_roles)),
            ) if open_roles else ()
        else:
            chosen, remaining = [], list(rest)
            for role in open_roles:
                pick = min(remaining, key=lambda p: _gap(p, role))
                chosen.append(pick)
                remaining.remove(pick)
        for person, role in zip(chosen, open_roles):
            row[role] = person
            counts[person][role] = counts[person].get(role, 0) + 1
            for other in open_roles:
                expected[person][other] = expected[person].get(other, 0.0) + 1 / len(open_roles)
        rows.append(row)
        day_open_roles.append(open_roles)
    _improve_role_balance(rows, day_open_roles, counts, expected, role_names)
    for row in rows:
        if role_names and row[role_names[0]] != "-":
            first = row[role_names[0]]
            first_role_counts[first] = first_role_counts.get(first, 0) + 1
    return rows, first_role_counts


def _improve_role_balance(rows, day_open_roles, counts, expected, role_names, max_rounds=500):
    """Gün gün dağıtımın kalan dengesizliğini ay bütününe bakarak giderir.

    İki görev (r1, r2) için zincir arar: fazlası olan kişi bir günde r1'i
    yanındakine verir, o kişi başka bir günde r1'i bir sonrakine verir...
    Zincirin sonundaki kişi eksikliği olan biridir; aradakilerin sayısı
    değişmez. Kimin hangi gün nöbetçi olduğu değişmez, yalnız görevler değişir.
    """
    def _diff(person, r1, r2):
        return ((counts[person].get(r1, 0) - expected[person].get(r1, 0.0))
                - (counts[person].get(r2, 0) - expected[person].get(r2, 0.0)))

    def _find_chain(start, r1, r2):
        # Genişlik öncelikli arama: kişi -> (önceki kişi, gün).
        parent = {start: None}
        queue = [start]
        base = _diff(start, r1, r2)
        while queue:
            person = queue.pop(0)
            for day, row in enumerate(rows):
                roles = day_open_roles[day]
                if row.get(r1) != person or r1 not in roles or r2 not in roles:
                    continue
                other = row.get(r2)
                if other in (None, "-") or other in parent:
                    continue
                parent[other] = (person, day)
                if base - _diff(other, r1, r2) > 2 + 1e-9:
                    chain, node = [], other
                    while parent[node] is not None:
                        prev, prev_day = parent[node]
                        chain.append(prev_day)
                        node = prev
                    return chain
                queue.append(other)
        return None

    pairs = [(r1, r2) for r1 in role_names for r2 in role_names if r1 != r2]
    for _ in range(max_rounds):
        improved = False
        for r1, r2 in pairs:
            for start in sorted(counts, key=lambda p: -_diff(p, r1, r2)):
                if _diff(start, r1, r2) <= 1 + 1e-9:
                    break
                chain = _find_chain(start, r1, r2)
                if not chain:
                    continue
                for day in chain:
                    row = rows[day]
                    a, b = row[r1], row[r2]
                    row[r1], row[r2] = b, a
                    counts[a][r1] -= 1
                    counts[a][r2] = counts[a].get(r2, 0) + 1
                    counts[b][r2] -= 1
                    counts[b][r1] = counts[b].get(r1, 0) + 1
                improved = True
                break
            if improved:
                break
        if not improved:
            break


def fixed_role_conflicts(schedule, day_columns, fixed_roles, groups=None):
    """Aynı göreve sabit, yerin kapasitesinden (yuva sayısından; yoksa 1) fazla kişinin birlikte nöbetçi olduğu günler.

    Dönüş: [(sütun, görev, [kişiler]), ...].
    """
    conflicts = []
    if not fixed_roles:
        return conflicts
    capacity = {place: len(slots) for place, slots in groups or []}
    for column in day_columns:
        by_role = {}
        for person in schedule.index[schedule[column]]:
            if person in fixed_roles:
                by_role.setdefault(fixed_roles[person], []).append(person)
        for role, people in by_role.items():
            if len(people) > capacity.get(role, 1):
                conflicts.append((column, role, people))
    return conflicts


def synchronize_changed_role_rows(
    rows_liste,
    previous_schedule,
    current_schedule,
    role_names,
    day_columns,
    day_details,
    fixed_roles=None,
    groups=None,
):
    """Keep role rows aligned with changed schedule columns.

    Existing valid role placements are retained and newly assigned people fill
    open roles. A copied list is returned so it can be saved atomically with
    the current schedule.
    """
    synchronized_rows = [dict(row) for row in (rows_liste or [])]
    for column in changed_schedule_columns(previous_schedule, current_schedule):
        row_index = day_columns.index(column)
        current_row = (
            synchronized_rows[row_index]
            if row_index < len(synchronized_rows)
            else {"Tarih": day_details[column]["full_date"]}
        )
        assigned_people = current_schedule.index[current_schedule[column]].tolist()
        new_row = {"Tarih": current_row.get("Tarih", day_details[column]["full_date"])}
        assigned_in_roles = []
        for role_name in role_names:
            person = current_row.get(role_name, "-")
            if person in assigned_people and person != "-" and person not in assigned_in_roles:
                new_row[role_name] = person
                assigned_in_roles.append(person)
            else:
                new_row[role_name] = "-"
        for person in assigned_people:
            if person not in assigned_in_roles:
                for role_name in role_names:
                    if new_row[role_name] == "-":
                        new_row[role_name] = person
                        break
        new_row = apply_fixed_roles(new_row, role_names, fixed_roles, groups)
        if row_index < len(synchronized_rows):
            synchronized_rows[row_index] = new_row
        else:
            synchronized_rows.append(new_row)
    return synchronized_rows


def assignment_warnings(
    schedule,
    person,
    column,
    columns,
    day_details,
    min_rest,
    person_limits=None,
    preferences=None,
    forbidden_pairs=None,
    people_per_shift=None,
    previous_last_shift=None,
):
    """Bir kişi bir güne atandıktan hemen sonra gösterilecek uyarıları döner.

    ``schedule`` atama yapılmış hâlidir; kişi o gün atanmamışsa liste boştur.
    """
    if (
        person not in schedule.index
        or column not in schedule.columns
        or not bool(schedule.at[person, column])
    ):
        return []

    warnings = []
    day = day_details[column]["day_num"]
    rule = (person_limits or {}).get(person, {})
    if column in rule.get("leave_blocked", ()):
        warnings.append(f"{person}: izin öncesi veya sonrası nöbetsiz gün.")
    min_rest = max(min_rest, rule.get("rest_days", 0))
    if "max_fridays" in rule or rule.get("free_weekends") or rule.get("half"):
        assigned = {c for c in schedule if schedule.at[person, c]}
        warnings.extend(f"{person}: {msg}" for msg in work_rule_issues(assigned, day_details, {**rule, "rest_days": 0}))

    nearby_days = sorted(
        day_details[other]["day_num"]
        for other in columns
        if other != column
        and other in schedule.columns
        and bool(schedule.at[person, other])
        and abs(day_details[other]["day_num"] - day) <= min_rest
    )
    if nearby_days:
        days_text = ", ".join(str(d) for d in nearby_days)
        warnings.append(
            f"{person}: {days_text}. günde de nöbeti var — {min_rest} gün dinlenme kuralına uymuyor."
        )
    previous_day = (previous_last_shift or {}).get(person)
    if previous_day is not None and day - previous_day <= min_rest:
        ago = "son günü" if previous_day == 0 else f"son gününden {-previous_day} gün önce"
        warnings.append(
            f"{person}: önceki ayın {ago} nöbeti var — {min_rest} gün dinlenme kuralına uymuyor."
        )

    max_limit = (person_limits or {}).get(person, {}).get("max", 999)
    total = int(schedule.loc[person].sum())
    if max_limit < 999 and total > max_limit:
        warnings.append(f"{person}: toplam {total} nöbet, en fazla {max_limit} olmalı.")
    sp_cap = special_cap(person_limits, person)
    if sp_cap < 999 and _is_special_day(day_details[column]):
        sp_total = sum(
            1 for other in columns
            if other in schedule.columns and _is_special_day(day_details[other])
            and bool(schedule.at[person, other])
        )
        if sp_total > sp_cap:
            warnings.append(f"{person}: {sp_total} hafta sonu/tatil nöbeti, en fazla {sp_cap} olmalı.")

    if (
        preferences is not None
        and person in preferences.index
        and column in preferences.columns
    ):
        try:
            preference = int(preferences.at[person, column])
        except (TypeError, ValueError):
            preference = 0
        if preference == PREF_LEAVE:
            warnings.append(f"{person}: {day}. gün izinli olarak işaretli.")
        elif preference == PREF_UNAVAILABLE:
            warnings.append(f"{person}: {day}. gün müsait değil olarak işaretli.")
        elif preference == 2:
            warnings.append(f"{person}: {day}. gün kaçınmak istediği gün.")

    others = [p for p in schedule.index[schedule[column]].tolist() if p != person]
    for other in others:
        if tuple(sorted((person, other))) in (forbidden_pairs or set()):
            warnings.append(f"{day}. gün: {person} ve {other} birlikte çalışamaz.")

    if people_per_shift is not None and len(others) + 1 > people_per_shift:
        warnings.append(
            f"{day}. gün: {len(others) + 1} kişi atandı, en fazla {people_per_shift} olmalı."
        )

    return warnings


# "Tarih" liste sütunu; diğerleri Nöbet Yükü tablosunun sütunları (ad çakışınca hesap hata veriyordu).
RESERVED_ROLE_NAMES = ("Tarih", "Toplam", "Hafta sonu", "Cuma", "Tatil", "Limit", "Uygun")


def normalize_role_names(text, count):
    """Görev adlarını virgüllü metinden tam ``count`` tane, benzersiz olarak üretir.

    Aynı ad iki kez yazılınca ("AYB, AYB") ya da bir göreve "Tarih" denince
    satırdaki kişiler birbirinin üzerine yazılıp listeden kayboluyordu.
    Tekrar eden adlar "AYB 2" gibi numaralanır; eksikler GörevN ile tamamlanır.
    Dönüş: (adlar, değiştirilen_adlar)
    """
    raw = [part.strip() for part in (text or "").split(",") if part.strip()]
    names = []
    adjusted = []
    used = set(name.casefold() for name in RESERVED_ROLE_NAMES)

    def _unique(base):
        candidate = base
        number = 2
        while candidate.casefold() in used:
            candidate = f"{base} {number}"
            number += 1
        return candidate

    for name in raw[:count]:
        unique = _unique(name)
        if unique != name:
            adjusted.append((name, unique))
        used.add(unique.casefold())
        names.append(unique)
    index = 1
    while len(names) < count:
        candidate = f"Görev{index}"
        index += 1
        if candidate.casefold() in used:
            continue
        used.add(candidate.casefold())
        names.append(candidate)
    return names, adjusted


MAX_PEOPLE_PER_SHIFT = 12


def normalize_role_places(text):
    """"AYB:5, GYB:2" yazımını görev yerlerine ve nöbet yuvalarına çevirir.

    Yazımda hiç ":" yoksa None döner (eski "AYB, GYB" yazımı normalize_role_names ile
    çalışır). Sayısız yer 1 kişidir. Bir kişilik yer adını aynen korur ("Acil"),
    daha çoğu "AYB 1", "AYB 2"… yuvaları olur. Günlük toplam en çok MAX_PEOPLE_PER_SHIFT.
    Dönüş: {"names": yuvalar, "groups": [(yer, [yuvalar])], "total": toplam, "notes": [uyarılar]}
    """
    if ":" not in (text or ""):
        return None
    notes = []
    places = []
    for part in re.split(r"[,;\n]", text):
        name, _, number = part.partition(":")
        name, number = name.strip(), number.strip()
        if not name:
            continue
        try:
            count = max(1, int(number)) if number else 1
            if number and int(number) < 1:
                notes.append(f"{name}: {number} kişi olamaz, 1 kişi alındı.")
        except ValueError:
            count = 1
            notes.append(f"{name}: '{number}' sayı değil, 1 kişi alındı.")
        places.append([name, count])
    if not places:
        return None
    room = MAX_PEOPLE_PER_SHIFT
    kept = []
    for name, count in places:
        if room <= 0:
            notes.append(f"Günlük toplam en çok {MAX_PEOPLE_PER_SHIFT} kişi: {name} alınmadı.")
            continue
        if count > room:
            notes.append(f"Günlük toplam en çok {MAX_PEOPLE_PER_SHIFT} kişi: {name} {room} kişiye indirildi.")
            count = room
        room -= count
        kept.append((name, count))
    taken = {name.casefold() for name in RESERVED_ROLE_NAMES}

    def _slots_of(place, count):
        return [place] if count == 1 else [f"{place} {i}" for i in range(1, count + 1)]

    groups = []
    for name, count in kept:
        place, number = name, 2
        while any(n.casefold() in taken for n in [place, *_slots_of(place, count)]):
            place = f"{name} {number}"
            number += 1
        taken.update(n.casefold() for n in [place, *_slots_of(place, count)])
        if place != name:
            notes.append(f"Görev yeri adları benzersiz olmalı: {name} → {place}")
        groups.append((place, _slots_of(place, count)))
    names = [slot for _, slots in groups for slot in slots]
    return {"names": names, "groups": groups, "total": len(names), "notes": notes}


def place_of_role(role, groups):
    """Yuvanın ("AYB 2") görev yerini ("AYB") verir; yuvası olmayan ad aynen döner."""
    for place, slots in groups or []:
        if role in slots:
            return place
    return role


def place_values(row, groups):
    """Satırdaki kişileri yer yer toplar: [("AYB", ["Ali", "Can"]), ("GYB", ["Su"])]. Boş yuvalar atlanır."""
    out = []
    for place, slots in groups:
        people = [row.get(slot) for slot in slots if row.get(slot) not in (None, "", "-")]
        if people:
            out.append((place, people))
    return out


def place_table_row(row, groups):
    """Paylaşım tablosu satırı: yuvalar yerde birleşir {"AYB": "Ali, Can", "GYB": "Su"}; boş yer "-"."""
    out = {}
    for place, slots in groups:
        people = [row.get(slot) for slot in slots if row.get(slot) not in (None, "", "-")]
        out[place] = ", ".join(people) if people else row.get(slots[0], "-") if len(slots) == 1 else "-"
    return out


def infer_place_groups(role_names):
    """Yer bilgisi saklanmadığı için ("AYB 1", "AYB 2" …) ardışık numaralı yuvaları yere toplar.

    Kayıtlı çizelgede yalnız sütun adları var; "X 1, X 2, …" diye 1'den ardışık giden iki ya da
    daha çok sütun tek yer ("X") sayılır. Diğer adlar kendi başına bir yerdir.
    """
    roles = list(role_names)
    groups, i = [], 0
    while i < len(roles):
        base, _, number = roles[i].rpartition(" ")
        if base and number == "1":
            run = [roles[i]]
            while i + len(run) < len(roles) and roles[i + len(run)] == f"{base} {len(run) + 1}":
                run.append(roles[i + len(run)])
            if len(run) > 1:
                groups.append((base, run))
                i += len(run)
                continue
        groups.append((roles[i], [roles[i]]))
        i += 1
    return groups


def collapse_place_columns(df, groups):
    """Çok kişilik yerin yuva sütunlarını ("AYB 1…AYB 5") yerin tek toplam sütununa indirir."""
    out = df.copy()
    for place, slots in groups:
        cols = [slot for slot in slots if slot in out.columns]
        if len(slots) > 1 and cols:
            position = out.columns.get_loc(cols[0])
            total = out[cols].sum(axis=1)
            out = out.drop(columns=cols)
            out.insert(position, place, total)
    return out


def detect_renames(old_names, new_names, known=None, aliases=None):
    """Ekip listesinde yeniden adlandırılan kişileri bulur: {eski: yeni}.

    Yalnızca kişi sayısı aynı kaldığında ve aynı sıradaki bir isim, listede
    başka yerde olmayan yeni bir isimle değiştirildiğinde ad değişikliği
    sayılır; ekleme/çıkarma/sıra değişikliği ad değişikliği değildir.

    ``known`` ekipte daha önce görülmüş (ya da saklı) isimlerdir. Satırlar
    tek tek değiştirilirken (ör. sıra değiştirme) bir isim bir an listeden
    düşüp sonra başka satıra yazılır; bu, ad değişikliği sanılınca bir
    kişinin nöbetleri başka birine geçiyordu. Bilinen bir isme geçiş yalnızca
    önceki adına geri dönüşse (``aliases[yeni] == eski``) ad değişikliğidir.
    """
    old_names = list(old_names or [])
    new_names = list(new_names or [])
    if not old_names or len(old_names) != len(new_names):
        return {}
    known = set(known or ())
    aliases = aliases or {}
    renames = {}
    old_set, new_set = set(old_names), set(new_names)
    for old, new in zip(old_names, new_names):
        if old == new:
            continue
        if old in new_set or new in old_set:
            return {}
        if new in known and aliases.get(new) != old:
            return {}
        renames[old] = new
    return renames


def rename_people_in_rows(rows, renames):
    """Görev satırlarındaki isimleri yeni adlarına çevirir."""
    if not rows or not renames:
        return rows
    return [
        {key: (renames.get(value, value) if key != "Tarih" else value) for key, value in row.items()}
        for row in rows
    ]


def align_rows_to_roles(rows, old_roles, new_roles, schedule, day_columns, day_details):
    """Görev satırlarını yeni görev düzenine taşır ve çizelgeyle eşitler.

    Görev adları ya da nöbet başına kişi sayısı değiştikten sonra eski bir ay
    açılınca (ya da geri alınınca) satırlar eski düzende kalıyordu; yeni görev
    sütunu olmadığı için ikinci nöbetçi listede görünmüyordu. Kişiler sırayla
    yeni görevlere taşınır, eksikler boş görevlere eklenir.
    """
    old_roles = list(old_roles or [])
    remapped = []
    for row in rows or []:
        new_row = {"Tarih": row.get("Tarih", "")}
        for index, role in enumerate(new_roles):
            new_row[role] = row.get(old_roles[index], "-") if index < len(old_roles) else "-"
        # Kaldırılan görevlerdeki kişiler boş kalan görevlere geçer.
        for old_role in old_roles[len(new_roles):]:
            person = row.get(old_role, "-")
            if person in (None, "", "-") or person in new_row.values():
                continue
            for role in new_roles:
                if new_row[role] in (None, "", "-"):
                    new_row[role] = person
                    break
        remapped.append(new_row)
    return synchronize_changed_role_rows(remapped, None, schedule, list(new_roles), day_columns, day_details)


def drop_unknown_people_from_rows(rows, people):
    """Ekipte olmayan isimleri görev satırlarından "-" ile siler."""
    if not rows:
        return rows
    people = set(people)
    return [
        {
            key: (value if key == "Tarih" or value in people or value in (None, "", "-") else "-")
            for key, value in row.items()
        }
        for row in rows
    ]


def record_renames(aliases, renames):
    """Ad değişikliklerini {eski_ad: güncel_ad} sözlüğüne işler.

    Diğer aylar veritabanında eski adla kalır; açılırken bu sözlükle güncel
    ada çevrilir. Zincirler (A→B, B→C) tek adıma indirilir, geri dönüş
    (A→B, B→A) eski kaydı siler.
    """
    aliases = dict(aliases or {})
    for old, new in (renames or {}).items():
        if old == new:
            continue
        aliases.pop(new, None)
        for key, value in list(aliases.items()):
            if value == old:
                aliases[key] = new
        aliases[old] = new
    return {key: value for key, value in aliases.items() if key != value}


def resolve_alias(name, aliases, team):
    """Kayıttaki eski adı ekipteki güncel adına çevirir.

    Ekipte zaten olan bir isim (ör. eski adı alan yeni biri) değişmez; güncel
    adı ekipte olmayan eski adlar da olduğu gibi kalır.
    """
    if name in team or not aliases:
        return name
    seen = set()
    current = name
    while current in aliases and current not in seen:
        seen.add(current)
        current = aliases[current]
    return current if current in team else name


def _alias_map(names, aliases, team):
    """Kayıttaki isimler için {eski: yeni}; aynı kişiye iki kayıt düşerse dokunmaz."""
    names = list(names)
    mapping = {}
    for name in names:
        target = resolve_alias(name, aliases, team)
        if target != name and target not in names and target not in mapping.values():
            mapping[name] = target
    return mapping


def _clean_hidden(value):
    """Kayıttaki saklı kişileri doğrular: {kişi: {"shifts": [gün], "prefs": {"gün": kod}}}."""
    cleaned = {}
    if not isinstance(value, dict):
        return cleaned
    for person, data in value.items():
        if not isinstance(person, str) or not isinstance(data, dict):
            continue
        shifts = sorted({
            day for day in data.get("shifts", [])
            if isinstance(day, int) and not isinstance(day, bool) and 1 <= day <= 31
        })
        prefs = {}
        raw_prefs = data.get("prefs", {})
        if isinstance(raw_prefs, dict):
            for day, code in raw_prefs.items():
                if (
                    str(day).isdecimal() and 1 <= int(day) <= 31
                    and isinstance(code, int) and not isinstance(code, bool) and 1 <= code <= MAX_PREF_CODE
                ):
                    prefs[str(int(day))] = code
        if shifts or prefs:
            cleaned[person] = {"shifts": shifts, "prefs": prefs}
    return cleaned


def stash_removed_people(hidden, schedule, preferences, team):
    """Ekipten çıkan kişilerin bu aydaki nöbet ve tercihlerini saklar.

    Eskiden ekipten silinen (ya da virgülü bozulan) bir ismin nöbetleri
    hemen kaydedilip kalıcı olarak kayboluyordu. Saklanan veri gün
    numarasıyla tutulur; isim ekibe geri yazılınca ``take_back_people``
    ile geri gelir. Dönüş: (saklananlar, bu çağrıda saklanan kişiler).
    """
    hidden = {person: dict(data) for person, data in (hidden or {}).items()}
    stashed = []
    if schedule is None:
        return hidden, stashed
    team = set(team)
    for person in schedule.index:
        if person in team:
            continue
        shifts = sorted(
            _column_day(column) for column in schedule.columns
            if _column_day(column) is not None and bool(schedule.at[person, column])
        )
        prefs = {}
        if preferences is not None and person in preferences.index:
            for column in preferences.columns:
                day = _column_day(column)
                try:
                    code = int(preferences.at[person, column])
                except (TypeError, ValueError):
                    continue
                if day is not None and 1 <= code <= MAX_PREF_CODE:
                    prefs[str(day)] = code
        if shifts or prefs:
            hidden[person] = {"shifts": shifts, "prefs": prefs}
            stashed.append(person)
    return hidden, stashed


def take_back_people(hidden, schedule, preferences, team):
    """Ekibe geri yazılan kişilerin saklı nöbet ve tercihlerini geri koyar.

    ``schedule`` ve ``preferences`` yerinde güncellenir.
    Dönüş: (kalan saklılar, geri gelen kişiler).
    """
    hidden = dict(hidden or {})
    returned = []
    if schedule is None:
        return hidden, returned
    day_to_column = {_column_day(column): column for column in schedule.columns}
    for person in team:
        if person not in hidden or person not in schedule.index:
            continue
        data = hidden.pop(person)
        for day in data.get("shifts", []):
            column = day_to_column.get(day)
            if column is not None:
                schedule.at[person, column] = True
        if preferences is not None and person in preferences.index:
            for day, code in data.get("prefs", {}).items():
                column = day_to_column.get(int(day))
                if column is not None and column in preferences.columns:
                    preferences.at[person, column] = int(code)
        returned.append(person)
    return hidden, returned


def update_locked_cells(locked, cells_now_assigned, cells_now_free):
    """Elle atanan hücreleri sabitler, elle kaldırılanların sabitliğini siler."""
    updated = set(locked or ())
    updated |= set(cells_now_assigned)
    updated -= set(cells_now_free)
    return updated


def active_locks(locked, schedule):
    """Hâlâ atanmış olan sabit hücreler (ekipten çıkan/kaldırılanlar düşer)."""
    return {
        (person, column) for person, column in (locked or ())
        if person in schedule.index and column in schedule.columns
        and bool(schedule.at[person, column])
    }


def locks_to_json(locked):
    return sorted([person, column] for person, column in (locked or ()))


def locks_from_saved(saved_locks, saved_day_by_column, gun_detaylari, team):
    """Kayıttaki [kişi, sütun] listesini bu ayın sütunlarına eşler."""
    day_to_column = {details["day_num"]: column for column, details in gun_detaylari.items()}
    restored = set()
    for item in saved_locks or ():
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        person, saved_column = item
        day = saved_day_by_column.get(saved_column, _column_day(saved_column))
        column = day_to_column.get(day)
        if person in team and column is not None:
            restored.add((person, column))
    return restored


def find_person_role(rows_liste, role_names, day_index, person):
    """Return the role assigned to a person on a schedule day, if any."""
    if not rows_liste or day_index < 0 or day_index >= len(rows_liste):
        return None

    row = rows_liste[day_index]
    if not isinstance(row, dict):
        return None

    return next(
        (role_name for role_name in (role_names or []) if row.get(role_name) == person),
        None,
    )


def build_limit_violation_messages(schedule, names, person_limits, special_columns=None):
    """Return the user-facing messages for personal shift-limit violations.

    ``special_columns`` (hafta sonu/tatil sütunları) verilirse hafta sonu
    sınırı da denetlenir.
    """
    messages = []
    special_columns = [c for c in (special_columns or ()) if c in schedule.columns]
    for name in names:
        limits = person_limits.get(name, {})
        min_limit = limits.get("min", 0)
        max_limit = limits.get("max", 999)
        total = int(schedule.loc[name].sum())
        if min_limit > 0 and total < min_limit:
            messages.append(
                f"🔻 **{name}**: Min {min_limit} nöbet gerekli, şu an {total} atanmış."
            )
        if max_limit < 999 and total > max_limit:
            messages.append(
                f"🔺 **{name}**: Max {max_limit} nöbet aşıldı, şu an {total} atanmış."
            )
        sp_cap = limits.get("max_special", 999)
        if sp_cap < 999 and special_columns:
            sp_total = int(schedule.loc[name, special_columns].sum())
            if sp_total > sp_cap:
                messages.append(
                    f"🔺 **{name}**: En fazla {sp_cap} hafta sonu/tatil nöbeti, şu an {sp_total} atanmış."
                )
    return messages


def undo_history_state(session_state, current_snapshot):
    """Move the current state to redo history and return the undo snapshot."""
    if not session_state.get("undo_history"):
        return None
    session_state.setdefault("redo_history", []).append(current_snapshot)
    return session_state["undo_history"].pop()


def redo_history_state(session_state, current_snapshot):
    """Move the current state to undo history and return the redo snapshot."""
    if not session_state.get("redo_history"):
        return None
    session_state.setdefault("undo_history", []).append(current_snapshot)
    return session_state["redo_history"].pop()


def update_persistence_feedback(session_state, saved, error_message=None):
    """Keep database persistence feedback visible across a Streamlit rerun."""
    if saved:
        session_state["auto_save_failed"] = False
        session_state.pop("persistence_error", None)
        return None

    message = error_message or "❌ Çizelge kaydedilemedi. Veritabanı bağlantısını kontrol edin."
    session_state["auto_save_failed"] = True
    session_state["persistence_error"] = message
    return message


def restore_auto_saved_schedule(
    session_state,
    load_schedule_fn,
    schedule_name,
    yil,
    ay,
    isimler,
    sutunlar,
    gun_detaylari,
    role_names=None,
    on_error=None,
    aliases=None,
):
    """Otomatik kaydı session state'e geri yükler; başarısız olursa state'e dokunmaz.

    ``on_error`` yalnızca yükleyici bir istisna oluşturduğunda çağrılır. Böylece
    veritabanında henüz otomatik kayıt bulunmaması ile gerçek bir DB hatası
    birbirinden ayrılabilir.

    ``aliases`` ({eski_ad: güncel_ad}) ile kayıttaki eski adlar güncel ekibe
    eşlenir. Ekipte olmayan kişilerin verisi silinmez, ``hidden_people``
    içinde saklanır.
    """
    try:
        loaded = load_schedule_fn(schedule_name, yil, ay)
    except Exception as exc:
        if on_error is not None:
            on_error(exc)
        return False

    if not isinstance(loaded, tuple) or len(loaded) < 4:
        return False

    _, saved_schedule, saved_preferences, saved_settings = loaded[:4]
    saved_rows = loaded[4] if len(loaded) > 4 else None
    if saved_schedule is None or saved_schedule.empty:
        return False
    # Eksik hücre (NaN) bool'a çevrilince True olurdu; atanmamış say.
    saved_schedule = as_bool_frame(saved_schedule)

    # Ad değişikliğinden önceki kayıtlar eski adla durur; güncel ada çevir.
    renames = _alias_map(saved_schedule.index, aliases, isimler)
    saved_hidden = _clean_hidden(saved_settings.get("hidden")) if isinstance(saved_settings, dict) else {}
    if renames:
        saved_schedule = saved_schedule.rename(index=renames)
        if saved_preferences is not None:
            saved_preferences = saved_preferences.rename(index=renames)
        if saved_rows:
            saved_rows = rename_people_in_rows(saved_rows, renames)
        if isinstance(saved_settings, dict) and saved_settings.get("locked"):
            saved_settings = dict(saved_settings)
            saved_settings["locked"] = [
                [renames.get(item[0], item[0]), item[1]]
                for item in saved_settings["locked"]
                if isinstance(item, (list, tuple)) and len(item) == 2
            ]
    # Saklı kişi o ayda kendi satırı olan birine eşlenmez: ikisi aynı ayda
    # ayrı kişilerdi (eski, hatalı bir takma ad saklı nöbeti başkasına veriyordu).
    hidden_renames = {
        person: target
        for person, target in _alias_map(saved_hidden, aliases, isimler).items()
        if target not in saved_schedule.index
    }
    saved_hidden = {hidden_renames.get(person, person): data for person, data in saved_hidden.items()}

    restored_schedule = pd.DataFrame(False, index=isimler, columns=sutunlar)
    saved_days = {}
    for saved_column in saved_schedule.columns:
        try:
            saved_days[int(str(saved_column).split()[0])] = saved_column
        except (ValueError, IndexError):
            continue

    for person in isimler:
        if person not in saved_schedule.index:
            continue
        for column in sutunlar:
            saved_column = saved_days.get(gun_detaylari[column]["day_num"])
            if saved_column is not None:
                try:
                    restored_schedule.at[person, column] = bool(saved_schedule.at[person, saved_column])
                except Exception:
                    continue

    session_state["schedule_bool"] = restored_schedule
    if isinstance(saved_settings, dict) and saved_settings.get("locked"):
        session_state["locked_cells"] = active_locks(
            locks_from_saved(
                saved_settings["locked"],
                {column: day for day, column in saved_days.items()},
                gun_detaylari,
                isimler,
            ),
            restored_schedule,
        )

    restored_rows = None
    if saved_rows:
        saved_rows_by_day = {}
        for saved_row in saved_rows:
            try:
                saved_day = int(str(saved_row.get("Tarih", "")).split(".")[0])
            except (ValueError, TypeError, IndexError):
                continue
            saved_rows_by_day[saved_day] = dict(saved_row)

        if saved_rows_by_day:
            restored_rows = []
            for column in sutunlar:
                saved_row = saved_rows_by_day.get(gun_detaylari[column]["day_num"])
                if saved_row is None:
                    restored_rows = None
                    break
                saved_row["Tarih"] = gun_detaylari[column].get(
                    "full_date", saved_row.get("Tarih", "")
                )
                restored_rows.append(saved_row)
            # Ekipten çıkarılan kişiler listede kalmasın.
            if restored_rows:
                restored_rows = drop_unknown_people_from_rows(restored_rows, isimler)

    if restored_rows:
        restored_role_names = []
        for restored_row in restored_rows:
            for restored_role_name in restored_row:
                if (
                    restored_role_name != "Tarih"
                    and restored_role_name not in restored_role_names
                ):
                    restored_role_names.append(restored_role_name)
        active_role_names = role_names or restored_role_names
        if list(restored_role_names) != list(active_role_names):
            # Kayıt eski görev düzeniyle yapılmış: satırları güncel görevlere taşı.
            restored_rows = align_rows_to_roles(
                restored_rows, restored_role_names, active_role_names,
                restored_schedule, sutunlar, gun_detaylari,
            )
            restored_role_names = list(active_role_names)
        session_state["cached_rows_liste"] = restored_rows
        session_state["cached_role_names"] = restored_role_names or active_role_names
        session_state["cached_key"] = (
            yil, ay, tuple(isimler), tuple(sutunlar), tuple(active_role_names)
        )
        session_state["cached_role_schedule"] = restored_schedule.copy(deep=True)
        session_state["should_regenerate_assignments"] = False
    else:
        # Legacy schedules do not contain role rows; regenerate them normally.
        session_state["should_regenerate_assignments"] = True

    if saved_preferences is not None:
        restored_preferences = pd.DataFrame(0, index=isimler, columns=sutunlar)
        for person in isimler:
            if person not in saved_preferences.index:
                continue
            for column in sutunlar:
                saved_column = saved_days.get(gun_detaylari[column]["day_num"])
                if saved_column is not None and saved_column in saved_preferences.columns:
                    try:
                        restored_preferences.at[person, column] = int(
                            saved_preferences.at[person, saved_column]
                        )
                    except Exception:
                        continue
        session_state["pref_df"] = restored_preferences

    # Ekipte olmayanların verisi silinmesin: saklanır, ekibe dönünce geri gelir.
    hidden, _ = stash_removed_people(saved_hidden, saved_schedule, saved_preferences, isimler)
    if session_state.get("pref_df") is None and any(
        hidden.get(person, {}).get("prefs") for person in isimler
    ):
        session_state["pref_df"] = pd.DataFrame(0, index=isimler, columns=sutunlar)
    hidden, returned = take_back_people(
        hidden, restored_schedule, session_state.get("pref_df"), isimler
    )
    session_state["hidden_people"] = hidden
    if returned and not session_state.get("should_regenerate_assignments"):
        # Geri gelen kişiler görev satırlarına yerleşsin.
        session_state["cached_role_schedule"] = None

    return True


# Kalıcı ayar adı -> (session_state anahtarı, doğrulayıcı)
def _int_in(low, high):
    def _check(value):
        if isinstance(value, bool):
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if low <= number <= high and number == value else None
    return _check


def _text(value):
    return value if isinstance(value, str) else None


def _period_texts(value):
    """{"2026-10": "29", ...} biçimindeki aylık metinleri doğrular."""
    if not isinstance(value, dict):
        return None
    cleaned = {
        key: text for key, text in value.items()
        if isinstance(key, str) and re.fullmatch(r"\d{4}-\d{2}", key) and isinstance(text, str)
    }
    return cleaned


def _period_fixed_roles(value):
    """{"2026-10": {kişi: görev}, ...} biçimindeki aylık sabit görev yerlerini doğrular."""
    if not isinstance(value, dict):
        return None
    return {
        key: _fixed_roles(roles) or {} for key, roles in value.items()
        if isinstance(key, str) and re.fullmatch(r"\d{4}-\d{2}", key)
    }


def _period_list(value):
    """["2026-09", ...] biçimindeki ay listesini doğrular."""
    if not isinstance(value, list):
        return None
    return sorted({key for key in value if isinstance(key, str) and re.fullmatch(r"\d{4}-\d{2}", key)})


def _telafi_devri(value):
    """Ertesi aya devredilen telafileri doğrular: [{"donem": "2026-11", "cikan": "Ali", "yedek": "Ece"}]."""
    if not isinstance(value, list):
        return None
    kayitlar = []
    for item in value:
        if not isinstance(item, dict):
            continue
        donem, cikan, yedek = item.get("donem"), item.get("cikan"), item.get("yedek")
        if (isinstance(donem, str) and re.fullmatch(r"\d{4}-\d{2}", donem)
                and all(isinstance(x, str) and 0 < len(x) <= 100 for x in (cikan, yedek))):
            kayitlar.append({"donem": donem, "cikan": cikan, "yedek": yedek})
    return kayitlar[-20:]


def _bool(value):
    return value if isinstance(value, bool) else None


def _non_negative_float(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _aliases(value):
    """{eski_ad: güncel_ad} biçimindeki ad değişikliği kayıtlarını doğrular."""
    if not isinstance(value, dict):
        return None
    return {
        old: new for old, new in value.items()
        if isinstance(old, str) and isinstance(new, str) and old and new and old != new
    }


def leave_buffers(rules, prefs, details, adjacent, aliases, previous, following):
    """Return protected cells and conflicts beyond this month, without editing leave or payroll.

    adjacent holds (day offset, month length, JSON) entries for neighboring drafts and publications.
    """
    active = {p: r for p, r in rules.items() if r.get("before_leave") or r.get("after_leave")}
    if not active:
        return {}, []
    days = {v["day_num"]: c for c, v in details.items()}
    leaves = {p: {d for d, c in days.items() if p in prefs.index and c in prefs and prefs.at[p, c] == PREF_LEAVE}
              for p in active}
    errors = []
    for offset, size, raw in adjacent:
        if not raw:
            continue
        try:
            data = json.loads(raw)
            for col, values in data.items():
                day = _column_day(col)
                if day is None or not 1 <= day <= size:
                    raise ValueError
                for person, code in values.items():
                    name = resolve_alias(person, aliases, prefs.index)
                    if name in active and int(code) == PREF_LEAVE:
                        leaves[name].add(offset + day)
        except (TypeError, AttributeError, ValueError):
            errors.append("Komşu ay izinleri okunamadı. İzin çevresindeki nöbetler doğrulanamadı.")
    blocked = {}
    for p, rule in active.items():
        before, after = rule.get("before_leave", 0), rule.get("after_leave", 0)
        for day in sorted(leaves[p]):
            for d in range(day - before, day + after + 1):
                if d in days and d not in leaves[p]:
                    blocked[p, days[d]] = "izin öncesi" if d < day else "izin sonrası"
            if day not in days:
                continue
            if p in previous and day - previous[p] <= before:
                errors.append(f"{p} · Önceki ayın son nöbeti izin öncesi {before} günlük sınıra giriyor.")
            if p in following and len(days) + following[p] - day <= after:
                errors.append(f"{p} · Sonraki ayın ilk nöbeti izin sonrası {after} günlük sınıra giriyor.")
    return blocked, list(dict.fromkeys(errors))


def _work_rules(value):
    if not isinstance(value, dict):
        return None
    bounds = {"max_fridays": (0, 5), "free_weekends": (1, 5), "rest_days": (1, 7),
              "before_leave": (1, 7), "after_leave": (1, 7), "half": (1, 2)}
    valid = {}
    for person, entry in value.items():
        if not isinstance(person, str) or not person.strip() or not isinstance(entry, dict):
            continue
        rule = {k: entry[k] for k, (lo, hi) in bounds.items()
                if type(entry.get(k)) is int and lo <= entry[k] <= hi}
        # A valid mandatory limit always wins over an inconsistent duplicate.
        for k, (lo, hi) in bounds.items():
            key = "soft_" + k
            if k not in rule and type(entry.get(key)) is int and lo <= entry[key] <= hi:
                rule[key] = entry[key]
        if rule:
            valid[person] = rule
    return valid


def _weekly_rules(value):
    if not isinstance(value, dict):
        return None
    return {name: codes for name, codes in value.items()
            if isinstance(name, str) and name.strip() and isinstance(codes, list)
            and len(codes) == 7 and all(type(v) is int and v in (0, 1, 2, 4) for v in codes)
            and any(codes)}


def _share_pins(value):
    """{kişi: "tuz$özet"} biçimindeki paylaşım PIN özetlerini doğrular (PIN'in kendisi saklanmaz)."""
    if not isinstance(value, dict):
        return None
    return {
        person: digest for person, digest in value.items()
        if isinstance(person, str) and person and isinstance(digest, str)
        and re.fullmatch(r"[0-9a-f]{32}\$[0-9a-f]{64}", digest)
    }


def _fixed_roles(value):
    """{kişi: görev} biçimindeki sabit görev yerlerini doğrular."""
    if not isinstance(value, dict):
        return None
    return {
        person: role for person, role in value.items()
        if isinstance(person, str) and isinstance(role, str) and person and role
    }


# Yıl seçimi aralığı (eskiden 2030'da bitiyordu; Aralık 2030'da varsayılan
# "gelecek ay" 2031 olacağı için uygulama açılmazdı).
YEAR_MIN = 2024
YEAR_MAX = 2100

APP_SETTINGS_FIELDS = {
    "team": ("isimler_text", _text),
    "year": ("yil_val", _int_in(YEAR_MIN, YEAR_MAX)),
    "month": ("ay_val", _int_in(1, 12)),
    "people_per_shift": ("kisi_sayisi_val", _int_in(1, MAX_PEOPLE_PER_SHIFT)),
    "rest_days": ("min_bosluk_val", _int_in(0, 3)),
    "holidays_by_period": ("holidays_by_period", _period_texts),
    "hourly_rate": ("nobet_ucreti_val", _non_negative_float),
    "title": ("unvan_val", lambda value: _unvan(value)),
    "risky_unit": ("riskli_birim_val", _bool),
    "hourly_rate_source": ("nobet_ucreti_kaynak", _text),
    "role_names": ("role_names_text", _text),
    "forbidden_pairs": ("forbidden_pairs_text", _text),
    "fixed_roles": ("fixed_roles", _fixed_roles),
    "forbidden_by_period": ("forbidden_by_period", _period_texts),
    "together_by_period": ("together_by_period", _period_texts),
    "fixed_roles_by_period": ("fixed_roles_by_period", _period_fixed_roles),
    "together_pairs": ("together_pairs_text", _text),
    "limits": ("limits_text", _text),
    "limits_by_period": ("limits_by_period", _period_texts),
    "balance_history": ("balance_history", _bool),
    "name_aliases": ("name_aliases", _aliases),
    "last_backup": ("last_backup_at", _text),
    "open_months": ("open_months", _period_list),
    "carried_backups": ("telafi_devir", _telafi_devri),
    "personnel": ("personel_text", _text),
    "place_rules": ("place_rules", _place_rules),
    "work_rules": ("work_rules", _work_rules),
    "weekly_rules": ("weekly_rules", _weekly_rules),
    "share_pins": ("share_pins", _share_pins),
}


def apply_app_settings(session_state, settings):
    """Kayıtlı ayarları session state'e yazar; geçersiz değerleri atlar."""
    if not isinstance(settings, dict):
        return
    for name, (state_key, check) in APP_SETTINGS_FIELDS.items():
        if name in settings:
            value = check(settings[name])
            if value is not None:
                session_state[state_key] = value
    # Aya özel kısıtlarda "son işlenen ay" unutulur: açık ayın kaydı yeniden okunur,
    # başka ayın metni onun üzerine yazılmaz (nobet_ekip.constraints_for_period).
    session_state.pop("limits_period", None)


def collect_app_settings(session_state):
    """Session state'teki güncel ayarları kaydedilecek sözlüğe çevirir."""
    settings = {
        name: session_state.get(state_key)
        for name, (state_key, _check) in APP_SETTINGS_FIELDS.items()
        if session_state.get(state_key) is not None
    }
    # Derin kopya: iç içe sözlükler (aylık tatiller) sonradan değişince
    # "son kaydedilen" kopya da değişip kaydı engellemesin.
    return json.loads(json.dumps(settings, ensure_ascii=False))


# Ayar çakışması uyarısında hangi ayarın farklı olduğunu söylemek için.
SETTINGS_FIELD_LABELS = {
    "team": "ekip", "year": "yıl", "month": "ay", "people_per_shift": "nöbet başına kişi",
    "rest_days": "dinlenme", "holidays_by_period": "tatiller", "hourly_rate": "saat ücreti",
    "title": "ünvan", "risky_unit": "riskli birim", "hourly_rate_source": "ücret kaynağı",
    "role_names": "görev yerleri", "forbidden_pairs": "birlikte çalışamayan",
    "fixed_roles": "sabit görev yeri", "together_pairs": "birlikte çalışmak isteyen",
    "limits": "nöbet sınırları", "limits_by_period": "aylık nöbet sınırları",
    "forbidden_by_period": "aylık yasak çiftler", "together_by_period": "aylık birlikte çalışacaklar",
    "fixed_roles_by_period": "aylık sabit görev yerleri", "balance_history": "önceki aylarla dengele",
    "name_aliases": "ad değişiklikleri", "last_backup": "son yedek",
    "open_months": "açılan aylar", "carried_backups": "devreden telafi", "personnel": "personel listesi",
    "place_rules": "tarihli görev yerleri",
    "work_rules": "kişisel nöbet sınırları",
    "weekly_rules": "haftalık çalışma kuralları",
    "share_pins": "paylaşım PIN'leri",
}


def settings_difference_labels(mine, theirs):
    """İki ayar kaydında farklı olan alanların adları (uyarı metni için)."""
    mine, theirs = mine or {}, theirs or {}
    return [
        SETTINGS_FIELD_LABELS.get(key, key)
        for key in sorted(set(mine) | set(theirs))
        if mine.get(key) != theirs.get(key)
    ]


def device_label(user_agent):
    """Tarayıcı bilgisinden kısa cihaz adı: "iPhone · Safari", "Mac · Chrome"."""
    ua = str(user_agent or "")
    device = next((name for key, name in (
        ("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
        ("Macintosh", "Mac"), ("Windows", "Windows"), ("Linux", "Linux"),
    ) if key in ua), "Bilinmeyen cihaz")
    browser = next((name for key, name in (
        ("Edg/", "Edge"), ("CriOS", "Chrome"), ("FxiOS", "Firefox"), ("Firefox/", "Firefox"),
        ("Chrome/", "Chrome"), ("Safari/", "Safari"),
    ) if key in ua), "")
    if device in ("iPhone", "iPad") and "Safari/" not in ua and not browser:
        browser = "Ana Ekran uygulaması"
    return f"{device} · {browser}" if browser else device


def writer_tag(user_agent, session_id):
    """Kaydı yapan oturumun etiketi (veritabanına yazılır, en çok 200 karakter)."""
    return f"{device_label(user_agent)} · oturum {str(session_id or '?')[:6]}"[:200]


def conflict_writer_text(writer, saved_at, own_tag):
    """Çakışma uyarısına eklenen "son kaydı kim yaptı" cümlesi."""
    if not writer:
        return ""
    when = ""
    if saved_at is not None:
        try:
            if saved_at.tzinfo is None:  # saat dilimi bilinmiyorsa UTC sayılır
                saved_at = saved_at.replace(tzinfo=timezone.utc)
            when = " " + saved_at.astimezone(TR_TZ).strftime("%H:%M")
        except (AttributeError, ValueError, TypeError):
            when = ""
    same = " (bu cihaz, başka bir sekme ya da pencere)" if writer.split(" · oturum")[0] == own_tag.split(" · oturum")[0] else ""
    return f" Son kaydı yapan: {writer}{when}{same}. Bu sekme: {own_tag}."


# Son bakılan ay her sekmenin kendisine aittir; başka sekmenin ayı bu sekmeye alınmaz.
SETTINGS_VIEW_KEYS = ("year", "month")

# Aya özel kısıtlar: üst düzey anahtar -> aylık kayıt anahtarı. Üst düzey anahtar o an
# bakılan ayın kopyasıdır; iki cihaz farklı aylara bakınca kendiliğinden ayrışır.
PERIODIC_SETTINGS = {
    "limits": "limits_by_period",
    "forbidden_pairs": "forbidden_by_period",
    "together_pairs": "together_by_period",
    "fixed_roles": "fixed_roles_by_period",
}


def _merge_period_records(base, mine, theirs):
    """Aylık kayıtları ay ay üç yönlü birleştirir; aynı ayı iki taraf farklı değiştirdiyse None."""
    if not all(isinstance(side, dict) for side in (base, mine, theirs)):
        return None
    merged = {}
    for period in set(base) | set(mine) | set(theirs):
        mine_changed = mine.get(period) != base.get(period)
        theirs_changed = theirs.get(period) != base.get(period)
        if mine_changed and theirs_changed and mine.get(period) != theirs.get(period):
            return None
        source = mine if mine_changed else theirs
        if period in source:
            merged[period] = source[period]
    return merged


def merge_app_settings(base, mine, theirs):
    """Ayar kaydı çakışınca iki oturumun değişikliklerini alan alan birleştirir.

    ``base``: bu oturumun son bildiği kayıt, ``mine``: bu oturumun şimdiki
    ayarları, ``theirs``: veritabanındaki güncel kayıt. Aynı alanı iki taraf
    farklı değiştirdiyse None döner (gerçek çakışma). Değilse (birleşik
    ayarlar, bu oturuma alınacak alanlar) döner.
    """
    if not isinstance(base, dict) or not isinstance(theirs, dict):
        return None
    mine = mine or {}
    keys = set(base) | set(mine) | set(theirs)
    mine_changed = {key for key in keys if mine.get(key) != base.get(key)}
    theirs_changed = {key for key in keys if theirs.get(key) != base.get(key)}
    # Aylık kayıtları iki taraf da değiştirdiyse ay ay birleştirilir; ay çakışmıyorsa
    # kayıt ve onun üst düzey kopyası çakışma sayılmaz (kopya bu oturumun ayıdır).
    period_merged = {}
    for top, by_key in PERIODIC_SETTINGS.items():
        if by_key in mine_changed & theirs_changed and mine.get(by_key) != theirs.get(by_key):
            records = _merge_period_records(base.get(by_key), mine.get(by_key), theirs.get(by_key))
            if records is not None:
                period_merged[by_key] = records
    resolved = set(period_merged) | {top for top, by_key in PERIODIC_SETTINGS.items() if by_key in period_merged}
    if any(
        mine.get(key) != theirs.get(key)
        for key in (mine_changed & theirs_changed) - set(SETTINGS_VIEW_KEYS) - resolved
    ):
        return None
    merged = {}
    for key in keys:
        source = mine if key in mine_changed or key in SETTINGS_VIEW_KEYS else theirs
        if key in source:
            merged[key] = source[key]
    merged.update(period_merged)
    # Aylık kayıtları ve üst düzey kopyalarını oturuma adopt_period_records alır; bunlar
    # ayrıca bildirilmez (yoksa yalnız başka aya bakan cihaz öbürünün kaydını durdururdu).
    periodic = {
        key for top, by_key in PERIODIC_SETTINGS.items() if isinstance(merged.get(by_key), dict)
        for key in (top, by_key)
    }
    adopt = {
        key: merged[key] for key in theirs_changed - mine_changed - set(SETTINGS_VIEW_KEYS) - periodic
        if key in merged
    }
    return merged, adopt


PENDING_PREFS_KEY = "nobet_bekleyen_tercihler"


def pending_prefs_payload(owner, yil, ay, version, preferences):
    """Kaydedilmemiş tercihler için tarayıcıda saklanacak metin.

    ``version``: ayın veritabanındaki son bilinen sürümü; geri yüklerken
    arada başka bir kayıt olup olmadığını anlamak için.
    """
    return json.dumps({
        "owner": owner or "",
        "period": period_key(yil, ay),
        "version": version,
        "columns": [str(column) for column in preferences.columns],
        "prefs": {
            str(person): [int(value) for value in preferences.loc[person].tolist()]
            for person in preferences.index
        },
    }, ensure_ascii=False)


def is_pending_prefs_for(raw, owner, yil, ay):
    """Tarayıcıdaki bekleyen tercihler bu kullanıcının bu ayına mı ait?"""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and data.get("owner") == (owner or "")
        and data.get("period") == period_key(yil, ay)
    )


def apply_pending_prefs(raw, owner, yil, ay, version, preferences):
    """Tarayıcıdaki kaydedilmemiş tercihleri ``preferences``'a uygular.

    Kayıt bu kullanıcıya ve aya aitse ve ay o zamandan beri başka yerde
    kaydedilmediyse (sürüm aynı) yeni tablo döner; değilse None. Ekipten
    çıkmış kişiler ve artık olmayan günler atlanır.
    """
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        if (
            not isinstance(data, dict)
            or data.get("owner") != (owner or "")
            or data.get("period") != period_key(yil, ay)
            or data.get("version") != version
        ):
            return None
        columns = [str(column) for column in data["columns"]]
        result = preferences.copy()
        changed = False
        for person, codes in data["prefs"].items():
            if person not in result.index or len(codes) != len(columns):
                continue
            for column, code in zip(columns, codes):
                code = int(code)
                if column in result.columns and 0 <= code <= MAX_PREF_CODE and result.at[person, column] != code:
                    result.at[person, column] = code
                    changed = True
    except (TypeError, ValueError, KeyError):
        return None
    return result if changed else None


def persistence_fingerprint(schedule, preferences, rows, locked=None, hidden=None):
    """Veritabanına yazılan anlık görüntünün (çizelge+tercih+roller+sabitler+saklılar) kimliği."""
    parts = [
        schedule_fingerprint(schedule) if schedule is not None else "-",
        schedule_fingerprint(preferences) if preferences is not None else "-",
        json.dumps(rows or [], ensure_ascii=False, sort_keys=True, default=str),
        json.dumps(locks_to_json(locked), ensure_ascii=False),
        json.dumps(hidden or {}, ensure_ascii=False, sort_keys=True),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


PERIOD_STATE_KEYS = (
    "schedule_bool",
    "pref_df",
    "cached_rows_liste",
    "cached_role_names",
    "cached_role_schedule",
    "cached_key",
    "undo_history",
    "redo_history",
    "incomplete_simulation",
    "reset_pending",
    "prev_month_context",
    "locked_cells",
    "hidden_people",
    "schedule_version",
    "yedek_telafi",
)


def switch_schedule_period(session_state, new_period, save_fn=None):
    """Ay/yıl değiştiğinde eski dönemin verisini kaydedip state'i temizler.

    Eski çizelgenin yeni aya taşınması, otomatik kayıtla birlikte o ayın
    kayıtlı çizelgesinin üzerine yazılmasına yol açıyordu. Dönem değişince
    önce giden dönem ``save_fn(period, schedule, preferences, rows)`` ile
    kaydedilir, ardından döneme bağlı tüm state silinir; böylece çağıran taraf
    yeni dönemin kaydını sıfırdan yükleyebilir. Dönem değiştiyse True döner.
    ``save_fn`` False döndürür ya da hata verirse hiçbir şey silinmez,
    ``period_switch_blocked`` eski dönemle doldurulur ve False döner.
    """
    old_period = session_state.get("loaded_period")
    if old_period is None or tuple(old_period) == tuple(new_period):
        return False

    schedule = session_state.get("schedule_bool")
    if save_fn is not None and schedule is not None:
        try:
            saved = save_fn(
                tuple(old_period),
                schedule,
                session_state.get("pref_df"),
                session_state.get("cached_rows_liste"),
            )
        except Exception:
            saved = False
        if saved is False:
            # Çıkılan ayın son hâli yazılamadı: durumu silme, çağıran ayı geri döndürsün.
            session_state["period_switch_blocked"] = tuple(old_period)
            return False

    for key in PERIOD_STATE_KEYS:
        session_state.pop(key, None)
    session_state.pop("loaded_period", None)
    return True


def use_compact_schedule_editor(person_count, day_count, threshold=500):
    """Çok büyük çizelgelerde hücre başına bileşen yerine tek tablo kullanılır."""
    return person_count * day_count > threshold


def normalize_preference_grid(preferences):
    """Tercih tablosunu yalnızca geçerli 0-4 tam sayı kodlarıyla normalleştirir."""
    normalized = preferences.apply(pd.to_numeric, errors="coerce")
    invalid = (
        normalized.isna().any().any()
        or ((normalized < 0) | (normalized > MAX_PREF_CODE)).any().any()
        or (normalized % 1 != 0).any().any()
    )
    return None if invalid else normalized.astype(int)


def preference_summary(schedule, preferences, people):
    """Analiz'deki ekip tercih özeti: kişi başına tercih ve kaçınma sonuçları.

    Tercih kodları: 1 = tercih, 2 = kaçın, 3 = izin, 4 = müsait değil.
    Kimsenin işaretli günü yoksa None döner.
    """
    rows = []
    any_marked = False
    for person in people:
        counts = {1: [0, 0], 2: [0, 0], 3: [0, 0], 4: [0, 0]}  # [işaretli gün, o güne düşen nöbet]
        for column in schedule.columns:
            try:
                code = int(preferences.at[person, column])
            except (KeyError, TypeError, ValueError):
                code = 0
            if code in counts:
                counts[code][0] += 1
                if person in schedule.index and bool(schedule.at[person, column]):
                    counts[code][1] += 1
        any_marked = any_marked or any(marked for marked, _ in counts.values())
        rows.append({
            "İsim": person,
            "🟢 Tercih günü": counts[1][0],
            "Tercihte nöbet": counts[1][1],
            "Başarı": f"%{round(counts[1][1] / counts[1][0] * 100)}" if counts[1][0] else "-",
            "🟡 Kaçın günü": counts[2][0],
            "Kaçına düşen": counts[2][1],
            "🔴 İzin günü": counts[3][0],
            "🔴 İzinde nöbet": counts[3][1],
            "🟣 Müsait değilken nöbet": counts[4][1],
        })
    if not any_marked:
        return None
    return pd.DataFrame(rows).set_index("İsim")


def build_schedule_analysis(
    schedule,
    rows_liste,
    role_names,
    isimler,
    gun_detaylari,
    person_limits,
    nobet_ucreti,
    gunluk_mesai=None,
    resmi_tatil_gunleri=None,
):
    """Çizelge görünümünde kullanılan saf analiz tablolarını üretir.

    ``gunluk_mesai``: (isteğe bağlı) {kişi: {gün: zorunlu saat}}; izinli günler
    düşülmüş kişisel mesai (``personal_daily_work_hours``). Verilmezse izinsiz
    zorunlu mesai. ``nobet_ucreti``: tek saat ücreti ya da ``UCRET_TURLERI``
    sözlüğü. ``resmi_tatil_gunleri``: %25 artırımlı resmi/dini bayram günleri (gün
    numaraları); elle eklenen tatiller artırım almaz. Verilmezse tüm tatiller.
    Ücret haftalık hesaplanır (``haftalik_ucret_saatleri``, UCRET_KURALLARI.md).
    """
    if gunluk_mesai is None:
        _ilk = next(iter(gun_detaylari.values()))["full_date"].split()[0].split(".")
        gunluk_mesai = personal_daily_work_hours(
            gun_detaylari, official_half_days(int(_ilk[2]), int(_ilk[1])), None, isimler)
    all_role_counts = {role: {isim: 0 for isim in isimler} for role in role_names}
    for row in rows_liste:
        for role in role_names:
            person = row.get(role, "-")
            if person in all_role_counts[role]:
                all_role_counts[role][person] += 1

    special_columns = [
        column for column in schedule.columns
        if gun_detaylari[column]["weekend"] or gun_detaylari[column]["holiday"]
    ]
    totals = schedule.sum(axis=1)
    friday_columns = [column for column in schedule.columns if is_friday_column(gun_detaylari[column])]
    friday_totals = schedule[friday_columns].sum(axis=1) if friday_columns else pd.Series(0, index=isimler)
    special_totals = schedule[special_columns].sum(axis=1) if special_columns else pd.Series(0, index=isimler)
    holiday_columns = [column for column in schedule.columns if gun_detaylari[column]["holiday"]]
    holiday_totals = schedule[holiday_columns].sum(axis=1) if holiday_columns else pd.Series(0, index=isimler)

    stats_load = []
    stats_finance = []
    for isim in isimler:
        toplam = int(totals.get(isim, 0))
        nobet_gunleri = [gun_detaylari[column]["day_num"] for column in schedule.columns if schedule.at[isim, column]] \
            if isim in schedule.index else []
        saat, fm_saat, mesai, satirlar = haftalik_ucret_saatleri(
            gun_detaylari, nobet_gunleri, gunluk_mesai.get(isim, {}), nobet_ucreti, resmi_tatil_gunleri
        )
        ucret = sum(tutar for _, _, tutar in satirlar.values())
        limits = person_limits.get(isim, {})
        min_limit = limits.get("min", 0)
        max_limit = limits.get("max", 999)
        if min_limit > 0 and max_limit < 999:
            limit_text = f"{min_limit}-{max_limit}"
        elif min_limit > 0:
            limit_text = f"≥{min_limit} nöbet"
        elif max_limit < 999:
            limit_text = f"≤{max_limit} nöbet"
        else:
            limit_text = "-"
        sp_cap = limits.get("max_special", 999)
        special_count = int(special_totals.get(isim, 0))
        if sp_cap < 999:
            limit_text = (f"{limit_text} · " if limit_text != "-" else "") + f"≤{sp_cap} hafta sonu"

        stats_load.append({
            "İsim": isim,
            "Toplam": toplam,
            # Hafta sonu sütunu tatil günlerini de sayar (ekip tablosundaki sınır gibi).
            "Hafta sonu": int(special_totals.get(isim, 0)),
            "Cuma": int(friday_totals.get(isim, 0)),
            "Tatil": int(holiday_totals.get(isim, 0)),
            **{role: all_role_counts[role].get(isim, 0) for role in role_names},
            "Limit": limit_text,
            "Uygun": "✓" if min_limit <= toplam <= max_limit and special_count <= sp_cap else "⚠",
        })
        stats_finance.append({
            "İsim": isim,
            "Nöbet saati": int(saat),
            "Zorunlu mesai": int(mesai),
            "Fazla mesai": int(fm_saat),
            "Ücret (TL)": round(ucret, 2),
        })

    pair_matrix = pd.DataFrame(0, index=isimler, columns=isimler, dtype=int)
    for column in schedule.columns:
        assigned = schedule.index[schedule[column]].tolist()
        for first, second in _combinations(assigned, 2):
            pair_matrix.loc[first, second] += 1
            pair_matrix.loc[second, first] += 1
    pair_display = pair_matrix.astype(str)
    for isim in isimler:
        pair_display.loc[isim, isim] = "-"

    return (
        pd.DataFrame(stats_load).set_index("İsim"),
        pd.DataFrame(stats_finance).set_index("İsim"),
        pair_display,
    )


def validate_inputs(isimler, yil, ay, gun_sayisi, tatil_gunleri, nobet_ucreti, min_bosluk, kisi_sayisi=2):
    """Tüm girdileri doğrular, (is_valid, errors, warnings) döner."""
    errors = []
    warnings = []

    # Ekip doğrulama
    if not isimler or len(isimler) == 0:
        errors.append("❌ En az 1 kişi ekleyin")
    elif len(isimler) > 50:
        errors.append("❌ Maksimum 50 kişi ekleyebilirsiniz")

    # Ad uzunluğu (veritabanı sütunu 255 karakter; makul sınır 60)
    if any(len(str(isim)) > 60 for isim in isimler):
        errors.append("❌ Bir ad en fazla 60 karakter olabilir")
    if any(str(isim).strip() == "-" for isim in isimler):
        errors.append("❌ Ad \"-\" olamaz (listede boş gün işareti)")

    # Yinelenen isim kontrolü
    if len(isimler) != len(set(isimler)):
        errors.append("❌ Aynı isimde 2 kişi olamaz")

    # Ücret doğrulama
    if nobet_ucreti < 0:
        errors.append("❌ Saatlik ücret negatif olamaz")
    elif nobet_ucreti == 0:
        warnings.append("⚠️ Saatlik ücret 0 TL")

    # Tatil günü doğrulama
    unique_holidays = sorted(set(tatil_gunleri))
    invalid_holidays = [h for h in unique_holidays if h < 1 or h > gun_sayisi]
    if invalid_holidays:
        errors.append(f"❌ Geçersiz tatil günleri: {invalid_holidays}")

    # Dinlenme süresi doğrulama
    if min_bosluk < 0 or min_bosluk > 7:
        errors.append("❌ Dinlenme süresi 0-7 gün arasında olmalı")

    # Fizibilite uyarıları — tatiller de nöbet tutulan günlerdir.
    total_positions_needed = gun_sayisi * kisi_sayisi
    team_size = len(isimler)
    # Dinlenme kuralıyla bir kişi en fazla her (min_bosluk + 1) günde bir nöbet tutar.
    max_per_person = -(-gun_sayisi // (max(0, min_bosluk) + 1))
    capacity = team_size * max_per_person

    if team_size < kisi_sayisi:
        errors.append(f"❌ {kisi_sayisi} kişi nöbet için en az {kisi_sayisi} kişi gerekli")
    elif team_size > 0 and capacity < total_positions_needed:
        warnings.append(
            f"⚠️ {min_bosluk} gün dinlenme kuralıyla {team_size} kişi bu ay en fazla "
            f"{capacity} nöbet tutabilir, ama {total_positions_needed} nöbet gerekiyor — "
            "bazı günler eksik kalacak. Ekibe kişi ekleyin ya da günlük kişi sayısını azaltın."
        )
    elif team_size > 0 and total_positions_needed < team_size:
        warnings.append(f"⚠️ Nöbetleri dağıtmak için çok fazla kişi var ({team_size} kişi, {total_positions_needed} pozisyon)")

    return len(errors) == 0, errors, warnings


def _split_pair(pair_str, team):
    """"Ali-Ayşe" → ("Ali", "Ayşe"). İsimde tire varsa ("Ayşe-Nur-Ali") ekipteki
    isimlere uyan bölme seçilir; uyan yoksa ilk tireden bölünür."""
    positions = [i for i, ch in enumerate(pair_str) if ch == "-"]
    if team:
        team = set(team)
        for i in positions:
            left, right = pair_str[:i].strip(), pair_str[i + 1:].strip()
            if left in team and right in team:
                return left, right
    left, right = pair_str.split("-", 1)
    return left.strip(), right.strip()


def parse_forbidden_pairs(forbidden_input, team=None):
    """Birlikte çalışamayan çiftleri metin girdisinden küme olarak döner.

    ``team`` verilirse isminde tire olan kişiler doğru ayrılır."""
    forbidden_pairs = set()
    if not forbidden_input or not forbidden_input.strip():
        return forbidden_pairs
    all_pairs = []
    for line in forbidden_input.strip().split('\n'):
        all_pairs.extend(line.split(','))
    for pair_str in all_pairs:
        pair_str = pair_str.strip()
        if '-' in pair_str:
            p1, p2 = _split_pair(pair_str, team)
            if p1 and p2:
                forbidden_pairs.add(tuple(sorted((p1, p2))))
    return forbidden_pairs


def parse_together_pairs(together_input, team=None, forbidden_pairs=None):
    """Birlikte nöbet tutmak isteyen ikililer (yasak ikili metniyle aynı biçim).

    Aynı ikili hem yasak hem birlikte işaretliyse yasak geçerlidir."""
    pairs = parse_forbidden_pairs(together_input, team)
    return pairs - set(forbidden_pairs or ())


def parse_person_limits_with_issues(limits_text):
    """Kişisel limitleri ayrıştırır: (limitler, hatalı_satırlar, hata_mesajları).

    "İsim:min-max" ya da "İsim:min-max:hs" biçimindeki her satırı okur; "hs"
    en fazla hafta sonu/tatil nöbetidir (``max_special``, yoksa sınırsız).
    Biçimi bozuk satırlar ile negatif / min > max değerler atlanır ve
    kullanıcıya gösterilmek üzere ayrıca döndürülür.
    """
    person_limits = {}
    invalid_lines = []
    errors = []
    if not limits_text or not limits_text.strip():
        return person_limits, invalid_lines, errors
    for line in limits_text.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        name_part, separator, range_part = line.partition(':')
        name = name_part.strip()
        range_part, special_sep, special_part = range_part.strip().partition(':')
        range_part = range_part.strip()
        if not separator or not name or '-' not in range_part:
            invalid_lines.append(line)
            continue
        try:
            # rsplit so that a negative min like "-1-10" is parsed correctly
            min_str, max_str = range_part.rsplit('-', 1)
            min_val = int(min_str)
            max_val = int(max_str)
            special_val = int(special_part) if special_sep else None
        except ValueError:
            invalid_lines.append(line)
            continue
        if min_val < 0 or max_val < 0 or (special_val is not None and special_val < 0):
            errors.append(f"**{name}**: negatif değer ({range_part}) — atlandı")
        elif min_val > max_val:
            errors.append(f"**{name}**: min ({min_val}) > max ({max_val}) — atlandı")
        else:
            if name in person_limits:
                errors.append(
                    f"**{name}** birden fazla satırda — son satır ({min_val}-{max_val}) kullanılıyor"
                )
            person_limits[name] = {'min': min_val, 'max': max_val}
            if special_val is not None and special_val < 999:
                person_limits[name]['max_special'] = special_val
    return person_limits, invalid_lines, errors


def parse_person_limits(limits_text):
    """Kişisel limit metnini sözlüğe çevirir: {'Ali': {'min': 5, 'max': 10}}."""
    return parse_person_limits_with_issues(limits_text)[0]


def forbidden_pairs_to_text(pairs):
    """İkilileri ayarlarda saklanan metne çevirir: "Ali-Ayşe, Can-Ece"."""
    return ", ".join(f"{a}-{b}" for a, b in sorted(tuple(sorted(pair)) for pair in pairs))


def person_limits_to_text(limits):
    """Kişisel limitleri saklanan metne çevirir: "Ali:3-8" ya da hafta sonu
    sınırı varsa "Ali:0-8:2" satırları (999 = sınırsız)."""
    lines = []
    for name, value in limits.items():
        line = f"{name}:{value['min']}-{value['max']}"
        if value.get('max_special', 999) < 999:
            line += f":{value['max_special']}"
        lines.append(line)
    return "\n".join(lines)


def team_settings_rows(names, limits):
    """Ayarlardaki ekip tablosunun satırları: [{"name", "max", "max_special", "min"}].

    Sınırsız en fazla değerler None olur. "En az nöbet" tabloda ayrı kutu değildir;
    kayıttaki değer satırda durur, tablo kapanınca metne geri yazılır.
    """
    rows = []
    for name in names:
        value = (limits or {}).get(name, {})
        rows.append({
            "name": name,
            "min": int(value.get("min") or 0),
            "max": None if value.get("max", 999) >= 999 else value["max"],
            "max_special": None if value.get("max_special", 999) >= 999 else value["max_special"],
        })
    return rows


def compact_team_rows(rows):
    """Ekip tablosunu düzenler: adı silinen satırlar çıkar, sonda hep bir boş satır kalır.

    Virgülle yazılan (ya da yapıştırılan) "Ali, Ayşe" ayrı satırlara bölünür;
    satırdaki limitler ilk isimde kalır.
    """
    kept = []
    for row in rows:
        names = [part.strip() for part in str(row.get("name") or "").split(",") if part.strip()]
        for i, name in enumerate(names):
            if i == 0:
                kept.append(dict(row, name=name))
            else:
                kept.append({"name": name, "min": 0, "max": None, "max_special": None})
    kept.append({"name": "", "min": 0, "max": None, "max_special": None})
    return kept


def team_settings_texts(rows):
    """Ekip tablosu satırlarını saklanan metinlere çevirir: (ekip_metni, limit_metni).

    Adı boş satırlar atlanır; virgül ve iki nokta (limit satırını bozar) boşluğa çevrilir.
    Aynı ad iki kez yazılırsa limiti ilk satırdan alınır.
    """
    names = []
    limits = {}
    for row in rows:
        # Virgül adı bölmesin, iki nokta limit satırını bozmasın diye boşluğa çevrilir.
        name = " ".join(str(row.get("name") or "").replace(",", " ").replace(":", " ").split())
        if not name:
            continue
        names.append(name)
        if name in limits:
            continue
        value = {
            "min": int(row.get("min") or 0),
            "max": 999 if row.get("max") is None else int(row["max"]),
        }
        if row.get("max_special") is not None:
            value["max_special"] = int(row["max_special"])
        if has_total_limit(value) or value.get("max_special", 999) < 999:
            limits[name] = value
    return ", ".join(names), person_limits_to_text(limits)


def rename_in_pairs_text(text, old_team, renames):
    """Yasak ikili metnindeki isimleri yeni adlarına çevirir."""
    if not text or not renames:
        return text
    pairs = parse_forbidden_pairs(text, old_team)
    return forbidden_pairs_to_text(
        tuple(renames.get(name, name) for name in pair) for pair in pairs
    )


def toggle_pair_text(text, team, pair):
    """Çapraz tablodan tıklanan ikiliyi yasak listesine ekler ya da çıkarır."""
    pairs = set(parse_forbidden_pairs(text, team))
    key = tuple(sorted(pair))
    if key in pairs:
        pairs.discard(key)
    else:
        pairs.add(key)
    return forbidden_pairs_to_text(pairs)


def unknown_names(names, team):
    """Ekipte olmayan isimleri sıralı ve tekrarsız döner."""
    team_set = set(team)
    return sorted({name for name in names if name not in team_set})


def last_shift_offsets(prev_schedule, prev_month_days):
    """Önceki ayın son nöbetlerini bu aya göre gün olarak döner.

    0 önceki ayın son günü, -1 bir önceki gün… Nöbeti olmayan kişi yer almaz.
    """
    offsets = {}
    if prev_schedule is None or prev_schedule.empty:
        return offsets
    for person in prev_schedule.index:
        days = [
            _column_day(column) for column in prev_schedule.columns
            if _column_day(column) is not None and bool(prev_schedule.at[person, column])
        ]
        if days:
            offsets[person] = max(days) - prev_month_days
    return offsets


def special_shift_counts(schedule, yil, ay, holidays=()):
    """Kişi başına hafta sonu veya tatil günü nöbet sayısı."""
    holiday_set = set(holidays)
    counts = {}
    if schedule is None or schedule.empty:
        return counts
    for column in schedule.columns:
        day = _column_day(column)
        if day is None:
            continue
        try:
            is_special = date(yil, ay, day).weekday() >= 5 or day in holiday_set
        except ValueError:
            continue
        if not is_special:
            continue
        for person in schedule.index[schedule[column].astype(bool)]:
            counts[person] = counts.get(person, 0) + 1
    return counts


def history_special_adjustment(history_counts, team, clip=2):
    """Geçmiş özel gün nöbetlerini ekip ortalamasına göre farka çevirir.

    Fark ±``clip`` ile sınırlanır; böylece yeni gelen biri geçmişi olmadığı
    için bütün hafta sonlarını almaz.
    """
    if not team:
        return {}
    mean = sum(history_counts.get(person, 0) for person in team) / len(team)
    return {
        person: max(-clip, min(clip, history_counts.get(person, 0) - mean))
        for person in team
    }


def schedule_totals(schedule):
    """Kişi başına toplam nöbet (çizelgedeki herkes, nöbetsizler 0)."""
    if schedule is None:
        return {}
    return {person: int(schedule.loc[person].astype(bool).sum()) for person in schedule.index}


def holiday_shift_counts(schedule, holidays):
    """Kişi başına tatil (bayram, yılbaşı vb.) günü nöbet sayısı; herkes yer alır."""
    holiday_set = set(holidays)
    if schedule is None or schedule.empty:
        return {}
    counts = {person: 0 for person in schedule.index}
    for column in schedule.columns:
        if _column_day(column) in holiday_set:
            for person in schedule.index[schedule[column].astype(bool)]:
                counts[person] += 1
    return counts


def history_adjustment(monthly_counts, team, clip=2, monthly_available=None):
    """Aylık sayıları kişi başına "ortalamadan fark"a çevirir ve toplar.

    ``monthly_counts``: her ay için {kişi: sayı}; o ay çizelgede olan herkes
    yer alır (0 dahil). Her ay yalnızca o ay ekipte olanların ortalamasıyla
    karşılaştırılır; o ay ekipte olmayanın farkı 0'dır. Böylece yeni gelen,
    geçmişi olmadığı için "borçlu" sayılmaz. Sonuç ±``clip`` ile sınırlanır.

    ``monthly_available``: (isteğe bağlı) her ay için {kişi: müsait gün}.
    Verilirse kişinin payı müsait olduğu güne göre oranlanır: izinli ya da
    müsait değil olduğu için az tutan "eksik" sayılmaz.
    """
    team = list(team or [])
    totals = {person: 0.0 for person in team}
    monthly_available = list(monthly_available or ())
    for index, counts in enumerate(monthly_counts or ()):
        present = [person for person in team if person in counts]
        if len(present) < 2:
            continue
        month_sum = sum(counts[person] for person in present)
        available = monthly_available[index] if index < len(monthly_available) else None
        if available:
            weights = {person: max(0, available.get(person, 0)) for person in present}
            weight_sum = sum(weights.values())
            if weight_sum <= 0:
                continue
            expected = {person: month_sum * weights[person] / weight_sum for person in present}
        else:
            expected = {person: month_sum / len(present) for person in present}
        for person in present:
            totals[person] += counts[person] - expected[person]
    return {person: max(-clip, min(clip, round(value, 2))) for person, value in totals.items()}


def unavailable_day_counts(pref_json):
    """Kayıtlı tercih JSON'undan kişi başına nöbet yazılamayan gün sayısı.

    İzin (3) ve Müsait Değil (4) ikisi de sayılır: o ay az tutan "eksik" sayılmaz.
    """
    try:
        data = json.loads(pref_json) if pref_json else None
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    counts = {}
    for column in data.values():
        if not isinstance(column, dict):
            continue
        for person, value in column.items():
            try:
                if int(value) in BLOCKED_PREFS:
                    counts[str(person)] = counts.get(str(person), 0) + 1
            except (TypeError, ValueError):
                continue
    return counts


def _row_day_and_weekday(row):
    tarih = str(row.get("Tarih", "")).strip()
    parsed = parse_schedule_import_date(tarih)
    weekday = tarih.split()[-1] if tarih.split() else ""
    return (parsed["day"] if parsed else None), weekday


def build_share_text(rows, role_names, yil, ay, special_days=(), gruplar=None):
    """WhatsApp'a yapıştırmaya hazır günlük liste."""
    special = set(special_days)
    lines = [f"📅 {TR_AY_ADLARI[ay]} {yil} Nöbet Listesi", ""]
    for row in rows:
        day, weekday = _row_day_and_weekday(row)
        label = f"{day} {TR_AY_ADLARI[ay]} {weekday}".strip() if day else str(row.get("Tarih", ""))
        if day in special:
            label = f"*{label}*"
        if gruplar:
            # Yuvası olmayan sütunlar ("Ek 1": görev sayısından fazla nöbetçi) kendi adıyla yazılır.
            covered = {slot for _, slots in gruplar for slot in slots}
            full = list(gruplar) + [(role, [role]) for role in role_names if role not in covered]
            parts = [f"{place}: {', '.join(people)}" for place, people in place_values(row, full)]
        else:
            parts = [
                f"{role}: {row.get(role)}" for role in role_names
                if row.get(role) not in (None, "", "-")
            ]
        lines.append(f"{label} — {' · '.join(parts) if parts else 'boş'}")
    return "\n".join(lines)


def preference_overview(preferences, people):
    """Tercih Belirle'deki işaretler kişi başına gün listesi olarak.

    [{"İsim", "Tercih", "Kaçın", "İzin", "Müsait Değil"}, ...]; değerler
    "3, 5, 10-12" biçiminde, işaret yoksa "-". Hiç işaretli gün yoksa boş liste.
    """
    day_columns = {}
    for column in preferences.columns:
        try:
            day_columns[column] = int(str(column).split()[0])
        except (ValueError, IndexError):
            continue
    rows = []
    any_marked = False
    for person in people:
        days = {code: [] for _, _, code in TALEP_TURLERI}
        for column, day in day_columns.items():
            try:
                code = int(preferences.at[person, column])
            except (KeyError, TypeError, ValueError):
                continue
            if code in days:
                days[code].append(day)
        any_marked = any_marked or any(days.values())
        row = {"İsim": person}
        for _, label, code in TALEP_TURLERI:
            row[label] = format_day_ranges(days[code]) or "-"
        rows.append(row)
    return rows if any_marked else []


def build_preference_share_text(rows, yil, ay):
    """WhatsApp'a yapıştırmaya hazır tercih listesi (teyit için)."""
    lines = [f"📝 {TR_AY_ADLARI[ay]} {yil} nöbet tercihleri", ""]
    for row in rows:
        parts = [
            f"{label}: {row[label]}" for _, label, _ in TALEP_TURLERI
            if row.get(label) not in (None, "", "-")
        ]
        lines.append(f"*{row['İsim']}* — {' · '.join(parts) if parts else 'talep yok'}")
    lines += ["", "Yanlış ya da eksik varsa liste hazırlanmadan önce yazın."]
    return "\n".join(lines)


def shared_default_month(months, today):
    """Paylaşım sayfasında ilk açılacak ay: bu ay, yoksa bugünden önceki son ay.

    ``months``: sıralı [(yıl, ay), ...]. Bugünden önce ay yoksa ilki seçilir.
    Dönen değer listedeki sıra (boş listede None).
    """
    if not months:
        return None
    current = (today.year, today.month)
    if current in months:
        return months.index(current)
    earlier = [i for i, period in enumerate(months) if period <= current]
    return earlier[-1] if earlier else 0


def shared_visible_months(months, today):
    """Kalıcı paylaşım linkinde gösterilecek aylar: geçmiş aylar, bu ay ve
    sonraki ay. Daha ileri aylar taslak sayılır, ekibe gösterilmez."""
    next_period = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    return [period for period in months if tuple(period) <= next_period]


# --- Ekip talepleri (paylaşım linkinden gelen tercih/izin istekleri) ---
# (anahtar, kutu adı, tercih değeri). Değerler Tercih Belirle'dekiyle aynı.
TALEP_TURLERI = (
    ("tercih", "Tercih", 1),
    ("kacin", "Kaçın", 2),
    ("izin", "İzin", 3),
    ("musait_degil", "Müsait Değil", 4),
)
TALEP_METIN_SINIRI = 100
TALEP_ACIK_AY_SAYISI = 3


def request_open_months(today, count=TALEP_ACIK_AY_SAYISI):
    """Ekibin talep girebileceği aylar: bu ay ve sonraki aylar (geçmiş aylar kapalı)."""
    periods = []
    year, month = today.year, today.month
    for _ in range(count):
        periods.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return periods


def parse_team_request(texts, year, month, today):
    """Talep kutularını ({tür: metin}) ayrıştırır: ({tür: [gün, ...]}, [hata, ...]).

    Her kutu tatil kutusuyla aynı biçimdedir ("3,5,10-14"). Geçmiş günler,
    kapalı aylar, aynı günün iki kutuda yazılması ve boş talep hata sayılır;
    hata varsa talep gönderilmez.
    """
    errors = []
    if (year, month) not in request_open_months(today):
        return {}, ["Bu ay için talep gönderilemez."]
    max_day = calendar.monthrange(year, month)[1]
    first_open = today.day if (year, month) == (today.year, today.month) else 1
    days_by_kind = {}
    owner_of_day = {}
    for key, label, _ in TALEP_TURLERI:
        text = str(texts.get(key) or "").strip()
        if not text:
            continue
        if len(text) > TALEP_METIN_SINIRI:
            errors.append(f"{label}: en fazla {TALEP_METIN_SINIRI} karakter yazılabilir.")
            continue
        days, invalid = parse_holiday_days(text, max_day)
        if invalid:
            errors.append(
                f"{label}: " + ", ".join(f"'{part}'" for part in invalid)
                + f" anlaşılmadı. Günleri 1-{max_day} arasında 5 ya da 10-14 biçiminde, virgülle ayırarak yazın."
            )
        past = [day for day in days if day < first_open]
        if past:
            errors.append(f"{label}: geçmiş günler yazılamaz ({format_day_ranges(past)}).")
        days = [day for day in days if day >= first_open]
        for day in days:
            if day in owner_of_day:
                errors.append(f"{day}. gün hem {owner_of_day[day]} hem {label} kutusunda yazılı.")
            else:
                owner_of_day[day] = label
        if days:
            days_by_kind[key] = days
    if not errors and not days_by_kind:
        errors.append("En az bir kutuya gün yazın.")
    return (days_by_kind if not errors else {}), errors


def format_day_ranges(days):
    """[3, 5, 10, 11, 12] -> "3, 5, 10-12"."""
    parts = []
    days = sorted(set(int(day) for day in days))
    start = prev = None
    for day in days + [None]:
        if start is not None and day == prev + 1:
            prev = day
            continue
        if start is not None:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = day
    return ", ".join(parts)


def team_request_summary(days_by_kind):
    """Talep özetini kutu sırasıyla [(kutu adı, "3, 5, 10-12"), ...] olarak döner."""
    return [
        (label, format_day_ranges(days_by_kind[key]))
        for key, label, _ in TALEP_TURLERI
        if days_by_kind.get(key)
    ]


def apply_team_request(pref_df, person, days_by_kind):
    """Talebi tercih tablosuna yazar: (yeni tablo, değişen hücre sayısı).

    Yalnızca talepte yazılı günler değişir; kişinin diğer günleri olduğu gibi kalır.
    Talep önceden onaylanmış bir talebin yerine geçiyorsa (``onceki``) yeni talepte
    olmayan eski günler, hâlâ eski talepteki değerdeyse boşaltılır.
    """
    result = pref_df.copy()
    if person not in result.index:
        return result, 0
    columns = {}
    for column in result.columns:
        try:
            columns[int(str(column).split()[0])] = column
        except (ValueError, IndexError):
            continue
    changed = 0
    _new_days = {int(day) for key, _, _ in TALEP_TURLERI for day in days_by_kind.get(key) or []}
    _previous = days_by_kind.get("onceki") or {}
    for key, _, value in TALEP_TURLERI:
        for day in _previous.get(key) or []:
            column = columns.get(int(day))
            if column is not None and int(day) not in _new_days and int(result.at[person, column]) == value:
                result.at[person, column] = 0
                changed += 1
    for key, _, value in TALEP_TURLERI:
        for day in days_by_kind.get(key) or []:
            column = columns.get(int(day))
            if column is None:
                continue
            if int(result.at[person, column]) != value:
                result.at[person, column] = value
                changed += 1
    return result, changed


def shared_day_states(rows, yil, ay, today):
    """Her satır için "past", "today" ya da "future" (tarihi okunamayan: "future")."""
    states = []
    for row in rows:
        day, _ = _row_day_and_weekday(row)
        try:
            row_date = date(yil, ay, day) if day else None
        except ValueError:
            row_date = None
        if row_date is None or row_date > today:
            states.append("future")
        elif row_date == today:
            states.append("today")
        else:
            states.append("past")
    return states


def on_duty_summary(rows, role_names, yil, ay, today, gruplar=None):
    """Bugün ve yarın nöbetçi olanlar: [("Bugün", "Ali (AYB) · Ayşe (GYB)"), ...].

    Yalnızca bu ayın satırlarındaki günler yazılır; nöbetçisi olmayan gün "boş".
    """
    wanted = {today: "Bugün", today + timedelta(days=1): "Yarın"}
    found = {}
    for row in rows:
        day, _ = _row_day_and_weekday(row)
        try:
            row_date = date(yil, ay, day) if day else None
        except ValueError:
            continue
        if row_date not in wanted:
            continue
        parts = []
        for role in role_names:
            value = row.get(role)
            if value in (None, "", "-"):
                continue
            parts.append(str(value) if role == "Nöbetçiler" else f"{value} ({place_of_role(role, gruplar)})")
        found[row_date] = " · ".join(parts) or "boş"
    return [(wanted[d], found[d]) for d in sorted(found)]


TR_AY_KISA = {1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
              7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara"}
TR_GUN_UZUN = {0: "Pazartesi", 1: "Salı", 2: "Çarşamba", 3: "Perşembe", 4: "Cuma",
               5: "Cumartesi", 6: "Pazar"}


def shared_date_label(row, yil, ay):
    """Paylaşım tablosundaki kısa tarih: "4 Kas Çar" (okunamazsa olduğu gibi)."""
    day, weekday = _row_day_and_weekday(row)
    if not day:
        return str(row.get("Tarih", ""))
    return f"{day} {TR_AY_KISA[ay]} {weekday}".strip()


def shared_day_kinds(rows, yil, ay):
    """Her satır için "holiday", "weekend" ya da "" (resmi tatil ve hafta sonu)."""
    holidays = {d for d, _ in official_holidays(yil, ay)}
    kinds = []
    for row in rows:
        day, _ = _row_day_and_weekday(row)
        try:
            row_date = date(yil, ay, day) if day else None
        except ValueError:
            row_date = None
        if row_date is None:
            kinds.append("")
        elif day in holidays:
            kinds.append("holiday")
        elif row_date.weekday() >= 5:
            kinds.append("weekend")
        else:
            kinds.append("")
    return kinds


def next_shift(periods, person, today):
    """Kişinin bugün ya da sonraki ilk nöbeti.

    ``periods``: [((yıl, ay), satırlar, görev_adları), ...]. Dönen değer
    {"date", "roles", "partners"} ya da nöbet yoksa None.
    """
    found = None
    for (yil, ay), rows, roles in periods:
        for row in rows or ():
            day, _ = _row_day_and_weekday(row)
            try:
                row_date = date(yil, ay, day) if day else None
            except ValueError:
                continue
            if row_date is None or row_date < today or (found and row_date >= found["date"]):
                continue
            mine = [r for r in roles if r != "Nöbetçiler" and row.get(r) == person]
            if "Nöbetçiler" in roles:
                together = [n.strip() for n in str(row.get("Nöbetçiler") or "").split(",") if n.strip()]
                if person not in together:
                    together = None
            else:
                together = [row.get(r) for r in roles if row.get(r) not in (None, "", "-")] if mine else None
            if together is None:
                continue
            found = {
                "date": row_date,
                "roles": list(dict.fromkeys(place_of_role(r, infer_place_groups(roles)) for r in mine)),
                "partners": [n for n in together if n != person],
            }
    return found


def next_shift_text(shift, today):
    """"4 Kasım Çarşamba · 3 gün sonra · Elif ile" biçiminde kart metni."""
    when = shift["date"]
    days = (when - today).days
    relative = "bugün" if days == 0 else "yarın" if days == 1 else f"{days} gün sonra"
    parts = [f"{when.day} {TR_AY_ADLARI[when.month]} {TR_GUN_UZUN[when.weekday()]}", relative]
    if shift["roles"]:
        parts.append(", ".join(shift["roles"]))
    if shift["partners"]:
        parts.append(", ".join(shift["partners"]) + " ile")
    return " · ".join(parts)


def short_display_names(names):
    """Dar ekran için kısa adlar: "Ayşe Yılmaz" → "Ayşe Y.".

    Kısalınca iki kişi aynı görünecekse soyadından bir harf daha eklenir;
    yine ayırt edilemiyorsa tam ad kalır. Tek kelimelik ad değişmez.
    """
    names = list(names)

    def _short(name, letters):
        parts = str(name).split()
        if len(parts) < 2:
            return str(name)
        return f"{' '.join(parts[:-1])} {parts[-1][:letters]}."

    result = {}
    for name in names:
        for letters in range(1, 6):
            candidate = _short(name, letters)
            clash = any(_short(other, letters) == candidate for other in names if other != name)
            if not clash:
                result[name] = candidate
                break
        else:
            result[name] = str(name)
    return result


def most_paired(schedule, people, columns, limit=3):
    """En çok birlikte nöbet tutan ikililer: [(a, b, sayı), ...] (çoktan aza)."""
    counts = {}
    for c in columns:
        if c not in schedule.columns:
            continue
        who = [p for p in people if p in schedule.index and bool(schedule.at[p, c])]
        for a, b in _combinations(who, 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(a, b, n) for (a, b), n in ordered[:limit]]


def simulation_summary(schedule, people, columns, gun_detaylari, person_limits=None):
    """Simülasyon bildirimi için kısa denge özeti (bu ayın farkları)."""
    person_limits = person_limits or {}
    free = [p for p in people if not has_total_limit(person_limits.get(p, {}))]
    # Bildirimdeki fark, analiz tablosundaki en çok ile en azdır.
    sp_people = list(people)

    def _range(group, test):
        values = [sum(1 for c in columns if test(gun_detaylari[c]) and bool(schedule.at[p, c]))
                  for p in group if p in schedule.index]
        return max(values) - min(values) if len(values) >= 2 else 0

    parts = [
        f"hafta sonu farkı {_range(sp_people, lambda d: d['weekend'] or d['holiday'])}",
        f"Cuma farkı {_range(people, is_friday_column)}",
        f"toplam farkı {_range(free, lambda d: True)}",
    ]
    pairs = most_paired(schedule, people, columns, limit=1)
    if pairs:
        parts.append(f"en çok birlikte {pairs[0][2]} nöbet")
    return "Bu ay: " + ", ".join(parts) + "."


def simulation_toast(summary, auto_improved):
    """Simülasyon sonrası tek bildirim metni (İyileştir devreye girdiyse aynı bildirimde söylenir)."""
    head = "En adil sonuç seçildi (✨ İyileştir düzeltti). " if auto_improved else "En adil sonuç seçildi. "
    return head + summary


def shared_updated_text(moment):
    """Son güncelleme zamanı: "17 Ekim 2026, 14:30" (bilinmiyorsa boş)."""
    if not isinstance(moment, datetime):
        return ""
    return f"{moment.day} {TR_AY_ADLARI[moment.month]} {moment.year}, {moment:%H:%M}"


def _ics_escape(text):
    return (
        str(text).replace("\\", "\\\\").replace(";", "\\;")
        .replace(",", "\\,").replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
    )


def _ics_fold(line):
    """RFC 5545: satırlar 75 baytta katlanır (devam satırı boşlukla başlar)."""
    out, current = [], b""
    for char in line:
        encoded = char.encode("utf-8")
        if len(current) + len(encoded) > (75 if not out else 74):
            out.append(current.decode("utf-8"))
            current = b""
        current += encoded
    out.append(current.decode("utf-8"))
    return "\r\n ".join(out)


def shift_title(unit):
    unit = (unit or "").strip()
    return f"Nöbet ({unit})" if unit and unit != "-" else "Nöbet"


def build_person_ics(person, rows, role_names, yil, ay, gruplar=None):
    """Kişinin nöbetlerini telefon takvimine eklenecek .ics olarak üretir.

    Her nöbet tüm gün etkinliğidir; başlıkta ve açıklamada görev yeri (birim)
    ve o gün birlikte nöbet tutanlar ile onların birimleri yazar.
    """
    person_hash = hashlib.sha1(person.encode("utf-8")).hexdigest()[:10]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Adil Nobet//nobeting//TR",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_ics_escape(person + ' nöbetleri')}",
    ]
    for row in rows:
        roles = [role for role in role_names if row.get(role) == person]
        if not roles:
            continue
        day, _ = _row_day_and_weekday(row)
        if not day:
            continue
        try:
            start = date(yil, ay, day)
        except ValueError:
            continue
        end = date.fromordinal(start.toordinal() + 1)
        unit = ", ".join(dict.fromkeys(place_of_role(role, gruplar) for role in roles))
        partners = [
            f"{row.get(role)} ({place_of_role(role, gruplar)})" for role in role_names
            if role not in roles and row.get(role) not in (None, "", "-")
        ]
        description = f"Görev yeri: {unit}"
        if partners:
            description += "\nBirlikte: " + ", ".join(partners)
        lines += [
            "BEGIN:VEVENT",
            f"UID:nobet-{start:%Y%m%d}-{person_hash}@nobeting",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{start:%Y%m%d}",
            f"DTEND;VALUE=DATE:{end:%Y%m%d}",
            f"SUMMARY:{_ics_escape(shift_title(unit))}",
            f"DESCRIPTION:{_ics_escape(description)}",
            "TRANSP:OPAQUE",
            # Tüm gün etkinliği gece yarısı başlar; -6 saat = önceki gün 18:00.
            "BEGIN:VALARM",
            "ACTION:DISPLAY",
            f"DESCRIPTION:{_ics_escape('Yarın nöbetin var — ' + unit)}",
            "TRIGGER:-PT6H",
            "END:VALARM",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\r\n".join(_ics_fold(line) for line in lines) + "\r\n"


def add_overflow_roles(rows, role_names, schedule, columns):
    """Görev sayısından fazla atanan kişileri "Ek 1", "Ek 2"… sütunlarına ekler.

    Bir güne görev sayısından fazla kişi atanınca (ya da nöbet başına kişi
    sayısı sonradan düşürülünce) fazla kişi Günlük Liste, WhatsApp, Excel,
    paylaşım bağlantısı ve takvim dosyasında hiç görünmüyordu.
    Dönüş: (satırlar, görevler); fazla kişi yoksa girdiler aynen döner.
    """
    role_names = list(role_names)
    extras = []
    for index, column in enumerate(columns):
        row = rows[index] if index < len(rows) else {}
        placed = {row.get(role) for role in role_names}
        assigned = (
            schedule.index[schedule[column].astype(bool)].tolist()
            if column in schedule.columns else []
        )
        extras.append([person for person in assigned if person not in placed])
    most = max((len(extra) for extra in extras), default=0)
    if not most:
        return rows, role_names
    used = {name.casefold() for name in role_names} | {"tarih"}
    extra_roles = []
    number = 1
    while len(extra_roles) < most:
        name = f"Ek {number}"
        number += 1
        if name.casefold() not in used:
            extra_roles.append(name)
    out = []
    for index, row in enumerate(rows):
        new_row = dict(row)
        extra = extras[index] if index < len(extras) else []
        for position, role in enumerate(extra_roles):
            new_row[role] = extra[position] if position < len(extra) else "-"
        out.append(new_row)
    return out, role_names + extra_roles


# --- YEDEK (tüm veriyi indirme ve geri yükleme) ---
BACKUP_FORMAT = "nobeting-yedek"
BACKUP_VERSION = 1
BACKUP_MAX_BYTES = 20 * 1024 * 1024
# Ayarlar sözlüğü ve her ayın kendi ayarları (kilitli nöbetler, saklı kişiler)
# gerçekte birkaç KB; büyük içerik reddedilir.
_BACKUP_MAX_SETTINGS_BYTES = 200 * 1024
_BACKUP_MAX_SCHEDULES = 1200
_BACKUP_MAX_PEOPLE = 300
_BACKUP_MAX_TEXT = 255
_BACKUP_MAX_CELLS = 500_000


def _parse_json_text(value):
    if value in (None, ""):
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def build_backup(settings, schedules, created_at=None):
    """Veritabanı satırlarından indirilecek yedek sözlüğünü kurar.

    ``schedules``: db.export_owner_data'nın döndürdüğü kayıtlar
    (name, year, month, team_members, pref_json, settings_json,
    rows_liste_json, cells=[(kişi, gün, atandı)]).
    """
    items = []
    for row in schedules or ():
        team = _parse_json_text(row.get("team_members"))
        if not isinstance(team, list):
            team = [m.strip() for m in str(row.get("team_members") or "").split(",") if m.strip()]
        # Uygulama da çizelgeyi ekip listesine göre okur; listede olmayanın
        # hücreleri görünmez, yedeğe de girmez (yoksa geri yükleme reddederdi).
        members = set(str(member) for member in team)
        cells = [cell for cell in (row.get("cells") or []) if str(cell[0]) in members]
        item = {
            "name": row["name"],
            "year": int(row["year"]),
            "month": int(row["month"]),
            "team": [str(member) for member in team],
            "days": list(dict.fromkeys(str(day) for _, day, _ in cells)),
            "assigned": [[str(person), str(day)] for person, day, assigned in cells if assigned],
            "preferences": _parse_json_text(row.get("pref_json")),
            "settings": _parse_json_text(row.get("settings_json")),
            "rows": _parse_json_text(row.get("rows_liste_json")),
        }
        # Yayın durumu ve uzman listesi (db.export_owner_data verir).
        for key in ("published", "uzman", "publication"):
            if key in row:
                item[key] = row[key]
        items.append(item)
    items.sort(key=lambda item: (item["year"], item["month"], item["name"]))
    return {
        "format": BACKUP_FORMAT,
        "version": BACKUP_VERSION,
        "created_at": (created_at or now_tr()).strftime("%Y-%m-%d %H:%M"),
        "settings": settings if isinstance(settings, dict) else None,
        "schedules": items,
    }


def backup_to_bytes(backup):
    return json.dumps(backup, ensure_ascii=False, indent=1).encode("utf-8")


def _short_text(value, limit=_BACKUP_MAX_TEXT):
    return isinstance(value, str) and 0 < len(value) <= limit


def _matching_roles(rows, assigned, year, month):
    """Tam tarihli görevleri kontrol et. Ek görevliler ayrı sütunda olmayabilir."""
    by_day = {}
    for person, column in assigned:
        by_day.setdefault(_column_day(column), set()).add(person)
    checked = set()
    for row in rows or []:
        when = parse_schedule_import_date(row.get("Tarih"))
        if not when or not when.get("year"):
            continue  # Eski serbest metinli etiket
        day = when["day"]
        placed = [v for k, v in row.items() if k != "Tarih" and v not in (None, "", "-")]
        if ((when["year"], when["month"]) != (year, month) or day in checked
                or len(set(placed)) != len(placed) or not set(placed) <= by_day.get(day, set())):
            return False
        checked.add(day)
    return True


def _valid_publication(pub, year, month):
    if not isinstance(pub, dict):
        return False
    try:
        team = json.loads(pub["team_members"])
        if not isinstance(team, list) or len(team) > _BACKUP_MAX_PEOPLE or not all(_short_text(p) for p in team):
            return False
        if pub.get("pref_json") and not _valid_backup_preferences(json.loads(pub["pref_json"])):
            return False
        if pub.get("settings_json") and not _valid_backup_month_settings(json.loads(pub["settings_json"])):
            return False
        rows = json.loads(pub.get("rows_liste_json") or "[]")
        cells = pub["data_rows"]
        if not isinstance(cells, list) or len(cells) > len(team) * 31 or not _valid_backup_rows(rows):
            return False
        seen = set()
        for p, c, assigned in cells:
            if p not in team or not _short_text(c, 50) or not isinstance(assigned, bool) or (p, c) in seen:
                return False
            seen.add((p, c))
        return _matching_roles(rows, [(p, c) for p, c, v in cells if v], year, month)
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def parse_backup(raw):
    """Yüklenen yedek dosyasını doğrular.

    Dönen değer (yedek, hatalar). Hata varsa yedek None'dır; dosya hiçbir
    şeye yazılmadan reddedilir.
    """
    if raw is None:
        return None, ["Dosya okunamadı."]
    if len(raw) > BACKUP_MAX_BYTES:
        return None, ["Dosya çok büyük (en fazla 20 MB)."]
    try:
        data = json.loads(raw.decode("utf-8-sig") if isinstance(raw, (bytes, bytearray)) else raw)
    except (UnicodeDecodeError, ValueError, RecursionError):
        # RecursionError: binlerce kat iç içe yazılmış dosya.
        return None, ["Dosya bir Nöbet yedeği değil (JSON okunamadı)."]
    if not isinstance(data, dict) or data.get("format") != BACKUP_FORMAT:
        return None, ["Dosya bir Nöbet yedeği değil."]
    if data.get("version") != BACKUP_VERSION:
        return None, ["Yedek dosyasının sürümü desteklenmiyor."]
    settings = data.get("settings")
    if settings is not None and not isinstance(settings, dict):
        return None, ["Yedekteki ayarlar bozuk."]
    if settings is not None and len(json.dumps(settings, ensure_ascii=False)) > _BACKUP_MAX_SETTINGS_BYTES:
        return None, ["Yedekteki ayarlar çok büyük."]
    schedules = data.get("schedules")
    if not isinstance(schedules, list) or len(schedules) > _BACKUP_MAX_SCHEDULES:
        return None, ["Yedekteki çizelge listesi bozuk."]

    errors = []
    clean = []
    seen = set()
    skipped = 0
    for index, item in enumerate(schedules, start=1):
        label = f"{index}. kayıt"
        if not isinstance(item, dict):
            errors.append(f"{label}: bozuk.")
            continue
        name, year, month = item.get("name"), item.get("year"), item.get("month")
        if not _short_text(name):
            errors.append(f"{label}: adı geçersiz.")
            continue
        if (isinstance(year, bool) or not isinstance(year, int) or not YEAR_MIN <= year <= YEAR_MAX
                or isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12):
            errors.append(f"{label} ({name}): yıl/ay geçersiz.")
            continue
        # Uygulama yalnızca "Otomatik_YYYY_AA" kayıtlarını kullanır; diğerleri
        # (eski elle kayıtlar) görünmeden yer kaplardı, geri yüklenmez.
        if name != otomatik_kayit_adi(year, month):
            skipped += 1
            continue
        key = (name, year, month)
        if key in seen:
            errors.append(f"{label} ({name} {month}/{year}): iki kez var.")
            continue
        seen.add(key)
        team, days, assigned = item.get("team"), item.get("days"), item.get("assigned")
        if (not isinstance(team, list) or len(team) > _BACKUP_MAX_PEOPLE
                or not all(_short_text(person) for person in team)):
            errors.append(f"{label} ({name} {month}/{year}): ekip listesi geçersiz.")
            continue
        if not isinstance(days, list) or len(days) > 31 or not all(_short_text(day, 50) for day in days):
            errors.append(f"{label} ({name} {month}/{year}): gün listesi geçersiz.")
            continue
        if (not isinstance(assigned, list)
                or not all(isinstance(cell, list) and len(cell) == 2 for cell in assigned)
                or not all(cell[0] in team and cell[1] in days for cell in assigned)):
            errors.append(f"{label} ({name} {month}/{year}): nöbetler geçersiz.")
            continue
        preferences, sched_settings, rows = item.get("preferences"), item.get("settings"), item.get("rows")
        if preferences is not None and not _valid_backup_preferences(preferences):
            errors.append(f"{label} ({name} {month}/{year}): tercihler geçersiz.")
            continue
        if sched_settings is not None and not _valid_backup_month_settings(sched_settings):
            errors.append(f"{label} ({name} {month}/{year}): ay ayarları geçersiz.")
            continue
        if (sched_settings is not None
                and len(json.dumps(sched_settings, ensure_ascii=False)) > _BACKUP_MAX_SETTINGS_BYTES):
            errors.append(f"{label} ({name} {month}/{year}): ay ayarları çok büyük.")
            continue
        if rows is not None and not _valid_backup_rows(rows):
            errors.append(f"{label} ({name} {month}/{year}): görev listesi geçersiz.")
            continue
        if not _matching_roles(rows, assigned, year, month):
            errors.append(f"{label}: görev listesi ile atamalar uyuşmuyor.")
            continue
        if item.get("publication") is not None and not _valid_publication(item["publication"], year, month):
            errors.append(f"{label}: yayın kopyası geçersiz.")
            continue
        if "published" in item and not isinstance(item["published"], bool):
            errors.append(f"{label} ({name} {month}/{year}): yayın bilgisi geçersiz.")
            continue
        if "uzman" in item and item["uzman"] is not None and not _valid_backup_uzman(item["uzman"]):
            errors.append(f"{label} ({name} {month}/{year}): uzman listesi geçersiz.")
            continue
        entry = {
            "name": name, "year": year, "month": month,
            "team": list(dict.fromkeys(team)), "days": list(dict.fromkeys(days)),
            "assigned": [tuple(cell) for cell in assigned],
            "preferences": preferences, "settings": sched_settings, "rows": rows,
        }
        for key in ("published", "uzman", "publication"):
            if key in item:
                entry[key] = item[key]
        clean.append(entry)
    if not errors and sum(len(item["team"]) * len(item["days"]) for item in clean) > _BACKUP_MAX_CELLS:
        errors.append("Yedek çok büyük (çok fazla kişi/gün).")
    if errors:
        return None, errors[:10]
    return {
        "created_at": str(data.get("created_at") or "")[:40],
        "settings": settings,
        "schedules": clean,
        "skipped": skipped,
    }, []


def _valid_backup_uzman(uzman):
    """Uzman listesi {"file_name": ad, "days": {"1": [ad1, ad2], ...}} biçiminde olmalı."""
    if not isinstance(uzman, dict) or not _short_text(uzman.get("file_name")):
        return False
    days = uzman.get("days")
    if not isinstance(days, dict) or len(days) > 31:
        return False
    return all(
        isinstance(day, str) and day.isdigit() and 1 <= int(day) <= 31
        and isinstance(names, list) and len(names) <= MAX_PEOPLE_PER_SHIFT
        and all(isinstance(n, str) and len(n) <= _BACKUP_MAX_TEXT for n in names)
        for day, names in days.items()
    )


def _valid_backup_preferences(preferences):
    """Tercihler {gün: {kişi: 0-4}} biçiminde olmalı (pandas to_json çıktısı)."""
    if not isinstance(preferences, dict) or len(preferences) > 31:
        return False
    for day, column in preferences.items():
        if not _short_text(day, 50) or not isinstance(column, dict) or len(column) > _BACKUP_MAX_PEOPLE:
            return False
        for person, value in column.items():
            if not _short_text(person) or isinstance(value, bool):
                return False
            if value is not None and (not isinstance(value, (int, float)) or not 0 <= value <= MAX_PREF_CODE):
                return False
    return True


def _valid_backup_month_settings(settings):
    """Ay ayarları uygulamanın yazdığı biçimde olmalı:
    {"locked": [[kişi, gün], ...], "hidden": {kişi: {"shifts": [...], "prefs": {...}}}}.

    Liste ya da sözlük olması gereken yerde başka bir değer ("locked": 5 gibi)
    geri yüklendikten sonra o ay her açılışta program hatası veriyordu.
    Bilinmeyen başka alanlar (eski sürümlerden kalan) reddedilmez.
    """
    if not isinstance(settings, dict) or not isinstance(settings.get("locked") or [], list):
        return False
    hidden = settings.get("hidden") or {}
    return isinstance(hidden, dict) and all(
        isinstance(data, dict)
        and isinstance(data.get("shifts", []), list)
        and isinstance(data.get("prefs", {}), dict)
        for data in hidden.values()
    )


def _valid_backup_rows(rows):
    """Görev listesi: en fazla 31 satır, her satır kısa metin değerli sözlük."""
    if not isinstance(rows, list) or len(rows) > 31:
        return False
    for row in rows:
        if not isinstance(row, dict) or len(row) > 60:
            return False
        for key, value in row.items():
            if not _short_text(key):
                return False
            if value is not None and not isinstance(value, (str, int, float)):
                return False
            if isinstance(value, str) and len(value) > _BACKUP_MAX_TEXT:
                return False
    return True


def backup_summary(backup):
    """"14 ay (Ocak 2026 – Şubat 2027), ekip ve ayarlar" gibi kısa açıklama."""
    schedules = backup.get("schedules") or []
    parts = []
    if schedules:
        periods = sorted({(item["year"], item["month"]) for item in schedules})
        first, last = periods[0], periods[-1]
        span = f"{TR_AY_ADLARI[first[1]]} {first[0]}"
        if last != first:
            span += f" – {TR_AY_ADLARI[last[1]]} {last[0]}"
        parts.append(f"{len(periods)} ay ({span})")
    if backup.get("settings"):
        parts.append("ekip ve ayarlar")
    return ", ".join(parts) if parts else "boş yedek"


# Uygulamada saklanan yedekler: her ay için Yedekle tuşuyla alınan tek yedek
# ve son geri yüklemeden önceki hâlin tek kopyası (year=0, tüm veri).
SNAPSHOT_MANUAL = "Yedekle"
SNAPSHOT_BEFORE_RESTORE = "Geri yükleme öncesi"
# Günün ilk açılışında alınan tüm veri kopyası; haftanın her günü için tek
# yer (year=0, month=1..7) olduğundan son 7 günün kopyası kalır.
SNAPSHOT_DAILY = "Günlük otomatik"


def daily_snapshot_due(snapshots, today):
    """Bugünün (``today``: date) günlük kopyası henüz alınmadıysa True."""
    return not any(
        item.get("reason") == SNAPSHOT_DAILY and str(item.get("created_tr", ""))[:10] == today.isoformat()
        for item in snapshots
    )


def snapshot_time_text(item):
    """"2026-10-16 12:05" -> "16.10.2026 12:05"."""
    text = str(item.get("created_tr", ""))
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M").strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return text


def snapshot_label(item):
    """Listede görünen satır: "Mart 2026 · 10.03.2026 14:20 yedeklendi"."""
    try:
        period = f"{TR_AY_ADLARI[int(item.get('month'))]} {int(item.get('year'))}"
    except (TypeError, ValueError, IndexError, KeyError):
        period = "?"
    return f"{period} · {snapshot_time_text(item)} yedeklendi"


def month_backup(backup, year, month):
    """Tüm veriden yalnızca o ayın otomatik kaydını içeren yedek (ayarlar hariç)."""
    name = otomatik_kayit_adi(year, month)
    return {
        **backup,
        "settings": None,
        "schedules": [item for item in backup.get("schedules") or [] if item.get("name") == name],
    }


def backup_reminder(last_backup_text, today=None, days=30):
    """Son yedek eskiyse ya da hiç yoksa hatırlatma metni, değilse None."""
    today = today or now_tr().date()
    try:
        last = datetime.strptime(str(last_backup_text or "")[:10], "%Y-%m-%d").date()
    except ValueError:
        return "Henüz yedek indirilmedi."
    age = (today - last).days
    if age >= days:
        return f"Son yedek {age} gün önce indirildi."
    return None


# Yüklendiği andaki dosya zamanı: nobet_tazele.py bu farklılaşınca modülü yeniden
# yükler (Streamlit Cloud yeni kodu çekse de eski modül hafızada kalabiliyordu).
# En sonda: yükleme yarıda hata verirse damga eski kalır, sonraki çalışma yeniden dener.
_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
