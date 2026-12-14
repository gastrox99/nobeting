"""Geçmiş dönem nöbet sayıları ve dengeleme hesapları."""
import os
from datetime import date
from nobet_gunler import _column_day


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


_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
