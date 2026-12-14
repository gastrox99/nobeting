"""Çizelgelerin karşılaştırılabilir ölçüleri ve puanları."""
import os
from nobet_kurallar import monthly_balance
from nobet_algoritma import (
    alternate_day_chains, has_total_limit, is_friday_column, pair_repeat_excess,
    prior_weekend_weeks, soft_issues, spread_targets, together_split_count,
)


# Önem sırası (kullanıcı: hafta sonu/tatil > Cuma; toplam farkı en fazla 1 kuralı).
PRIMARY_METRICS = ("unfilled", "min_short", "total", "weekend", "load", "special", "holiday", "friday")
SECONDARY_METRICS = (
    "together_split", "consecutive_weekends", "alt_chain", "avoid", "pair_repeat", "missed_preference", "long_gap",
    "spread", "soft", "total_history", "special_history", "holiday_history", "chain_extra",
)
METRIC_LABELS = {
    "unfilled": "boş nöbet",
    "total": "toplam nöbet farkı",
    "weekend": "hafta sonu farkı",
    "load": "toplam ve hafta sonu yük farkı",
    "chain_extra": "uzun gün aşırı dizi cezası",
    "special": "hafta sonu/tatil farkı",
    "holiday": "tatil farkı",
    "friday": "Cuma farkı",
    "total_history": "önceki aylarla toplam farkı",
    "together_split": "birlikte nöbet isteyenlerin ayrı düştüğü gün",
    "consecutive_weekends": "art arda hafta sonu nöbeti",
    "alt_chain": "üst üste gün aşırı nöbet",
    "soft": "karşılanmayan esnek hedef",
    "avoid": "kaçınılan güne düşen nöbet",
    "pair_repeat": "aynı ikilinin fazladan birlikte nöbeti",
    "missed_preference": "karşılanmayan tercih",
    "long_gap": "uzun nöbetsiz dönem (gün)",
}
WEIGHTS = {
    "unfilled": 100_000_000_000,
    "min_short": 10_000_000_000,
    "total": 1_000_000_000,
    "weekend": 20_000_000,
    "load": 2_000_000,
    "special_history": 1_000,
    "holiday_history": 1_000,
    "chain_extra": 30_000,
    "soft": 120_000,
    "avoid": 150_000,
    "together_split": 150_000,
    "missed_preference": 120_000,
    "special": 100_000,
    "alt_chain": 30_000,
    "holiday": 20_000,
    "friday": 5_000,
    "total_history": 1_000,
    "consecutive_weekends": 60,
    "pair_repeat": 30,
    "long_gap": 15,
    "spread": 1,
}
# Boş nöbet doldurulurken "kötüleşemez" sınırından çıkan öncelikli dengeler.
_FILL_RELAXED = ("weekend", "load", "special", "holiday", "friday")
# Geçmiş aylardan gelen farklar kesirli olabilir (ör. 2/9); çözücü yalnız tam
# sayı kabul ettiği için bu ölçüler 100 ile çarpılıp kuruşa yuvarlanır.
SCALE = 100
SCALED_METRICS = ("special_history", "holiday_history", "total_history")


def _history(values):
    """Geçmiş farklarını iki basamağa yuvarlar (çözücü ve ölçüler aynı sayıyı görsün)."""
    return {p: round(float(v), 2) for p, v in (values or {}).items()}


def _is_special(info):
    return bool(info["weekend"] or info["holiday"])


def _pref(df_preferred, person, column):
    if df_preferred is None or person not in df_preferred.index or column not in df_preferred.columns:
        return 0
    try:
        return int(df_preferred.at[person, column])
    except (TypeError, ValueError):
        return 0


def _spread_pairs(people, columns, gun_detaylari, min_bosluk, kisi_sayisi):
    """Aya yayma cezası: ideal aralıktan yakın iki nöbet → (kişi, sütun1, sütun2, ceza)."""
    ideal = len(people) / max(1, kisi_sayisi)
    days = {c: gun_detaylari[c]["day_num"] for c in columns}
    pairs = []
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            distance = days[second] - days[first]
            if min_bosluk < distance < ideal:
                weight = int(round(ideal - distance))
                if weight > 0:
                    pairs.append((first, second, weight))
    return pairs


def _long_gap_windows(people, columns, gun_detaylari, kisi_sayisi, person_limits=None):
    """Uzun boşluk ölçüsü: kişi başı, beklenen aralığın 2 katı uzunluğundaki
    ardışık gün pencereleri → (kişi, [sütunlar]). Hiç nöbet düşmeyen her
    pencere 1 puandır; boşluk pencereden uzadıkça her gün 1 puan artar."""
    gaps, _ = spread_targets(people, len(columns), kisi_sayisi, person_limits)
    ordered = sorted(columns, key=lambda c: gun_detaylari[c]["day_num"])
    windows = []
    for p in people:
        width = int(round(2 * gaps[p])) + 1
        for start in range(0, len(ordered) - width + 1):
            windows.append((p, ordered[start:start + width]))
    return windows


def long_chains(columns, days):
    """Üçlüler ayrıca sayılır. Dördüncü ve beşinci nöbette ek ceza."""
    by_day = {days[c]: c for c in columns}
    for start in by_day:
        for size, cost in ((4, 3), (5, 12)):
            seq = range(start, start + 2 * size, 2)
            if all(d in by_day for d in seq):
                yield [by_day[d] for d in seq], cost


def schedule_metrics(schedule, people, columns, gun_detaylari, kisi_sayisi, min_bosluk,
                     person_limits=None, df_preferred=None, history_special=None,
                     history_total=None, history_holiday=None, together_pairs=None,
                     initial_last_shift=None):
    """Çizelgenin adalet ölçüleri (hepsinde az = iyi). İyileştir öncesi/sonrası karşılaştırılır."""
    person_limits = person_limits or {}
    history_special = history_special or {}
    history_total = history_total or {}
    history_holiday = history_holiday or {}

    def assigned(person, column):
        return bool(person in schedule.index and column in schedule.columns and schedule.at[person, column])

    def spread(values, name=None):
        return round(max(values) - min(values), 2) if values else 0

    totals = {p: sum(assigned(p, c) for c in columns) for p in people}
    free = [p for p in people if not has_total_limit(person_limits.get(p, {}))]
    # Fark, tablodaki en çok ile en azdır. Sınırı olan kişi dışarıda kalırsa
    # ekran "fark 0" derken tabloda bir kişi 0, diğerleri 2 görünebiliyor.
    weekends = {p: sum(assigned(p, c) for c in columns if gun_detaylari[c]["weekend"]) for p in people}
    specials = {p: sum(assigned(p, c) for c in columns if _is_special(gun_detaylari[c])) for p in people}
    holidays = {p: sum(assigned(p, c) for c in columns if gun_detaylari[c]["holiday"]) for p in people}

    def past(counts, history):
        return spread([counts[p] + history.get(p, 0) for p in people]) if history else 0

    has_friday = any(is_friday_column(gun_detaylari[c]) for c in columns)
    weeks = sorted({gun_detaylari[c]["week"] for c in columns if gun_detaylari[c]["weekend"]})
    prior = prior_weekend_weeks(gun_detaylari, initial_last_shift)
    consecutive = 0
    for p in people:
        worked = {w for w in weeks if any(
            assigned(p, c) for c in columns if gun_detaylari[c]["weekend"] and gun_detaylari[c]["week"] == w
        )}
        if p in prior and prior[p] + 1 in worked:
            consecutive += 1
        consecutive += sum(1 for w in worked if w + 1 in worked)
    pairs = _spread_pairs(people, columns, gun_detaylari, min_bosluk, kisi_sayisi)
    windows = _long_gap_windows(people, columns, gun_detaylari, kisi_sayisi, person_limits)
    return {
        "unfilled": sum(max(0, kisi_sayisi - sum(assigned(p, c) for p in people)) for c in columns),
        "min_short": sum(
            max(0, person_limits[p].get("min", 0) - totals[p]) for p in people if p in person_limits
        ),
        **monthly_balance(totals, weekends, free, spread),
        "special": spread(list(specials.values())),
        "holiday": spread(list(holidays.values())),
        "special_history": past(specials, history_special),
        "holiday_history": past(holidays, history_holiday),
        "friday": spread([
            sum(assigned(p, c) for c in columns if is_friday_column(gun_detaylari[c])) for p in people
        ]) if has_friday else 0,
        "total_history": spread([totals[p] + history_total.get(p, 0) for p in free])
        if history_total and len(free) >= 2 else 0,
        "consecutive_weekends": consecutive,
        "soft": sum(len(soft_issues({c for c in columns if assigned(p, c)}, gun_detaylari, person_limits[p],
                                    (initial_last_shift or {}).get(p)))
                    for p in people if any(k.startswith("soft_") for k in person_limits.get(p, {}))),
        "avoid": sum(1 for p in people for c in columns if assigned(p, c) and _pref(df_preferred, p, c) == 2),
        "missed_preference": sum(
            1 for p in people for c in columns if not assigned(p, c) and _pref(df_preferred, p, c) == 1
        ),
        "pair_repeat": pair_repeat_excess(schedule, people, columns, kisi_sayisi, exempt=together_pairs),
        "together_split": together_split_count(schedule, together_pairs, columns),
        "chain_extra": sum(cost for seq, cost in long_chains(columns, {c: gun_detaylari[c]["day_num"] for c in columns})
                           for p in people if all(assigned(p, c) for c in seq)),
        "alt_chain": alternate_day_chains(
            schedule, people, columns, {c: gun_detaylari[c]["day_num"] for c in columns}
        ),
        "long_gap": sum(1 for p, window in windows if not any(assigned(p, c) for c in window)),
        "spread": sum(
            weight for p in people for first, second, weight in pairs
            if assigned(p, first) and assigned(p, second)
        ),
    }


def weighted_score(metrics):
    return sum(weight * metrics.get(name, 0) for name, weight in WEIGHTS.items())


def improvement_lines(before, after):
    """Kullanıcıya gösterilecek değişiklikler: ["Cuma farkı 2 → 1", ...]."""
    lines = []
    if before.get("rule_breaking"):
        lines.append(f"kural dışı nöbet {before['rule_breaking']} → 0")
    for name in PRIMARY_METRICS + SECONDARY_METRICS:
        if name in METRIC_LABELS and after.get(name, 0) != before.get(name, 0):
            lines.append(f"{METRIC_LABELS[name]} {before.get(name, 0):g} → {after.get(name, 0):g}")
    if not lines and after["spread"] < before["spread"]:
        lines.append("nöbetler aya daha düzenli yayıldı")
    return lines


_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
