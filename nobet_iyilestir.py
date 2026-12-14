# -*- coding: utf-8 -*-
"""İyileştir: mevcut çizelgeyi OR-Tools (CP-SAT) ile daha adil hâle getirir.

Simülasyonun yerine geçmez; onun bulduğu listeden başlar. Kurallar
(izin, dinlenme, günlük kişi sayısı, yasak ikili, en fazla nöbet, en fazla
hafta sonu, kilitli nöbetler) aynen uygulanır. Birlikte nöbet isteyen
ikililer ikincil ölçüler arasındadır. Boş yer doldurma, aylık toplam,
hafta sonu ve birleşik yük sırasıyla değerlendirilir. Kişisel limiti
olanların nöbet sayısı değişmez. Hafta sonu sınırı olanın hafta sonu sayısı,
sınırın içindeyse, değişmez. Boş nöbet varsa bu ikisi sınırın içinde yalnız
dolan boş kadar artabilir. Çözücü bunların
içinde tercihleri, art arda hafta sonlarını ve nöbet aralıklarını da
iyileştirir. ortools yalnızca düğmeye basılınca yüklenir.
"""
import os
from itertools import combinations
from time import monotonic
from nobet_kurallar import monthly_balance, work_rule_issues

import pandas as pd

from nobet_algoritma import add_work_constraints, soft_issues
from nobet_core import (
    add_place_capacity, place_capacity_issues,
    alternate_day_chains, has_total_limit, is_friday_column, pair_repeat_allowed, pair_repeat_excess, prior_weekend_weeks, special_cap, spread_targets,
    together_split_count,
)

from nobet_adalet import (  # noqa: F401
    PRIMARY_METRICS, SECONDARY_METRICS, METRIC_LABELS, WEIGHTS,
    SCALE, SCALED_METRICS, _history,
    _is_special, _pref, _spread_pairs, _long_gap_windows,
    schedule_metrics, weighted_score, improvement_lines, long_chains,
)

def rule_breaking_shifts(current, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk,
                         forbidden_pairs=None, fixed_assignments=None, initial_last_shift=None):
    """Kilitli olmayan, kurala uymayan nöbet sayısı (izin günü, dinlenme, yasak ikili).

    İyileştir çözüm bulamadığında nedenini söylemek için kullanılır.
    """
    fixed = set(fixed_assignments or ())
    initial = initial_last_shift or {}
    days = {c: gun_detaylari[c]["day_num"] for c in columns}

    def assigned(p, c):
        return bool(p in current.index and c in current.columns and current.at[p, c])

    bad = set()
    for p in people:
        mine = [c for c in columns if assigned(p, c)]
        for c in mine:
            if (p, c) in fixed:
                continue
            if p in df_unwanted_bool.index and c in df_unwanted_bool.columns and bool(df_unwanted_bool.at[p, c]):
                bad.add((p, c))
            if p in initial and days[c] - initial[p] <= min_bosluk:
                bad.add((p, c))
            if any(o != c and abs(days[o] - days[c]) <= min_bosluk for o in mine):
                bad.add((p, c))
    for c in columns:
        for a, b in (forbidden_pairs or ()):
            if assigned(a, c) and assigned(b, c):
                bad.update(cell for cell in ((a, c), (b, c)) if cell not in fixed)
    return len(bad)


def respects_priorities(before, after):
    if after["min_short"] > before["min_short"]:
        return False
    for key in ("unfilled", "total", "weekend", "load"):
        if after[key] != before[key]:
            return after[key] < before[key]
    return all(after[k] <= before[k] for k in ("special", "holiday", "friday"))


def improve_cycles(frame, people, columns, blocked, details, gap, count, metrics_args,
                   fixed, forbidden, allowed, groups, deadline):
    """Aynı sayıda nöbeti koruyan ikili ve iki yönde üçlü değişimleri dene."""
    if monotonic() >= deadline:
        return frame
    limits = metrics_args.get("person_limits") or {}
    previous = metrics_args.get("initial_last_shift") or {}

    def assess(table):
        return schedule_metrics(table, people, columns, details, count, gap, **metrics_args)

    def valid(table, changed):
        if rule_breaking_shifts(table, people, columns, blocked, details, gap, forbidden, fixed, previous):
            return False
        if allowed and place_capacity_issues(table, details, groups, allowed):
            return False
        for p in changed:
            mine = {c for c in columns if table.at[p, c]}
            if work_rule_issues(mine, details, limits.get(p, {}), previous.get(p)):
                return False
            # Toplamlar değişmez. Kişisel özel gün sayısı da CP-SAT gibi sabit.
            if special_cap(limits, p) < 999:
                special = [c for c in columns if _is_special(details[c])]
                if sum(c in mine for c in special) != sum(bool(frame.at[p, c]) for c in special):
                    return False
        return True

    best = assess(frame)
    # Her iki boyuta da süre ayır. Kabul edilen hamleden sonra listeyi yeniden oku.
    half = (deadline + monotonic()) / 2
    for size, end in ((2, half), (3, deadline)):
        while monotonic() < end:
            cells = [(p, c) for c in columns for p in people if frame.at[p, c] and (p, c) not in fixed]
            found = False
            for combo in combinations(cells, size):
                if monotonic() >= end:
                    break
                persons, cols = zip(*combo)
                if len(set(persons)) < size or len(set(cols)) < size:
                    continue
                for step in range(1, size):
                    new = list(zip(persons, cols[step:] + cols[:step]))
                    if any(frame.at[p, c] or (p in blocked.index and c in blocked.columns
                                               and blocked.at[p, c]) for p, c in new):
                        continue
                    trial = frame.copy()
                    for cell in combo:
                        trial.at[cell] = False
                    for cell in new:
                        trial.at[cell] = True
                    if not valid(trial, persons):
                        continue
                    result = assess(trial)
                    if respects_priorities(best, result) and weighted_score(result) < weighted_score(best):
                        frame, best, found = trial, result, True
                        break
                if found:
                    break
            if not found:
                break
    return frame


def improve_schedule(current, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk, kisi_sayisi,
                     forbidden_pairs=None, person_limits=None, df_preferred=None,
                     fixed_assignments=None, initial_last_shift=None, history_special=None,
                     history_total=None, history_holiday=None, time_limit=5.0, together_pairs=None,
                     allowed=None, place_groups=()):
    """Mevcut çizelgeden daha iyisini arar.

    Dönen değer (yeni_çizelge, önceki_ölçüler, yeni_ölçüler). Daha iyisi
    bulunamazsa yeni_çizelge None olur. Alt sıradaki denge yalnız daha
    yüksek öncelikli bir ölçü iyileşirse gevşeyebilir.
    """
    from ortools.sat.python import cp_model

    person_limits = person_limits or {}
    history_special = _history(history_special)
    history_total = _history(history_total)
    history_holiday = _history(history_holiday)
    initial_last_shift = initial_last_shift or {}
    fixed = {(p, c) for p, c in (fixed_assignments or ()) if p in people and c in columns}
    together_pairs = {
        tuple(sorted(pair)) for pair in (together_pairs or ())
        if pair[0] in people and pair[1] in people and tuple(sorted(pair)) not in set(forbidden_pairs or ())
    } if kisi_sayisi >= 2 else set()
    metric_args = dict(
        person_limits=person_limits, df_preferred=df_preferred, history_special=history_special,
        history_total=history_total, history_holiday=history_holiday, together_pairs=together_pairs,
        initial_last_shift=initial_last_shift,
    )
    before = schedule_metrics(current, people, columns, gun_detaylari, kisi_sayisi, min_bosluk, **metric_args)
    days = {c: gun_detaylari[c]["day_num"] for c in columns}

    model = cp_model.CpModel()
    # Boş nöbet varken dondurulan sayıların artışı (aşağıda dolan boş sayısıyla sınırlanır).
    grow_total, grow_special = [], []
    x = {(p, c): model.NewBoolVar(f"x_{i}_{j}") for i, p in enumerate(people) for j, c in enumerate(columns)}

    if allowed:
        for c in columns:
            add_place_capacity(model, x, c, place_groups, allowed.get(days[c]))

    # Kurallar: simülasyonla aynı. Kilitli nöbet her zaman kalır.
    soft = []
    for p in people:
        soft.extend(add_work_constraints(model, x, p, gun_detaylari, person_limits.get(p, {}), initial_last_shift.get(p)))
        for c in columns:
            if (p, c) in fixed:
                model.Add(x[p, c] == 1)
                continue
            if p in df_unwanted_bool.index and c in df_unwanted_bool.columns and bool(df_unwanted_bool.at[p, c]):
                model.Add(x[p, c] == 0)
            if p in initial_last_shift and days[c] - initial_last_shift[p] <= min_bosluk:
                model.Add(x[p, c] == 0)
        for i, first in enumerate(columns):
            for second in columns[i + 1:]:
                if days[second] - days[first] <= min_bosluk and not ((p, first) in fixed and (p, second) in fixed):
                    model.Add(x[p, first] + x[p, second] <= 1)
        sp_cap = special_cap(person_limits, p)
        if sp_cap < 999:
            locked_sp = sum(1 for c in columns if (p, c) in fixed and _is_special(gun_detaylari[c]))
            special_vars = [x[p, c] for c in columns if _is_special(gun_detaylari[c])]
            model.Add(sum(special_vars) <= max(sp_cap, locked_sp))
            # Toplam limiti olan kişinin nöbet sayısı dondurulur; hafta sonu
            # sınırı olanın hafta sonu sayısı da, sınırın içindeyse, öyle kalır.
            # Yoksa çözücü bu nöbeti hafta içine kaydırıp farkı küçültüyor.
            current_sp = sum(
                1 for c in columns
                if p in current.index and c in current.columns and bool(current.at[p, c])
                and _is_special(gun_detaylari[c])
            )
            if locked_sp <= current_sp <= sp_cap:
                if before["unfilled"]:
                    model.Add(sum(special_vars) >= current_sp)
                    grow_special.append(sum(special_vars) - current_sp)
                else:
                    model.Add(sum(special_vars) == current_sp)
        if has_total_limit(person_limits.get(p, {})):
            locked = sum(1 for c in columns if (p, c) in fixed)
            cap = max(person_limits[p].get("max", 999), locked)
            model.Add(sum(x[p, c] for c in columns) <= cap)
            # Limitli kişi toplam dengesinde sayılmaz; nöbet sayısı da değişmesin
            # (yoksa çözücü fazla/eksik nöbeti ona yükleyip diğerlerini dengeliyordu).
            current_total = sum(
                1 for c in columns if p in current.index and c in current.columns and bool(current.at[p, c])
            )
            if current_total <= cap:
                if current_total >= person_limits[p].get("min", 0):
                    if before["unfilled"]:
                        model.Add(sum(x[p, c] for c in columns) >= current_total)
                        grow_total.append(sum(x[p, c] for c in columns) - current_total)
                    else:
                        model.Add(sum(x[p, c] for c in columns) == current_total)
                else:
                    # Alt sınırın altındaki kişinin nöbeti azalmaz; çözücü eksiği kapatabilir.
                    model.Add(sum(x[p, c] for c in columns) >= current_total)
    for c in columns:
        for a, b in (forbidden_pairs or ()):
            if a in people and b in people and not ((a, c) in fixed and (b, c) in fixed):
                model.Add(x[a, c] + x[b, c] <= 1)

    def range_of(exprs, terms_name, bound=1000):
        high = model.NewIntVar(-bound, bound, f"hi_{terms_name}")
        low = model.NewIntVar(-bound, bound, f"lo_{terms_name}")
        model.AddMaxEquality(high, exprs)
        model.AddMinEquality(low, exprs)
        value = model.NewIntVar(0, 2 * bound, terms_name)
        model.Add(value == high - low)
        return value

    expr = {"soft": sum(soft)}
    unfilled = []
    for c in columns:
        locked = sum(1 for p in people if (p, c) in fixed)
        gap = model.NewIntVar(0, kisi_sayisi, f"u_{days[c]}")
        model.Add(sum(x[p, c] for p in people) <= max(kisi_sayisi, locked))
        model.Add(sum(x[p, c] for p in people) + gap >= kisi_sayisi)
        unfilled.append(gap)
    expr["unfilled"] = sum(unfilled)
    # Sınırlı kişiye yalnız boş günleri doldurmak için nöbet eklenir; başkasının fazlası ona aktarılmaz.
    if grow_total:
        model.Add(sum(grow_total) <= before["unfilled"] - expr["unfilled"])
    if grow_special:
        special_gaps = [gap for c, gap in zip(columns, unfilled) if _is_special(gun_detaylari[c])]
        special_before = sum(
            max(0, kisi_sayisi - sum(1 for p in people if p in current.index and c in current.columns
                                     and bool(current.at[p, c])))
            for c in columns if _is_special(gun_detaylari[c])
        )
        model.Add(sum(grow_special) <= special_before - sum(special_gaps))
    totals = {p: sum(x[p, c] for c in columns) for p in people}
    shorts = []
    for p, limits in person_limits.items():
        if p in people and limits.get("min", 0) > 0:
            short = model.NewIntVar(0, limits["min"], f"short_{len(shorts)}")
            model.Add(short >= limits["min"] - totals[p])
            shorts.append(short)
    expr["min_short"] = sum(shorts)
    free = [p for p in people if not has_total_limit(person_limits.get(p, {}))]

    def count(p, test):
        return sum(x[p, c] for c in columns if test(gun_detaylari[c]))

    def scaled_range(values, history, terms_name, group, monthly):
        # SCALE ile çarpılmış tam sayılar: kesirli geçmiş farkı modele girebilsin.
        cumulative = range_of(
            [SCALE * values[p] + int(round(SCALE * history.get(p, 0))) for p in group],
            terms_name, bound=1000 * SCALE,
        )
        unequal = model.NewBoolVar("")
        model.Add(monthly > 0).OnlyEnforceIf(unequal)
        model.Add(monthly == 0).OnlyEnforceIf(unequal.Not())
        penalty = model.NewIntVar(0, 2000 * SCALE, "")
        model.Add(penalty == cumulative).OnlyEnforceIf(unequal)
        model.Add(penalty == 0).OnlyEnforceIf(unequal.Not())
        return penalty

    weekends = {p: count(p, lambda d: d["weekend"]) for p in people}
    specials = {p: count(p, _is_special) for p in people}
    holidays = {p: count(p, lambda d: d["holiday"]) for p in people}
    expr.update(monthly_balance(totals, weekends, free, range_of))
    expr["special"] = range_of(list(specials.values()), "special")
    expr["holiday"] = range_of(list(holidays.values()), "holiday")
    for key, counts, past in (("special_history", specials, history_special),
                              ("holiday_history", holidays, history_holiday)):
        expr[key] = scaled_range(counts, past, key, people, expr[key.removesuffix("_history")]) if past else 0
    expr["friday"] = range_of(
        [count(p, is_friday_column) for p in people], "friday"
    ) if any(is_friday_column(gun_detaylari[c]) for c in columns) else 0
    expr["total_history"] = scaled_range(
        totals, history_total, "total_history", free, expr["total"]
    ) if history_total and len(free) >= 2 else 0

    weeks = sorted({gun_detaylari[c]["week"] for c in columns if gun_detaylari[c]["weekend"]})
    prior = prior_weekend_weeks(gun_detaylari, initial_last_shift)
    consecutive = []
    for p in people:
        worked = {}
        for w in weeks:
            worked[w] = model.NewBoolVar("")
            model.AddMaxEquality(worked[w], [
                x[p, c] for c in columns if gun_detaylari[c]["weekend"] and gun_detaylari[c]["week"] == w
            ])
        for w in weeks:
            if w + 1 in worked:
                both = model.NewBoolVar("")
                model.Add(both >= worked[w] + worked[w + 1] - 1)
                consecutive.append(both)
        nxt = prior.get(p)
        if nxt is not None and nxt + 1 in worked:
            link = model.NewBoolVar("")
            model.Add(link == worked[nxt + 1])
            consecutive.append(link)
    expr["consecutive_weekends"] = sum(consecutive)
    expr["avoid"] = sum(x[p, c] for p in people for c in columns if _pref(df_preferred, p, c) == 2)
    expr["missed_preference"] = sum(1 - x[p, c] for p in people for c in columns if _pref(df_preferred, p, c) == 1)
    spread_terms = []
    for p in people:
        for first, second, weight in _spread_pairs(people, columns, gun_detaylari, min_bosluk, kisi_sayisi):
            both = model.NewBoolVar("")
            model.Add(both >= x[p, first] + x[p, second] - 1)
            spread_terms.append(weight * both)
    expr["spread"] = sum(spread_terms)
    # Aynı ikili: beklenenden fazla ortak nöbet (schedule_metrics ile aynı ölçü).
    pair_terms = []
    if kisi_sayisi >= 2 and len(people) >= 2:
        pair_limit = pair_repeat_allowed(len(people), len(columns), kisi_sayisi)
        for i, a in enumerate(people):
            for b in people[i + 1:]:
                if tuple(sorted((a, b))) in together_pairs:
                    continue
                together = []
                for c in columns:
                    both = model.NewBoolVar("")
                    model.Add(both >= x[a, c] + x[b, c] - 1)
                    together.append(both)
                excess = model.NewIntVar(0, len(columns), "")
                model.Add(excess >= sum(together) - pair_limit)
                pair_terms.append(excess)
    expr["pair_repeat"] = sum(pair_terms)
    # Birlikte nöbet isteyenler: ikiliden yalnız birinin nöbetçi olduğu günler.
    split_terms = []
    for a, b in sorted(together_pairs):
        for c in columns:
            split = model.NewBoolVar("")
            model.Add(split >= x[a, c] - x[b, c])
            model.Add(split >= x[b, c] - x[a, c])
            split_terms.append(split)
    expr["together_split"] = sum(split_terms)
    long_gap_terms = []
    for p, window in _long_gap_windows(people, columns, gun_detaylari, kisi_sayisi, person_limits):
        empty = model.NewBoolVar("")
        model.Add(sum(x[p, c] for c in window) + empty >= 1)
        long_gap_terms.append(empty)
    expr["long_gap"] = sum(long_gap_terms)
    # Gün aşırı zincir: d, d+2, d+4 üçlüsünün hepsi doluysa 1 (schedule_metrics ile aynı ölçü).
    by_day = {days[c]: c for c in columns}
    chain_terms = []
    for p in people:
        for d, c in by_day.items():
            if d + 2 in by_day and d + 4 in by_day:
                triple = model.NewBoolVar("")
                model.Add(triple >= x[p, c] + x[p, by_day[d + 2]] + x[p, by_day[d + 4]] - 2)
                chain_terms.append(triple)
    expr["alt_chain"] = sum(chain_terms)
    extra = []
    for seq, cost in long_chains(columns, days):
        for p in people:
            full = model.NewBoolVar("")
            model.Add(full >= sum(x[p, c] for c in seq) - len(seq) + 1)
            extra.append(cost * full)
    expr["chain_extra"] = sum(extra)

    # Yalnız daha yüksek öncelikli bir iyileşme, alttaki sınırı gevşetebilir.
    # Boş gün için gerekirse uygun kişiye fazladan nöbet verilir (#279 B → C).
    model.Add(expr["min_short"] <= before["min_short"])
    unchanged = []
    for key in ("unfilled", "total", "weekend", "load"):
        model.Add(expr[key] <= before[key]).OnlyEnforceIf(unchanged)
        improved_key = model.NewBoolVar("better_" + key)
        model.Add(expr[key] < before[key]).OnlyEnforceIf(improved_key)
        unchanged.append(improved_key.Not())
    for key in ("special", "holiday", "friday"):
        model.Add(expr[key] <= before[key]).OnlyEnforceIf(unchanged)
    model.Minimize(sum(
        (WEIGHTS[name] // SCALE if name in SCALED_METRICS else WEIGHTS[name]) * expr[name] for name in WEIGHTS
    ))
    for p in people:
        for c in columns:
            model.AddHint(x[p, c], bool(p in current.index and c in current.columns and current.at[p, c]))

    solver = cp_model.CpSolver()
    reserve = min(0.35, float(time_limit) * 0.1)
    solver.parameters.max_time_in_seconds = float(time_limit) - reserve
    solver.parameters.num_workers = max(1, min(4, os.cpu_count() or 1))
    solver.parameters.random_seed = 0
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, before, before

    improved = pd.DataFrame(False, index=list(current.index), columns=list(current.columns))
    for (p, c), var in x.items():
        if solver.Value(var):
            improved.at[p, c] = True
    improved = improve_cycles(improved, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk,
                              kisi_sayisi, metric_args, fixed, forbidden_pairs, allowed, place_groups,
                              monotonic() + reserve)
    after = schedule_metrics(improved, people, columns, gun_detaylari, kisi_sayisi, min_bosluk, **metric_args)
    # Girişte kural dışı nöbet varsa çözücünün kurala uyan listesi puana bakılmadan
    # kabul edilir; yoksa bozuk liste "daha iyi puanlı" görünüp ekranda kalıyordu.
    broken = rule_breaking_shifts(current, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk,
                                  forbidden_pairs, fixed, initial_last_shift)
    if broken:
        return improved, {**before, "rule_breaking": broken}, {**after, "rule_breaking": 0}
    worse = not respects_priorities(before, after)
    # Yalnız ekranda görünmeyen "aya yayılma" ölçüsü iyileşiyorsa liste değişmez; yoksa her
    # basışta adalet sayıları aynı kalırken onlarca nöbetin yeri oynuyordu.
    visible_gain = any(after.get(name, 0) < before.get(name, 0) for name in WEIGHTS if name != "spread")
    if worse or not visible_gain or weighted_score(after) >= weighted_score(before):
        return None, before, before
    return improved, before, after


def improve_if_needed(schedule, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk, kisi_sayisi,
                      **kwargs):
    """Boş nöbet, toplam/hafta sonu/Cuma farkı 1'den büyük, karşılanmayan tercih (yeşil),
    kaçınılan güne yazılmış nöbet ya da ayrı düşen "birlikte" ikili varsa bir kez ``improve_schedule`` dener. Dönen değer: (çizelge, düzeldi_mi); çözücü yoksa,
    hata verirse ya da daha iyisini bulamazsa çizelge aynen döner. Hata Ayarlar > «Son hatalar»a yazılır."""
    metric_keys = ("person_limits", "df_preferred", "history_special", "history_total", "history_holiday",
                   "together_pairs", "initial_last_shift")
    try:
        before = schedule_metrics(
            schedule, people, columns, gun_detaylari, kisi_sayisi, min_bosluk,
            **{key: kwargs[key] for key in metric_keys if key in kwargs},
        )
        if (
            before["unfilled"] == 0
            and before["total"] <= 1
            and before.get("load", 0) <= 1
            and before.get("weekend", 0) <= 1
            and not before.get("alt_chain", 0)
            and before["special"] <= 1
            and before["friday"] <= 1
            and before["missed_preference"] == 0
            and before.get("soft", 0) == 0
            and before["avoid"] == 0
            and before["together_split"] == 0
        ):
            return schedule, False
        improved, _, _ = improve_schedule(
            schedule, people, columns, df_unwanted_bool, gun_detaylari, min_bosluk, kisi_sayisi, **kwargs,
        )
    except Exception as exc:
        # Liste bozulmaz, ama hata sessizce yutulmasın (eskiden hiçbir yerde görünmüyordu).
        from db import log_unexpected
        log_unexpected("Otomatik İyileştir", exc)
        return schedule, False
    if improved is None:
        return schedule, False
    return improved, True


# Yüklendiği andaki dosya zamanı: nobet_tazele.py bu farklılaşınca modülü yeniden
# yükler (Streamlit Cloud yeni kodu çekse de eski modül hafızada kalabiliyordu).
# En sonda: yükleme yarıda hata verirse damga eski kalır, sonraki çalışma yeniden dener.
_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
