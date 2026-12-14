"""Atamaları koruyarak toplam ve özel gün dağılımını dengeleyen takaslar."""
import os
from datetime import date, timedelta
from nobet_kurallar import _together_count, special_cap, together_partners


def _balance_fridays(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                     df_preferred, min_bosluk, forbidden_pairs, fixed_assignments,
                     initial_last_shift, max_moves=200, together_pairs=None):
    """Cuma sayılarındaki farkı takasla azaltır; toplamlar değişmez.

    Çok Cuması olan kişinin bir Cuma nöbeti, az Cuması olan kişinin bir hafta
    içi nöbetiyle yer değiştirir. Hafta sonu/tatil nöbetlerine dokunulmaz.
    """
    friday_cols = [c for c in sutunlar if is_friday_column(gun_detaylari[c])]
    weekday_cols = [
        c for c in sutunlar
        if not gun_detaylari[c]["weekend"] and not gun_detaylari[c]["holiday"] and c not in friday_cols
    ]
    return _balance_by_swaps(
        schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool, df_preferred,
        min_bosluk, forbidden_pairs, fixed_assignments, initial_last_shift,
        friday_cols, weekday_cols, max_moves=max_moves, together_pairs=together_pairs,
    )


def _balance_holidays(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                      df_preferred, min_bosluk, forbidden_pairs, fixed_assignments,
                      initial_last_shift, history_holiday, max_moves=200, together_pairs=None,
                      prior_weeks=None):
    """Bayram/tatil sayılarındaki farkı (varsa son 12 ay dahil) takasla azaltır.

    Çok tatil nöbeti olanın bir tatil nöbeti, az olanın tatil olmayan bir
    hafta sonu nöbetiyle yer değiştirir. Toplam, hafta sonu/tatil ve Cuma
    sayıları değişmez; yalnızca hangi özel günün kimde olduğu değişir.
    """
    holiday_cols = [c for c in sutunlar if gun_detaylari[c]["holiday"]]
    weekend_cols = [
        c for c in sutunlar if gun_detaylari[c]["weekend"] and not gun_detaylari[c]["holiday"]
    ]
    return _balance_by_swaps(
        schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool, df_preferred,
        min_bosluk, forbidden_pairs, fixed_assignments, initial_last_shift,
        holiday_cols, weekend_cols, extra_counts=history_holiday, max_moves=max_moves,
        swap_ok=_no_new_back_to_back_weekends(schedule, sutunlar, gun_detaylari, prior_weeks),
        together_pairs=together_pairs,
    )


def _balance_specials(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                      df_preferred, min_bosluk, forbidden_pairs, fixed_assignments,
                      initial_last_shift, history_special, max_moves=200, capped=None,
                      together_pairs=None, prior_weeks=None):
    """Hafta sonu/tatil sayılarındaki bu ayki farkı takasla azaltır.

    Simülasyon seçimi hafta sonu dengesini aya yayma ve bayram takibiyle
    birlikte tartar; bu yüzden fark bazen 2 kalabiliyordu. Çok hafta
    sonu/tatil nöbeti olanın bir özel gün nöbeti, az olanın Cuma olmayan bir
    hafta içi nöbetiyle yer değiştirir. Toplam ve Cuma sayıları değişmez.
    Önce art arda hafta sonu oluşturmayan takaslar denenir; fark yine 2 ya
    da daha fazla kalırsa denge önce gelir (art arda hafta sonu olabilir).
    Hafta sonu sınırı olan kişiler (``capped``) bu takaslara katılmaz.
    """
    isimler = [p for p in isimler if p not in (capped or ())]
    special_cols = [c for c in sutunlar if gun_detaylari[c]["weekend"] or gun_detaylari[c]["holiday"]]
    weekday_cols = [
        c for c in sutunlar
        if c not in special_cols and not is_friday_column(gun_detaylari[c])
    ]
    schedule = _balance_by_swaps(
        schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool, df_preferred,
        min_bosluk, forbidden_pairs, fixed_assignments, initial_last_shift,
        special_cols, weekday_cols, extra_counts=history_special, max_moves=max_moves,
        swap_ok=_no_new_back_to_back_weekends(schedule, sutunlar, gun_detaylari, prior_weeks),
        together_pairs=together_pairs,
    )
    return _balance_by_swaps(
        schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool, df_preferred,
        min_bosluk, forbidden_pairs, fixed_assignments, initial_last_shift,
        special_cols, weekday_cols, extra_counts=history_special, max_moves=max_moves,
        together_pairs=together_pairs,
    )


def prior_weekend_weeks(gun_detaylari, initial_last_shift):
    """Önceki ayın son hafta sonu nöbeti varsa {kişi: hafta numarası}.

    Hafta numarası bu ayın günleriyle aynı sayıdır. 0 = önceki ayın son günü.
    """
    if not gun_detaylari or not initial_last_shift:
        return {}
    info = next(item for item in gun_detaylari.values() if item["day_num"] == 1)
    raw = info["full_date"].split()[0]
    day_s, month_s, year_s = raw.split(".")
    day1 = date(int(year_s), int(month_s), int(day_s))
    found = {}
    for person, offset in getattr(initial_last_shift, "weekends", initial_last_shift).items():
        if offset is None:
            continue
        try:
            offset = int(offset)
        except (TypeError, ValueError):
            continue
        shift = day1 + timedelta(days=offset - 1)
        if shift.weekday() >= 5:
            found[person] = (shift.toordinal() - shift.weekday()) // 7
    return found


def _no_new_back_to_back_weekends(schedule, sutunlar, gun_detaylari, prior_weeks=None):
    """Takas art arda hafta sonu nöbeti oluşturmasın (simülasyon bundan kaçınır)."""
    weekend_days = [c for c in sutunlar if gun_detaylari[c]["weekend"]]
    prior_weeks = prior_weeks or {}

    def back_to_back(person):
        weeks = {
            gun_detaylari[c].get("week", (gun_detaylari[c]["day_num"] - 1) // 7)
            for c in weekend_days if bool(schedule.at[person, c])
        }
        if person in prior_weeks:
            weeks.add(prior_weeks[person])
        weeks = sorted(weeks)
        return sum(1 for a, b in zip(weeks, weeks[1:]) if b == a + 1)

    def swap_ok(giver, receiver, apply_swap, undo_swap):
        before = back_to_back(giver) + back_to_back(receiver)
        apply_swap()
        after = back_to_back(giver) + back_to_back(receiver)
        undo_swap()
        return after <= before

    return swap_ok


def _balance_by_swaps(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                      df_preferred, min_bosluk, forbidden_pairs, fixed_assignments,
                      initial_last_shift, target_cols, partner_cols, extra_counts=None,
                      max_moves=200, swap_ok=None, together_pairs=None):
    """``target_cols`` sayılarındaki farkı takasla azaltır; toplamlar değişmez.

    Çok sayısı olan kişinin bir hedef gün nöbeti, az olanın bir eş gün
    (``partner_cols``) nöbetiyle yer değiştirir. ``extra_counts`` geçmiş
    aylardan gelen farktır. İkisi de yeni gününde müsait olmalı, kaçınma
    günü olmamalı, dinlenme kuralına ve yasak çiftlere uymalı; sabit
    nöbetler yerinden oynamaz.

    ``together_pairs`` verilirse önce birlikte ikilileri ayırmayan takaslar
    denenir; fark yine 2 ya da daha fazla kalırsa denge önce gelir.
    """
    if together_pairs:
        def _keeps_together(giver, receiver, apply_swap, undo_swap):
            cols = [c for c in sutunlar if bool(schedule.at[giver, c]) != bool(schedule.at[receiver, c])]

            def together():
                return sum(_together_count(schedule.index[schedule[c]], together_pairs) for c in cols)

            before = together()
            apply_swap()
            after = together()
            undo_swap()
            return after >= before and (swap_ok is None or swap_ok(giver, receiver, apply_swap, undo_swap))

        schedule = _balance_by_swaps(
            schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool, df_preferred,
            min_bosluk, forbidden_pairs, fixed_assignments, initial_last_shift,
            target_cols, partner_cols, extra_counts=extra_counts, max_moves=max_moves,
            swap_ok=_keeps_together,
        )
    fixed = set(fixed_assignments or ())
    initial = initial_last_shift or {}
    extra = extra_counts or {}
    # Bir farkta hafta sonu yükünü toplamı yüksek olandan düşük olana taşı.
    totals = {p: int(schedule.loc[p].sum()) for p in isimler} if any(gun_detaylari[c]["weekend"] and not gun_detaylari[c]["holiday"] for c in target_cols) else dict.fromkeys(isimler, 0)
    day_of = {col: gun_detaylari[col]["day_num"] for col in sutunlar}
    target_cols = list(target_cols)
    partner_cols = list(partner_cols)
    if not target_cols or not partner_cols:
        return schedule

    def avoided(person, col):
        if df_preferred is None or person not in df_preferred.index or col not in df_preferred.columns:
            return False
        try:
            return int(df_preferred.at[person, col]) == 2
        except (TypeError, ValueError):
            return False

    def can_take(person, col, dropped):
        if bool(df_unwanted_bool.at[person, col]) or avoided(person, col):
            return False
        day = day_of[col]
        previous = initial.get(person)
        if previous is not None and day - previous <= min_bosluk:
            return False
        for other in sutunlar:
            if other in (col, dropped) or not bool(schedule.at[person, other]):
                continue
            if abs(day_of[other] - day) <= min_bosluk:
                return False
        if forbidden_pairs:
            for mate in schedule.index[schedule[col]]:
                if tuple(sorted((person, mate))) in forbidden_pairs:
                    return False
        return True

    for _ in range(max_moves):
        counts = {
            p: sum(1 for c in target_cols if bool(schedule.at[p, c]))
            for p in isimler
        }
        move = None
        for giver in sorted(isimler, key=lambda p: (-counts[p], -extra.get(p, 0))):
            for receiver in sorted(isimler, key=lambda p: (counts[p], extra.get(p, 0))):
                gap = counts[giver] - counts[receiver]
                if gap <= 0:
                    break
                if gap == 1 and (totals[giver], extra.get(giver, 0)) <= (totals[receiver], extra.get(receiver, 0)):
                    continue
                for tcol in target_cols:
                    if not bool(schedule.at[giver, tcol]) or bool(schedule.at[receiver, tcol]):
                        continue
                    if (giver, tcol) in fixed:
                        continue
                    for pcol in partner_cols:
                        if not bool(schedule.at[receiver, pcol]) or bool(schedule.at[giver, pcol]):
                            continue
                        if (receiver, pcol) in fixed:
                            continue
                        # Takası önce uygula, iki tarafı da yeni hâliyle kontrol et.
                        schedule.at[giver, tcol] = False
                        schedule.at[receiver, pcol] = False
                        ok = can_take(receiver, tcol, pcol) and can_take(giver, pcol, tcol)
                        schedule.at[giver, tcol] = True
                        schedule.at[receiver, pcol] = True
                        if ok and swap_ok is not None:
                            def _apply(g=giver, r=receiver, t=tcol, q=pcol):
                                schedule.at[g, t] = False
                                schedule.at[g, q] = True
                                schedule.at[r, q] = False
                                schedule.at[r, t] = True

                            def _undo(g=giver, r=receiver, t=tcol, q=pcol):
                                schedule.at[g, t] = True
                                schedule.at[g, q] = False
                                schedule.at[r, q] = True
                                schedule.at[r, t] = False

                            ok = swap_ok(giver, receiver, _apply, _undo)
                        if ok:
                            move = (giver, receiver, tcol, pcol)
                            break
                    if move:
                        break
                if move:
                    break
            if move:
                break
        if move is None:
            break
        giver, receiver, tcol, pcol = move
        schedule.at[giver, tcol] = False
        schedule.at[giver, pcol] = True
        schedule.at[receiver, pcol] = False
        schedule.at[receiver, tcol] = True
    return schedule


def _fill_open_days(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                    df_preferred, min_bosluk, forbidden_pairs, person_limits,
                    initial_last_shift, kisi_sayisi, together_pairs=None):
    """Dengeleme takaslarından sonra doldurulabilir hâle gelen boş yerleri doldurur.

    Takas birini bir günden çekince o kişi, daha önce kimsenin alamadığı
    bir güne uygun hâle gelebilir. Aday izinli olmamalı, dinlenme kuralına,
    yasak çiftlere ve max limitine uymalı. Kaçınma günü olmayan ve en az
    nöbeti olan önce gelir; kaçınma günü yalnızca başka aday yoksa verilir.
    O gün nöbetçi olanla birlikte tutmak isteyen (``together_pairs``) öne alınır.
    """
    initial = initial_last_shift or {}
    limits = person_limits or {}
    partners = together_partners(together_pairs)
    day_of = {col: gun_detaylari[col]["day_num"] for col in sutunlar}

    def avoided(person, col):
        if df_preferred is None or person not in df_preferred.index or col not in df_preferred.columns:
            return False
        try:
            return int(df_preferred.at[person, col]) == 2
        except (TypeError, ValueError):
            return False

    def special(col):
        info = gun_detaylari[col]
        return bool(info.get("weekend") or info.get("holiday"))

    def eligible(person, col):
        if bool(schedule.at[person, col]) or bool(df_unwanted_bool.at[person, col]):
            return False
        day = day_of[col]
        previous = initial.get(person)
        if previous is not None and day - previous <= min_bosluk:
            return False
        for other in sutunlar:
            if other != col and bool(schedule.at[person, other]) and abs(day_of[other] - day) <= min_bosluk:
                return False
        if forbidden_pairs:
            for mate in schedule.index[schedule[col]]:
                if tuple(sorted((person, mate))) in forbidden_pairs:
                    return False
        max_limit = limits.get(person, {}).get("max")
        if max_limit is not None and int(schedule.loc[person].sum()) >= max_limit:
            return False
        if special(col) and sum(
            1 for c in sutunlar if special(c) and bool(schedule.at[person, c])
        ) >= special_cap(limits, person):
            return False
        return True

    for col in sutunlar:
        while int(schedule[col].sum()) < kisi_sayisi:
            candidates = [p for p in isimler if eligible(p, col)]
            if not candidates:
                break
            sp = special(col)
            on_duty = set(schedule.index[schedule[col]])
            best = min(candidates, key=lambda p: (
                avoided(p, col),
                -len(partners.get(p, set()) & on_duty),
                int(schedule.loc[p].sum()),
                sum(1 for c in sutunlar if special(c) and bool(schedule.at[p, c])) if sp else 0,
                isimler.index(p),
            ))
            schedule.at[best, col] = True
    return schedule


def _is_special_day(info):
    """Hafta sonu ya da tatil günü mü?"""
    return bool(info.get("weekend") or info.get("holiday"))


def is_friday_column(info):
    """Tatil olmayan Cuma mı? (Tatile denk gelen Cuma zaten özel gün sayılır.)"""
    return info.get("weekday") == 4 and not info.get("weekend") and not info.get("holiday")


def _balance_totals(schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                    df_preferred, min_bosluk, forbidden_pairs, person_limits,
                    fixed_assignments, initial_last_shift, history_special,
                    max_moves=500, history_total=None, history_holiday=None,
                    together_pairs=None, prior_weeks=None, allow_avoid=False):
    """Toplam nöbet farkını kurallara uyarak en fazla 1'e indirir.

    Gün gün ilerleyen seçim ay sonunda toplamlarda kayma bırakabiliyordu
    (ör. 62 nöbet / 9 kişide biri 6, biri 8). En çok nöbeti olandan en az
    olana, aynı gün içinde, şu koşullarla bir nöbet aktarılır:
    alan kişi o gün müsait, dinlenme kuralına ve yasak
    çiftlere uyuyor, max limitini aşmıyor; veren kişinin nöbeti sabit değil
    ve min limitinin altına düşmüyor; hafta sonu/tatil dengesi bozulmuyor.
    Tercih edilen günler mümkün olduğunca korunur. Kaçınılan gün, toplam
    farkı 1'in üstündeyken ve başka gün kalmadıysa kullanılabilir.

    Toplam farkı zaten 1 iken önceki aylar (``history_total``) hesaba katılır:
    geçmişiyle birlikte 2 ya da daha fazla önde olan kişinin fazla nöbeti,
    geçmişi az olana geçer. Bu ayın farkı yine 1'i aşmaz.
    Tatil günü aktarılırken son 12 ayın tatil sayısı (``history_holiday``)
    bozulmaz. Birlikte nöbet isteyen ikiliyi (``together_pairs``) ayıran
    aktarım en sona kalır; yalnızca geçmiş yüzünden yapılacaksa hiç yapılmaz.
    """
    limits = person_limits or {}
    history_total = history_total or {}
    history_holiday = history_holiday or {}
    prior_weeks = prior_weeks or {}
    weekend_cols = [c for c in sutunlar if gun_detaylari[c]["weekend"]]
    fixed = set(fixed_assignments or ())
    initial = initial_last_shift or {}
    day_of = {col: gun_detaylari[col]["day_num"] for col in sutunlar}
    special_cols = {col for col in sutunlar if gun_detaylari[col]["weekend"] or gun_detaylari[col]["holiday"]}
    friday_cols = {col for col in sutunlar if is_friday_column(gun_detaylari[col])}
    holiday_cols = {col for col in sutunlar if gun_detaylari[col]["holiday"]}

    def pref(person, col):
        if df_preferred is None or person not in df_preferred.index or col not in df_preferred.columns:
            return 0
        try:
            return int(df_preferred.at[person, col])
        except (TypeError, ValueError):
            return 0

    def rest_ok(person, col):
        day = day_of[col]
        previous = initial.get(person)
        if previous is not None and day - previous <= min_bosluk:
            return False
        for other in sutunlar:
            if other != col and bool(schedule.at[person, other]) and abs(day_of[other] - day) <= min_bosluk:
                return False
        return True

    for _ in range(max_moves):
        totals = {p: int(schedule.loc[p].sum()) for p in isimler}
        specials = {
            p: sum(1 for c in special_cols if bool(schedule.at[p, c]))
            for p in isimler
        }
        month_specials = {p: sum(1 for c in special_cols if bool(schedule.at[p, c])) for p in isimler}
        fridays = {p: sum(1 for c in friday_cols if bool(schedule.at[p, c])) for p in isimler}
        holidays = {
            p: sum(1 for c in holiday_cols if bool(schedule.at[p, c]))
            for p in isimler
        }
        overall = {p: totals[p] + history_total.get(p, 0) for p in isimler}
        best_move = None
        for giver in sorted(isimler, key=lambda p: (-totals[p], -overall[p])):
            if totals[giver] - 1 < limits.get(giver, {}).get("min", 0):
                continue
            for receiver in sorted(isimler, key=lambda p: (totals[p], overall[p])):
                gap = totals[giver] - totals[receiver]
                if gap <= 0:
                    break
                # Fark 1 ise yalnızca geçmişiyle birlikte belirgin önde olan verir.
                if gap == 1 and overall[giver] - overall[receiver] < 2:
                    continue
                if totals[receiver] + 1 > limits.get(receiver, {}).get("max", 999):
                    continue
                for col in sutunlar:
                    if not bool(schedule.at[giver, col]) or bool(schedule.at[receiver, col]):
                        continue
                    if (giver, col) in fixed or bool(df_unwanted_bool.at[receiver, col]):
                        continue
                    on_avoid = pref(receiver, col) == 2
                    # Fark 1 iken kaçınılan güne geçilmez. Fark daha büyükse
                    # önce diğer günler; kaçınılan gün yalnız onlar yetmezse.
                    if on_avoid and (not allow_avoid or gap <= 1):
                        continue
                    # Yalnızca geçmiş yüzünden yapılan aktarım verenin tercih ettiği günü almaz.
                    if gap == 1 and pref(giver, col) == 1:
                        continue
                    if col in special_cols and specials[giver] <= specials[receiver]:
                        continue
                    if col in special_cols and month_specials[receiver] >= special_cap(limits, receiver):
                        continue
                    if col in friday_cols and fridays[giver] <= fridays[receiver]:
                        continue
                    if col in holiday_cols and holidays[giver] <= holidays[receiver]:
                        continue
                    others = [p for p in schedule.index[schedule[col]] if p not in (giver, receiver)]
                    if forbidden_pairs and any(tuple(sorted((receiver, o))) in forbidden_pairs for o in others):
                        continue
                    if not rest_ok(receiver, col):
                        continue
                    breaks = 0
                    if together_pairs:
                        breaks = (_together_count(others + [giver], together_pairs)
                                  - _together_count(others + [receiver], together_pairs))
                        if breaks > 0 and gap == 1:
                            continue
                    # Önceki ayın hafta sonuna bitişik hafta sonu, başka gün varken seçilmesin.
                    owned = {
                        gun_detaylari[c]["week"] for c in weekend_cols if bool(schedule.at[receiver, c])
                    }
                    if receiver in prior_weeks:
                        owned.add(prior_weeks[receiver])
                    week = gun_detaylari[col]["week"]
                    links_weekend = (
                        col in weekend_cols and week not in owned
                        and ((week - 1) in owned or (week + 1) in owned)
                    )
                    # Önce hafta içi; verenin tercih ettiği gün en son, alanın tercih ettiği gün önce.
                    score = (
                        (1000 if on_avoid else 0)
                        + (80 if links_weekend else 0)
                        + (50 * max(0, breaks))
                        + (10 if col in special_cols else 0)
                        + (4 if col in friday_cols else 0)
                        + (5 if pref(giver, col) == 1 else 0)
                        - (3 if pref(receiver, col) == 1 else 0)
                    )
                    if best_move is None or score < best_move[0]:
                        best_move = (score, giver, receiver, col)
                if best_move is not None:
                    break
            if best_move is not None:
                break
        if best_move is None:
            break
        _, giver, receiver, col = best_move
        schedule.at[giver, col] = False
        schedule.at[receiver, col] = True
    if not allow_avoid:
        totals_now = [int(schedule.loc[p].sum()) for p in isimler]
        if totals_now and max(totals_now) - min(totals_now) > 1:
            return _balance_totals(
                schedule, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                df_preferred, min_bosluk, forbidden_pairs, person_limits,
                fixed_assignments, initial_last_shift, history_special,
                max_moves=max_moves, history_total=history_total,
                history_holiday=history_holiday, together_pairs=together_pairs,
                prior_weeks=prior_weeks, allow_avoid=True,
            )
    return schedule


_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
