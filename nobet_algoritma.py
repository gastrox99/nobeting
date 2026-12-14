# -*- coding: utf-8 -*-
"""nobet_algoritma.py - Nöbet listesini kuran simülasyon ve denge takasları."""
import os
import random
from itertools import combinations as _combinations
from numbers import Integral

import numpy as np
import pandas as pd

from nobet_gunler import _column_day


from nobet_kurallar import (  # noqa: F401
    monthly_balance, together_partners, together_split_count, _together_count, special_cap,
    has_total_limit, special_capped_people, full_weekends, outside_half,
    soft_issues, work_rule_issues, add_work_constraints,
)
from nobet_dengeleme import (  # noqa: F401
    _balance_fridays, _balance_holidays, _balance_specials, prior_weekend_weeks,
    _no_new_back_to_back_weekends, _balance_by_swaps, _fill_open_days, _is_special_day,
    is_friday_column, _balance_totals,
)


def _find_valid_group(adaylar, kisi_sayisi, forbidden_pairs):
    """Sıralı listeden forbidden_pairs'e uymayan kisi_sayisi boyutunda grup bulur.
    Önce greedy (sıra korunur), başarısız olursa tam kombinasyon araması yapar."""
    secilenler = []
    for p in adaylar:
        valid = True
        if forbidden_pairs:
            for s in secilenler:
                if tuple(sorted((p, s))) in forbidden_pairs:
                    valid = False
                    break
        if valid:
            secilenler.append(p)
            if len(secilenler) >= kisi_sayisi:
                return secilenler
    # Greedy yetmedi; tüm kombinasyonları dene (geçerli varsa mutlaka bulur)
    if len(secilenler) < kisi_sayisi and forbidden_pairs and len(adaylar) >= kisi_sayisi:
        for combo in _combinations(adaylar, kisi_sayisi):
            ok = True
            for i in range(len(combo)):
                for j in range(i + 1, len(combo)):
                    if tuple(sorted((combo[i], combo[j]))) in forbidden_pairs:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return list(combo)
    return secilenler


def _pick_varied_group(adaylar, needed, scores, sabitler, pair_count, forbidden_pairs, partners=None):
    """Sıralı adaylardan ``needed`` kişi seçer; aynı gün nöbet tutanlarla daha
    önce çok birlikte tutmuş adayın puanı PAIR_WEIGHT kadar kötüleşir (aynı
    ikili her nöbette yan yana düşmesin). Yasak ikililer seçilmez; seçim
    tıkanırsa eski yöntem (_find_valid_group) kullanılır.

    ``partners`` birlikte nöbet isteyenlerdir: eşi o gün nöbetçi olan aday
    TOGETHER_WEIGHT kadar öne alınır; eşi o güne gelemeyecek aday aynı kadar
    geri itilir. Birlikte ikililere tekrar cezası uygulanmaz."""
    partners = partners or {}
    secilenler = []
    havuz = list(adaylar)
    while len(secilenler) < needed:
        yanindakiler = list(sabitler) + secilenler
        kalan_yer = needed - len(secilenler) - 1
        en_iyi, en_iyi_puan = None, None
        for aday in havuz:
            if forbidden_pairs and any(tuple(sorted((aday, y))) in forbidden_pairs for y in yanindakiler):
                continue
            esler = partners.get(aday, ())
            puan = scores[aday] + PAIR_WEIGHT * sum(
                pair_count.get(tuple(sorted((aday, y))), 0) for y in yanindakiler if y not in esler
            )
            if esler:
                gelen = sum(1 for y in yanindakiler if y in esler)
                if gelen:
                    puan -= TOGETHER_WEIGHT * gelen
                elif not (kalan_yer > 0 and any(e in havuz and e != aday for e in esler)):
                    puan += TOGETHER_WEIGHT
            if en_iyi_puan is None or puan < en_iyi_puan:
                en_iyi, en_iyi_puan = aday, puan
        if en_iyi is None:
            break
        secilenler.append(en_iyi)
        havuz.remove(en_iyi)
    if len(secilenler) < needed:
        eski = _find_valid_group(adaylar, needed, forbidden_pairs)[:needed]
        if len(eski) > len(secilenler):
            return eski
    return secilenler


def pair_repeat_excess(schedule, people, columns, kisi_sayisi, exempt=None):
    """Aynı ikilinin beklenenden fazla birlikte nöbet tutma sayısı.

    Her ikiliye düşen ortak nöbetin yukarı yuvarlanmış ortalaması (en az 1)
    "normal" sayılır; bunu aşan her ortak nöbet 1 puandır (az = iyi).
    ``exempt`` (birlikte nöbet isteyen ikililer) sayılmaz.
    """
    exempt = {tuple(sorted(p)) for p in (exempt or ())}
    people = list(people)
    if len(people) < 2 or kisi_sayisi < 2:
        return 0
    allowed = pair_repeat_allowed(len(people), len(columns), kisi_sayisi)
    counts = {}
    for c in columns:
        who = [p for p in people if p in schedule.index and c in schedule.columns and schedule.at[p, c]]
        for a, b in _combinations(sorted(who), 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    return sum(max(0, v - allowed) for pair, v in counts.items() if pair not in exempt)


def pair_repeat_allowed(n_people, n_days, kisi_sayisi):
    """Bir ikilinin ayda "normal" sayılan ortak nöbet sayısı."""
    pairs = n_people * (n_people - 1) / 2
    per_day = kisi_sayisi * (kisi_sayisi - 1) / 2
    return max(1, int(np.ceil(n_days * per_day / max(1, pairs) - 1e-9)))


def spread_targets(isimler, n_days, kisi_sayisi, person_limits=None):
    """Kişi başı beklenen nöbet aralığı ve "nöbet hızı" çarpanı.

    Herkes eşit alırsa iki nöbet arası kişi sayısı / günlük nöbetçi gün olur.
    En fazla nöbeti bundan az olan kişinin aralığı kendi limitine göredir
    (30 günde en fazla 3 → 10 günde bir); hızı da buna göre ölçülür, yoksa
    az nöbeti olduğu için hep öne alınır, limitini ayın başında doldurur.
    Dönen değer ({kişi: aralık}, {kişi: çarpan}).
    """
    team_gap = len(isimler) / max(1, kisi_sayisi)
    avg_shifts = n_days * kisi_sayisi / max(1, len(isimler))
    gaps, pace = {}, {}
    for p in isimler:
        max_limit = (person_limits or {}).get(p, {}).get('max', 999)
        if 0 < max_limit < avg_shifts:
            gaps[p] = n_days / max_limit
            pace[p] = avg_shifts / max_limit
        else:
            gaps[p] = team_gap
            pace[p] = 1.0
    return gaps, pace



# Aya yayma ağırlıkları: beklenen aralıktan her eksik gün için seçim cezası
# ve simülasyonlar arasında seçimde kısa aralık başına ceza. Denge
# kurallarından (toplam ×10, Cuma ×40, hafta sonu ×100) bilerek hafiftir.
SPREAD_WEIGHT = 3
SPREAD_SCORE_WEIGHT = 4
# Uzun süre nöbet tutmayan öne alınır: beklenen aralıktan sonraki her boş gün
# için seçimde öncelik; simülasyonlar arasında seçimde en uzun boşluğu
# beklenenin LONG_GAP_LIMIT katını aşan kişi başına, aşan her gün için ceza.
LONG_GAP_WEIGHT = 3
LONG_GAP_SCORE_WEIGHT = 10
LONG_GAP_LIMIT = 1.5
# Aynı ikiliyi tekrar tekrar aynı güne koymama: seçimde önceki her ortak
# nöbet başına ceza ve simülasyonlar arasında seçimde beklenenden fazla ortak
# nöbet başına ceza. Hafta sonu/Cuma dengesinden hafiftir.
PAIR_WEIGHT = 12
PAIR_SCORE_WEIGHT = 15
# Birlikte nöbet isteyenler: eşi o gün nöbetçiyse seçimde öncelik (tercih
# edilen gün -500'den hafif, hafta sonu dengesindeki 1 farktan ağır) ve
# simülasyonlar arasında seçimde ikiliden yalnız birinin nöbetçi olduğu her
# gün için ceza. Kesin kural değildir; denge ve kurallar önce gelir.
TOGETHER_WEIGHT = 400
TOGETHER_SCORE_WEIGHT = 80
# Gün aşırı zincir: iki nöbet arası tam 2 gün (nöbet-boş-nöbet). İki nöbet
# normaldir; üçüncüsü (ve sonrakiler) hem seçimde hem simülasyonlar arasında
# seçimde cezalanır. Hafta sonu dengesinden (×100) hafif, toplamdan ağırdır.
ALT_CHAIN_WEIGHT = 40
ALT_CHAIN_SCORE_WEIGHT = 60


def alternate_day_chains(schedule, people, columns, day_of=None):
    """Gün aşırı zincirde ikiyi aşan nöbet sayısı (d, d+2, d+4 üçlüsü başına 1).

    3 nöbetlik zincir 1, 4 nöbetlik 2 sayılır.
    """
    excess = 0
    for p in people:
        if p not in schedule.index:
            continue
        days = {
            (day_of[c] if day_of else _column_day(c)) for c in columns
            if c in schedule.columns and bool(schedule.at[p, c])
        }
        excess += sum(1 for d in days if d + 2 in days and d + 4 in days)
    return excess


def weekend_pair_count(schedule, columns, gun_detaylari):
    """Bu aydaki art arda hafta sonu çiftleri. Aradaki boş hafta sayacı sıfırlamaz.

    Önceki ayın hafta sonu bu sayıya girmez; o, seçim anındaki ayrı cezadadır.
    """
    total = 0
    for person in schedule.index:
        worked = {
            gun_detaylari[c]["week"] for c in columns
            if gun_detaylari[c]["weekend"] and c in schedule.columns and bool(schedule.at[person, c])
        }
        total += sum(1 for week in worked if week + 1 in worked)
    return total


def chain_cost(length):
    """Örtüşen üçlü, dörtlü ve beşli pencerelerin bu nöbete düşen cezası."""
    return int(length >= 3) + 3 * (length >= 4) + 12 * (length >= 5)


def _assign_equivalent_rows(frame, people, columns, info, blocked, preferences, excluded, histories):
    """Yalnız birebir aynı koşullardaki kişilerin aylık satırlarını değiştir.

    Böylece toplam, hafta sonu, tatil ve dinlenme dağılımları aynen kalır.
    Geçmişte fazla tutan, bu ay eşit dağıtılamayan yükte geriye alınır.
    """
    groups = {}
    for p in people:
        if p in excluded:
            continue
        key = tuple(((p, c) in blocked, preferences.get((p, c), 0)) for c in columns)
        groups.setdefault(key, []).append(p)
    for group in groups.values():
        if len(group) < 2:
            continue
        counts = {p: (int(frame.loc[p].sum()),
                      sum(bool(frame.at[p, c]) for c in columns if _is_special_day(info[c])),
                      sum(bool(frame.at[p, c]) for c in columns if info[c]["holiday"])) for p in group}
        # Eşit bir kategorinin farkı sıfırdır. Öncelik toplam, özel gün, tatil.
        for i, past in enumerate(histories):
            if not past:
                continue
            buckets = {}
            for p in group:
                protected = tuple(counts[p][j] for j in range(i) if histories[j])
                buckets.setdefault(protected, []).append(p)
            for bucket in buckets.values():
                if len({past.get(p, 0) for p in bucket}) < 2:
                    continue
                recipients = sorted(bucket, key=lambda p: (past.get(p, 0), -counts[p][i]))
                rows = sorted(recipients, key=lambda p: -counts[p][i])
                if rows != recipients:
                    frame.loc[recipients, :] = frame.loc[rows, :].to_numpy(copy=True)
                    counts.update({p: counts[q] for p, q in zip(recipients, rows)})


def run_scheduling_core(isimler, sutunlar, df_unwanted_bool, gun_detaylari,
                        min_bosluk, kisi_sayisi, forbidden_pairs=None,
                        person_limits=None, df_preferred=None,
                        simulation_count=10, progress_callback=None,
                        initial_last_shift=None, history_special=None,
                        fixed_assignments=None, history_total=None,
                        history_holiday=None, together_pairs=None):
    """
    Saf zamanlama algoritması (Streamlit bağımsız).
    progress_callback(int) isteğe bağlı ilerleme bildirimi için kullanılır.

    simulation_count pozitif bir tamsayı olmalıdır; aksi halde ValueError yükseltilir.

    initial_last_shift: {kişi: gün} önceki ayın son nöbeti, bu aya göre
        (0 = önceki ayın son günü, -1 = ondan önceki gün). Ay geçişinde
        dinlenme kuralı için kullanılır.
    history_special: {kişi: fark} önceki aylardaki hafta sonu/tatil
        nöbetlerinin ekip ortalamasından farkı; dengelemede hesaba katılır.
    fixed_assignments: {(kişi, sütun)} elle sabitlenmiş nöbetler. Aynen
        korunur; dinlenme kuralı, max limit ve yasak çiftlerde hesaba katılır,
        simülasyon yalnızca kalan boşlukları doldurur.
    history_total: {kişi: fark} önceki aylardaki toplam nöbetlerin ay
        ortalamasından farkı. Bu ayın toplam farkı yine en fazla 1 kalır;
        geçmişi fazla olan, bu ayın "1 fazla" alanlarından olmaz.
    history_holiday: {kişi: fark} son 12 aydaki tatil/bayram nöbetlerinin
        ekip ortalamasından farkı; tatil günleri azı olana verilir.

    Nöbetler aya yayılır: kişinin son nöbetinden bu yana geçen gün,
    beklenen aralıktan (spread_targets) kısaysa hafif ceza alır, uzunsa
    her fazla gün için öne alınır. Bunlar denge kurallarından hafiftir.

    together_pairs: {(kişi, kişi)} birlikte nöbet tutmak isteyenler; mümkün
        olduğunca aynı güne konur (güçlü tercih, kesin kural değil).
    """
    together_pairs = {tuple(sorted(p)) for p in (together_pairs or ()) if p[0] in isimler and p[1] in isimler}
    if forbidden_pairs:
        together_pairs -= set(forbidden_pairs)
    if kisi_sayisi < 2:
        together_pairs = set()
    partners = together_partners(together_pairs)
    initial_last_shift = initial_last_shift or {}
    prior_weeks = prior_weekend_weeks(gun_detaylari, initial_last_shift)
    history_special = history_special or {}
    history_total = history_total or {}
    history_holiday = history_holiday or {}
    person_gap, pace = spread_targets(isimler, len(sutunlar), kisi_sayisi, person_limits)
    team_gap = {p: len(isimler) / max(1, kisi_sayisi) for p in isimler}
    fixed_by_col = {}
    fixed_days = {}
    fixed_special = {}
    for person, column in (fixed_assignments or ()):
        if person in isimler and column in gun_detaylari:
            fixed_by_col.setdefault(column, []).append(person)
            fixed_days.setdefault(person, set()).add(gun_detaylari[column]["day_num"])
            if _is_special_day(gun_detaylari[column]):
                fixed_special[person] = fixed_special.get(person, 0) + 1
    # Hafta sonu sınırı olanlar sınıra kadar alır; hafta sonu dengesine katılmaz.
    sp_caps = {p: special_cap(person_limits, p) for p in isimler}
    capped = {p for p in isimler if sp_caps[p] < 999}
    balanced = [p for p in isimler if p not in capped] or list(isimler)
    for column in fixed_by_col:
        fixed_by_col[column].sort(key=isimler.index)
    if isinstance(simulation_count, bool) or not isinstance(simulation_count, Integral) or simulation_count <= 0:
        raise ValueError("Simülasyon sayısı pozitif bir tamsayı olmalıdır.")
    # Arayüzdeki Simülasyon da aynı tohumu kullansın (NOBET_SEED boşsa dokunulmaz).
    _nobet_seed = os.environ.get("NOBET_SEED")
    if _nobet_seed:
        random.seed(int(_nobet_seed))

    # Tercih ve izin tabloları denemeler boyunca değişmez; iç döngüde pandas'tan
    # hücre hücre okumak yerine bir kez sözlük/kümeye çevrilir (aynı karşılaştırmalar).
    pref_bonus_of = {}
    if df_preferred is not None:
        pref_cols = [c for c in sutunlar if c in df_preferred.columns]
        for kisi in isimler:
            if kisi not in df_preferred.index:
                continue
            for c in pref_cols:
                pref_val = df_preferred.at[kisi, c]
                if pref_val == 1:
                    pref_bonus_of[(kisi, c)] = -500
                elif pref_val == 2:
                    pref_bonus_of[(kisi, c)] = 300
    unwanted_cells = {(k, c) for k in isimler for c in sutunlar if df_unwanted_bool.at[k, c]}

    best_schedule = None
    best_score = float('inf')
    best_empty = 0

    free = [p for p in isimler if not has_total_limit((person_limits or {}).get(p, {}))]
    best_rank = None
    attempts = int(simulation_count)
    attempt = -1
    while attempt + 1 < attempts:
        attempt += 1
        # Her dört simülasyondan biri eski, sade yaymayla kurulur. Çok sıkışık
        # ekiplerde (az kişi, sık nöbet) yeni öncelikler boş gün bırakabiliyor;
        # öyleyse aşağıda aynı sayıda sade simülasyon daha denenir.
        plain = attempt % 4 == 3 or attempt >= simulation_count
        gap_target = team_gap if plain else person_gap
        long_weight = 0 if plain else LONG_GAP_WEIGHT
        if progress_callback:
            progress_callback(min(attempt + 1, simulation_count))

        weeks_worked = {p: set() for p in isimler}
        stat_weekend = dict.fromkeys(isimler, 0)
        runs = {p: {} for p in isimler}
        stat_total = {i: 0 for i in isimler}
        stat_special = {i: 0 for i in isimler}
        stat_friday = {i: 0 for i in isimler}
        stat_holiday = {i: 0 for i in isimler}
        short_gaps = 0
        month_last = {i: 0 for i in isimler}
        # Aralık bu aya göre ölçülür; önceki ay bilinmiyorsa son nöbet yarım
        # aralık önce sayılır (ay başındaki herkes birden "uzun boş" olmasın).
        spread_from = {i: initial_last_shift.get(i, -10 if plain else -gap_target[i] / 2) for i in isimler}
        worst_gap = {i: 0 for i in isimler}
        stat_consecutive_weekend = {i: 0 for i in isimler}
        pair_count = {}
        last_weekend_shift = {i: prior_weeks.get(i, -10) for i in isimler}
        last_shift_day = {i: initial_last_shift.get(i, -10) for i in isimler}
        alt_chains = 0

        temp_schedule = pd.DataFrame(
            {col: [False] * len(isimler) for col in sutunlar}, index=isimler
        )
        future_fixed = {i: len(fixed_days.get(i, ())) for i in isimler}
        future_fixed_special = {i: fixed_special.get(i, 0) for i in isimler}

        def get_decision_score(p, is_sp, col, is_friday=False, is_holiday=False, day=None):
            # Limitli kişi limitine göre ne kadar ilerlediğiyle karşılaştırılır;
            # sabit nöbetleri de baştan sayılır.
            done = stat_total[p] if plain or pace[p] == 1.0 else (stat_total[p] + future_fixed[p]) * pace[p]
            total = done + (random.random() * 0.5)
            sp_count = stat_special[p]
            consecutive_penalty = stat_consecutive_weekend[p] * 2
            # Önceki ayın son hafta sonunun hemen ertesi hafta: seçilirken de ceza.
            # Sayaç ancak atamadan sonra artar; ceza yalnız ona bakarsa ilk çift kaçardı.
            if (
                gun_detaylari[col].get("weekend")
                and prior_weeks.get(p) is not None
                and gun_detaylari[col]["week"] == prior_weeks[p] + 1
            ):
                consecutive_penalty += 2
            pref_bonus = pref_bonus_of.get((p, col), 0)
            limit_penalty = 0
            min_bonus = 0
            if person_limits and p in person_limits:
                max_limit = person_limits[p].get('max', 999)
                if stat_total[p] >= max_limit:
                    limit_penalty = 50000
                # Minimumuna ulaşmamış kişi öne alınır (çoğunlukla hafta içi).
                if stat_total[p] < person_limits[p].get('min', 0):
                    min_bonus = -250
            # Son nöbete çok yakın günler hafifçe geri itilir, uzun süredir
            # nöbet tutmayan öne alınır (aya yayma).
            spread_penalty = 0
            if day is not None:
                gap = day - spread_from[p]
                if gap < gap_target[p]:
                    spread_penalty = (gap_target[p] - gap) * SPREAD_WEIGHT
                else:
                    spread_penalty = -(gap - gap_target[p]) * long_weight
                # Üçüncü gün aşırı nöbet (nöbet-boş-nöbet-boş-nöbet) geri itilir.
                spread_penalty += ALT_CHAIN_WEIGHT * chain_cost(runs[p].get(day - 2, 0) + 1)
            if is_sp:
                # Bayram/tatil: bu ay az tutan öne; hafta sonu dengesinden (×100) hafif.
                holiday_penalty = (
                    stat_holiday[p] * 60 if is_holiday else 0
                )
                return ((sp_count * 100) + (total * 10) + consecutive_penalty + pref_bonus
                        + limit_penalty + min_bonus + holiday_penalty + spread_penalty)
            # Cuma da dengelenir; hafta sonu/tatil dengesinden (×100) daha hafif.
            friday_penalty = stat_friday[p] * 40 if is_friday else 0
            return ((total * 10) + (sp_count * 1) + friday_penalty + pref_bonus
                    + limit_penalty + min_bonus + spread_penalty)

        empty_shifts = 0
        limit_violations = 0

        for col in sutunlar:
            info = gun_detaylari[col]
            gun_no = info['day_num']
            is_sp = info['weekend'] or info['holiday']
            is_weekend = info['weekend']
            is_friday = is_friday_column(info)
            is_holiday = bool(info['holiday'])
            weekend_num = info.get('week', (gun_no - 1) // 7)

            # Sabit nöbetler önce ve aynen yerleşir.
            sabitler = fixed_by_col.get(col, [])
            for k in sabitler:
                future_fixed[k] -= 1
                if is_sp:
                    future_fixed_special[k] -= 1
            needed = max(0, kisi_sayisi - len(sabitler))

            adaylar = []
            for k in isimler:
                if k in sabitler:
                    continue
                if (k, col) in unwanted_cells:
                    continue
                if (gun_no - last_shift_day[k]) <= min_bosluk:
                    continue
                # Yaklaşan sabit nöbetinin dinlenme aralığına girme.
                if any(0 < f - gun_no <= min_bosluk for f in fixed_days.get(k, ())):
                    continue
                if person_limits and k in person_limits:
                    max_limit = person_limits[k].get('max', 999)
                    # Kalan sabit nöbetleri için yer bırak.
                    if stat_total[k] + future_fixed[k] >= max_limit:
                        continue
                # Hafta sonu sınırı: kalan sabit hafta sonları için de yer bırak.
                if is_sp and stat_special[k] + future_fixed_special[k] >= sp_caps[k]:
                    continue
                if forbidden_pairs and any(
                    tuple(sorted((k, f))) in forbidden_pairs for f in sabitler
                ):
                    continue
                adaylar.append(k)

            random.shuffle(adaylar)
            scores = {x: get_decision_score(x, is_sp, col, is_friday, is_holiday, gun_no) for x in adaylar}
            adaylar.sort(key=scores.get)

            # Yeterli aday yoksa günü tamamen boş bırakma: uyan adayları ata,
            # eksik kalan her nöbetçiyi say (eskiden 1 kişi müsaitken gün boştu).
            secilenler = (
                _pick_varied_group(adaylar, needed, scores, sabitler, pair_count, forbidden_pairs, partners)
                if adaylar and needed else []
            )
            empty_shifts += needed - len(secilenler)
            gunun_ekibi = sorted(list(sabitler) + secilenler)
            for a, b in _combinations(gunun_ekibi, 2):
                pair_count[(a, b)] = pair_count.get((a, b), 0) + 1
            for k in list(sabitler) + secilenler:
                temp_schedule.at[k, col] = True
                stat_total[k] += 1
                if is_sp:
                    stat_special[k] += 1
                if is_friday:
                    stat_friday[k] += 1
                if is_holiday:
                    stat_holiday[k] += 1
                if gun_no - last_shift_day[k] < person_gap[k] * 0.6:
                    short_gaps += 1
                runs[k][gun_no] = runs[k].get(gun_no - 2, 0) + 1
                alt_chains += chain_cost(runs[k][gun_no])
                last_shift_day[k] = gun_no
                spread_from[k] = gun_no
                worst_gap[k] = max(worst_gap[k], gun_no - month_last[k])
                month_last[k] = gun_no
                if is_weekend:
                    weeks_worked[k].add(weekend_num)
                    stat_weekend[k] += 1
                    if last_weekend_shift[k] >= 0 and weekend_num == last_weekend_shift[k] + 1:
                        stat_consecutive_weekend[k] += 1
                    elif last_weekend_shift[k] >= 0 and weekend_num > last_weekend_shift[k] + 1:
                        stat_consecutive_weekend[k] = 0
                    last_weekend_shift[k] = weekend_num

        if person_limits:
            for p, limits in person_limits.items():
                if stat_total.get(p, 0) < limits.get('min', 0):
                    limit_violations += 1

        totals = list(stat_total.values())
        specials = [stat_special[i] for i in balanced]
        # Seçim bu aydaki her çifti sayar. Döngüdeki sayaç aradan sonra sıfırlanır;
        # o yalnız uzayan seriyi, seçildiği anda cezalandırır.
        consecutive_weekends = sum(w + 1 in weeks for weeks in weeks_worked.values() for w in weeks)
        consecutive_weekends += sum(w + 1 in weeks_worked[p] for p, w in prior_weeks.items() if p in weeks_worked)
        std_dev_total = np.std(totals)
        std_dev_special = np.std(specials)
        range_total = max(totals) - min(totals)
        # Hafta sonu/tatil farkı Cuma farkından daha ağır cezalandırılır.
        range_special = max(specials) - min(specials)
        fridays = list(stat_friday.values())
        range_friday = max(fridays) - min(fridays)
        holidays = [stat_holiday[i] for i in isimler]
        range_holiday = max(holidays) - min(holidays)

        allowed_pairs = pair_repeat_allowed(len(isimler), len(sutunlar), kisi_sayisi)
        long_gaps = sum(
            max(0, max(worst_gap[p], len(sutunlar) + 1 - month_last[p]) - LONG_GAP_LIMIT * person_gap[p])
            for p in isimler if month_last[p]
        )
        pair_excess = sum(
            max(0, v - allowed_pairs) for pair, v in pair_count.items() if pair not in together_pairs
        )
        together_split = together_split_count(temp_schedule, together_pairs, sutunlar)

        score = (
            (empty_shifts * 10000) +
            (limit_violations * 5000) +
            (consecutive_weekends * 0.01) +
            (range_total * 100) +
            (range_special * 60) +
            (range_friday * 30) +
            (range_holiday * 20) +
            (short_gaps * SPREAD_SCORE_WEIGHT) +
            (long_gaps * LONG_GAP_SCORE_WEIGHT) +
            (pair_excess * PAIR_SCORE_WEIGHT) +
            (alt_chains * ALT_CHAIN_SCORE_WEIGHT) +
            (together_split * TOGETHER_SCORE_WEIGHT) +
            (std_dev_total * 10) +
            (std_dev_special * 5)
        )

        balance = monthly_balance(stat_total, stat_weekend, free, lambda v, _: max(v) - min(v))
        rank = (empty_shifts, limit_violations, *balance.values(), range_special, score)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_score = score
            best_schedule = temp_schedule.copy()
            best_empty = empty_shifts
        if attempt + 1 == simulation_count and best_empty:
            attempts = 2 * simulation_count

    def balance_month(table, history_total, history_special, history_holiday):
        table = _balance_totals(
            table, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
            df_preferred, min_bosluk, forbidden_pairs, person_limits,
            {(p, c) for c, people in fixed_by_col.items() for p in people},
            initial_last_shift, history_special,
            history_total=history_total, history_holiday=history_holiday,
            together_pairs=together_pairs, prior_weeks=prior_weeks,
        )
        table = _balance_specials(
            table, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
            df_preferred, min_bosluk, forbidden_pairs,
            {(p, c) for c, people in fixed_by_col.items() for p in people},
            initial_last_shift, history_special, capped=capped, together_pairs=together_pairs,
            prior_weeks=prior_weeks,
        )
        table = _balance_fridays(
            table, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
            df_preferred, min_bosluk, forbidden_pairs,
            {(p, c) for c, people in fixed_by_col.items() for p in people},
            initial_last_shift, together_pairs=together_pairs,
        )
        if any(gun_detaylari[c]["holiday"] for c in sutunlar):
            table = _balance_holidays(
                table, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
                df_preferred, min_bosluk, forbidden_pairs,
                {(p, c) for c, people in fixed_by_col.items() for p in people},
                initial_last_shift, history_holiday, together_pairs=together_pairs,
                prior_weeks=prior_weeks,
            )
        table = _fill_open_days(
            table, isimler, sutunlar, gun_detaylari, df_unwanted_bool,
            df_preferred, min_bosluk, forbidden_pairs, person_limits,
            initial_last_shift, kisi_sayisi, together_pairs=together_pairs,
        )
        return table

    if best_schedule is not None:
        # İlk dengeleme geçmişi görmez. Geçmişle yapılan takaslar aynı
        # aylık dağılımı koruyorsa yalnızca fazla yükün sahibini değiştirir.
        best_schedule = balance_month(best_schedule, {}, {}, {})
        if history_total or history_special or history_holiday:
            def distribution(frame):
                totals = frame.sum(axis=1)
                weekends = frame[[c for c in sutunlar if gun_detaylari[c]["weekend"]]].sum(axis=1)
                special = frame[[c for c in sutunlar if _is_special_day(gun_detaylari[c])]].sum(axis=1)
                holidays = frame[[c for c in sutunlar if gun_detaylari[c]["holiday"]]].sum(axis=1)
                return tuple(sorted(v) for v in (totals, weekends, totals + weekends, special, holidays))

            original = distribution(best_schedule)
            if any(past and len(set(counts)) > 1 for past, counts in
                   zip((history_total, history_special, history_holiday), (original[0], original[3], original[4]))):
                candidate = balance_month(best_schedule.copy(), history_total, history_special, history_holiday)
                if distribution(candidate) == original:
                    best_schedule = candidate
            excluded = set(fixed_days) | set(initial_last_shift) | set(person_limits or {})
            for pair in list(forbidden_pairs or ()) + list(together_pairs):
                excluded.update(pair)
            _assign_equivalent_rows(best_schedule, isimler, sutunlar, gun_detaylari, unwanted_cells,
                                    pref_bonus_of, excluded, (history_total, history_special, history_holiday))
    return best_schedule, best_score


# Damga en sonda: yükleme yarıda kalırsa sonraki çalışma yeniden dener (nobet_tazele.py).
_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
