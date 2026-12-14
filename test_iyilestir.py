"""İyileştir düğmesinin çözücüsü (nobet_iyilestir): kurallar korunur, öncelikli dengeler kötüleşmez."""

import random

import pandas as pd
import pytest

pytest.importorskip("ortools")

import nobet_core as n  # noqa: E402
from nobet_iyilestir import (  # noqa: E402
    PRIMARY_METRICS,
    improve_schedule,
    respects_priorities,
    improvement_lines,
    rule_breaking_shifts,
    schedule_metrics,
    weighted_score,
)


def _month(yil=2026, ay=11, team=8):
    days = 30 if ay == 11 else 31
    hol, _ = n.parse_holiday_days(n.default_holiday_text(yil, ay), days)
    gd = n.build_gun_detaylari(yil, ay, days, hol)
    cols = list(gd)
    names = [f"K{i}" for i in range(team)]
    return gd, cols, names


def _check_rules(schedule, names, cols, gd, unwanted, gap, k, pairs, limits, fixed):
    day = {c: gd[c]["day_num"] for c in cols}
    for p, c in fixed:
        assert schedule.at[p, c]
    for p in names:
        mine = sorted(day[c] for c in cols if schedule.at[p, c])
        assert all(b - a > gap for a, b in zip(mine, mine[1:])), p
        for c in cols:
            if schedule.at[p, c] and (p, c) not in fixed:
                assert not unwanted.at[p, c]
        if p in limits:
            assert len(mine) <= limits[p]["max"]
    for c in cols:
        assert schedule[c].sum() <= k
        for a, b in pairs:
            assert not (schedule.at[a, c] and schedule.at[b, c])


def test_kurallar_korunur_ve_oncelikli_dengeler_kotulesmez():
    gd, cols, names = _month()
    rng = random.Random(3)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    prefs = pd.DataFrame(0, index=names, columns=cols)
    for p in names:
        for c in rng.sample(cols, 3):
            unwanted.at[p, c] = True
        for c in rng.sample(cols, 3):
            if not unwanted.at[p, c]:
                prefs.at[p, c] = rng.choice((1, 2))
    pairs = {("K0", "K1")}
    limits = {"K2": {"min": 0, "max": 5}}
    fixed = {("K3", cols[4])}
    unwanted.at["K3", cols[4]] = False
    gap, k = 1, 2
    random.seed(3)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, gap, k, pairs, limits, prefs,
                                       simulation_count=30, fixed_assignments=fixed)
    improved, before, after = improve_schedule(
        current, names, cols, unwanted, gd, gap, k, forbidden_pairs=pairs, person_limits=limits,
        df_preferred=prefs, fixed_assignments=fixed, time_limit=3,
    )
    assert improved is not None
    _check_rules(improved, names, cols, gd, unwanted, gap, k, pairs, limits, fixed)
    for name in PRIMARY_METRICS:
        assert after[name] <= before[name], name
    assert weighted_score(after) < weighted_score(before)
    assert after == schedule_metrics(improved, names, cols, gd, k, gap, person_limits=limits, df_preferred=prefs)


def test_onceki_ayin_son_nobeti_ve_dinlenme_korunur():
    gd, cols, names = _month(team=6)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    current = pd.DataFrame(False, index=names, columns=cols)
    # Herkes sırayla; K0 önceki ayın son günü nöbetçi (0) olduğu için 1. gün tutamaz.
    for i, c in enumerate(cols):
        current.at[names[(i + 1) % len(names)], c] = True
    improved, _, _ = improve_schedule(current, names, cols, unwanted, gd, 2, 1,
                                      initial_last_shift={"K0": 0}, time_limit=2)
    result = improved if improved is not None else current
    day = {c: gd[c]["day_num"] for c in cols}
    assert not any(result.at["K0", c] for c in cols if day[c] <= 2)
    _check_rules(result, names, cols, gd, unwanted, 2, 1, set(), {}, set())


def test_daha_iyisi_yoksa_liste_degismez():
    gd, cols, names = _month(team=1)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    current = pd.DataFrame(True, index=names, columns=cols)
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 0, 1, time_limit=2)
    assert improved is None
    assert before == after


def test_degisiklik_metni():
    before = dict.fromkeys(PRIMARY_METRICS, 0) | {"consecutive_weekends": 3, "alt_chain": 0, "avoid": 0, "pair_repeat": 0, "long_gap": 0,
                                                  "missed_preference": 2, "spread": 5}
    after = dict(before, friday=0, consecutive_weekends=0, missed_preference=1)
    before = dict(before, friday=2)
    assert improvement_lines(before, after) == [
        "Cuma farkı 2 → 0", "art arda hafta sonu nöbeti 3 → 0", "karşılanmayan tercih 2 → 1",
    ]
    assert improvement_lines(after, dict(after, spread=1)) == ["nöbetler aya daha düzenli yayıldı"]


@pytest.mark.parametrize("max_limit", [6, 9])
def test_limitli_kisinin_nobet_sayisi_degismez(max_limit):
    # Eskiden limitli kişi toplam dengesinde sayılmadığı için 4'e düşüyor ya da
    # 11'e çıkıyordu (toplam farkı 1 → 4).
    gd, cols, names = _month()
    rng = random.Random(13)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    prefs = pd.DataFrame(0, index=names, columns=cols)
    for p in names:
        for c in rng.sample(cols, 4):
            unwanted.at[p, c] = True
        for c in rng.sample(cols, 4):
            if not unwanted.at[p, c]:
                prefs.at[p, c] = rng.choice((1, 2))
    limits = {"K0": {"min": 0, "max": max_limit}}
    random.seed(13)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, 1, 2, person_limits=limits,
                                       df_preferred=prefs, simulation_count=10)
    improved, _, _ = improve_schedule(current, names, cols, unwanted, gd, 1, 2, person_limits=limits,
                                      df_preferred=prefs, time_limit=3)
    result = improved if improved is not None else current
    assert result.loc["K0"].sum() == current.loc["K0"].sum()
    free = result.drop(index="K0").sum(axis=1)
    assert free.max() - free.min() <= 1


def test_kurala_uymayan_nobet_sayilir():
    gd, cols, names = _month(team=4)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    current = pd.DataFrame(False, index=names, columns=cols)
    current.at["K0", cols[0]] = True
    current.at["K0", cols[1]] = True          # dinlenme kuralı (1 gün)
    current.at["K1", cols[5]] = True
    unwanted.at["K1", cols[5]] = True          # izin günü
    current.at["K2", cols[9]] = True
    current.at["K3", cols[9]] = True           # birlikte çalışamaz
    assert rule_breaking_shifts(current, names, cols, unwanted, gd, 1,
                                forbidden_pairs={("K2", "K3")}) == 5
    # Kilitli nöbet sayılmaz; önceki ayın son nöbeti de dinlenmeye katılır.
    assert rule_breaking_shifts(current, names, cols, unwanted, gd, 1, forbidden_pairs={("K2", "K3")},
                                fixed_assignments={("K1", cols[5])}) == 4
    clean = pd.DataFrame(False, index=names, columns=cols)
    clean.at["K0", cols[0]] = True
    assert rule_breaking_shifts(clean, names, cols, unwanted, gd, 1) == 0
    assert rule_breaking_shifts(clean, names, cols, unwanted, gd, 1, initial_last_shift={"K0": 0}) == 1


def test_kesirli_gecmis_farki_cozucuyu_bozmaz():
    # Canlıda "Önceki aylarla dengele" açıkken 9 kişide geçmiş farkı 2/9 gibi
    # kesirli çıkıyordu ve çözücü "Failed to convert integer linear expression" veriyordu.
    gd, cols, names = _month(team=9)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    history_special = n.history_special_adjustment({p: (3 if p == "K0" else 2) for p in names}, names)
    history_total = n.history_adjustment([{p: (7 if p in ("K0", "K1") else 6) for p in names}], names)
    history_holiday = n.history_adjustment([{p: (1 if p == "K2" else 0) for p in names}], names)
    assert any(v != int(v) for v in history_special.values())
    random.seed(1)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, 1, 2, simulation_count=10)
    improved, before, after = improve_schedule(
        current, names, cols, unwanted, gd, 1, 2, history_special=history_special,
        history_total=history_total, history_holiday=history_holiday, time_limit=3,
    )
    result = improved if improved is not None else current
    _check_rules(result, names, cols, gd, unwanted, 1, 2, set(), {}, set())
    for name in PRIMARY_METRICS:
        assert after[name] <= before[name], name


def _special_count(schedule, person, cols, gd):
    return sum(1 for c in cols if schedule.at[person, c] and (gd[c]["weekend"] or gd[c]["holiday"]))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hafta_sonu_siniri_simulasyon_ve_iyilestirde_asilmaz(seed):
    gd, cols, names = _month(team=9)
    rng = random.Random(seed)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    for p in names:
        for c in rng.sample(cols, 3):
            unwanted.at[p, c] = True
    limits = {"K0": {"min": 0, "max": 999, "max_special": 1}, "K1": {"min": 0, "max": 999, "max_special": 0}}
    random.seed(seed)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, 1, 2, person_limits=limits,
                                       simulation_count=20)
    assert _special_count(current, "K0", cols, gd) <= 1
    assert _special_count(current, "K1", cols, gd) == 0
    # Yalnız hafta sonu sınırı olan kişi toplam dengesinde kalır.
    totals = current.sum(axis=1)
    assert totals.max() - totals.min() <= 1
    assert current.sum().min() == 2  # boş gün yok
    improved, _, _ = improve_schedule(current, names, cols, unwanted, gd, 1, 2, person_limits=limits,
                                      time_limit=3)
    result = improved if improved is not None else current
    assert _special_count(result, "K0", cols, gd) <= 1
    assert _special_count(result, "K1", cols, gd) == 0
    others = [_special_count(result, p, cols, gd) for p in names if p not in limits]
    assert max(others) - min(others) <= 1


def test_hafta_sonu_siniri_uyari_ve_neden():
    gd, cols, names = _month(team=3)
    weekend = [c for c in cols if gd[c]["weekend"]]
    schedule = pd.DataFrame(False, index=names, columns=cols)
    schedule.at["K0", weekend[0]] = True
    schedule.at["K0", weekend[2]] = True
    limits = {"K0": {"min": 0, "max": 999, "max_special": 1}}
    messages = n.build_limit_violation_messages(schedule, names, limits, weekend)
    assert messages and "hafta sonu" in messages[0]
    warnings = n.assignment_warnings(schedule, "K0", weekend[2], cols, gd, 0, limits)
    assert any("hafta sonu" in w for w in warnings)
    schedule.at["K0", weekend[2]] = False
    reasons = dict(n.explain_missing_day(schedule, weekend[4], gd,
                                         pd.DataFrame(False, index=names, columns=cols), 0, limits))
    assert any("K0" in r for r in reasons.get("nöbet limitinde", []))


def _fixed_pairs_schedule(names, cols, k=2):
    """Her gün aynı ikililer sırayla: (K0,K1), (K2,K3), ... — eski davranışın abartısı."""
    schedule = pd.DataFrame(False, index=names, columns=cols)
    groups = [names[i:i + k] for i in range(0, len(names), k)]
    for i, c in enumerate(cols):
        for p in groups[i % len(groups)]:
            schedule.at[p, c] = True
    return schedule


def test_ayni_ikili_olcusu():
    gd, cols, names = _month(team=10)
    assert n.pair_repeat_allowed(10, 30, 2) == 1
    assert n.pair_repeat_allowed(8, 30, 2) == 2
    # 5 ikili × 6 ortak nöbet; her biri 1'i aşan 5 fazla → 25.
    assert n.pair_repeat_excess(_fixed_pairs_schedule(names, cols), names, cols, 2) == 25
    assert n.pair_repeat_excess(_fixed_pairs_schedule(names, cols), names, cols, 1) == 0


def test_iyilestir_ayni_ikiliyi_dagitir():
    gd, cols, names = _month(team=10)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    current = _fixed_pairs_schedule(names, cols)
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 1, 2, time_limit=5)
    assert improved is not None
    assert before["pair_repeat"] == 25
    # Süre sınırlı çözücü yavaş/yüklü makinede daha az ilerler (yükte 5 görüldü): en az yarıya insin.
    assert after["pair_repeat"] <= before["pair_repeat"] // 2
    assert all(after[m] <= before[m] for m in PRIMARY_METRICS)
    assert "aynı ikilinin fazladan birlikte nöbeti 25 → " in " ".join(improvement_lines(before, after))


def _clumped_schedule(names, cols):
    # K0 ve K1 ayın ilk 11 gününde 6 nöbeti bitirir, sonra 19 gün boş kalır.
    schedule = pd.DataFrame(False, index=names, columns=cols)
    rest = []
    for i, c in enumerate(cols):
        if i % 2 == 0 and i <= 10:
            schedule.loc[["K0", "K1"], c] = True
        else:
            rest.append(c)
    others = names[2:]
    for j, c in enumerate(rest):
        schedule.at[others[(2 * j) % len(others)], c] = True
        schedule.at[others[(2 * j + 1) % len(others)], c] = True
    return schedule


def test_uzun_bosluk_olcusu():
    gd, cols, names = _month(team=10)
    metrics = schedule_metrics(_clumped_schedule(names, cols), names, cols, gd, 2, 1)
    # 12-30 arası 19 boş gün; 11 günlük pencereden 9 tane, iki kişi → 18.
    assert metrics["long_gap"] == 18


def test_iyilestir_uzun_boslugu_azaltir():
    gd, cols, names = _month(team=10)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    improved, before, after = improve_schedule(
        _clumped_schedule(names, cols), names, cols, unwanted, gd, 1, 2, time_limit=5,
    )
    assert improved is not None
    assert before["long_gap"] == 18
    assert after["long_gap"] <= before["long_gap"] // 2
    assert all(after[m] <= before[m] for m in PRIMARY_METRICS)
    assert "uzun nöbetsiz dönem (gün) 18 → " in " ".join(improvement_lines(before, after))


def _alternate_day_schedule(names, cols):
    """K0-K1 1,3,5,7. günler (4'lü gün aşırı zincir), K2-K3 9,11,13 (3'lü); kalan günler sırayla."""
    schedule = pd.DataFrame(False, index=names, columns=cols)
    for d in (1, 3, 5, 7):
        schedule.loc[["K0", "K1"], cols[d - 1]] = True
    for d in (9, 11, 13):
        schedule.loc[["K2", "K3"], cols[d - 1]] = True
    others = names[4:]
    j = 0
    for d in range(1, len(cols) + 1):
        if d in (1, 3, 5, 7, 9, 11, 13):
            continue
        for _ in range(2):
            schedule.at[others[j % len(others)], cols[d - 1]] = True
            j += 1
    return schedule


def test_gun_asiri_zincir_olcusu():
    gd, cols, names = _month(team=10)
    schedule = _alternate_day_schedule(names, cols)
    # 4'lü zincir 2, 3'lü zincir 1 sayılır: K0, K1 2+2; K2, K3 1+1.
    assert n.alternate_day_chains(schedule, ["K0", "K1", "K2", "K3"], cols) == 6
    assert schedule_metrics(schedule, ["K0", "K1", "K2", "K3"], cols, gd, 2, 1)["alt_chain"] == 6
    two = pd.DataFrame(False, index=["K0"], columns=cols)
    two.loc["K0", [cols[0], cols[2], cols[6], cols[8]]] = True
    assert n.alternate_day_chains(two, ["K0"], cols) == 0


def test_iyilestir_gun_asiri_zinciri_kirar():
    gd, cols, names = _month(team=10)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    current = _alternate_day_schedule(names, cols)
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 1, 2, time_limit=5)
    assert improved is not None
    assert before["alt_chain"] >= 6
    # Yükte 3 görüldü (0 beklenirken): zincir azalmalı.
    assert after["alt_chain"] < before["alt_chain"]
    # #279 öncelik sırası: toplam/hafta sonu/yük düzelirken Cuma farkı artabilir (yavaş makinede 1 → 2 görüldü).
    assert respects_priorities(before, after)
    assert "üst üste gün aşırı nöbet" in " ".join(improvement_lines(before, after))


def test_cozucu_her_calismada_gunluge_satir_yazmaz(capsys):
    # Çekirdek sayısı ölçümü (Ekim 2026) tamamlandı; satır her İyileştir'de günlüğü dolduruyordu.
    gd, cols, names = _month(team=4)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    random.seed(1)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, 1, 2, set(), {}, None, simulation_count=5)
    capsys.readouterr()
    improve_schedule(current, names, cols, unwanted, gd, 1, 2, time_limit=1)
    assert "İyileştir çekirdek" not in capsys.readouterr().out


# Kasım 2026, tohum 202611, arayüzden indirilen liste. Işık'ın tek hafta sonu
# 7 Kasım. İyileştir bu nöbeti alıp "hafta sonu farkı 1 → 0" diyordu; tabloda
# fark 1'den 2'ye çıkıyordu.
_ISIK_ROSTER = """
01 Zeynep Arslan,Burak Yıldız
02 Ayşe Demir,Işık Polat
03 Can Öztürk,Elif Şahin
04 Zeynep Arslan,Deniz Aksoy
05 Mehmet Kaya,Selin Acar
06 Emre Koç,Ayşe Demir
07 Işık Polat,Elif Şahin
08 Selin Acar,Can Öztürk
09 Emre Koç,Deniz Aksoy
10 Burak Yıldız,Mehmet Kaya
11 Elif Şahin,Ayşe Demir
12 Işık Polat,Zeynep Arslan
13 Can Öztürk,Selin Acar
14 Deniz Aksoy,Emre Koç
15 Ayşe Demir,Mehmet Kaya
16 Elif Şahin,Burak Yıldız
17 Can Öztürk,Zeynep Arslan
18 Selin Acar,Işık Polat
19 Emre Koç,Deniz Aksoy
20 Mehmet Kaya,Zeynep Arslan
21 Burak Yıldız,Can Öztürk
22 Selin Acar,Elif Şahin
23 Burak Yıldız,Ayşe Demir
24 Deniz Aksoy,Emre Koç
25 Mehmet Kaya,Elif Şahin
26 Zeynep Arslan,Selin Acar
27 Elif Şahin,Burak Yıldız
28 Ayşe Demir,Mehmet Kaya
29 Deniz Aksoy,Emre Koç
30 Ayşe Demir,Can Öztürk
"""


def _isik_case():
    names = [
        "Ayşe Demir", "Mehmet Kaya", "Zeynep Arslan", "Can Öztürk", "Elif Şahin",
        "Burak Yıldız", "Selin Acar", "Emre Koç", "Deniz Aksoy", "Işık Polat",
    ]
    gd, cols, _ = _month(team=1)
    by_day = {gd[c]["day_num"]: c for c in cols}
    schedule = pd.DataFrame(False, index=names, columns=cols)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    preferred = pd.DataFrame(0, index=names, columns=cols)
    for line in _ISIK_ROSTER.strip().splitlines():
        day, who = line.split(" ", 1)
        for person in who.split(","):
            schedule.at[person, by_day[int(day)]] = True
    for day in range(16, 23):
        unwanted.at["Ayşe Demir", by_day[day]] = True
        preferred.at["Ayşe Demir", by_day[day]] = 3
    for day in (7, 8):
        unwanted.at["Mehmet Kaya", by_day[day]] = True
        preferred.at["Mehmet Kaya", by_day[day]] = 4
    for day in (6, 13, 20, 27):
        preferred.at["Zeynep Arslan", by_day[day]] = 1
    for day in (28, 29):
        preferred.at["Zeynep Arslan", by_day[day]] = 2
    for day in (2, 9, 16):
        preferred.at["Can Öztürk", by_day[day]] = 2
    limits = {"Işık Polat": {"min": 0, "max": 4, "max_special": 1}}
    return gd, cols, names, schedule, unwanted, preferred, limits


def _specials(schedule, names, cols, gd):
    return {
        p: sum(1 for c in cols if schedule.at[p, c] and (gd[c]["weekend"] or gd[c]["holiday"]))
        for p in names
    }


def test_hafta_sonu_siniri_olanin_sayisi_korunur_ve_fark_herkesi_sayar():
    gd, cols, names, schedule, unwanted, preferred, limits = _isik_case()
    before_counts = _specials(schedule, names, cols, gd)
    assert before_counts["Işık Polat"] == 1
    before = schedule_metrics(
        schedule, names, cols, gd, 2, 1, person_limits=limits, df_preferred=preferred,
        together_pairs={("Emre Koç", "Deniz Aksoy")},
    )
    inclusive = max(before_counts.values()) - min(before_counts.values())
    assert before["special"] == inclusive
    improved, _, after = improve_schedule(
        schedule, names, cols, unwanted, gd, 1, 2,
        forbidden_pairs={("Burak Yıldız", "Selin Acar")},
        person_limits=limits, df_preferred=preferred,
        together_pairs={("Emre Koç", "Deniz Aksoy")},
        time_limit=8,
    )
    result = improved if improved is not None else schedule
    after_counts = _specials(result, names, cols, gd)
    assert after_counts["Işık Polat"] == 1
    assert result.loc["Işık Polat"].sum() == 4
    seen = max(after_counts.values()) - min(after_counts.values())
    assert after["special"] == seen
    assert seen <= inclusive
    text = " ".join(improvement_lines(before, after))
    assert "hafta sonu/tatil farkı 1 → 0" not in text


def test_hafta_sonu_farki_sinirli_kisi_sifirken_de_tablodaki_farktir():
    gd, cols, names = _month(team=4)
    schedule = pd.DataFrame(False, index=names, columns=cols)
    weekends = [c for c in cols if gd[c]["weekend"] or gd[c]["holiday"]]
    for i, person in enumerate(names[1:]):
        schedule.at[person, weekends[i]] = True
        schedule.at[person, weekends[i + 3]] = True
    limits = {"K0": {"min": 0, "max": 999, "max_special": 0}}
    metrics = schedule_metrics(schedule, names, cols, gd, 2, 1, person_limits=limits)
    assert metrics["special"] == 2
    text = n.simulation_summary(schedule, names, cols, gd, limits)
    assert "hafta sonu farkı 2" in text


def test_kendiliginden_iyilestir_birlikte_nobet_ayri_duserse_calisir(monkeypatch):
    # Diğer ölçüler temizken birlikte nöbet isteyenler ayrı düştüyse çözücü denenmeli.
    import nobet_iyilestir
    metrics = {key: 0 for key in PRIMARY_METRICS + ("missed_preference", "avoid", "together_split")}
    metrics["together_split"] = 3
    monkeypatch.setattr(nobet_iyilestir, "schedule_metrics", lambda *a, **k: dict(metrics))
    monkeypatch.setattr(nobet_iyilestir, "improve_schedule", lambda *a, **k: ("yeni", None, None))
    assert nobet_iyilestir.improve_if_needed("eski", [], [], None, {}, 1, 2) == ("yeni", True)
    metrics["together_split"] = 0
    assert nobet_iyilestir.improve_if_needed("eski", [], [], None, {}, 1, 2) == ("eski", False)


def test_kendiliginden_iyilestir_hata_verirse_liste_korunur_hata_kaydedilir(monkeypatch):
    # Simülasyondan sonraki otomatik deneme hata verirse liste olduğu gibi kalır;
    # eskiden hata sessizce yutuluyordu, şimdi Ayarlar > «Son hatalar»da görünür.
    import sys
    import nobet_iyilestir
    metrics = {key: 0 for key in PRIMARY_METRICS + ("missed_preference", "avoid", "together_split")}
    metrics["unfilled"] = 1
    monkeypatch.setattr(nobet_iyilestir, "schedule_metrics", lambda *a, **k: dict(metrics))

    def _bozuk(*args, **kwargs):
        raise RuntimeError("çözücü düştü")

    monkeypatch.setattr(nobet_iyilestir, "improve_schedule", _bozuk)
    kayitlar = []
    monkeypatch.setattr(sys.modules["db"], "log_unexpected", lambda action, exc: kayitlar.append((action, str(exc))))
    assert nobet_iyilestir.improve_if_needed("eski", [], [], None, {}, 1, 2) == ("eski", False)
    assert kayitlar == [("Otomatik İyileştir", "çözücü düştü")]


def test_bos_nobet_toplam_farki_sifirken_de_doldurulur():
    """Simülasyon herkese eşit verip bir günü boş bırakırsa İyileştir o günü doldurmalı.

    Doldurmak toplam farkını 0'dan 1'e çıkarır (kural "en fazla 1"); eskiden
    "öncelikli dengeler kötüleşemez" sınırı bunu engelliyor, gün boş kalıyordu.
    """
    gd_all, cols_all, _ = _month()
    want = (2, 3, 4, 5, 9, 10, 11, 12, 16)  # hafta içi, Cuma yok
    cols = [c for c in cols_all if gd_all[c]["day_num"] in want]
    gd = {c: gd_all[c] for c in cols}
    names = ["A", "B", "C", "D"]
    current = pd.DataFrame(False, index=names, columns=cols)
    for p, own in zip(names, ((2, 9), (3, 10), (4, 11), (5, 12))):
        for c in cols:
            current.at[p, c] = gd[c]["day_num"] in own
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 1, 1, time_limit=3)
    assert (before["unfilled"], before["total"]) == (1, 0)
    assert improved is not None
    assert (after["unfilled"], after["total"]) == (0, 1)
    _check_rules(improved, names, cols, gd, unwanted, 1, 1, set(), {}, set())


def test_bos_nobet_dolmuyorsa_oncelikli_dengeler_kotulesmez():
    """Boş gün doldurulamıyorsa eski kural aynen geçerli: hiçbir öncelikli denge kötüleşmez."""
    gd, cols, names = _month(team=4)
    rng = random.Random(5)
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    for c in cols[10:12]:
        unwanted[c] = True  # iki gün herkes izinli: bu günler dolamaz
    for p in names:
        for c in rng.sample(cols, 4):
            unwanted.at[p, c] = True
    random.seed(5)
    current, _ = n.run_scheduling_core(names, cols, unwanted, gd, 1, 1, set(), {}, None, simulation_count=20)
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 1, 1, time_limit=3)
    assert before["unfilled"] >= 2
    if improved is not None:
        assert after["unfilled"] == before["unfilled"]
        for name in PRIMARY_METRICS:
            assert after[name] <= before[name], name


def test_tercih_hafta_sonundan_hafta_sonu_cumadan_once_gelir():
    """Kullanıcı kararı (16 Kas): tercihler > hafta sonu dengesi > Cuma dengesi.

    Bir kaçınılan günü (ya da karşılanmayan tercihi, ayrı düşen birlikte
    ikiliyi) düzeltmek için hafta sonu farkı 1 artarsa çözücü bunu seçmeli;
    hafta sonunu düzeltmek için de Cuma farkı 1 artabilir.
    """
    base = {name: 0 for name in PRIMARY_METRICS} | {
        "together_split": 1, "consecutive_weekends": 0, "alt_chain": 0, "avoid": 1, "pair_repeat": 0,
        "missed_preference": 1, "long_gap": 0, "spread": 0,
    }
    for pref in ("avoid", "missed_preference", "together_split"):
        traded = dict(base, **{pref: 0, "special": 1})
        assert weighted_score(traded) < weighted_score(base), pref
    assert weighted_score(dict(base, special=0, friday=1)) < weighted_score(dict(base, special=1))


def test_kurala_uymayan_listede_kurala_uyan_cozum_puandan_bagimsiz_kabul_edilir():
    # A izinli olduğu Pazartesi'ye yazılmış; kurala uyan tek düzeltmede B kaçındığı
    # Pazartesi'ye düşüyor (puan kötüleşiyor). Yine de kural dışı liste ekranda kalmamalı.
    gd_all = n.build_gun_detaylari(2026, 11, 30, [])
    cols = list(gd_all)[1:5]
    gd = {c: gd_all[c] for c in cols}
    names = ["A", "B"]
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    unwanted.at["A", cols[0]] = True
    prefs = pd.DataFrame(0, index=names, columns=cols)
    prefs.at["B", cols[0]] = 2
    current = pd.DataFrame(False, index=names, columns=cols)
    for i, c in enumerate(cols):
        current.at[names[i % 2], c] = True
    assert rule_breaking_shifts(current, names, cols, unwanted, gd, 0) == 1

    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 0, 1, df_preferred=prefs, time_limit=3)

    assert improved is not None
    assert rule_breaking_shifts(improved, names, cols, unwanted, gd, 0) == 0
    assert "kural dışı nöbet 1 → 0" in improvement_lines(before, after)


def test_limitli_kisi_bos_gunu_doldurur_ama_fazlasi_ona_yuklenmez():
    # R11: K0'ın sınırı 4, şu an 1 nöbeti var; 6. günü yalnız K0 tutabilir.
    # Eskiden limitli kişinin sayısı dondurulduğu için gün boş kalıyordu.
    gd, cols, names = _month(team=3)
    cols = cols[:6]
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    for c in cols[:4] + cols[5:]:
        unwanted.at["K2", c] = True
    unwanted.at["K1", cols[5]] = True
    current = pd.DataFrame(False, index=names, columns=cols)
    for person, c in (("K0", cols[0]), ("K1", cols[1]), ("K1", cols[2]), ("K1", cols[3]), ("K2", cols[4])):
        current.at[person, c] = True
    limits = {"K0": {"min": 0, "max": 4}}
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 0, 1,
                                               person_limits=limits, time_limit=3)
    assert before["unfilled"] == 1
    assert improved is not None and after["unfilled"] == 0
    assert improved.at["K0", cols[5]]
    # K1'in fazlası (toplam farkını küçültmek için) K0'a aktarılmaz: K0 yalnız boş günü alır.
    assert improved.loc["K0"].sum() == 2


def test_hafta_ici_bos_gun_hafta_sonu_sinirliya_hafta_sonu_yuklemez():
    # Tek boş gün hafta içi (6 Kasım Cuma, yalnız K0 tutabilir). K2'nin hafta sonu sınırı var;
    # boşu doldururken K0'ın hafta sonu nöbeti K2'ye aktarılmamalı.
    gd, cols, names = _month(team=3)
    cols = cols[:7]
    assert gd[cols[0]]["weekend"] and gd[cols[6]]["weekend"]
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    for c in (cols[0], cols[5], cols[6]):
        unwanted.at["K1", c] = True
    unwanted.at["K2", cols[5]] = True
    current = pd.DataFrame(False, index=names, columns=cols)
    for person, c in (("K0", cols[0]), ("K0", cols[6]), ("K2", cols[1]), ("K1", cols[2]),
                      ("K2", cols[3]), ("K1", cols[4])):
        current.at[person, c] = True
    limits = {"K2": {"min": 0, "max": 999, "max_special": 2}}
    improved, before, after = improve_schedule(current, names, cols, unwanted, gd, 0, 1,
                                               person_limits=limits, time_limit=3)
    assert before["unfilled"] == 1
    assert improved is not None and after["unfilled"] == 0
    assert _special_count(improved, "K2", cols, gd) == 0


def test_yalniz_aya_yayilma_iyilesiyorsa_liste_degismez():
    # 8 kişi, günde 2: ilk basış görünür ölçüleri düzeltir; sonraki basışlar yalnız
    # görünmeyen "spread" ölçüsü için onlarca nöbetin yerini oynatıyordu.
    gd, cols, names = _month(team=8)
    schedule = pd.DataFrame(False, index=names, columns=cols)
    for j, c in enumerate(cols):
        schedule.at[names[(2 * j) % 8], c] = True
        schedule.at[names[(2 * j + 1) % 8], c] = True
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    first, _, _ = improve_schedule(schedule, names, cols, unwanted, gd, 1, 2, time_limit=3)
    assert first is not None
    for _ in range(2):
        again, before, after = improve_schedule(first, names, cols, unwanted, gd, 1, 2, time_limit=3)
        if again is None:
            continue
        assert any(after[k] < before[k] for k in after if k != "spread"), (before, after)
        first = again
