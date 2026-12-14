from datetime import date
import pandas as pd
from nobet_core import build_gun_detaylari
from nobet_planlama import solve, quality, differences


def fixture():
    details = build_gun_detaylari(2027, 1, 6, [])
    frame = pd.DataFrame(False, index=list("ABCD"), columns=list(details))
    for i in range(6):
        frame.iat[i % 4, i] = True
    return frame, dict(
        details=details,
        blocked=frame & False,
        preferences=frame.astype(int),
        gap=1,
        count=1,
        locks=set(),
        limits={},
        pairs=[],
        previous={},
        fixed={},
        groups=[],
        today=date(2027, 1, 2),
        period=(2027, 1),
    )


def test_repair_preserves_history_and_locks():
    f, args = fixture()
    args["blocked"].iat[2, 2] = True
    new, _ = solve(f, "Onar", **args)
    assert (new != f).sum().sum() == 2 and not new.iat[2, 2]
    assert new.iloc[:, :2].equals(f.iloc[:, :2])
    args["locks"].add(("C", f.columns[2]))
    assert solve(f, "Onar", **args)[0] is None
    assert f.iat[2, 2]


def test_swap_and_infeasible():
    f, args = fixture()
    new, _ = solve(f, "Becayiş", swap=("C", f.columns[2]), **args)
    assert (new != f).sum().sum() == 4 and not new.iat[2, 2]
    assert new.sum(axis=1).equals(f.sum(axis=1))
    args["blocked"].iloc[:, 3] = True
    assert solve(f, "Dengeli", **args)[0] is None


def test_compare():
    a = [{"Tarih": "01.01.2027 Cum", "X": "A", "Y": "B"}]
    b = [{"Tarih": "01.01.2027 Cum", "X": "C", "Y": "A"}]
    assert len(differences(a, b)) == 3
    assert differences(a, b, "A") == [{"Tarih": "01.01.2027 Cum", "Kişi": "A", "Önce": "X", "Sonra": "Y"}]
    assert not differences(a, a)


def test_three_modes():
    f, args = fixture()
    for mode in ("Dengeli", "Tercih", "Dinlenme"):
        new, _ = solve(f, mode, **args)
        assert new.sum().eq(1).all()
        assert quality(new, args["details"], args["preferences"])["En kısa ara"] >= 1


def test_rolling_balance():
    from nobet_yil import rolling_balance

    nov = pd.DataFrame({"28 Cmt": [True, False], "30 Pzt": [True, False]}, index=["A", "B"])
    dec = pd.DataFrame({"6 Paz": [True, False]}, index=["A", "C"])
    prefs = {(2026, 11): pd.DataFrame({str(c): [0, 3] for c in range(1, 16)}, index=nov.index).to_json()}
    report = rolling_balance({(2026, 11): nov, (2026, 12): dec}, prefs, {}, ["A", "B", "C"], {}).set_index(
        "Kişi"
    )
    assert report.at["A", "Ardışık hafta sonu"] == 1
    assert report.at["A", "Paydan fark"] == 1.17
    assert report.at["C", "Ay"] == 1


def test_forbidden_places_and_cross_month():
    f, args = fixture()
    args.update(count=2, today=date(2026,12,31), previous={"A":0},
                fixed={"A":"X","B":"X"}, groups=[("X",["X"]),("Y",["Y"])],
                pairs=[("C","D")],limits={"A":{"min":2,"max":3,"max_special":1}})
    new, _ = solve(f, "Dengeli", **args)
    assert not new.iat[0,0]
    assert not (new.loc["A"] & new.loc["B"]).any()
    assert not (new.loc["C"] & new.loc["D"]).any()
    assert 2 <= new.loc["A"].sum() <= 3
    assert new.loc["A"].iloc[1:3].sum() <= 1


def test_same_place_slot_order_is_not_a_change():
    row = {"Tarih":"01.01.2027 Cum","AYB 1":"A","AYB 2":"B"}
    assert differences([row],[{**row,"AYB 1":"B","AYB 2":"A"}]) == []


def test_onayli_teklif_baska_takasla_degistirilemez():
    from nobet_planlama import checked_swap
    f, args = fixture()
    new, _ = solve(f, "Becayiş", swap=("C", f.columns[2]), **args)
    cells = [[p, c] for c in f for p in f.index if f.at[p, c] and not new.at[p, c]]
    assert checked_swap(f, cells, args).equals(new)
    assert checked_swap(new, cells, args) is None
    args["locks"].add(tuple(cells[0]))
    assert checked_swap(f, cells, args) is None
    args["locks"].clear()
    args["blocked"].at[cells[0][0], cells[1][1]] = True
    assert checked_swap(f, cells, args) is None


def test_onayli_becayis_baska_gundeki_bilincli_ihlale_takilmaz():
    # GEL-5: yönetici başka bir gün "müsait değil" güne onaylı elle nöbet yazdıysa
    # ya da aralık kuralını bilerek aştıysa, ilgisiz bir becayiş yine uygulanabilmeli.
    from nobet_planlama import checked_swap
    f, args = fixture()
    new, _ = solve(f, "Becayiş", swap=("C", f.columns[2]), **args)
    cells = [[p, c] for c in f for p in f.index if f.at[p, c] and not new.at[p, c]]
    others = [p for p in f.index if p not in {p for p, _ in cells}]
    owner_last = next(p for p in others if f.at[p, f.columns[-1]] or f.at[p, f.columns[-2]])
    day = next(c for c in f.columns[-2:] if f.at[owner_last, c])
    args["blocked"].at[owner_last, day] = True
    args["locks"] = {(owner_last, day)}
    assert checked_swap(f, cells, args).equals(new)
    # Takasın kendisi kuralı bozuyorsa yine reddedilir.
    args["blocked"].at[cells[0][0], cells[1][1]] = True
    assert checked_swap(f, cells, args) is None


def test_onayli_becayis_baska_kisinin_aralik_ihlaline_takilmaz():
    from nobet_planlama import checked_swap
    f, args = fixture()
    new, _ = solve(f, "Becayiş", swap=("C", f.columns[2]), **args)
    cells = [[p, c] for c in f for p in f.index if f.at[p, c] and not new.at[p, c]]
    swap_people = {p for p, _ in cells}
    swap_days = {c for _, c in cells}
    # Takasa girmeyen biri, takasa girmeyen iki ardışık günde (aralık 1) elle yazılmış.
    other = next(p for p in f.index if p not in swap_people)
    days = [c for c in f.columns if c not in swap_days]
    pair = next((a, b) for a, b in zip(days, days[1:])
                if list(f.columns).index(b) - list(f.columns).index(a) == 1)
    g, h = f.copy(), new.copy()
    for frame in (g, h):
        for c in pair:
            frame.loc[:, c] = False
            frame.at[other, c] = True
    args["locks"] = {(other, c) for c in pair}
    assert checked_swap(g, cells, args).equals(h)


def test_planlar_once_aylik_toplam_sonra_hafta_sonu_esitligini_korur():
    # GEL-1 / #279: istekli biri çok "istiyorum" işaretlese de hiçbir plan aylık toplam
    # ya da hafta sonu eşitliğini tercih uğruna bozmaz.
    details = build_gun_detaylari(2027, 2, 28, [])
    frame = pd.DataFrame(False, index=list("ABCD"), columns=list(details))
    for i, c in enumerate(frame):
        frame.iat[i % 4, i] = True
    prefs = frame.astype(int) * 0
    for c in list(frame)[:24:2]:
        prefs.at["A", c] = 1
    args = dict(details=details, blocked=frame & False, preferences=prefs, gap=1, count=1,
                locks=set(), limits={}, pairs=[], previous={}, fixed={}, groups=[],
                today=date(2027, 1, 1), period=(2027, 2))
    special = [c for c in frame if details[c]["weekend"] or details[c]["holiday"]]
    for mode in ("Dengeli", "Tercih", "Dinlenme"):
        new, _ = solve(frame, mode, **args)
        totals = new.sum(axis=1)
        weekends = new[special].sum(axis=1)
        assert totals.max() - totals.min() == 0, (mode, totals.to_dict())
        assert weekends.max() - weekends.min() == 0, (mode, weekends.to_dict())
