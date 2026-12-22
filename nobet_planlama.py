"""İsteğe bağlı planlama araçları. Çözüm üretmek kayıtları değiştirmez."""

from datetime import date
import pandas as pd
import streamlit as st

from nobet_algoritma import add_work_constraints
from nobet_core import add_place_capacity, infer_place_groups, place_of_role, parse_schedule_import_date, special_cap


def differences(before, after, person=None):
    def flatten(rows):
        result = {}
        for i, row in enumerate(rows):
            label = row.get("Tarih", "")
            day = (parse_schedule_import_date(label) or {}).get("day", i + 1)
            roles = [r for r in row if r != "Tarih"]
            groups = infer_place_groups(roles)
            for r in roles:
                p = row[r]
                if p not in ("-", "", None) and (not person or person == p):
                    result[day, p] = (label, place_of_role(r, groups))
        return result

    a, b = flatten(before), flatten(after)
    changes = []
    for key in sorted(a.keys() | b.keys()):
        label, old = a.get(key, ("", "—"))
        when, new = b.get(key, ("", "—"))
        if old != new:
            changes.append({"Tarih": when or label, "Kişi": key[1], "Önce": old, "Sonra": new})
    return changes


def quality(frame, details, preferences):
    def span(series):
        return int(series.max() - series.min())

    special = [c for c in frame if details[c]["weekend"] or details[c]["holiday"]]
    gaps = []
    for p in frame.index:
        days = [details[c]["day_num"] for c in frame if frame.at[p, c]]
        gaps.extend(b - a - 1 for a, b in zip(days, days[1:]))
    wanted = preferences.eq(1)
    return {
        "Toplam farkı": span(frame.sum(axis=1)),
        "Hafta sonu ve tatil farkı": span(frame[special].sum(axis=1)),
        "Tercih": f"{(frame & wanted).sum().sum()}/{wanted.sum().sum()}",
        "Kaçın ihlali": int((frame & preferences.eq(2)).sum().sum()),
        "En kısa ara": min(gaps, default=None),
    }


def solve(
    frame,
    mode,
    *,
    details,
    blocked,
    preferences,
    gap,
    count,
    locks,
    limits,
    pairs,
    previous,
    fixed,
    groups,
    today,
    period,
    swap=None,
    history=None,
    together=(),
    allowed=None,
    scope=None,
):
    """``scope``: (kişiler, günler, kabul edilen hücreler). Verilirse kurallar yalnız bu
    kişiler ve günler için denetlenir; kabul edilen (taslakta zaten var olan) nöbetlerin
    yönetici onaylı kural aşımları sorun sayılmaz. Becayiş denetimi içindir."""
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    people, cols = list(frame.index), list(frame)
    x = {(p, c): model.new_bool_var("") for p in people for c in cols}
    special = [c for c in cols if details[c]["weekend"] or details[c]["holiday"]]
    soft = []
    near, changes, prefs, totals, weekends, splits = [], [], [], [], [], []
    scope_people, scope_cols, accepted = scope or (people, cols, ())
    for c in cols:
        day = details[c]["day_num"]
        if c not in scope_cols:
            continue
        if sum(not blocked.at[p, c] and day - previous.get(p, -99) > gap for p in people) < count:
            return None, f"{day}. gün için yeterli kişi yok. İzinleri ve komşu ay nöbetlerini kontrol edin."
        model.add(sum(x[p, c] for p in people) == count)
        for a, b in pairs:
            if a in people and b in people:
                model.add(x[a, c] + x[b, c] <= 1)
        for a, b in together:
            if a in people and b in people:
                split = model.new_bool_var("")
                model.add_abs_equality(split, x[a, c] - x[b, c])
                splits.append(split)
        add_place_capacity(model, x, c, groups, (allowed or {}).get(day))
        for place, slots in groups:
            model.add(sum(x[p, c] for p in people if fixed.get(p) == place) <= len(slots))
    for p in people:
        if p not in scope_people:
            for c in cols:
                model.add(x[p, c] == int(frame.at[p, c]))
            continue
        lim = limits.get(p, {})
        soft.extend(add_work_constraints(model, x, p, details, lim, previous.get(p)))
        total = sum(x[p, c] for c in cols)
        sp = sum(x[p, c] for c in special)
        model.add_linear_constraint(total, lim.get("min", 0), lim.get("max", 999))
        model.add(sp <= special_cap(limits, p))
        totals.append(total)
        weekends.append(sp)
        if swap:
            model.add(total == int(frame.loc[p].sum()))
        for i, c in enumerate(cols):
            day = details[c]["day_num"]
            v = x[p, c]
            old = int(frame.at[p, c])
            if (p, c) in locks or date(*period, day) <= today:
                if old and blocked.at[p, c] and (p, c) not in accepted:
                    return (
                        None,
                        f"{p} · {c} değiştirilemeyen bir nöbet. Kilit ve uygunluk durumunu kontrol edin.",
                    )
                model.add(v == old)
            if (p, c) not in accepted and (blocked.at[p, c] or day - previous.get(p, -99) <= gap):
                model.add(v == 0)
            for d in cols[i + 1 : i + gap + 1]:
                if (p, c) not in accepted or (p, d) not in accepted:
                    model.add(v + x[p, d] <= 1)
            if i + gap + 1 < len(cols):
                close = model.new_bool_var("")
                model.add(close >= v + x[p, cols[i + gap + 1]] - 1)
                near.append(close)
            changes.append(1 - v if old else v)
            if preferences.at[p, c] == 1:
                prefs.append(1 - v)
            elif preferences.at[p, c] == 2:
                prefs.append(v)
    if swap:
        model.add(x[swap] == 0)
        model.add(sum(changes) == 4)

    def spread(values):
        hi, lo = (model.new_int_var(-10000, 10000, "") for _ in range(2))
        model.add_max_equality(hi, values)
        model.add_min_equality(lo, values)
        return hi - lo

    pref_weight, near_weight = (45 if mode == "Tercih" else 5), (32 if mode == "Dinlenme" else 2)
    rest = pref_weight * (sum(prefs) + sum(soft)) + near_weight * sum(near) + 4 * sum(splits)
    # #279 öncelik sırası (nobet_adalet ile aynı): önce aylık toplam eşitliği, sonra hafta
    # sonu eşitliği, sonra planın kendi önceliği. Her basamak alttakilerin en büyük
    # değerinden ağır basar; tercih ya da dinlenme eşitliği bozamaz.
    weekend_weight = pref_weight * (len(prefs) + len(soft)) + near_weight * len(near) + 4 * len(splits) + 1
    total_weight = weekend_weight * (len(cols) + 1)
    cost = total_weight * spread(totals) + weekend_weight * spread(weekends) + rest
    if mode == "Onar":
        # Önce değişen hücre sayısını en aza indir. Eşit sonuçlarda dengeyi gözet.
        cost += total_weight * (len(cols) + 1) * sum(changes)
    if history:
        # Aylık maliyetin tek puanını bile geçmişle değiştirme. Toplamlar
        # eşitse aşağıdaki terim tüm adaylarda aynı sabittir.
        past = [round(100 * history.get(p, 0)) for p in people]
        weights = [h - min(past) for h in past]
        bound = len(cols) * sum(weights)
        cost = cost * (bound + 1) + sum(w * x[p, c] for p, w in zip(people, weights) for c in cols)
    model.minimize(cost)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 3
    solver.parameters.num_workers = 2
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if status == cp_model.INFEASIBLE:
            return (
                None,
                "Kuralları koruyan çözüm yok. Kilitleri, gün başına kapasiteyi ve kişi sınırlarını inceleyin.",
            )
        return None, "Süre içinde çözüm bulunamadı. Taslak korunuyor."
    result = pd.DataFrame(
        [[bool(solver.value(x[p, c])) for c in cols] for p in people], index=people, columns=cols
    )
    return result, "Süre sınırında bulunan geçerli çözüm." if status != cp_model.OPTIMAL else ""


def render_planner(frame, context, undo, disabled, **args):
    state = st.session_state
    details = args["details"]
    prefs = args["preferences"]
    st.caption(
        "Bugün ve geçmiş günler ile kilitli nöbetler korunur. Yalnızca seçtiğiniz sonuç taslağa işlenir."
    )
    group = st.radio(
        "Ne yapmak istiyorsunuz?", ["Listeyi onar / planları karşılaştır", "🔁 Becayiş (nöbet değişimi)"],
        key="plan_group",
    )
    if group.startswith("Listeyi"):
        action = st.selectbox(
            "Planlama aracı", ["En az değişiklikle onar", "Üç planı karşılaştır"], key="plan_tool",
        )
    else:
        action = st.selectbox(
            "Becayiş işlemi", ["Becayiş bul", "Becayiş teklif et", "Bekleyen becayiş"], key="plan_swap_tool",
        )
    owner = context[0]
    if state.pop("swap_applied", None) == (owner, *args["period"]):
        st.success("Becayiş taslağa işlendi. Ekibin görmesi için kontrol edip yayınlayın.")
    _plan_days = state.pop("plan_applied", None)
    if _plan_days:
        # Uygulamadan sonra öneri tablosu kayboluyor ve hiçbir şey yazmıyordu.
        st.success(f"Plan taslağa işlendi ({_plan_days} gün değişti). Beğenmezseniz ↩️ Geri ile dönebilirsiniz; "
                   "kontrol edip yayınlayın.")
    if action == "Bekleyen becayiş":
        if disabled:
            st.warning("Ay kilitli veya kayıt bekliyor.")
        else:
            pending_swap(owner, frame, args, undo)
        return
    swap = None
    modes = ["Onar"]
    if action.startswith("Becayiş"):
        options = [
            (p, c)
            for c in frame
            for p in frame.index
            if frame.at[p, c]
            and date(*args["period"], details[c]["day_num"]) > args["today"]
            and (p, c) not in args["locks"]
        ]
        if not options:
            st.info("İlerideki günlerde değişime açık nöbet yok.")
            return
        swap = st.selectbox("Değiştirilecek nöbet", options, format_func=lambda t: f"{t[1]} · {t[0]}")
        modes = ["Becayiş"]
        st.caption(
            "İki kişinin toplam nöbet sayısını koruyan bir becayiş aranır. Uygulamadan önce iki kişiyle de görüşün."
        )
    elif action.startswith("Üç"):
        modes = ["Dengeli", "Tercih", "Dinlenme"]
        st.caption(
            "Tercih planı daha fazla isteği karşılamayı, dinlenme planı ise asgari aralıkla tutulan nöbetleri azaltmayı önceler. Aynı sonuçlar bir kez gösterilir."
        )
    else:
        st.caption(
            "Önce izin veya müsait değil günlerini girin. Elle kilitlenen nöbet değişecekse kilidini kaldırın."
        )
    signature = (
        context,
        action,
        swap,
        args["today"],
        args["fixed"],
        args["groups"],
        args.get("allowed"),
        tuple((c, details[c]["holiday"]) for c in frame),
    )
    entry = state.get("plans")
    if entry and (entry[0] != signature or not entry[1].equals(frame) or disabled):
        state.pop("plans", None)
        st.info("Planlama bilgileri değişti. Yeni önizleme oluşturun.")
    if disabled:
        st.warning("Ay kilitli, bekleyen kayıt var veya ay geçişi doğrulanamadı.")
        return
    if st.button("Önizleme oluştur", key="plan_generate"):
        solutions, notes = {}, []
        with st.spinner("Kurallar ve görev yerleri denetleniyor…"):
            for mode in modes:
                try:
                    proposal, note = solve(frame, mode, swap=swap, **args)
                except ImportError:
                    st.error("Planlama çözücüsü yüklenemedi.")
                    return
                if note:
                    notes.append(f"{mode} · {note}")
                if proposal is not None and not any(proposal.equals(v) for v in solutions.values()):
                    solutions[mode] = proposal
        state.plans = (signature, frame.copy(), solutions, notes)
    entry = state.get("plans")
    if not entry:
        return
    _, _, plans, notes = entry
    for note in notes:
        st.info(note)
    if not plans:
        return
    st.dataframe(
        pd.DataFrame(
            [
                {"Plan": k, **quality(v, details, prefs), "Değişen gün": int((frame != v).any(axis=0).sum())}
                for k, v in {"Mevcut": frame, **plans}.items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Farklar en çok ve en az nöbet tutan kişi arasındadır. En kısa ara ay içindeki tam boş gün sayısıdır."
    )
    selected = st.radio("Önizlenecek plan", list(plans), horizontal=True)
    new = plans[selected]
    changes = []
    for c in frame:
        if not new[c].equals(frame[c]):
            changes.append(
                {
                    "Gün": c,
                    "Çıkan": ", ".join(frame.index[frame[c] & ~new[c]]) or "—",
                    "Giren": ", ".join(frame.index[new[c] & ~frame[c]]) or "—",
                }
            )
    if not changes:
        st.success("Bu çözüm mevcut listeyle aynı.")
        return
    st.dataframe(pd.DataFrame(changes), hide_index=True)
    if action == "Becayiş teklif et":
        import db
        st.caption("Ayda aynı anda bir teklif açık olabilir. İki kişinin de PIN’i olmalı. "
                   "Ekip bağlantısında Nöbet Listesi → Ücretim ve yıllık özetim bölümünden yanıt verilir. "
                   "Yanıtları Bekleyen becayiş aracından izleyin. Otomatik mesaj gönderilmez.")
        if st.button("İki kişinin onayına sun"):
            cells = [[p, c] for c in frame for p in frame.index if frame.at[p, c] and not new.at[p, c]]
            try:
                if db.swap_action(owner, *args["period"], "send", cells=cells):
                    st.success("Teklif ekip bağlantısında iki kişinin yanıtına açıldı.")
                else:
                    st.warning("Açık teklif, iki kişinin PIN’leri ve yayınlanan listedeki nöbetleri kontrol edin.")
            except Exception as error:
                db.log_unexpected("Becayiş teklifi", error)
                st.error("Teklif kaydedilemedi.")
        return
    if st.button("Seçilen planı taslağa uygula", key="plan_apply", type="primary"):
        undo("Planlama")
        state.schedule_bool = new.copy()
        state.should_regenerate_assignments = False
        state.pop("plans", None)
        state.plan_applied = len(changes)
        st.rerun()


def show_diff(owner, year, month, current=None, person=None, pay_context=None):
    from db import publication_rows, log_unexpected

    try:
        previous, latest = publication_rows(owner, year, month)
        old, new = (latest, current) if current is not None else (previous, latest)
        if old is None or new is None:
            st.info("Karşılaştırılacak iki liste henüz yok.")
            return
        changes = differences(old, new, person)
    except Exception as exc:
        log_unexpected("Yayın karşılaştırma", exc)
        st.warning("Yayın karşılaştırması şu an okunamadı.")
        return
    if not changes:
        st.caption("Nöbet günleri ve görev yerleri aynı.")
    else:
        if current is not None and person is None:
            summary = publication_impact(old, new, changes, pay_context)
            st.markdown(f"**{len(summary)} kişi etkileniyor**")
            st.dataframe(pd.DataFrame(summary), hide_index=True)
            if pay_context is not None:
                st.caption("Tahmini fark iki listeye de güncel ücret ve mesai ayarları uygulanarak hesaplanır. "
                           "Mesai bilgisi olmayanların farkı boş bırakılır.")
            st.caption("Gün ve görev yeri değişiklikleri")
        st.dataframe(pd.DataFrame(changes), hide_index=True)


def checked_swap(frame, cells, args):
    """Sadece onaylanan dört hücreyi değiştir, güncel kurallarla yeniden çöz."""
    (a, x), (b, y) = cells
    if any(p not in frame.index or c not in frame for p, c in cells):
        return None
    changed = {(a, x), (b, y), (a, y), (b, x)}
    if (len(changed) != 4 or changed.intersection(args["locks"])
            or not frame.at[a, x] or not frame.at[b, y] or frame.at[a, y] or frame.at[b, x]):
        return None
    for _, c in cells:
        if date(*args["period"], args["details"][c]["day_num"]) <= args["today"]:
            return None
    candidate = frame.copy()
    for p, c in changed:
        candidate.at[p, c] = not frame.at[p, c]
    frozen = {(p, c) for p in frame.index for c in frame}
    # Yalnız takasa giren iki kişi ve iki gün denetlenir; taslakta zaten olan
    # (yöneticinin bilerek kural aştığı olabilecek) nöbetler kabul edilir.
    accepted = {(p, c) for p in (a, b) for c in frame if frame.at[p, c] and candidate.at[p, c]}
    result, _ = solve(candidate, "Onar", **{**args, "locks": frozen},
                      scope=({a, b}, {x, y}, accepted))
    return result


def pending_swap(owner, frame, args, undo):
    import db
    key = owner, *args["period"]
    try:
        offer = db.swap_offer(*key)
        if not offer:
            st.info("Bu ay bekleyen teklif yok. Becayiş teklif et ile öneri oluşturabilirsiniz.")
            return
        labels = {"yes": "Kabul", "no": "Ret"}
        votes = offer["votes"]
        cells = offer["cells"]
        for i, (person, day) in enumerate(cells):
            st.text(f"{person} · {day} → {cells[1-i][1]} · {labels.get(votes.get(person), 'Bekleniyor')}")
        _accepted = sum(votes.get(p) == "yes" for p, _ in cells)
        if _accepted == len(cells):
            st.success(f"{_accepted}/{len(cells)} kabul: iki kişi de onayladı, taslağa uygulayabilirsiniz.")
        else:
            st.caption(f"Onay: {_accepted}/{len(cells)} kabul.")
        oid = offer["id"]
        if st.button("Teklifi kapat", key="cancel_" + oid):
            db.swap_action(*key, "cancel", oid)
            st.rerun()
        if not all(votes.get(p) == "yes" for p, _ in cells):
            st.caption("Yanıtları güncellemek için yenileyin. Ret varsa teklifi kapatın.")
            st.button("Yanıtları yenile", key="refresh_" + oid)
            return
        if st.button("Kuralları denetle ve taslağa uygula", key="take_" + oid):
            candidate = checked_swap(frame, cells, args)
            if candidate is None:
                st.warning("Güncel kurallar veya taslak bu becayişe uygun değil. Teklif uygulanmadı.")
            else:
                # Teklif, taslak kaydedildikten sonra kapanır (finish_pending_swap):
                # önce kapatılırsa kayıt olmadığında takas hiçbir yerde kalmıyordu.
                undo("Becayiş")
                st.session_state.schedule_bool = candidate.copy()
                st.session_state.should_regenerate_assignments = False
                st.session_state.pop("plans", None)
                st.session_state.swap_take_pending = (key, oid, cells)
                st.rerun()
    except Exception as error:
        db.log_unexpected("Becayiş kontrolü", error)
        st.error("Becayiş işlemi tamamlanamadı. Güncel durumu kontrol edin.")


def finish_pending_swap(state, owner, period, schedule):
    """Taslak kaydedildikten sonra çağrılır: uygulanan becayiş teklifini kapatır.

    Kaydedilen taslak o ayın ve takasın hâlini taşımıyorsa (ay değişti, Geri alındı)
    teklif açık kalır."""
    pending = state.pop("swap_take_pending", None)
    if not pending:
        return
    import db
    key, oid, ((a, x), (b, y)) = pending
    if key != (owner, *period) or not all(
        p in schedule.index and c in schedule and schedule.at[p, c] == value
        for p, c, value in ((a, y, True), (b, x, True), (a, x, False), (b, y, False))
    ):
        return
    try:
        taken = db.swap_action(*key, "take", oid)
    except Exception as error:
        db.log_unexpected("Becayiş teklifini kapatma", error)
        taken = None
    if taken:
        state.swap_applied = key
    else:
        st.warning("Becayiş taslağa işlendi, ancak teklif bu arada değişmiş ya da kapatılmış. "
                   "Becayişi istemiyorsanız Geri ile alın.")


def publication_impact(before, after, changes, pay_context=None):
    """Compare assignments at current rates, including moves with zero net shifts."""
    from nobet_core import haftalik_ucret_saatleri

    def days(rows, name):
        return sorted({(parse_schedule_import_date(row.get("Tarih", "")) or {}).get("day", i + 1)
                       for i, row in enumerate(rows)
                       if any(p == name for key, p in row.items() if key != "Tarih")})

    result = []
    for name in sorted({change["Kişi"] for change in changes}):
        old, new = days(before, name), days(after, name)
        item = {"Kişi": name, "Önce": len(old), "Sonra": len(new), "Nöbet farkı": len(new) - len(old)}
        if pay_context is not None:
            details, hours, rates, holidays = pay_context
            def amount(shifts):
                lines = haftalik_ucret_saatleri(details, shifts, hours[name], rates, holidays)[3]
                return sum(value for _, _, value in lines.values())
            item["Ücret farkı (TL)"] = round(amount(new) - amount(old), 2) if name in hours else None
        result.append(item)
    return result
