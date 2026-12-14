"""Çalışma sınırları, ikili tercihler ve kural kontrolleri."""
import os


def together_partners(together_pairs):
    """{kişi: {birlikte tutmak istediği kişiler}}."""
    partners = {}
    for a, b in together_pairs or ():
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    return partners


def together_split_count(schedule, together_pairs, columns):
    """Birlikte ikilisinden yalnız birinin nöbetçi olduğu gün sayısı (az = iyi)."""
    split = 0
    for a, b in together_pairs or ():
        if a not in schedule.index or b not in schedule.index:
            continue
        for c in columns:
            if c in schedule.columns and bool(schedule.at[a, c]) != bool(schedule.at[b, c]):
                split += 1
    return split


def _together_count(people, together_pairs):
    """Aynı gündeki kişilerden kaç birlikte ikilisi oluşur."""
    people = set(people)
    return sum(1 for a, b in together_pairs or () if a in people and b in people)


def monthly_balance(totals, weekends, free, span):
    """Aynı sırayla üretimde, ölçümde ve CP-SAT modelinde kullanılır."""
    return {
        "total": span([totals[p] for p in free], "total") if len(free) >= 2 else 0,
        "weekend": span(list(weekends.values()), "weekend"),
        "load": span([totals[p] + weekends[p] for p in free], "load") if len(free) >= 2 else 0,
    }


def special_cap(person_limits, person):
    """Kişinin bu ay en fazla hafta sonu/tatil nöbeti (999 = sınırsız)."""
    return (person_limits or {}).get(person, {}).get("max_special", 999)


def has_total_limit(limits):
    """Toplam nöbet limiti (en az / en fazla) var mı? Yalnız hafta sonu sınırı sayılmaz."""
    return limits.get("min", 0) > 0 or limits.get("max", 999) < 999


def special_capped_people(person_limits):
    """Hafta sonu/tatil sınırı olan kişiler; bu kişiler hafta sonu dengesine katılmaz."""
    return {p for p, v in (person_limits or {}).items() if v.get("max_special", 999) < 999}


def full_weekends(details):
    """Only count Saturday and Sunday pairs wholly inside the selected month."""
    days = {info["day_num"]: c for c, info in details.items()}
    return [(c, days[d + 1]) for d, c in days.items()
            if details[c].get("weekday") == 5 and d + 1 in days]


def outside_half(details, half):
    if half not in (1, 2):
        return []
    return [c for c, info in details.items() if (info["day_num"] <= 15) != (half == 1)]


def soft_issues(assigned, details, rule, previous=None):
    """One message per penalty unit. These never block publication."""
    issues = [f"{c} seçilen {rule['soft_half']}. yarının dışında."
              for c in outside_half(details, rule.get("soft_half")) if c in assigned]
    issues.extend(f"{c} {why} nöbetsiz gün hedefine uymuyor."
                  for c, why in rule.get("soft_leave_blocked", ()) if c in assigned)
    if "soft_max_fridays" in rule:
        cap = rule["soft_max_fridays"]
        fridays = [c for c in details if details[c].get("weekday") == 4 and c in assigned]
        issues.extend(f"{c} ile cuma hedefi ({cap}) aşıldı." for c in fridays[cap:])
    if "soft_free_weekends" in rule:
        target = rule["soft_free_weekends"]
        free = sum(a not in assigned and b not in assigned for a, b in full_weekends(details))
        issues.extend(f"{free} tam hafta sonu boş, {n}. boş hafta sonu hedefi karşılanmadı."
                      for n in range(free + 1, target + 1))
    if rule.get("soft_rest_days"):
        issues.extend(work_rule_issues(assigned, details, {"rest_days": rule["soft_rest_days"]},
                                      previous, rule.get("next_first")))
    return issues


def work_rule_issues(assigned, details, rule, previous=None, following=None):
    """Evaluate a person's assignments, including adjacent months when supplied."""
    issues = [f"{c} zorunlu {rule['half']}. yarının dışında."
              for c in outside_half(details, rule.get("half")) if c in assigned]
    if "max_fridays" in rule:
        # The personal cap applies even to public holidays, unlike the fairness metric.
        count = sum(details[c].get("weekday") == 4 for c in assigned)
        if count > rule["max_fridays"]:
            issues.append(f"{count} cuma nöbeti var, sınır {rule['max_fridays']}.")
    if rule.get("free_weekends"):
        free = sum(a not in assigned and b not in assigned for a, b in full_weekends(details))
        if free < rule["free_weekends"]:
            issues.append(f"{free} tam hafta sonu boş, en az {rule['free_weekends']} gerekli.")
    gap = rule.get("rest_days", 0)
    if gap and assigned:
        days = sorted(details[c]["day_num"] for c in assigned)
        if previous is not None and days[0] - previous <= gap:
            issues.append(f"Önceki ayın son nöbeti ile {days[0]}. gün arasında {gap} tam gün dinlenme yok.")
        for a, b in zip(days, days[1:]):
            if b - a <= gap:
                issues.append(f"{a}. ve {b}. gün arasında {gap} tam gün dinlenme yok.")
        if following is not None and len(details) - days[-1] + following <= gap:
            issues.append(f"{days[-1]}. gün ile sonraki ayın ilk nöbeti arasında {gap} tam gün dinlenme yok.")
    return issues


def add_work_constraints(model, x, person, details, rule, previous=None):
    """Apply mandatory rules and return the penalties for flexible targets."""
    for c in outside_half(details, rule.get("half")):
        model.add(x[person, c] == 0)
    for c in rule.get("leave_blocked", ()):
        model.add(x[person, c] == 0)
    if "max_fridays" in rule:
        model.add(sum(x[person, c] for c, info in details.items()
                      if info.get("weekday") == 4) <= rule["max_fridays"])
    if rule.get("free_weekends"):
        worked = []
        for a, b in full_weekends(details):
            flag = model.new_bool_var("")
            model.add_max_equality(flag, [x[person, a], x[person, b]])
            worked.append(flag)
        model.add(sum(worked) <= len(worked) - rule["free_weekends"])
    gap = rule.get("rest_days", 0)
    if gap:
        cols = sorted(details, key=lambda c: details[c]["day_num"])
        for i, c in enumerate(cols):
            day = details[c]["day_num"]
            if previous is not None and day - previous <= gap:
                model.add(x[person, c] == 0)
            if "next_first" in rule and len(cols) - day + rule["next_first"] <= gap:
                model.add(x[person, c] == 0)
            model.add(sum(x[person, d] for d in cols[i:i + gap + 1]) <= 1)

    penalties = [x[person, c] for c in outside_half(details, rule.get("soft_half"))]
    penalties.extend(x[person, c] for c, _ in rule.get("soft_leave_blocked", ()))

    def excess(expr):
        value = model.new_int_var(0, max(5, len(details)), "")
        model.add_max_equality(value, [0, expr])
        penalties.append(value)

    if "soft_max_fridays" in rule:
        excess(sum(x[person, c] for c in details if details[c].get("weekday") == 4)
               - rule["soft_max_fridays"])
    if "soft_free_weekends" in rule:
        worked = []
        for a, b in full_weekends(details):
            flag = model.new_bool_var("")
            model.add_max_equality(flag, [x[person, a], x[person, b]])
            worked.append(flag)
        excess(sum(worked) - len(worked) + rule["soft_free_weekends"])
    gap = rule.get("soft_rest_days")
    if gap:
        # Count each short interval once, even for three close shifts.
        cols = sorted(details, key=lambda c: details[c]["day_num"])
        for i, c in enumerate(cols):
            if previous is not None and details[c]["day_num"] - previous <= gap:
                penalties.append(x[person, c])
            elif i:
                recent = model.new_bool_var("")
                model.add_max_equality(recent, [x[person, d] for d in cols[max(0, i-gap):i]])
                excess(recent + x[person, c] - 1)
        if "next_first" in rule:
            tail = [x[person, c] for c in cols if len(cols) - details[c]["day_num"] + rule["next_first"] <= gap]
            if tail:
                close = model.new_bool_var("")
                model.add_max_equality(close, tail)
                penalties.append(close)
    return penalties


_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
