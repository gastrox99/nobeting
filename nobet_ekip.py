# -*- coding: utf-8 -*-
"""Ayarlar: ekip tablosu (isim + kişisel limitler), birlikte çalışamayanlar ve
birlikte çalışmak isteyenler çapraz tabloları, sabit görev yerleri.

Hepsi ayarlarda saklanan metinleri (``isimler_text``, ``limits_text``,
``forbidden_pairs_text``, ``together_pairs_text``) düzenler; kayıt, yedek ve Excel aynı metinleri
kullanmaya devam eder.
"""
import calendar
import copy
from datetime import date

import streamlit as st

from nobet_kalicilik import kayit_durdu_mu
from nobet_core import (
    compact_team_rows,
    md_kacis,
    month_team_now,
    forbidden_pairs_to_text,
    parse_forbidden_pairs,
    place_of_role,
    parse_person_limits,
    period_key,
    rename_in_pairs_text,
    team_settings_rows,
    team_settings_texts,
    toggle_pair_text,
    unknown_names,
)

_NAME = "w_ekip_ad_{}"
_MAX = "w_ekip_max_{}"
_SPECIAL = "w_ekip_hs_{}"


def _forget_boxes(prefix, *extra):
    """Çizilmeyen kutuların anahtarlarını tamamen siler (Ayarlar kapanırken).

    Kapalı panelde kutu anahtarına kodla yazılmaz: çizilmeyen kutuya yazılan değer
    Streamlit'te saklı kalır, panel açılınca kullanıcı tıklaması sanılırdı. Silinen
    kutular açılışta ayarlardaki metinden yeniden kurulur.
    """
    state = st.session_state
    for key in [k for k in list(state.keys()) if str(k).startswith(prefix)]:
        state.pop(key, None)
    for key in extra:
        state.pop(key, None)


# *_by_period içinde aya bağlı olmayan "eski aylar için varsayılan" kaydın anahtarı.
_ESKI_AYLAR = "0000-00"

# Aya özel ayarlar: (oturum anahtarı, ayarlardaki aylık anahtar, boş değer).
AYLIK_AYARLAR = (
    ("limits_text", "limits_by_period", ""),
    ("forbidden_pairs_text", "forbidden_by_period", ""),
    ("together_pairs_text", "together_by_period", ""),
    ("fixed_roles", "fixed_roles_by_period", {}),
)


def _kopya(value):
    return dict(value) if isinstance(value, dict) else value


def constraints_for_period(ss, period, kaynak=None):
    """Kişi başı sınırlar, yasak çiftler, birlikte çalışacaklar ve sabit görev yerleri aya özeldir.

    Her biri ``*_by_period`` ayarında aya göre saklanır. Ay değişince çıkılan ayınki
    kendi anahtarında kalır, girilen ayın kayıtlısı yüklenir. Kaydı olmayan ay:
    ileri gidilen yeni aya o anki değerler kopyalanır; geriye gidilen eski aya ise
    uygulama ilk kez bu özellikle açıldığı andaki (eski tek) değerler gelir, böylece
    bu ay için yazılan kısıt önceki aya yansımaz. Her çalışmada çağrılır; kısıt
    yazılınca ayın kaydı da güncellenir. ``kaynak``: kaydı olmayan ayın ekibi hangi aydan
    geldiyse o ay; kısıtlar da ondan alınır ki ekiple uyuşsun.
    """
    previous = ss.get("limits_period")
    for state_key, by_key, empty in AYLIK_AYARLAR:
        by_period = ss.get(by_key)
        if not isinstance(by_period, dict):
            by_period = ss[by_key] = {}
        current = ss.get(state_key) or _kopya(empty)
        by_period.setdefault(_ESKI_AYLAR, _kopya(current))
        if previous is not None and previous != period:
            by_period[previous] = _kopya(current)
            if period in by_period:
                ss[state_key] = _kopya(by_period[period])
            elif kaynak in by_period:
                ss[state_key] = _kopya(by_period[kaynak])
            elif period < previous:
                ss[state_key] = _kopya(by_period[_ESKI_AYLAR])
        elif previous is None and period in by_period:
            ss[state_key] = _kopya(by_period[period])
        by_period[period] = _kopya(ss.get(state_key) or empty)
    ss["limits_period"] = period


def ekibi_yaz(ss, ekip, period):
    """Oturumdaki ekibi verilen ayın ekibi yapar; fark ad değişikliği sayılmaz."""
    if ekip != _team_names(ss.get("isimler_text", "")):
        ss["isimler_text"] = ", ".join(ekip)
    ss.setdefault("seen_team_names", set(ss.get("isimler_cache") or [])).update(ekip)
    ss["isimler_cache"] = list(ekip)
    ss["ekip_donemi"] = tuple(period)


def ayin_ekibini_yukle(ss, period, load_fn):
    """Ekip aya özeldir: açılan ayın ekibi o ayın kaydından gelir.

    Eskiden tek ekip listesi bütün aylara uygulanıyor, bir aydan çıkarılan kişinin önceki
    aylardaki nöbetleri de ekranda kayboluyordu. Kaydı olmayan ay, kendinden önceki en yakın
    ayın ekibiyle başlar (``kaynak``). Oturumdaki ekibin hangi aya ait olduğu ``ekip_donemi``nde
    durur: ay değişimi yarıda kesilip geri dönülürse ekranda duran ayın ekibi geri yazılır.
    Ayın kaydı okunduysa sonucu döner (aynı çalışmada ikinci kez okunmasın), yoksa None.
    ``load_fn`` None: veritabanı yok, ekip olduğu gibi kalır.
    """
    period, sahibi = tuple(period), ss.get("ekip_donemi")
    if sahibi not in (None, period):
        ss.pop("ekip_bos_donem", None)
    elif load_fn is not None and not ss.get("app_settings_load_failed") and not _team_names(ss.get("isimler_text", "")):
        # Ekip bu ayda boşken yazılmaya başlanan yeni ekip, kayıttakiyle değiştirilmesin.
        ss["ekip_bos_donem"] = period
    yuklu = tuple(ss.get("loaded_period") or ()) if "schedule_bool" in ss else ()
    if load_fn is None or ss.get("ekip_bos_donem") == period or yuklu == period:
        if load_fn is not None and yuklu == period and sahibi not in (None, period):
            ekibi_yaz(ss, list(ss["schedule_bool"].index), period)
        ss["ekip_donemi"] = period
        return None
    okuma = {"period": period, "version": None, "bozuk": []}
    try:
        okuma["kayit"] = load_fn(okuma, okuma["bozuk"])
    except Exception as error:
        okuma["hata"] = error
        return okuma
    kayit = okuma["kayit"] or (None,) * 5
    ekip, own = kayit[0], (kayit[3] or {}).get("own_names")
    if not ekip:
        kaynak, ekip, own = okuma.get("previous") or ((), None, None)
        if yuklu and tuple(kaynak) <= yuklu < period and not kayit_durdu_mu(ss, yuklu):
            # Çıkılan ay daha yakın; son hâli henüz kaydedilmemiş olabilir, ekrandaki alınır.
            kaynak, ekip = yuklu, None
            ekibi_yaz(ss, list(ss["schedule_bool"].index), period)
        okuma["kaynak"] = period_key(*kaynak) if kaynak else None
    if ekip:
        yeni = month_team_now(ekip, ss.get("name_aliases"), own)
        adlar = {str(eski): ad for eski, ad in zip(ekip, yeni) if str(eski) != ad}
        for by_key in ("forbidden_by_period", "together_by_period") if adlar else ():
            # Tireli adlı ikili ancak o ayın ekibi bilinince doğru ayrılır; ad değişikliği burada tamamlanır.
            kayitlar, anahtar = ss.get(by_key) or {}, okuma.get("kaynak") or period_key(*period)
            if anahtar in kayitlar:
                kayitlar[anahtar] = rename_in_pairs_text(kayitlar[anahtar], [*map(str, ekip), *yeni], adlar)
        ekibi_yaz(ss, yeni, period)
    ss["ekip_donemi"] = period
    return okuma


def bekleyen_ekip_degisikligi(ss, period):
    """Ekranda duran aya henüz işlenmemiş ekip/sınır düzenlemesi varken başka aya mı geçiliyor?

    Kutuya yazıp hemen › düğmesine basınca ikisi aynı çalışmada gelir. Önce düzenleme kendi
    ayına işlenmeli; yoksa yeni ayın ekibi kutuların üzerine yazılır ve düzenleme kaybolurdu.
    Dönüş: önce işlenmesi gereken ay ya da None.
    """
    yuklu = tuple(ss.get("loaded_period") or ()) if "schedule_bool" in ss else ()
    if not yuklu or yuklu == tuple(period) or ss.get("ekip_donemi") != yuklu:
        return None
    source = (ss.get("isimler_text", ""), ss.get("limits_text", ""))
    ekip = list(dict.fromkeys(_team_names(source[0])))
    if ekip and ekip != list(ss["schedule_bool"].index):
        return yuklu
    if ss.get("_ekip_source") != source:
        return None
    names_text, limits_text = team_settings_texts(compact_team_rows(_kutu_satirlari(ss)))
    return yuklu if _team_names(names_text) != _team_names(source[0]) or limits_text != source[1] else None


def adopt_period_records(ss, merged):
    """Ayar birleştirmesinden gelen aylık kayıtları (öbür cihazın baktığı aylar dahil) oturuma alır.

    Alınmazsa bu oturumun sonraki kaydı öbür cihazın aylarını silerdi.
    """
    for state_key, by_key, _empty in AYLIK_AYARLAR:
        if by_key in merged:
            ss[by_key] = copy.deepcopy(merged[by_key])
            # Bakılan ayın üst düzey kopyası da eşitlenir; yoksa sonraki çalışma eski kopyayı
            # ayın kaydına yazıp öbür cihazın yazdığını silerdi.
            if ss.get("limits_period") in merged[by_key]:
                ss[state_key] = _kopya(ss[by_key][ss["limits_period"]])


def _sinir_metninde_adlari_degistir(text, renames):
    lines = []
    for line in (text or "").split("\n"):
        name, sep, rest = line.partition(":")
        lines.append(f"{renames.get(name.strip(), name.strip())}{sep}{rest}" if sep else line)
    return "\n".join(lines)


def rename_in_other_periods(ss, old_team, renames, period):
    """Ad değişikliğini diğer ayların kısıtlarına da uygular (bu ayınki zaten güncellendi)."""
    old_team = set(old_team) | set(ss.get("seen_team_names") or ())
    for state_key, by_key, _empty in AYLIK_AYARLAR:
        for key, value in (ss.get(by_key) or {}).items():
            if key == period:
                continue
            if state_key == "limits_text":
                ss[by_key][key] = _sinir_metninde_adlari_degistir(value, renames)
            elif state_key == "fixed_roles":
                ss[by_key][key] = {renames.get(p, p): r for p, r in value.items()}
            else:
                ss[by_key][key] = rename_in_pairs_text(value, old_team, renames)


def _team_names(text):
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def _tam_dagilim(kalan, kisi):
    """Kalanı tam sayılarla böler: 46/5 → "4 kişi 9, 1 kişi 10"; tam bölünürse "kişi başı 9"."""
    taban, fazla = divmod(kalan, kisi)
    if not fazla:
        return f"kişi başı {taban}"
    return f"{kisi - fazla} kişi {taban}, {fazla} kişi {taban + 1}" if taban else f"{fazla} kişi 1, {kisi - fazla} kişi 0"


def ekip_kalan_ozeti(isimler, limits, yil, ay, tatil_gunleri, kisi_sayisi):
    """Sınırı boş bırakılan kişilere kalan nöbet ve hafta sonu/tatil sayısının özeti.

    Ayın toplam ihtiyacından sınırı yazılanların toplamı düşülür, kalan sınırsız
    kişilere bölünür. Basit tahmin: izin ve yasak günleri hesaba katılmaz.
    """
    if not isimler:
        return None
    gun_sayisi = calendar.monthrange(yil, ay)[1]
    ozel_gun = sum(1 for d in range(1, gun_sayisi + 1)
                   if date(yil, ay, d).weekday() >= 5 or d in set(tatil_gunleri))
    satirlar = []
    for baslik, anahtar, ihtiyac in (
        ("Nöbet", "max", gun_sayisi * kisi_sayisi),
        ("Hafta sonu", "max_special", ozel_gun * kisi_sayisi),
    ):
        sinirlar = [limits.get(n, {}).get(anahtar, 999) for n in isimler]
        sinirli = [v for v in sinirlar if v < 999]
        sinirsiz = len(sinirlar) - len(sinirli)
        kalan = max(0, ihtiyac - sum(sinirli))
        if sinirsiz:
            satirlar.append(f"{baslik}: sınırsız {sinirsiz} kişiye kalan {kalan} ({_tam_dagilim(kalan, sinirsiz)})")
        else:
            uyari = " ⚠️ ihtiyaçtan az" if sum(sinirli) < ihtiyac else ""
            satirlar.append(f"{baslik}: herkesin sınırı var (toplam {sum(sinirli)}){uyari}")
    return (f"Ay ihtiyacı: {gun_sayisi * kisi_sayisi} nöbet ({gun_sayisi} gün × {kisi_sayisi} kişi), "
            f"{ozel_gun * kisi_sayisi} hafta sonu/tatil.\n\n" + "\n\n".join(satirlar)
            + "\n\nBasit tahmin: izin ve yasak günleri hesaba katılmadı.")


def _write_rows(rows):
    """Satırları kutulara yazar (kutular çizilmeden önce çağrılmalı)."""
    state = st.session_state
    for i, row in enumerate(rows):
        state[_NAME.format(i)] = row["name"]
        state[_MAX.format(i)] = row["max"]
        state[_SPECIAL.format(i)] = row["max_special"]
    for i in range(len(rows), state.get("_ekip_rows", 0)):
        for key in (_NAME, _MAX, _SPECIAL):
            state.pop(key.format(i), None)
    state["_ekip_rows"] = len(rows)
    state["_ekip_mins"] = [row.get("min", 0) for row in rows]


def _clear_limits():
    """Herkesin iki sınır kutusunu boşaltır; isimler kalır. Metne render_team_table yazar."""
    for i in range(st.session_state.get("_ekip_rows", 0)):
        st.session_state[_MAX.format(i)] = None
        st.session_state[_SPECIAL.format(i)] = None


def _kutu_satirlari(state):
    """Ekip tablosunun kutularında o an yazanlar."""
    mins = state.get("_ekip_mins", [])
    return [
        {
            "name": str(state.get(_NAME.format(i)) or ""),
            "min": mins[i] if i < len(mins) else 0,
            "max": state.get(_MAX.format(i)),
            "max_special": state.get(_SPECIAL.format(i)),
        }
        for i in range(state.get("_ekip_rows", 0))
    ]


def render_team_table(draw=True):
    """Her satır bir kişi: isim, en fazla nöbet, en fazla hafta sonu (boş = sınırsız).

    Sondaki boş satıra isim yazılınca altına yeni boş satır açılır; ismi
    silinen satır kaldırılır. Bir satırdaki ismi değiştirmek ad değişikliğidir.
    ``draw=False``: kutulardan gelen değerler metne yazılır, tablo çizilmez
    (Ayarlar kapanırken).
    """
    state = st.session_state
    source = (state.get("isimler_text", ""), state.get("limits_text", ""))
    if state.get("_ekip_source") != source:
        # İlk açılış ya da dışarıdan değişiklik (kayıt yükleme, geri yükleme).
        _names = _team_names(source[0])
        _write_rows(compact_team_rows(team_settings_rows(_names, parse_person_limits(source[1]))))

    rows = _kutu_satirlari(state)
    compacted = compact_team_rows(rows)
    if draw and [r["name"] for r in compacted] != [r["name"] for r in rows]:
        _write_rows(compacted)
    names_text, limits_text = team_settings_texts(compacted)
    if names_text != source[0] or limits_text != source[1]:
        # Eski kayıtlarda "Ali,Ayşe" gibi biçimler aynı ekibi gösterir; yeniden yazma.
        if _team_names(names_text) != _team_names(source[0]) or limits_text != source[1]:
            state.isimler_text = names_text
            state.limits_text = limits_text
    state["_ekip_source"] = (state.get("isimler_text", ""), state.get("limits_text", ""))
    if not draw:
        _forget_boxes("w_ekip_", "_ekip_source")
        return

    with st.container(key="ekip-tablo"):
        st.markdown("**👥 Ekip**")
        widths = [3, 2, 2]
        head = st.columns(widths, gap="small", vertical_alignment="bottom")
        head[0].caption("İsim")
        head[1].caption("En fazla nöbet")
        head[2].caption("En fazla hafta sonu")
        for i in range(state["_ekip_rows"]):
            last = i == state["_ekip_rows"] - 1
            cols = st.columns(widths, gap="small")
            cols[0].text_input(
                f"{i + 1}. kişi", key=_NAME.format(i), label_visibility="collapsed",
                placeholder="Yeni kişi ekle…" if last else "",
            )
            cols[1].number_input(
                f"{i + 1}. kişi en fazla nöbet", min_value=0, max_value=31, step=1, value=None,
                key=_MAX.format(i), label_visibility="collapsed", placeholder="—", disabled=last,
            )
            cols[2].number_input(
                f"{i + 1}. kişi en fazla hafta sonu", min_value=0, max_value=31, step=1, value=None,
                key=_SPECIAL.format(i), label_visibility="collapsed", placeholder="—", disabled=last,
            )
        st.button(
            "Sınırları temizle", key="ekip_sinir_temizle", on_click=_clear_limits, width="stretch",
            disabled=all(r["max"] is None and r["max_special"] is None for r in compacted),
        )
        st.caption("Boş bırakılan sayı sınırsızdır. Hafta sonuna tatiller de dahildir. "
                   "Kişiyi çıkarmak için ismini silin. Ekip aya özeldir: ekleme ve çıkarma "
                   "yalnız açık olan ayı değiştirir, yeni ay önceki ayın ekibiyle başlar.")


_FIXED = "w_sabit_gorev::{}"


def sabit_yer_secilebilir(role_names):
    """Tek görev yerinde (ör. AYB:5) yere sabitlemenin anlamı yok; o zaman bölüm de çizilmez."""
    return len(role_names) >= 2 and len(st.session_state.get("rol_gruplari") or ()) != 1


def render_fixed_roles(isimler, role_names, draw=True):
    """Görev başına çoklu seçim: seçilen kişinin nöbetleri hep o görevde olur.

    Ayarlarda ``fixed_roles`` ({kişi: görev}) olarak saklanır. Bir kişi tek
    göreve sabitlenebilir; başka bir görevde seçilince oraya taşınır.
    """
    state = st.session_state
    if not sabit_yer_secilebilir(role_names):
        return
    # Seçenekler görev yerleridir ("AYB"); eski kayıttaki yuva adı ("AYB 2") yere çevrilir.
    groups = state.get("rol_gruplari")
    places = [place for place, _ in groups] if groups else list(role_names)
    fixed = {p: place_of_role(r, groups) for p, r in (state.get("fixed_roles") or {}).items()}
    shown = state.get("_sabit_shown") or {}
    changed = False
    # Son çizimden bu yana değişen kutuyu bul ve sabit görevlere uygula.
    for role in places:
        key = _FIXED.format(role)
        if key not in state or role not in shown or list(state[key]) == shown[role]:
            continue
        chosen, before = set(state[key]), set(shown[role])
        for person in before - chosen:
            if fixed.get(person) == role:
                fixed.pop(person)
        for person in chosen - before:
            fixed[person] = role
        changed = True
        break
    if changed:
        state.fixed_roles = fixed
        state.fixed_roles_changed = True
    if not draw:
        _forget_boxes("w_sabit_gorev::", "_sabit_shown")
        return
    shown = {}
    for role in places:
        shown[role] = [p for p in isimler if fixed.get(p) == role]
        state[_FIXED.format(role)] = list(shown[role])
    state["_sabit_shown"] = shown

    with st.container(key="sabit-gorev"):
        for role in places:
            st.multiselect(
                role, isimler, key=_FIXED.format(role), placeholder="Kimse sabit değil",
            )
        st.caption("Seçilen kişinin nöbetleri hep bu görevde olur; bir yere yerin kişi sayısı kadar "
                   "kişi sabitlenebilir. Kimin nöbet tutacağını değiştirmez, yalnız görev yerini belirler.")


# İki ikili listesi aynı kodla çizilir: birlikte çalışamayanlar ve birlikte
# nöbet tutmak isteyenler. İki kişi seçilip Ekle denir; kayıtlı ikililer altta
# sıralanır ve tek dokunuşla silinir. Her biri kendi metnini kullanır.
PAIR_TABLES = {
    "yasak": {
        "text": "forbidden_pairs_text",
        "baslik": "🚫 Birlikte çalışamayanlar: aynı gün nöbet tutmayacak ikililer",
        "kisi": "Yasak: kişi {}",
        "caption": "Eklenen ikili aynı gün nöbet tutmaz.",
    },
    "birlikte": {
        "text": "together_pairs_text",
        "baslik": "🤝 Birlikte çalışmak isteyenler: mümkünse aynı gün nöbet tutacaklar",
        "kisi": "Birlikte: kişi {}",
        "caption": ("Eklenen ikili mümkün olduğunca aynı gün nöbet tutar. Kesin kural "
                    "değildir: izin, dinlenme ve hafta sonu/toplam dengesi önce gelir. "
                    "Birlikte çalışamayan olarak da eklenen ikili için yasak geçerlidir."),
    },
}


def _pair_toggle(kind, isimler, a, b, temizle=False):
    """İkiliyi metne ekler ya da çıkarır; düğmenin geri çağrısıdır (çalışmanın başında işler)."""
    state = st.session_state
    text_key = PAIR_TABLES[kind]["text"]
    state[text_key] = toggle_pair_text(state.get(text_key, ""), isimler, (a, b))
    if temizle:
        state[f"w_{kind}_a"] = state[f"w_{kind}_b"] = None


def render_pair_matrix(isimler, kind="yasak", draw=True):
    """İki kişi seç + Ekle, altta silinebilen ikili listesi (``kind``: yasak / birlikte).

    ``draw=False``: Ayarlar kapanırken çizilmez; kutu anahtarları unutulur.
    Ekle/sil düğmeleri metni geri çağrıyla değiştirir; kutu değerinden tıklama çıkarılmaz.
    """
    state = st.session_state
    table = PAIR_TABLES[kind]
    text = state.get(table["text"], "")
    if not draw:
        _forget_boxes(f"w_{kind}_")
        return
    pairs = parse_forbidden_pairs(text, isimler)
    with st.container(key=f"cift-{kind}"):
        if len(isimler) < 2:
            st.caption("Ekipte en az iki kişi olunca burada eklenebilir.")
        else:
            a = st.selectbox(table["kisi"].format(1), isimler, index=None, key=f"w_{kind}_a", placeholder="Kişi seçin")
            b = st.selectbox(table["kisi"].format(2), isimler, index=None, key=f"w_{kind}_b", placeholder="Kişi seçin")
            hazir = a is not None and b is not None and a != b
            zaten = hazir and tuple(sorted((a, b))) in pairs
            st.button(
                "➕ Ekle", key=f"w_{kind}_ekle", width="stretch", on_click=_pair_toggle,
                args=(kind, list(isimler), a, b, True), disabled=not hazir or zaten,
            )
            if a is not None and a == b:
                st.caption("İki ayrı kişi seçin.")
            elif zaten:
                st.caption("Bu ikili zaten listede.")
        icerde = sorted(p for p in pairs if not unknown_names(p, isimler))
        for a, b in icerde:
            st.button(
                f"✕ {md_kacis(a)} + {md_kacis(b)}", key=f"w_{kind}_sil::{a}::{b}", width="stretch",
                on_click=_pair_toggle, args=(kind, list(isimler), a, b), help="Listeden kaldır",
            )
        if len(isimler) >= 2:
            st.caption(table["caption"] if icerde else "Henüz ikili eklenmedi. " + table["caption"])
        _outside = [p for p in pairs if unknown_names(p, isimler)]
        if _outside and st.button("Ekipte olmayanların ikililerini sil", key=f"w_{kind}_temizle"):
            state[table["text"]] = forbidden_pairs_to_text(p for p in pairs if p not in _outside)
            st.rerun()


def render_place_rules(team, groups, year, month):
    if not team:
        st.caption("Önce ekibi girin.")
        return
    rules = st.session_state.get("place_rules") or []
    places = [name for name, _ in groups]
    st.caption("Başlangıç ve bitiş dahildir. Kişi nöbete seçilirse yalnız seçilen yerlerde çalışabilir. "
               "Sabit yer ve çakışan kurallarda yalnız ortak yerler geçerlidir. "
               "Kuralı kaydetmek mevcut nöbetleri veya yayını değiştirmez.")
    with st.form(f"place_rule_add_{year}_{month}"):
        person = st.selectbox("Kısıt uygulanacak kişi", team)
        left, right = st.columns(2)
        first = left.date_input("Başlangıç", date(year, month, 1), format="DD.MM.YYYY")
        last = right.date_input("Bitiş", date(year, month, calendar.monthrange(year, month)[1]), format="DD.MM.YYYY")
        selected = st.multiselect("İzin verilen görev yerleri", places)
        if st.form_submit_button("Görev yeri kuralı ekle"):
            if not first or not last or first > last:
                st.error("Başlangıç tarihi bitişten sonra olamaz.")
            elif not selected:
                st.error("En az bir görev yeri seçin.")
            else:
                entry = dict(person=person, start=first.isoformat(), end=last.isoformat(), places=sorted(selected))
                if entry in rules:
                    st.info("Aynı kural zaten kayıtlı.")
                else:
                    st.session_state.place_rules = rules + [entry]
                    st.rerun()
    if rules:
        def label(i):
            item = rules[i]
            start, end = (date.fromisoformat(item[k]).strftime("%d.%m.%Y") for k in ("start", "end"))
            return f"{item['person']} · {start} – {end} · {', '.join(item['places'])}"
        st.text("\n".join(label(i) for i in range(len(rules))))
        i = st.selectbox("Kaldırılacak kural", list(range(len(rules))), format_func=label)
        if st.button("Seçili görev yeri kuralını kaldır", key=f"remove_place_{label(i)}"):
            st.session_state.place_rules = rules[:i] + rules[i+1:]
            st.rerun()
