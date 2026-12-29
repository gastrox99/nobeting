# -*- coding: utf-8 -*-
"""Listenin altındaki düğme satırı (Dışa aktar, Paylaş, Yedekle) ve Excel yükleme.

PNG/Excel/HTML dosyaları yalnızca düğmeye tıklanınca üretilir.
"""
import calendar
import datetime
import difflib
import html
import importlib.util
import re
import textwrap
import zipfile
from pathlib import Path
from urllib.parse import quote
from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
import pandas as pd
import streamlit as st

from db import (
    MonthLocked, create_share_link, delete_all_share_links, get_share_link, load_uzman_list, log_unexpected,
    set_month_published,
    save_uzman_list,
)
from nobet_onkontrol import render_share_check
from nobet_pin import render_pin_yonetimi
from nobet_core import (
    EXCEL_IMPORT_MAX_BYTES,
    EXCEL_IMPORT_MAX_ROWS,
    TR_AY_ADLARI,
    build_preference_share_text,
    build_share_text,
    csv_safe_frame,
    import_schedule_table,
    md_kacis, place_of_role,
    parse_schedule_import_date,
    preference_overview,
)

# Adlardaki "$" matplotlib'te formül sayılıp resmi bozuyordu / düşürüyordu: resimlerde formül yorumu kapalı.
plt.rcParams["text.parse_math"] = False

# Excel export
EXCEL_AVAILABLE = importlib.util.find_spec("xlsxwriter") is not None

# Excel dosyası sıkıştırılmış bir pakettir: 2 MB'tan küçük bir dosya okunurken
# gigabaytlara büyüyüp sunucu belleğini doldurabiliyordu. Okumadan önce içindeki
# parçaların açılmış toplam boyutuna da bakılır (uygulamanın kendi Excel'i birkaç KB).
EXCEL_ACILMIS_SINIR = 20 * 1024 * 1024


def excel_cok_buyuk(dosya):
    """Yüklenen Excel sıkıştırılmış ya da açılmış hâliyle sınırı aşıyorsa True.

    Yalnız paketin dizinine bakar, içeriği açmaz. Excel olmayan dosya burada
    reddedilmez; "okunamadı" uyarısını okuma adımı verir.
    """
    if dosya.size > EXCEL_IMPORT_MAX_BYTES:
        return True
    try:
        with zipfile.ZipFile(dosya) as paket:
            return sum(parca.file_size for parca in paket.infolist()) > EXCEL_ACILMIS_SINIR
    except zipfile.BadZipFile:
        return False
    finally:
        dosya.seek(0)


def yer_gruplari(sutunlar, gruplar):
    """Liste sütunlarını (Tarih hariç) görev yerlerine böler: [(yer, [sütunlar])].

    Yuvası olmayan sütun ("Ek 1" gibi) kendi başına bir yer olur.
    """
    yer_of = {slot: place for place, slots in gruplar for slot in slots}
    sonuc = []
    for sutun in sutunlar:
        if sutun == "Tarih":
            continue
        yer = yer_of.get(sutun, sutun)
        if sonuc and sonuc[-1][0] == yer:
            sonuc[-1][1].append(sutun)
        else:
            sonuc.append((yer, [sutun]))
    return sonuc


def _cok_kisilik_yer_var(df, gruplar):
    return any(len(sutunlar) > 1 for _, sutunlar in yer_gruplari(df.columns, gruplar or []))


def convert_df_to_png(df, baslik=None, gruplar=None):
    """Tabloyu resme çevirir; resim tabloya (ve varsa başlığa) kırpılır.

    ``gruplar`` verilir ve bir yerde birden çok kişi varsa sütun başlıklarının üstüne yer adı satırı eklenir.
    """
    _yerli = _cok_kisilik_yer_var(df, gruplar)
    # Uzun adlar yan hücreye taşmasın: 16 karakterde alt satıra sarılır, satır yüksekliği buna göre artar.
    df = df.copy()
    for _c in df.columns:
        if _c != "Tarih":
            df[_c] = df[_c].map(lambda v: textwrap.fill(v, 16) if isinstance(v, str) else v)
    _satir_sayisi = [max([str(v).count("\n") + 1 for v in satir] or [1]) for satir in df.values]
    # Sütun çoğalınca Tarih sütunu daralıp metin kesiliyordu; tuval sütun sayısıyla genişler.
    fig, ax = plt.subplots(figsize=(max(8, 1.45 * len(df.columns)), (sum(_satir_sayisi) * 0.4) + (1.4 if _yerli else 1)))
    try:
        ax.axis('off')
        # Çok kişilik yerde yer adı üstteki satırda yazar; "AYB 1…AYB 5" yuva numaraları gösterilmez.
        _yuvalar = {s for _, slots in (gruplar or []) if len(slots) > 1 for s in slots}
        _etiketler = ["" if c in _yuvalar else c for c in df.columns] if _yerli else list(df.columns)
        table = ax.table(cellText=df.values, colLabels=_etiketler, loc='upper center', cellLoc='center')
        table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.2, 1.2)
        if baslik:
            ax.set_title(baslik, fontsize=14, fontweight='bold', pad=32 if _yerli else 8)

        if "Tarih" in df.columns:
            idx = df.columns.get_loc("Tarih")
            for i, row_data in enumerate(df['Tarih']):
                color = "white"
                if "Cmt" in row_data or "Paz" in row_data: color = "#dbeafe"
                for j in range(len(df.columns)):
                    table[i+1, j].set_facecolor(color)
                    if j == idx: table[i+1, j].set_text_props(ha='left')

        for i, n in enumerate(_satir_sayisi):
            for j in range(len(df.columns)):
                table[i + 1, j].set_height(table[i + 1, j].get_height() * n)

        for j in range(len(df.columns)):
            table[0, j].set_facecolor("#dddddd")
            table[0, j].set_text_props(weight='bold')

        if _yerli:
            _yukseklik = table[0, 0].get_height()
            for _n, (_yer, _sutunlar) in enumerate(yer_gruplari(df.columns, gruplar)):
                _renk = "#c7d2e5" if _n % 2 == 0 else "#e3eaf5"
                _js = [df.columns.get_loc(_c) for _c in _sutunlar]
                for _k, _j in enumerate(_js):
                    # Aynı yerin hücreleri birleşik görünsün: kenarlar dolgu renginde, yer adı ortadaki hücrede.
                    table.add_cell(-1, _j, width=table[0, _j].get_width(), height=_yukseklik,
                                   text=_yer if _k == len(_js) // 2 else "", loc='center',
                                   facecolor=_renk, edgecolor=_renk if len(_js) > 1 else "black")
                    table[-1, _j].set_text_props(weight='bold')
            table.add_cell(-1, 0, width=table[0, 0].get_width(), height=_yukseklik, text="",
                           facecolor="white", edgecolor="white")

        # bbox_inches='tight' tabloyu hesaba katmadığı için tuvalde ~%40 boşluk kalıyordu.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        extents = [table.get_window_extent(renderer)]
        if baslik:
            extents.append(ax.title.get_window_extent(renderer))
        crop = Bbox.union(extents).transformed(fig.dpi_scale_trans.inverted()).padded(0.15)
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches=crop, dpi=150)
        return buf.getvalue()
    finally:
        plt.close(fig)

def _sutun_genisligi(degerler, en_az=15, en_cok=40):
    """Sütun, içindeki en uzun ad sığacak kadar genişler (en az 15, en çok 40 karakter)."""
    uzun = max([len(str(v)) for v in degerler] or [0]) + 2
    return min(max(uzun, en_az), en_cok)


def _yazdir_yer_baslikli(writer, liste, gruplar):
    """Üst satırda birleşik yer adları, altında kişi sırası (1, 2, …) olan liste sayfası."""
    sayfa = writer.book.add_worksheet("Yer Başlıklı Liste")
    writer.sheets["Yer Başlıklı Liste"] = sayfa
    baslik = writer.book.add_format({"bold": True, "align": "center", "valign": "vcenter", "border": 1, "bg_color": "#C7D2E5"})
    sutun = 1
    sayfa.merge_range(0, 0, 1, 0, "Tarih", baslik)
    for yer, sutunlar in yer_gruplari(liste.columns, gruplar):
        if len(sutunlar) > 1:
            sayfa.merge_range(0, sutun, 0, sutun + len(sutunlar) - 1, yer, baslik)
            for sira in range(len(sutunlar)):
                sayfa.write_number(1, sutun + sira, sira + 1, baslik)
        else:
            sayfa.merge_range(0, sutun, 1, sutun, yer, baslik)
        sutun += len(sutunlar)
    for satir, (_, kayit) in enumerate(liste.iterrows(), start=2):
        for j, sutun_adi in enumerate(liste.columns):
            sayfa.write_string(satir, j, str(kayit[sutun_adi]))
    for j, ad in enumerate(liste.columns):
        sayfa.set_column(j, j, _sutun_genisligi(liste[ad]))


def convert_df_to_excel(df_liste, df_stats_load, df_stats_finance, yil=None, gruplar=None):
    """Convert dataframes to Excel with multiple sheets.

    Include the year in exported schedule labels when it is known so a later
    import can reject a schedule from the same month in the wrong year.
    """
    output = BytesIO()
    # Tek görev yerinde yerin sütunu "Toplam"ın aynısıdır; Excel'de tekrarlanmaz (ekrandaki tablo gibi).
    if gruplar and len(gruplar) == 1:
        df_stats_load = df_stats_load.drop(columns=[gruplar[0][0]], errors="ignore")
    _excel_list = df_liste.copy()
    if yil is not None and "Tarih" in _excel_list.columns:
        def _add_year_to_date_label(value):
            _parsed = parse_schedule_import_date(value)
            if not _parsed or _parsed["month"] is None or _parsed["year"] is not None:
                return value
            _match = re.match(r"^(\d{1,2}\s+[^\W\d_]+)(.*)$", str(value).strip())
            return f"{_match.group(1)} {yil}{_match.group(2)}" if _match else value

        _excel_list["Tarih"] = _excel_list["Tarih"].map(_add_year_to_date_label)

    # "=" ile başlayan isim/görev adı Excel'de formül olarak çalışmasın.
    with pd.ExcelWriter(output, engine='xlsxwriter',
                        engine_kwargs={"options": {"strings_to_formulas": False}}) as writer:
        _excel_list.to_excel(writer, sheet_name='Günlük Liste', index=False)
        df_stats_load.to_excel(writer, sheet_name='Nöbet Yükü')
        df_stats_finance.to_excel(writer, sheet_name='Ücret Özeti')
        # Günlük Liste sayfası içe aktarma için düz kalır; yer başlıklı görünüm ayrı sayfada.
        if _cok_kisilik_yer_var(_excel_list, gruplar):
            _yazdir_yer_baslikli(writer, _excel_list, gruplar)
        
        def _xl_col(n):
            s = ""
            while n >= 0:
                s = chr(65 + n % 26) + s
                n = n // 26 - 1
            return s
        n_cols = max(
            df_liste.shape[1],
            df_stats_load.shape[1] + 1,
            df_stats_finance.shape[1] + 1,
        )
        last_col = _xl_col(n_cols + 2)
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            worksheet.set_column(f'A:{last_col}', 15)
        # Uzun adlar dar sütunda kesilmesin: adların olduğu sütunlar içeriğe göre genişler.
        for sheet_name, tablo, indeksli in (("Günlük Liste", _excel_list, False), ("Nöbet Yükü", df_stats_load, True),
                                            ("Ücret Özeti", df_stats_finance, True)):
            sutunlar = ([tablo.index] if indeksli else []) + [tablo[c] for c in tablo.columns]
            for j, degerler in enumerate(sutunlar):
                writer.sheets[sheet_name].set_column(j, j, _sutun_genisligi(degerler))
    
    return output.getvalue()


# Uzman dosyasında birkaç ay alt alta olabilir; bir ay en fazla 31 satır olduğundan 400 satır yeter.
UZMAN_EXCEL_MAX_ROWS = 400
IDARE_SABLONU = Path(__file__).with_name("sablon") / "idare_ikili.xlsx"
_IDARE_GUNLERI = ("PAZARTESİ", "SALI", "ÇARŞAMBA", "PERŞEMBE", "CUMA", "CUMARTESİ", "PAZAR")


def fill_idare_sablonu(liste_rows, role_names, yil, ay, baslik=None):
    """İdarenin ikili nöbet çizelgesi şablonunu seçilen ayın listesiyle doldurur.

    Şablonda ad sütunları D ve E'dir; ilk iki görev bunlara yazılır. Ay 31 günden
    kısaysa fazla satırlar boş kalır. ``baslik`` verilirse şablonun başlığı değişir.
    """
    wb = openpyxl.load_workbook(IDARE_SABLONU)
    ws = wb.active
    if baslik:
        ws["B1"] = baslik
        ws["B1"].data_type = "s"  # "=" ile başlayan başlık formül olmasın.
    _ay_adi = TR_AY_ADLARI[ay].replace("i", "İ").replace("ı", "I").upper()
    ws["A3"] = f"AY/YIL: {_ay_adi}/{yil}"
    for gun in range(1, calendar.monthrange(yil, ay)[1] + 1):
        _tarih = datetime.date(yil, ay, gun)
        _satir = gun + 4
        ws[f"A{_satir}"] = _tarih
        ws[f"A{_satir}"].number_format = "DD.MM.YYYY"
        ws[f"B{_satir}"] = _IDARE_GUNLERI[_tarih.weekday()]
        _kayit = liste_rows[gun - 1] if gun <= len(liste_rows) else {}
        for _sutun, _gorev in zip("DE", role_names[:2]):
            _ad = _kayit.get(_gorev)
            _hucre = ws[f"{_sutun}{_satir}"]
            if _ad not in (None, "", "-"):
                _hucre.value = str(_ad)
                # "=" ile başlayan ad Excel'de formül olarak çalışmasın.
                _hucre.data_type = "s"
    output = BytesIO()
    wb.save(output)
    return output.getvalue()


def read_uzman_excel(dosya, yil, ay):
    """Diğer ekibin Excel'i ("Tarih" + iki nöbetçi sütunu): ({gün: (ad1, ad2)}, atlanan satır).

    Seçili ay dışındaki ya da okunamayan tarihli satırlar atlanır (sayılır). "Tarih"
    sütunu ve ardından iki sütun yoksa None döner.
    """
    tablo = pd.read_excel(dosya, header=None, nrows=UZMAN_EXCEL_MAX_ROWS, engine="openpyxl")
    # Başlık ("Tarih", büyük/küçük harf fark etmez) ilk 10 satırda aranır.
    baslik_i = tarih_i = None
    for _i in range(min(10, len(tablo))):
        _sutun = next((_j for _j, _c in enumerate(tablo.iloc[_i]) if "TARIH" in _ascii_buyuk(_c)), None)
        if _sutun is not None:
            baslik_i, tarih_i = _i, _sutun
            break
    if tarih_i is None or tarih_i + 2 >= tablo.shape[1]:
        return None
    gunler, atlanan = {}, 0
    for _, satir in tablo.iloc[baslik_i + 1:].iterrows():
        _t = parse_schedule_import_date(satir.iloc[tarih_i])
        if not _t or (_t["month"], _t["year"]) != (ay, yil) or _t["day"] in gunler:
            atlanan += 1
            continue
        gunler[_t["day"]] = tuple(
            "" if pd.isna(_v) else str(_v).strip() for _v in satir.iloc[tarih_i + 1:tarih_i + 3]
        )
    return gunler, atlanan


_ASCII_HARF = str.maketrans("İıŞşĞğÜüÖöÇç", "IISSGGUUOOCC")


def _ascii_buyuk(metin):
    """Türkçe harfleri ASCII'ye çevirip büyütür ("Murat Özgümüş" → "MURAT OZGUMUS")."""
    return " ".join(str(metin).translate(_ASCII_HARF).upper().split())


def _buyuk(metin):
    return metin.replace("i", "İ").replace("ı", "I").upper()


def personel_oku(metin):
    """"Ad;Soyad;Grup;Kısa ad" satırlarından [(ad, soyad, grup, kısa ad)]; adı ya da soyadı boş satırlar atlanır."""
    kisiler = []
    for satir in (metin or "").splitlines():
        ad, soyad, grup, kisa = ([_p.strip() for _p in satir.split(";")] + ["", "", "", ""])[:4]
        if ad and soyad:
            kisiler.append((ad, soyad, grup, kisa))
    return kisiler


def personel_yaz(kisiler):
    """[(ad, soyad, grup, kısa ad)] → kayıt metni; ad ve soyadı boş olanlar yazılmaz."""
    temiz = [[str(_p or "").replace(";", " ").strip() for _p in k] for k in kisiler]
    return "\n".join(";".join(k).rstrip(";") for k in temiz if k[0] and k[1])


def _eslesen_kisi(kayitlar, dosya_adi):
    """Dosyadaki ada karşılık gelen tek kayıt; birden çok ya da hiç aday varsa None."""
    _ad = _ascii_buyuk(dosya_adi)
    _parca = _ad.split()
    _asamalar = (
        lambda k: k["tam"] == _ad,
        lambda k: k["tam"].startswith(_ad + " "),
        lambda k: len(_parca) > 1 and len(_parca[-1]) == 1
        and k["ilk"] == _parca[0] and k["soyad"][0] == _parca[-1],
        lambda k: _ad.endswith(" " + k["soyad"]),
        lambda k: difflib.SequenceMatcher(None, _ad, k["tam"]).ratio() >= 0.85,
    )
    for _asama in _asamalar:
        _adaylar = [_k for _k in kayitlar if _asama(_k)]
        if _adaylar:
            return _adaylar[0] if len(_adaylar) == 1 else None
    return None


def _kisa_kayitlari(kisiler):
    _ilk = [_ascii_buyuk(_k[0]).split()[0] for _k in kisiler]
    _sayac = {_i: _ilk.count(_i) for _i in _ilk}
    _kayitlar = []
    for _sira, (_k, _i) in enumerate(zip(kisiler, _ilk)):
        ad, soyad = _k[0], _k[1]
        _elle = _k[3].strip() if len(_k) > 3 else ""
        _kisa = _elle or _buyuk(ad.split()[0]) + (f" {_buyuk(soyad)[0]}." if _sayac[_i] > 1 else "")
        _kayitlar.append({"sira": _sira, "ilk": _i, "soyad": _ascii_buyuk(soyad),
                          "tam": _ascii_buyuk(f"{ad} {soyad}"), "kisa": _kisa})
    return _kayitlar


def kisa_adlar(kisiler, dosya_adlari):
    """Dosyadaki adlar ("MURAT OZGUMUS", "SINEM A") → ortak listedeki kısa ad.

    Kısa ad, personel listesinde elle yazılmışsa o; yoksa adın ilk sözcüğüdür; aynı ilk ada sahip başka biri varsa soyadın baş harfi
    eklenir ("MURAT Ö."). Eşleştirme sırayla: tam ad, adın başı ("IREM GUR"), ad + soyad
    baş harfi ("SINEM A"), soyad sonu ("MEHMET ARDA BALCAN"), yazım benzerliği (≥ 0,85).
    Bir aşamada birden çok kişi çıkarsa, hiçbiri çıkmazsa ya da iki dosya adı aynı kısa ada denk gelirse ad olduğu gibi kalır.
    """
    _kayitlar = _kisa_kayitlari(kisiler)
    sonuc = {}
    for _dosya_adi in dosya_adlari:
        _k = _eslesen_kisi(_kayitlar, _dosya_adi)
        sonuc[_dosya_adi] = _k["kisa"] if _k else _dosya_adi
    # İki dosya adı aynı kısa ada çıkıyorsa ikisi de bağlanmaz (iki kişi tek ada karışmasın).
    _cakisan = {_k for _k in sonuc.values() if list(sonuc.values()).count(_k) > 1}
    return {_a: (_a if _k in _cakisan and _k != _a else _k) for _a, _k in sonuc.items()}


def tam_adlar(kisiler, adlar):
    """İdare şablonu için: personel listesinde bulunan ad → "Ad Soyad"; bulunamayan ya da karışan ad olduğu gibi kalır."""
    _kayitlar = _kisa_kayitlari(kisiler)
    _tam = {_k["sira"]: f"{kisiler[_k['sira']][0]} {kisiler[_k['sira']][1]}" for _k in _kayitlar}
    _sonuc = {}
    for _ad in adlar:
        # Personel listesine elle yazılmış kısa ad önce bakılır; tek kişiye uyuyorsa o kişidir.
        _elle = [_k for _k in _kayitlar if len(kisiler[_k["sira"]]) > 3 and kisiler[_k["sira"]][3].strip()
                 and _ascii_buyuk(kisiler[_k["sira"]][3]) == _ascii_buyuk(_ad)]
        _k = _elle[0] if len(_elle) == 1 else (None if _elle else _eslesen_kisi(_kayitlar, _ad))
        _sonuc[_ad] = _tam[_k["sira"]] if _k else _ad
    return _sonuc


def ortak_liste_excel(liste_rows, liste_roles, uzman_adlari, yil, ay, gun_detaylari):
    """Tarih | UZMAN (2 ad) | görev 1 | görev 2 biçiminde ortak liste; hafta sonu ve tatil gri."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ortak Liste"
    _kenar = Side(style="thin")
    _cerceve = Border(left=_kenar, right=_kenar, top=_kenar, bottom=_kenar)
    _gri = PatternFill("solid", fgColor="BFBFBF")
    _roller = list(liste_roles[:2])
    ws["A1"], ws["B1"] = "TARİH", "UZMAN"
    ws.merge_cells("B1:C1")
    for _sutun, _rol in zip("DE", _roller):
        ws[f"{_sutun}1"] = str(_rol)
        ws[f"{_sutun}1"].data_type = "s"  # "=" ile başlayan görev adı formül olmasın.
    for gun, _detay in sorted((d["day_num"], d) for d in gun_detaylari.values()):
        _satir = gun + 1
        _kayit = liste_rows[gun - 1] if gun <= len(liste_rows) else {}
        _adlar = list(uzman_adlari.get(gun, ("", ""))) + [_kayit.get(_rol) for _rol in _roller]
        ws[f"A{_satir}"] = _detay["full_date"]
        for _sutun, _ad in zip("BCDE", _adlar):
            if _ad not in (None, "", "-"):
                ws[f"{_sutun}{_satir}"].value = str(_ad)
                # "=" ile başlayan ad Excel'de formül olarak çalışmasın.
                ws[f"{_sutun}{_satir}"].data_type = "s"
        for _sutun in "ABCDE":
            _hucre = ws[f"{_sutun}{_satir}"]
            _hucre.border = _cerceve
            if _detay["weekend"] or _detay["holiday"]:
                _hucre.fill = _gri
    for _sutun in "ABCDE":
        ws[f"{_sutun}1"].font = Font(bold=True)
        ws[f"{_sutun}1"].alignment = Alignment(horizontal="center")
        ws[f"{_sutun}1"].border = _cerceve
        ws.column_dimensions[_sutun].width = 20
    output = BytesIO()
    wb.save(output)
    return output.getvalue()


def ortak_liste_satirlari(liste_rows, liste_roles, uzman_adlari, gun_detaylari):
    """Ortak listenin satırları: (başlıklar, [(tarih, uzman1, uzman2, görev1, görev2, gri_mi), ...])."""
    _roller = list(liste_roles[:2])
    _satirlar = []
    for gun, _detay in sorted((d["day_num"], d) for d in gun_detaylari.values()):
        _kayit = liste_rows[gun - 1] if gun <= len(liste_rows) else {}
        _adlar = list(uzman_adlari.get(gun, ("", ""))) + [_kayit.get(_rol) for _rol in _roller]
        _adlar = ["" if _ad in (None, "-") else str(_ad) for _ad in _adlar]
        _satirlar.append((_detay["full_date"], *_adlar, bool(_detay["weekend"] or _detay["holiday"])))
    return ["TARİH", "UZMAN", "", *map(str, _roller)], _satirlar


def ortak_liste_png(liste_rows, liste_roles, uzman_adlari, gun_detaylari):
    """Ortak listenin resmi; hafta sonu ve tatil gri."""
    _basliklar, _satirlar = ortak_liste_satirlari(liste_rows, liste_roles, uzman_adlari, gun_detaylari)
    fig, ax = plt.subplots(figsize=(8, len(_satirlar) * 0.4 + 1))
    try:
        ax.axis('off')
        table = ax.table(cellText=[s[:5] for s in _satirlar], colLabels=_basliklar, loc='center', cellLoc='center')
        table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.2, 1.2)
        for i, _satir in enumerate(_satirlar):
            for j in range(5):
                table[i + 1, j].set_facecolor("#bfbfbf" if _satir[5] else "white")
        for j in range(5):
            table[0, j].set_facecolor("#dddddd")
            table[0, j].set_text_props(weight='bold')
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        return buf.getvalue()
    finally:
        plt.close(fig)


def ortak_liste_metni(liste_rows, liste_roles, uzman_adlari, gun_detaylari, yil, ay):
    """WhatsApp'a yapıştırmaya hazır ortak liste; hafta sonu ve tatiller kalın."""
    _basliklar, _satirlar = ortak_liste_satirlari(liste_rows, liste_roles, uzman_adlari, gun_detaylari)
    _satir_metni = []
    for _tarih, _u1, _u2, _g1, _g2, _gri in _satirlar:
        _etiket = f"*{_tarih}*" if _gri else _tarih
        _parcalar = [f"{_etiket_adi}: {_ad}" for _etiket_adi, _ad in
                     (("Uzman", " / ".join(a for a in (_u1, _u2) if a)), (_basliklar[3], _g1), (_basliklar[4], _g2)) if _ad]
        _satir_metni.append(f"{_etiket} — {' · '.join(_parcalar) if _parcalar else 'boş'}")
    return "\n".join([f"📅 {TR_AY_ADLARI[ay]} {yil} Ortak Nöbet Listesi", "", *_satir_metni])


def ortak_liste_html(liste_rows, liste_roles, uzman_adlari, gun_detaylari):
    """Kendi yazdırma düğmesi olan ortak liste sayfası (A4 yatay; hafta sonu gri)."""
    _basliklar, _satirlar = ortak_liste_satirlari(liste_rows, liste_roles, uzman_adlari, gun_detaylari)
    _kacis = html.escape
    _govde = "".join(
        "<tr{}>".format(' class="g"' if _s[5] else "") + "".join(f"<td>{_kacis(h)}</td>" for h in _s[:5]) + "</tr>"
        for _s in _satirlar
    )
    return (
        "<style>@media (prefers-color-scheme: dark){button{color:#fafafa}}@page{size:A4 landscape;margin:10mm}body{font-family:sans-serif;font-size:12px}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #444;padding:2px 6px;text-align:center}"
        ".g td{background:#bfbfbf}@media screen{table{display:none}}@media print{button{display:none}}</style>"
        "<button onclick=\"window.print()\" style=\"width:100%;padding:8px;border-radius:8px;"
        "border:1px solid rgba(128,128,128,.4);background:transparent;color:inherit;font-size:14px;"
        "cursor:pointer;\">🖨️ Ortak listeyi yazdır (A4)</button>"
        f"<table><tr><th>{_kacis(_basliklar[0])}</th><th colspan=2>{_kacis(_basliklar[1])}</th>"
        f"<th>{_kacis(_basliklar[3])}</th><th>{_kacis(_basliklar[4])}</th></tr>{_govde}</table>"
    )


def _render_personel_listesi():
    """Uzman ve pratisyenlerin ad-soyad listesi; kısa adlar buradan bulunur, ayarlarla birlikte kaydedilir."""
    with st.expander("📇 Personel listesi (tam adlar ve kısa adlar için)"):
        st.caption("Ad, soyad ve grup (Uzman / Pratisyen). İdare şablonundaki tam adlar ve ortak listedeki "
                   "kısa adlar buradan bulunur; Kısa ad boşsa adın ilk sözcüğü kullanılır. "
                   "Satır ekleyip silerek düzenleyin.")
        _kayit = st.session_state.get("personel_text", "")
        _tablo = pd.DataFrame(personel_oku(_kayit), columns=["Ad", "Soyad", "Grup", "Kısa ad"])
        _yeni = st.data_editor(
            _tablo, num_rows="dynamic", hide_index=True, width="stretch", key="personel_tablosu",
            column_config={"Grup": st.column_config.SelectboxColumn("Grup", options=["Uzman", "Pratisyen"])},
        )
        with st.form("personel_toplu_ekle", clear_on_submit=True):
            _toplu = st.text_area("Toplu ekle (her satıra bir ad soyad)", height=110)
            _grup = st.selectbox("Grup", ["Uzman", "Pratisyen"])
            if st.form_submit_button("Ekle"):
                _var = {_ascii_buyuk(f"{_a} {_s}") for _a, _s, *_ in personel_oku(_kayit)}
                _eklenen = [(" ".join(_p[:-1]), _p[-1], _grup, "") for _p in (_l.split() for _l in _toplu.splitlines())
                            if len(_p) > 1 and _ascii_buyuk(" ".join(_p)) not in _var]
                if _eklenen:
                    st.session_state.personel_text = personel_yaz(personel_oku(_kayit) + _eklenen)
                    st.rerun()
        _yeni_metin = personel_yaz(_yeni.itertuples(index=False, name=None))
        if _yeni_metin != _kayit:
            # Ayarlar bir sonraki çalışmada kaydedilir; hemen yeniden çalıştırıp kaydı beklet.
            st.session_state.personel_text = _yeni_metin
            st.rerun()


def _kayitli_uzman_listesi(owner, yil, ay):
    """Ayın kayıtlı uzman listesi ``(dosya adı, günler)`` ya da None; oturumda bir kez okunur."""
    _onbellek = st.session_state.setdefault("uzman_listesi_kayit", {})
    if (owner, yil, ay) not in _onbellek:
        _onbellek[(owner, yil, ay)] = load_uzman_list(owner, yil, ay)
    return _onbellek[(owner, yil, ay)]


def _uzman_listesini_kaydet(owner, yil, ay, dosya, gunler):
    """Yüklenen dosyanın günlerini aya bir kez kaydeder (her yeniden çizimde değil)."""
    _isaret = (owner, yil, ay, dosya.file_id)
    if st.session_state.get("uzman_listesi_kaydedilen") == _isaret:
        return
    try:
        if st.session_state.get("ay_kilitli"):
            raise MonthLocked(yil, ay)
        _ok = save_uzman_list(owner, yil, ay, dosya.name, gunler)
    except MonthLocked:
        st.info("🔒 Ay kilitli; uzman listesi bu aya kaydedilmedi (indirmeler çalışır).")
        return
    if not _ok:
        st.warning("⚠️ Uzman listesi kaydedilemedi; indirmeler çalışır. Sonra yeniden yükleyin.")
        return
    st.session_state.uzman_listesi_kaydedilen = _isaret
    st.session_state.setdefault("uzman_listesi_kayit", {})[(owner, yil, ay)] = (dosya.name, gunler)
    st.success(f"✅ Uzman listesi bu aya kaydedildi ({dosya.name}).")


def _yuklenen_uzman_gunleri(dosya, yil, ay, gun_detaylari):
    """Yüklenen dosyanın ``{gün: (ad1, ad2)}`` günleri; okunamazsa uyarı yazar, None döner."""
    if excel_cok_buyuk(dosya):
        st.error("Dosya çok büyük (en fazla 2 MB).")
        return None
    try:
        _okunan = read_uzman_excel(dosya, yil, ay)
    except (ValueError, OSError, zipfile.BadZipFile):
        st.error("Dosya okunamadı. Excel (.xlsx) olduğundan emin olun.")
        return None
    except Exception as _e:
        log_unexpected("Uzman Excel", _e)
        st.error("Dosya okunamadı. Excel (.xlsx) olduğundan emin olun.")
        return None
    if _okunan is None:
        st.error("Dosya formatı uyumsuz: 'Tarih' sütunu ve ardından iki nöbetçi sütunu gerekli.")
        return None
    _gunler, _atlanan = _okunan
    if not _gunler:
        st.warning(f"Seçili döneme ({ay:02d}/{yil}) ait satır bulunamadı.")
        return None
    if len(_gunler) < len(gun_detaylari) or _atlanan:
        st.warning(f"⚠️ {len(gun_detaylari)} günden {len(_gunler)} gün okundu; "
                   f"{_atlanan} satır (başka ay ya da okunamayan tarih) atlandı.")
    return _gunler


def render_uzman_birlestirme(liste_rows, liste_roles, yil, ay, gun_detaylari, owner="", db_ready=False):
    """Dışa aktar içinde: uzman Excel'i yüklenince ortak liste ve uzman idare şablonu indirilir.

    Yüklenen liste aya kaydedilir; ay yeniden açılınca dosya yüklemeden hazır gelir.
    """
    _kayitli = _kayitli_uzman_listesi(owner, yil, ay) if db_ready else None
    with st.expander("👥 Uzman listesi ile ortak liste yap" + (" ✓" if _kayitli else ""), expanded=True):
        if _kayitli:
            st.caption(f"Uzman listesi: {_kayitli[0]} yüklendi. Değiştirmek için yeni dosyayı yükleyin.")
        else:
            st.caption("Diğer ekibin Excel'ini yükleyin (Tarih + iki nöbetçi sütunu). Ortak liste ve "
                       "uzman idare şablonu hazırlanır; bu ayın kendi listeniz de aynı yerde yer alır.")
        _dosya = st.file_uploader("Uzman Excel (.xlsx)", type=["xlsx"], key="uzman_excel",
                                  label_visibility="collapsed")
        if _dosya is not None:
            _gunler = _yuklenen_uzman_gunleri(_dosya, yil, ay, gun_detaylari)
            if _gunler is None:
                return
            if db_ready:
                _uzman_listesini_kaydet(owner, yil, ay, _dosya, _gunler)
            _tablo_anahtari = f"uzman_adlar_{_dosya.file_id}"
        elif _kayitli:
            _gunler, _tablo_anahtari = _kayitli[1], f"uzman_adlar_kayit_{yil}_{ay}"
        else:
            return
        _adlar = sorted({_ad for _cift in _gunler.values() for _ad in _cift if _ad})
        _personel = personel_oku(st.session_state.get("personel_text", ""))
        _kisa = kisa_adlar(_personel, _adlar)
        _bulunamayan = [_ad for _ad in _adlar if _kisa[_ad] == _ad]
        if _bulunamayan and st.session_state.get("personel_text"):
            st.warning("⚠️ Personel listesinde bulunamadı ya da başka bir adla karıştı: " + ", ".join(md_kacis(_ad) for _ad in _bulunamayan))
        st.caption("Listede görünecek adları düzeltebilirsiniz (ör. MURAT OZGUMUS → MURAT Ö.).")
        _duzenlenen = st.data_editor(
            pd.DataFrame({"Dosyadaki ad": _adlar, "Listede görünecek ad": [_kisa[_ad] for _ad in _adlar]}),
            disabled=["Dosyadaki ad"], hide_index=True, width="stretch", key=_tablo_anahtari,
        )
        _esle = dict(zip(_duzenlenen["Dosyadaki ad"], _duzenlenen["Listede görünecek ad"].fillna("")))
        # Düzeltilen kısa adlar personel listesine kaydedilir; bir dahaki sefere hazır gelir.
        _kayitlar = _kisa_kayitlari(_personel)
        _guncel = [list(_p) for _p in _personel]
        for _ad in _adlar:
            _yeni_kisa = str(_esle[_ad]).strip()
            _k = _eslesen_kisi(_kayitlar, _ad)
            if _k and _yeni_kisa and _yeni_kisa != _kisa[_ad]:
                _guncel[_k["sira"]][3] = _yeni_kisa
        if _guncel != [list(_p) for _p in _personel]:
            st.session_state.personel_text = personel_yaz(_guncel)
            st.rerun()
        _gorunen = {g: tuple(_esle.get(_ad, _ad) for _ad in _cift) for g, _cift in _gunler.items()}
        _baslik = st.text_input("Uzman çizelgesi başlığı", "YOĞUN BAKIM UZMAN DOKTOR NÖBET ÇİZELGESİ")
        _tam = tam_adlar(_personel, _adlar)
        _uzman_rows = [
            dict(zip(("Uzman 1", "Uzman 2"), (_tam.get(_ad, _ad) for _ad in _gunler.get(g, ("", "")))))
            for g in range(1, len(gun_detaylari) + 1)
        ]
        _xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        st.download_button("📋 Ortak liste (Excel)",
                           ortak_liste_excel(liste_rows, liste_roles, _gorunen, yil, ay, gun_detaylari),
                           f"ortak_liste_{yil}_{ay:02d}.xlsx", _xlsx, on_click="ignore", width="stretch")
        st.download_button("🏥 Uzman idare şablonu",
                           fill_idare_sablonu(_uzman_rows, ["Uzman 1", "Uzman 2"], yil, ay, baslik=_baslik),
                           f"idare_sablonu_uzman_{yil}_{ay:02d}.xlsx", _xlsx, on_click="ignore", width="stretch")
        st.download_button("🖼️ Ortak liste (PNG)",
                           ortak_liste_png(liste_rows, liste_roles, _gorunen, gun_detaylari),
                           f"ortak_liste_{yil}_{ay:02d}.png", "image/png", on_click="ignore", width="stretch")
        _ortak_metin = ortak_liste_metni(liste_rows, liste_roles, _gorunen, gun_detaylari, yil, ay)
        st.link_button("💬 Ortak listeyi WhatsApp'ta gönder", whatsapp_url(_ortak_metin), width="stretch")
        st.code(_ortak_metin, language=None)
        st.iframe(ortak_liste_html(liste_rows, liste_roles, _gorunen, gun_detaylari), height=48)


def whatsapp_url(text):
    """WhatsApp'ı verilen metin yazılı açan bağlantı (telefonda uygulama açılır)."""
    return "https://wa.me/?text=" + quote(text, safe="")


def app_base_url():
    try:
        _url = st.context.url
    except Exception:
        _url = None
    if _url:
        return _url.split("?")[0].split("#")[0].rstrip("/")
    try:
        return st.secrets["auth"]["redirect_uri"].rsplit("/oauth2callback", 1)[0]
    except Exception:
        return ""


def render_toolbar(df_liste, df_stats_load, df_stats_finance, liste_rows, liste_roles,
                   yil, ay, gun_detaylari, isimler, sutunlar, role_names,
                   db_ready, current_owner, save_undo_state, share_check=(), gruplar=None,
                   publish_errors=(), neighbors=None, fixed_roles=None, pay_context=None, coverage_error=None):
    """Dışa aktar / Paylaş / Yedekle düğmelerini çizer."""
    # PNG/Excel/HTML yalnızca butona tıklanınca üretilir (eskiden her nöbet
    # işaretlemesinde matplotlib ile yeniden çiziliyordu). Varsayılan argümanlar
    # o anki tabloları sabitler; on_click="ignore" indirmede sayfayı yeniden çizmez.
    def _png_bytes(_liste=df_liste.copy(), _gruplar=gruplar):
        return convert_df_to_png(_liste, f"{TR_AY_ADLARI[ay]} {yil} Nöbet Listesi", gruplar=_gruplar)

    def _excel_bytes(_liste=df_liste.copy(), _load=df_stats_load.copy(),
                     _finance=df_stats_finance.copy(), _yil=yil, _gruplar=gruplar):
        return convert_df_to_excel(_liste, _load, _finance, yil=_yil, gruplar=_gruplar)

    # Personel listesi burada okunur: işlev tıklamada ayrı iş parçacığında çalışır, orada
    # st.session_state boş görünür ve adlar soyadsız kalırdı.
    def _idare_bytes(_rows=liste_rows, _roles=list(liste_roles), _yil=yil, _ay=ay,
                     _personel=personel_oku(st.session_state.get("personel_text", ""))):
        _adlar = {_a for _r in _rows for _g in _roles[:2] if (_a := _r.get(_g)) not in (None, "", "-")}
        _tam = tam_adlar(_personel, _adlar)
        _tam_rows = [{**_r, **{_g: _tam[_r[_g]] for _g in _roles[:2] if _r.get(_g) in _tam}} for _r in _rows]
        return fill_idare_sablonu(_tam_rows, _roles, _yil, _ay)

    _share_cache = st.session_state.setdefault("share_token_cache", {})
    # Excel aktarımı sayfanın altında ayrı bir bölümde.
    # Kapsayıcı anahtarı (bottom-actions) telefonda dört düğmeyi tek satırda tutar (nobet_stil.py).
    _toolbar = st.container(key="bottom-actions")
    _export_col, _share_col, _pref_col, _snapshot_col, _ = _toolbar.columns([1, 1, 1, 1, 2])
    with _export_col:
        with st.popover("📤 Dışa aktar", width="stretch"):
            st.download_button("📊 Excel", _excel_bytes, f"nobet_{yil}_{ay:02d}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               on_click="ignore", width="stretch", disabled=not EXCEL_AVAILABLE)
            # Sık kullanılanlar üstte; WhatsApp metni ve az kullanılan biçimler katlı (telefonda kısa kalsın).
            _wa_text = build_share_text(
                liste_rows, liste_roles, yil, ay,
                special_days=[d["day_num"] for d in gun_detaylari.values() if d["weekend"] or d["holiday"]],
                gruplar=gruplar,
            )
            render_share_check(share_check)
            # Telefonda WhatsApp'ı metin yazılı açar; kişi ya da grup orada seçilir.
            st.link_button("💬 WhatsApp'ta gönder", whatsapp_url(_wa_text), type="primary", width="stretch")
            # Sayfanın kendi yazdırma penceresi (A4 yatay, yalnız tablo ve takvim; nobet_stil.py).
            st.iframe(
                "<style>@media (prefers-color-scheme: dark){button{color:#fafafa}}</style>"
                "<button onclick=\"window.parent.print()\" style=\"width:100%;padding:8px;border-radius:8px;"
                "border:1px solid rgba(128,128,128,.4);background:transparent;color:inherit;font-size:14px;"
                "cursor:pointer;\">🖨️ Yazdır (A4)</button>",
                height=48,
            )
            with st.expander("Diğer biçimler ve WhatsApp metni"):
                st.download_button("🖼️ Resim (PNG)", _png_bytes, f"nobet_{yil}_{ay:02d}.png", "image/png",
                                   on_click="ignore", width="stretch")
                # BOM'lu UTF-8: Excel'de Ş, ğ, ı gibi harfler bozulmadan açılır.
                st.download_button("📄 CSV", csv_safe_frame(df_liste).to_csv(index=False).encode('utf-8-sig'),
                                   f"nobet_{yil}_{ay:02d}.csv", "text/csv",
                                   on_click="ignore", width="stretch")
                st.caption("WhatsApp metni: sağ üstteki simgeyle kopyalayıp yapıştırın. "
                           "Hafta sonu ve tatiller kalın görünür.")
                st.code(_wa_text, language=None)
            st.markdown("**İdare şablonu**")
            st.download_button("🏥 İdare şablonuna aktar", _idare_bytes, f"idare_sablonu_{yil}_{ay:02d}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               on_click="ignore", width="stretch")
            if len(liste_roles) > 2:
                st.caption("⚠️ İdare şablonunda yalnız ilk iki görev sütunu var; 3. ve sonraki "
                           "kişiler şablona yazılmaz.")
            _render_personel_listesi()
            if st.toggle("Uzman listesiyle birleştir (ortak liste)", key="uzman_birlestir",
                         help="Personel listesini, bu ayın kayıtlı uzmanlarını ve ortak liste aktarımını açar."):
                render_uzman_birlestirme(liste_rows, liste_roles, yil, ay, gun_detaylari,
                                         owner=current_owner, db_ready=db_ready)
    errors = list(publish_errors)
    with _share_col:
        with st.popover("🔗 Paylaş", width="stretch"):
            if not db_ready:
                st.caption("Paylaşım için veritabanı bağlantısı gerekli.")
            else:
                # Tek kalıcı bağlantı (yıl 0, ay 0): bütün ayları gösterir.
                if "all" not in _share_cache:
                    _share_cache["published"] = set()
                    _share_cache["all"] = get_share_link(current_owner, 0, 0, _share_cache["published"])
                _token = _share_cache["all"]
                _published = _share_cache.setdefault("published", set())
                render_share_check(share_check)
                # Liste hazırlanırken ekip yarım nöbetleri görmesin: ay, siz yayınlayana kadar linkte gizli.
                if (yil, ay) in _published:
                    st.success(f"✅ {TR_AY_ADLARI[ay]} {yil} listesi yayında. "
                               "Taslağı yeniden yayınlayana kadar ekip son onaylı listeyi görür.")
                    if st.toggle("Yayındaki listeyle karşılaştır", key=f"diff_{yil}_{ay}"):
                        from nobet_planlama import show_diff
                        show_diff(current_owner, yil, ay, current=liste_rows, pay_context=pay_context)
                    if st.button("🙈 Yayından kaldır", width="stretch", key="yayindan_kaldir"):
                        if set_month_published(current_owner, yil, ay, False):
                            _published.discard((yil, ay))
                            st.rerun()
                        st.error("Yayından kaldırılamadı.")
                else:
                    st.warning(f"{TR_AY_ADLARI[ay]} {yil} listesi henüz yayınlanmadı; "
                               "ekip linkte bu ayın listesini ve ücretini görmez (talep gönderebilir).")
                for i, (col, row) in enumerate(zip(sutunlar, liste_rows), 1):
                    when = parse_schedule_import_date(row.get("Tarih")) or {}
                    if (when.get("year"), when.get("month"), when.get("day")) != (yil, ay, i):
                        errors.append(f"{i}. gün görev tarihi yanlış.")
                    placed = [row.get(r) for r in role_names]
                    assigned = set(st.session_state.schedule_bool.index[st.session_state.schedule_bool[col]])
                    if set(placed) != assigned or len(placed) != len(assigned):
                        # Gerçekten boş yerler aynı eksik nöbet uyarısıyla yayın engeli olarak kalır.
                        occupied = [p for p in placed if p not in (None, "", "-")]
                        if coverage_error and len(occupied) == len(assigned) and set(occupied) == assigned:
                            errors.append(coverage_error)
                        else:
                            errors.append(f"{i}. gün görev yerleri atamalarla uyuşmuyor.")
                    for r in role_names:
                        p = row.get(r)
                        if p in (fixed_roles or {}) and fixed_roles[p] != place_of_role(r, gruplar):
                            errors.append(f"{i}. gün {p} sabit görev yerinde değil.")
                if len(liste_rows) != len(sutunlar):
                    errors.append("Gün sayısı uyuşmuyor.")
                errors = list(dict.fromkeys(errors))
                if errors:
                    st.error("Yayın durduruldu. [Liste kontrollerine git](#liste-kontrol)")
                already = (yil, ay) in _published
                if st.button("📢 Yeniden yayınla" if already else "📢 Listeyi yayınla",
                             type="primary", width="stretch", disabled=bool(errors),
                             key="yeniden_yayinla" if already else "listeyi_yayinla"):
                    if not errors and set_month_published(
                        current_owner, yil, ay, True,
                        expected_version=st.session_state.schedule_version.get("version"), neighbors=neighbors
                    ):
                        _published.add((yil, ay))
                        st.rerun()
                    st.error("Yayınlanamadı. Ay veya komşu aylar değişmiş olabilir. Sayfayı yenileyin.")
                st.caption(
                    "Ekip arkadaşlarınız bu tek bağlantıyla giriş yapmadan bütün ayların listesini görebilir; "
                    "her ay yeni bağlantı göndermeniz gerekmez. Takvim aboneliği için ekip bağlantısını açıp adınızı seçin. Nöbet Listesi sekmesinde PIN olmadan bağlantı oluşturabilirsiniz. Ekip bağlantısını bilen herkes seçtiği kişinin yayınlanan nöbetlerine abone olabilir. İptal için ücret PIN’i gerekir."
                )
                if _token:
                    _share_url = f"{app_base_url()}?paylas={_token}"
                    st.code(_share_url, language=None)
                    st.link_button(
                        "💬 Bağlantıyı WhatsApp'ta gönder",
                        whatsapp_url(f"Nöbet listesi (kendi adını seçip nöbetlerini görebilirsin): {_share_url}"),
                        width="stretch",
                    )
                    render_pin_yonetimi(isimler)
                    with st.expander("Gelişmiş paylaşım ayarları (bağlantıyı yenile)"):
                        st.caption("Bu işlemler eski ekip bağlantısını ve ona bağlı takvim aboneliklerini geçersiz kılar.")
                        if st.button("🔄 Yeni bağlantı oluştur (eskileri çalışmaz)", width="stretch"):
                            # Eski aylık bağlantılar da kapanır.
                            if delete_all_share_links(current_owner):
                                _share_cache["all"] = create_share_link(current_owner, 0, 0)
                            st.rerun()
                        if st.button("🚫 Paylaşımı kapat", width="stretch"):
                            if delete_all_share_links(current_owner):
                                _share_cache["all"] = None
                            st.rerun()
                elif st.button("🔗 Bağlantı oluştur", type="primary", width="stretch"):
                    _share_cache["all"] = create_share_link(current_owner, 0, 0)
                    if not _share_cache["all"]:
                        st.error("Bağlantı oluşturulamadı.")
                    else:
                        st.rerun()

    with _pref_col:
        with st.popover("📝 Tercihler", width="stretch"):
            # Liste hazırlanmadan önce herkesin girilen günlerini grupla teyit etmek için.
            # Onay bekleyen ekip talepleri dahil değil; yalnızca tabloya işlenmiş tercihler.
            _pref_rows = preference_overview(st.session_state.get("pref_df", pd.DataFrame()), isimler)
            if not _pref_rows:
                st.caption("Bu ay Tercih Belirle'de işaretli tercih, kaçınma, izin ya da müsait değil günü yok.")
            else:
                st.caption(
                    f"{TR_AY_ADLARI[ay]} {yil} için herkesin girilen günleri. Listeyi hazırlamadan önce "
                    "grupla paylaşıp yanlış olan varsa düzeltebilirsiniz. Onay bekleyen ekip talepleri dahil değildir."
                )
                _pref_table = pd.DataFrame(_pref_rows)
                st.dataframe(_pref_table, hide_index=True, width="stretch")
                _pref_text = build_preference_share_text(_pref_rows, yil, ay)
                st.link_button("💬 WhatsApp'ta gönder", whatsapp_url(_pref_text),
                               type="primary", width="stretch")

                def _pref_png(_table=_pref_table.copy()):
                    return convert_df_to_png(_table)

                st.download_button("🖼️ Tablo resmi (PNG)", _pref_png, f"tercihler_{yil}_{ay:02d}.png",
                                   "image/png", on_click="ignore", width="stretch")
                st.caption("Ya da sağ üstteki simgeyle kopyalayıp yapıştırın.")
                st.code(_pref_text, language=None)

    with _snapshot_col:
        if db_ready:
            # Tıklama sayfa yeniden çizilmeden önce işlenir; yedek, bu çalışmada
            # son değişiklik kaydedildikten sonra alınır (_run_requested_snapshot).
            st.button(
                "💾 Ayı yedekle", width="stretch", key="snapshot_take_btn",
                help=f"{TR_AY_ADLARI[ay]} {yil} ayını yedekler. Her ayın tek yedeği olur; tekrar basarsanız eskisinin yerine geçer.",
                on_click=lambda: st.session_state.update(snapshot_requested=True),
            )
    return errors


def render_excel_import(yil, ay, gun_detaylari, isimler, sutunlar, role_names, save_undo_state):
    """Daha önce indirilen Excel listesini bu ayın taslağına yükler."""
    st.caption("Daha önce indirilen Excel dosyasını veya aynı formatta hazırladığınız listeyi yükleyin.")
    for _level, _msg in st.session_state.pop("excel_import_messages", []):
        getattr(st, _level)(_msg)
    _uploaded = st.file_uploader("Excel dosyası seçin (.xlsx)", type=["xlsx"], key="excel_import_uploader", label_visibility="collapsed",
                                  disabled=bool(st.session_state.get("ay_kilitli")))
    # Dosya kutuda kaldıkça sayfa her yenilendiğinde yeniden içe aktarılıp
    # sonsuz döngüye giriyordu (elle yapılan değişiklikler de eziliyordu).
    # Her yüklenen dosya yalnızca bir kez işlenir.
    _upload_id = (
        getattr(_uploaded, "file_id", None) or (_uploaded.name, _uploaded.size)
        if _uploaded is not None else None
    )
    if _uploaded is not None and not st.session_state.get("ay_kilitli") and _upload_id != st.session_state.get("excel_import_done"):
        _msgs = []
        _imp = None
        if excel_cok_buyuk(_uploaded):
            # Uygulamanın kendi Excel'i birkaç KB; büyük dosya sunucuyu yorar.
            _msgs.append(("error", "Dosya çok büyük (en fazla 2 MB). Uygulamadan indirilen Excel'i yükleyin."))
        else:
            try:
                _xl = pd.ExcelFile(_uploaded, engine="openpyxl")
                _sheet = "Günlük Liste" if "Günlük Liste" in _xl.sheet_names else _xl.sheet_names[0]
                _imp = import_schedule_table(
                    # Bir ay en fazla 31 gün; fazlası okunmaz.
                    pd.read_excel(_xl, sheet_name=_sheet, nrows=EXCEL_IMPORT_MAX_ROWS),
                    isimler, sutunlar, gun_detaylari, role_names, yil, ay,
                )
            except Exception as _e:
                if not isinstance(_e, (ValueError, OSError, zipfile.BadZipFile)):
                    log_unexpected("Excel içe aktarma", _e)
                _msgs.append(("error",
                    "Dosya okunamadı. Lütfen uygulamadan indirilen Excel formatını "
                    "('Tarih' + görev sütunları) kullandığınızdan emin olun."))
        if _imp is None:
            pass
        elif not _imp["format_ok"]:
            _msgs.append(("error", "Dosya formatı uyumsuz: 'Tarih' sütunu ve en az bir görev sütunu gerekli."))
        elif _imp["date_mismatch"]:
            _msgs.append(("warning",
                f"⚠️ Excel tarihleri seçili dönemle uyuşmuyor ({ay:02d}/{yil}). "
                f"{_imp['date_mismatch']['day']} günü için farklı ay/yıl veya geçersiz gün "
                "bulundu; yükleme iptal edildi."))
        elif _imp["duplicate_day"]:
            _msgs.append(("warning",
                f"⚠️ Excel'de {_imp['duplicate_day']}. gün iki satırda geçiyor; yükleme iptal edildi. "
                "Yinelenen satırı silip tekrar yükleyin."))
        elif _imp["matched"] == 0:
            _msgs.append(("warning",
                "Eşleşen gün bulunamadı; Excel tarihleri okunamadı. Tarih sütununda "
                "gün/ay/yıl bilgilerinin bulunduğunu kontrol edin."
                if _imp["unreadable_rows"] else
                f"Eşleşen gün bulunamadı. Excel tarihleri seçili dönemle ({ay:02d}/{yil}) "
                "uyumlu değil; yükleme iptal edildi."))
        elif _imp["double_booked"] or _imp["skipped_names"] or _imp["unreadable_rows"]:
            details = _imp["double_booked"] + _imp["skipped_names"]
            _msgs.append(("error", "Yükleme iptal edildi. Yinelenen kişi, bilinmeyen ad veya okunamayan tarih var. "
                          + ", ".join(details[:8])))
        else:
            current = st.session_state.schedule_bool
            proposed = _imp["schedule"]
            rows = _imp["rows"]
            touched = set(_imp["matched_days"])
            if len(touched) < len(sutunlar):
                st.warning(f"Dosyada {len(touched)}/{len(sutunlar)} gün var. Diğer günler korunacak.")
                for i, col in enumerate(sutunlar):
                    if i+1 not in touched:
                        proposed[col] = current[col]
                        rows[i] = st.session_state.cached_rows_liste[i]
            removed = int((current & ~proposed).to_numpy().sum())
            added = int((~current & proposed).to_numpy().sum())
            locked = st.session_state.get("locked_cells") or set()
            broken = any(p in current.index and c in sutunlar and current.at[p,c] and not proposed.at[p,c]
                         for p,c in locked)
            st.info(f"Önizleme · {added} atama eklenecek, {removed} atama kaldırılacak. Kilitler korunur.")
            st.dataframe(pd.DataFrame([rows[i-1] for i in sorted(touched)]), hide_index=True)
            if broken:
                st.error("Kilitli nöbet değişiyor. Önce ilgili kilidi kaldırın.")
            from nobet_core import place_errors
            allowed = st.session_state.get("day_places", {})
            for day in sorted(touched):
                for problem in place_errors(rows[day-1], st.session_state.get("rol_gruplari"), allowed.get(day), day):
                    st.error(problem)
                    broken = True
            if st.button("Vazgeç", key="excel_cancel"):
                st.session_state.excel_import_done = _upload_id
                st.rerun()
            if not st.button("Taslağa uygula", key="excel_apply", disabled=broken) or broken:
                return
            save_undo_state("Excel’den yükle")
            st.session_state.schedule_bool = proposed
            st.session_state.cached_rows_liste = rows
            st.session_state.cached_role_names = role_names
            st.session_state.cached_key = (yil, ay, tuple(isimler), tuple(sutunlar), tuple(role_names))
            st.session_state.cached_role_schedule = proposed.copy(deep=True)
            st.session_state.should_regenerate_assignments = False
            _msgs.append(("success", f"{len(touched)} gün taslağa işlendi."))
        st.session_state.excel_import_done = _upload_id
        st.session_state.excel_import_messages = _msgs
        st.rerun()
