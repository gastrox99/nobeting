# -*- coding: utf-8 -*-
"""Hız düzeltmelerinin testleri (dört rollü inceleme, 20 Ekim 2026, madde 5-8).

1. Simülasyon iç döngüsü tercih/izin tablolarını önceden sözlüğe çevirir; sonuç
   eski hücre hücre okumayla birebir aynı olmalı.
2. Kayıt ve yedekten geri yükleme hücreleri tek INSERT ile yazar.
3. Ayarlar paneli kapalıyken içi çizilmez; açık/kapalı oturumda saklanır.
4. Paylaşım sayfasında ekip listesi 10 sn önbellekte, jeton denetimi önbelleksiz.
"""
import hashlib
import inspect
import os
import random
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extensions
import pytest

import db
import nobet_algoritma
from nobet_core import build_gun_detaylari, parse_person_limits, run_scheduling_core

TEST_DB = os.environ.get("TEST_DATABASE_URL")


# --- 1. Simülasyon: önceden hesaplanan tablolar sonucu değiştirmez -----------------

# Eski iç döngü (hücre hücre pandas okuması). Referans fonksiyon, bugünkü
# run_scheduling_core kaynağında yalnız bu iki yer eski hâline döndürülerek kurulur;
# algoritmanın geri kalanı değişirse referans da onunla birlikte değişir.
_ESKI_TERCIH = '''            pref_bonus = 0
            if df_preferred is not None and p in df_preferred.index and col in df_preferred.columns:
                pref_val = df_preferred.at[p, col]
                if pref_val == 1:
                    pref_bonus = -500
                elif pref_val == 2:
                    pref_bonus = 300
'''
_YENI_TERCIH = '''            pref_bonus = pref_bonus_of.get((p, col), 0)
'''
_ESKI_IZIN = "                if df_unwanted_bool.at[k, col]:\n"
_YENI_IZIN = "                if (k, col) in unwanted_cells:\n"


def _eski_run_scheduling_core():
    source = inspect.getsource(run_scheduling_core)
    assert source.count(_YENI_TERCIH) == 1 and source.count(_YENI_IZIN) == 1, \
        "İç döngü değişti; testteki eski hâli de güncelleyin."
    source = source.replace(_YENI_TERCIH, _ESKI_TERCIH).replace(_YENI_IZIN, _ESKI_IZIN)
    namespace = dict(vars(nobet_algoritma))
    exec(compile(source, "eski_run_scheduling_core", "exec"), namespace)
    return namespace["run_scheduling_core"]


def _senaryo(team, seed):
    rng = random.Random(seed)
    gd = build_gun_detaylari(2026, 12, 31, [31])
    cols = list(gd)
    names = [f"K{i}" for i in range(team)]
    unwanted = pd.DataFrame(False, index=names, columns=cols)
    for person in names:
        for col in rng.sample(cols, rng.randint(2, 5)):
            unwanted.at[person, col] = True
    for col in cols[8:15]:
        unwanted.at["K3", col] = True
    preferred = pd.DataFrame(False, index=names, columns=cols)
    for person in names[:5]:
        for col in rng.sample(cols, 2):
            if not unwanted.at[person, col]:
                preferred.at[person, col] = True
    limits = parse_person_limits("K0:2-3\nK1:3-4:1\nK2:0-2\nK5:4-6:2")
    kwargs = dict(
        forbidden_pairs={("K4", "K5")}, person_limits=limits, df_preferred=preferred,
        together_pairs={("K1", "K2")}, initial_last_shift={"K4": 0, "K2": -1},
        history_special={"K0": 1.0, "K1": -1.0}, history_total={"K2": 0.5}, history_holiday={"K5": 1},
        fixed_assignments={("K0", cols[3]), ("K1", cols[20])},
    )
    return names, cols, unwanted, gd, kwargs


def _tercih_bicimi(names, cols, unwanted, team, bicim):
    """Kayıtta görülen tercih biçimleri: bool, 0/1/2, NaN'lı/eksik satır-sütunlu, yok."""
    if bicim == "bool":
        return None  # senaryodaki bool tablo
    if bicim == "yok":
        return "yok"
    rng = np.random.default_rng(team)
    pref = pd.DataFrame(rng.choice([0, 0, 0, 1, 2], size=(team, len(cols))), index=names, columns=cols)
    pref = pref.where(~unwanted, 0)
    if bicim == "nan_eksik":
        pref = pref.astype(float)
        pref.iloc[0, :5] = np.nan
        pref = pref.drop(index=names[-1]).drop(columns=cols[-2:])
    return pref


def _ozet(schedule):
    return hashlib.md5(schedule.values.tobytes()).hexdigest()


@pytest.mark.parametrize("team,kisi", [(6, 1), (8, 2), (14, 2), (20, 3)])
@pytest.mark.parametrize("bicim", ["bool", "int012", "nan_eksik", "yok"])
def test_simulasyon_sonucu_eski_hucre_okumasiyla_birebir_ayni(team, kisi, bicim):
    eski = _eski_run_scheduling_core()
    names, cols, unwanted, gd, kwargs = _senaryo(team, seed=team)
    pref = _tercih_bicimi(names, cols, unwanted, team, bicim)
    if isinstance(pref, pd.DataFrame):
        kwargs = dict(kwargs, df_preferred=pref)
    elif pref == "yok":
        kwargs = dict(kwargs, df_preferred=None)
    for seed in range(3):
        sonuclar = []
        for fonk in (eski, run_scheduling_core):
            random.seed(seed)
            schedule, score = fonk(names, cols, unwanted, gd, 1, kisi, simulation_count=12, **kwargs)
            sonuclar.append((_ozet(schedule), score))
        assert sonuclar[0] == sonuclar[1], (team, kisi, bicim, seed)


def test_simulasyon_izin_tablosu_sayisal_ve_nan_iken_de_ayni():
    # İzin tablosu bool değil de 0/1 ya da NaN içerirse "doğru mu" sorusu aynı yanıtlanır.
    eski = _eski_run_scheduling_core()
    names, cols, unwanted, gd, kwargs = _senaryo(10, seed=3)
    numeric = unwanted.astype(float)
    numeric.iloc[2, 4] = np.nan  # bool(nan) == True: izinli sayılır (eski davranış)
    for seed in range(3):
        sonuclar = []
        for fonk in (eski, run_scheduling_core):
            random.seed(seed)
            schedule, score = fonk(names, cols, numeric, gd, 1, 2, simulation_count=12, **kwargs)
            sonuclar.append((_ozet(schedule), score))
        assert sonuclar[0] == sonuclar[1]


def test_simulasyon_ic_dongusu_pandas_hucresi_okumaz():
    names, cols, unwanted, gd, kwargs = _senaryo(8, seed=1)
    reads = []
    original = pd.core.indexing._AtIndexer.__getitem__

    def counting(self, key):
        reads.append(key)
        return original(self, key)

    def okuma_sayisi(simulation_count):
        reads.clear()
        random.seed(0)
        with patch.object(pd.core.indexing._AtIndexer, "__getitem__", counting):
            run_scheduling_core(names, cols, unwanted, gd, 1, 2, simulation_count=simulation_count, **kwargs)
        return len(reads)

    # Eskiden her denemede binlerce okuma vardı; artık tablo başta bir kez okunur,
    # deneme sayısı arttıkça okuma (sonraki dengeleme adımları dışında) artmaz.
    tek, coklu = okuma_sayisi(1), okuma_sayisi(40)
    assert coklu - tek < 40 * len(names), (tek, coklu)


# --- 2. Kayıt: hücreler tek INSERT ile yazılır -----------------------------------

def test_kayit_ve_geri_yukleme_tek_sayfa_ister():
    """Veritabanı olmadan: execute_values'a satır sayısı kadar sayfa verilir."""
    import inspect as _inspect
    source = _inspect.getsource(db)
    assert source.count("execute_values(cur, ") == 2
    assert source.count("rows, page_size=len(rows))") == 2


class _SayanImlec(psycopg2.extensions.cursor):
    sayac = None
    sorgular = None

    def execute(self, query, vars=None):
        text = query.decode() if isinstance(query, bytes) else str(query)
        if _SayanImlec.sorgular is not None:
            _SayanImlec.sorgular.append(text)
        if "INSERT INTO schedule_data" in text and _SayanImlec.sayac is not None:
            _SayanImlec.sayac.append(text.count("),("))
        return super().execute(query, vars)


@pytest.fixture
def sayan_db(monkeypatch):
    if not TEST_DB:
        pytest.skip("TEST_DATABASE_URL tanımlı değil")
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    assert db.init_db(), db.get_last_error()
    real = psycopg2.connect
    inserts = []
    _SayanImlec.sayac = inserts
    monkeypatch.setattr(db.psycopg2, "connect",
                        lambda *a, **k: real(*a, cursor_factory=_SayanImlec, **k))
    owner = f"hiz-test-{uuid.uuid4().hex[:10]}@example.com"
    yield owner, inserts
    _SayanImlec.sayac = None
    conn = real(TEST_DB)
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM schedules WHERE owner = %s", (owner,))
        cur.execute("DELETE FROM app_settings WHERE key = %s", (db.settings_key(owner),))
    conn.close()


def _buyuk_ay(team=14, days=31):
    names = [f"Kişi{i}" for i in range(team)]
    cols = [f"{d} Gün" for d in range(1, days + 1)]
    schedule = pd.DataFrame(False, index=names, columns=cols)
    for d in range(days):
        schedule.iat[d % team, d] = True
    return names, schedule


def test_kayit_434_hucreyi_tek_insertle_yazar_ve_aynen_okur(sayan_db):
    owner, inserts = sayan_db
    names, schedule = _buyuk_ay()
    assert db.save_schedule("Otomatik_2026_12", 2026, 12, names, schedule,
                            rows_liste=[], owner=owner, expected_version=db.FORCE)
    # Eskiden 100'lük sayfalar: 434 satır için 5 INSERT.
    assert len(inserts) == 1
    assert inserts[0] + 1 == 14 * 31
    _, loaded, _, _, _ = db.load_schedule("Otomatik_2026_12", 2026, 12, owner=owner)
    assert loaded.loc[names, list(schedule.columns)].equals(schedule)


def test_geri_yukleme_her_ayi_tek_insertle_yazar(sayan_db):
    from nobet_core import backup_to_bytes, build_backup, parse_backup
    owner, inserts = sayan_db
    names, schedule = _buyuk_ay()
    for month in (11, 12):
        assert db.save_schedule(f"Otomatik_2026_{month}", 2026, month, names, schedule,
                                rows_liste=[], owner=owner, expected_version=db.FORCE)
    settings, schedules = db.export_owner_data(owner=owner)
    backup, errors = parse_backup(backup_to_bytes(build_backup(settings, schedules)))
    assert errors == []
    inserts.clear()
    assert db.restore_owner_data(backup, owner=owner)
    assert len(inserts) == 2  # ay başına bir INSERT
    _, loaded, _, _, _ = db.load_schedule("Otomatik_2026_12", 2026, 12, owner=owner)
    assert loaded.loc[names, list(schedule.columns)].equals(schedule)


def test_hucre_tiklamasi_kaydi_yedi_sorguda_biter(sayan_db):
    """Hücre tıklaması = bir kayıt; uzak veritabanında her sorgu bir gidiş-dönüş.

    Eskiden 9 sorgu: zaman sınırı ve kilit ayrı gidiyor, bitmemiş ayda bile
    açık aylar okunuyordu.
    """
    owner, _ = sayan_db
    names, schedule = _buyuk_ay(team=8)
    year, month = db._today().year, db._today().month  # bu ay: kilitli olamaz
    name = f"Otomatik_{year}_{month:02d}"
    box = {}
    assert db.save_schedule(name, year, month, names, schedule, rows_liste=[], owner=owner,
                            expected_version=db.FORCE, version_out=box)
    schedule.iat[0, 1] = True
    sorgular = []
    _SayanImlec.sorgular = sorgular
    try:
        assert db.save_schedule(name, year, month, names, schedule, rows_liste=[], owner=owner,
                                expected_version=box["version"], version_out=box)
    finally:
        _SayanImlec.sorgular = None
    assert len(sorgular) == 7, sorgular
    assert not any("app_settings" in q for q in sorgular)
    _, loaded, _, _, _ = db.load_schedule(name, year, month, owner=owner)
    assert loaded.loc[names, list(schedule.columns)].equals(schedule)


# --- 3. Ayarlar paneli: kapalıyken çizilmez, açık/kapalı oturumda kalır -----------

def _fakes(**extra):
    fakes = dict(
        init_db=lambda: True, get_last_error=lambda: None, is_database_configured=lambda: False,
        SCHEMA_VERSION="hiz-test",
        load_app_settings=lambda **k: None, save_app_settings=lambda *a, **k: True,
        load_schedule=lambda *a, **k: None, save_schedule=lambda *a, **k: True,
        load_auto_saved_assignments=lambda *a, **k: ({}, {}), list_backup_snapshots=lambda **k: [],
        get_share_link=lambda *a: None, list_team_requests=lambda *a, **k: [], ping_db=lambda: True,
        get_schedule_version=lambda *a, **k: None, get_settings_version=lambda *a, **k: None,
    )
    fakes.update(extra)
    return fakes


def _app(team="Ali, Ayşe, Can, Deniz"):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=120)
    at.session_state["isimler_text"] = team
    at.session_state["storage_init"] = {}
    at.session_state["yil_val"], at.session_state["ay_val"] = 2026, 10
    return at


@pytest.fixture
def uygulama():
    import streamlit
    streamlit.cache_resource.clear()
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, create=True, **_fakes()):
        yield _app
    streamlit.cache_resource.clear()


def _bolum_ac(at, anahtar):
    """Ayarlar'ın katlı bölümünü açar (ucret, yerler, yasak, birlikte, sabit, tarihli); açıksa dokunmaz."""
    acik = at.session_state["_bolum_acik"] if "_bolum_acik" in at.session_state else {}
    if not acik.get(anahtar):
        at.button(key=f"bolum_ac_{anahtar}").click().run()
        assert [e.value for e in at.exception] == []


def _ikili_ekle(at, tur, a, b):
    """İki kişiyi seçip Ekle der (tur: yasak / birlikte). Bölüm kapalıysa açılır."""
    _bolum_ac(at, tur)
    at.selectbox(key=f"w_{tur}_a").select(a)
    at.selectbox(key=f"w_{tur}_b").select(b)
    at.run()
    at.button(key=f"w_{tur}_ekle").click().run()
    assert [e.value for e in at.exception] == []


def _ikili_var(at, tur, a, b):
    return any(btn.key == f"w_{tur}_sil::{a}::{b}" for btn in at.button)


def _ikili_sil(at, tur, a, b):
    at.button(key=f"w_{tur}_sil::{a}::{b}").click().run()
    assert [e.value for e in at.exception] == []


def _acik(at):
    return any(box.key == "w_ekip_ad_0" for box in at.text_input)


def _ac_kapa(at):
    at.button(key="ayarlar_ac_kapa").click().run()
    assert [e.value for e in at.exception] == []


def test_ayarlar_kapaliyken_ici_cizilmez_acilip_kapanir(uygulama):
    at = uygulama()
    at.run()
    assert [e.value for e in at.exception] == []
    # Ekip varken kapalı başlar: ekip tablosu ve çapraz tablolar çizilmez.
    assert at.button(key="ayarlar_ac_kapa").label == "Ayarlar"
    assert not _acik(at)
    assert not any(str(box.key).startswith(("w_yasak_", "w_birlikte_")) for box in at.selectbox)
    assert not any(box.key == "ay_input_direct" for box in at.selectbox)
    _ac_kapa(at)
    assert _acik(at)
    # Kural bölümleri kapalı başlar: içindeki kutular başlığa tıklanınca çizilir.
    assert not any(box.key == "w_yasak_a" for box in at.selectbox)
    _bolum_ac(at, "yasak")
    assert any(box.key == "w_yasak_a" for box in at.selectbox)
    # Açık kalır (başka bir tıklamada da).
    at.run()
    at.run()
    assert _acik(at) and at.session_state["settings_expanded"] is True
    _ac_kapa(at)
    assert not _acik(at)
    at.run()
    assert not _acik(at)


def test_ekip_bosken_ayarlar_acik_baslar(uygulama):
    at = uygulama(team="")
    at.run()
    assert [e.value for e in at.exception] == []
    assert _acik(at)


def test_ayarlar_kapali_iken_degerler_korunur_ve_hesaplar_suruyor(uygulama):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "yerler")
    at.slider(key="kisi_slider_direct").set_value(3).run()
    at.text_input(key="w_role_names_text").input("AYB, GYB, NB").run()
    _ikili_ekle(at, "yasak", "Ali", "Can")
    # İkinci kişinin adı düzeltilir (kutudan gelen değer).
    at.text_input(key="w_ekip_ad_1").input("Ayşegül").run()
    at.button(key="ad_ayni_kisi").click().run()  # "Aynı kişi mi?" sorusu
    assert at.session_state["isimler_text"] == "Ali, Ayşegül, Can, Deniz"
    _ac_kapa(at)
    for _ in range(3):
        at.run()
    assert [e.value for e in at.exception] == []
    assert not _acik(at)
    # Kapalıyken de ayarlar hesaplanır ve kayda giden değerler değişmez.
    assert at.session_state["kisi_sayisi_val"] == 3
    assert at.session_state["rol_isimleri"] == ["AYB", "GYB", "NB"]
    assert at.session_state["forbidden_pairs"] == {("Ali", "Can")}
    assert at.session_state["isimler_text"] == "Ali, Ayşegül, Can, Deniz"
    # Üstteki ay oku kapalıyken de çalışır.
    at.button(key="month_next").click().run()
    assert [e.value for e in at.exception] == []
    assert at.session_state["ay_val"] == 11
    # Yeniden açılınca kutular aynı değerlerle gelir, ekip silinmez.
    _ac_kapa(at)
    assert at.selectbox(key="ay_input_direct").value == 11
    assert at.slider(key="kisi_slider_direct").value == 3
    assert at.text_input(key="w_role_names_text").value == "AYB, GYB, NB"
    assert _ikili_var(at, "yasak", "Ali", "Can")
    assert [at.text_input(key=f"w_ekip_ad_{i}").value for i in range(4)] == ["Ali", "Ayşegül", "Can", "Deniz"]
    at.run()
    assert at.session_state["isimler_text"] == "Ali, Ayşegül, Can, Deniz"
    assert not at.warning or all("Session State" not in w.value for w in at.warning)


# --- 4. Paylaşım: ekip listesi önbellekte, jeton her seferinde sorulur -------------

def test_paylasim_ekibi_onbellekte_jeton_her_seferinde_sorulur():
    import streamlit
    from streamlit.testing.v1 import AppTest
    import nobet_paylasim
    calls = {"token": 0, "settings": 0}

    def resolve(token, raise_on_error=False):
        calls["token"] += 1
        return ("sahip@example.com", 0, 0) if token == "abc123" else None

    def settings(owner="", raise_on_error=False, version_out=None, corrupt_out=None, active_teams_out=None):
        calls["settings"] += 1
        return {"team": "Ali, Ayşe"} if owner == "sahip@example.com" else None

    nobet_paylasim._cached_team.clear()
    streamlit.cache_resource.clear()
    fakes = _fakes(resolve_share_token=resolve, load_app_settings=settings,
                   list_shared_months=lambda owner, **k: [])
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, create=True, **fakes):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=120)
        at.query_params["paylas"] = "abc123"
        for _ in range(3):
            at.run()
            assert [e.value for e in at.exception] == []
            assert at.selectbox(key="paylasim_kisi").options == ["Ali", "Ayşe"]
    nobet_paylasim._cached_team.clear()
    streamlit.cache_resource.clear()
    assert calls["token"] == 3      # jeton denetimi önbelleksiz
    assert calls["settings"] == 1   # ekip listesi 10 sn önbellekte


def test_paylasim_kisi_secilince_ay_ve_ayarlar_birer_kez_okunur():
    """Liste, sıradaki nöbet ve ücret hesabı aynı ayı; ekip ve ücret aynı ayarları tek okumadan alır."""
    import streamlit
    from nobet_core import now_tr
    from streamlit.testing.v1 import AppTest
    _bugun = now_tr().date()
    calls = {"schedule": 0, "settings": 0}

    def schedule(*a, **k):
        calls["schedule"] += 1
        _satir = {"Tarih": f"15.{_bugun.month:02d}.{_bugun.year} Pzt", "Nöbetçi": "Ali"}
        return ["Ali", "Ayşe"], None, None, None, [_satir]

    def settings(owner="", raise_on_error=False, version_out=None, corrupt_out=None, active_teams_out=None):
        calls["settings"] += 1
        return {"team": "Ali, Ayşe"}

    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    fakes = _fakes(resolve_share_token=lambda t, raise_on_error=False: ("sahip@example.com", 0, 0),
                   load_app_settings=settings, load_schedule=schedule,
                   list_shared_months=lambda owner, **k: [(_bugun.year, _bugun.month, None, True)])
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, create=True, **fakes):
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=120)
        at.query_params["paylas"] = "abc123"
        at.run()
        at.selectbox(key="paylasim_kisi").select("Ali").run()
        assert [e.value for e in at.exception] == []
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    assert calls == {"schedule": 1, "settings": 1}


def test_paylasim_ekip_onbellegi_sahipleri_karistirmaz_hatayi_saklamaz():
    import nobet_paylasim
    nobet_paylasim._cached_settings.clear()
    calls = []
    fail = {"on": True}

    def settings(owner="", raise_on_error=False, version_out=None, corrupt_out=None, active_teams_out=None):
        calls.append(owner)
        if fail["on"]:
            if raise_on_error:
                raise psycopg2.OperationalError("uyku")
            return None
        return {"team": {"a@x": "Ali, Can", "b@x": "Ece"}[owner]}

    nobet_paylasim._cached_team.clear()
    try:
        with patch.object(nobet_paylasim, "load_app_settings", settings):
            # Okuma hatası önbelleğe "boş ekip" olarak yazılmaz.
            with pytest.raises(psycopg2.OperationalError):
                nobet_paylasim._cached_team("a@x")
            fail["on"] = False
            assert nobet_paylasim._cached_team("a@x") == ["Ali", "Can"]
            assert nobet_paylasim._cached_team("b@x") == ["Ece"]
            assert nobet_paylasim._cached_team("a@x") == ["Ali", "Can"]
    finally:
        nobet_paylasim._cached_team.clear()
        nobet_paylasim._cached_settings.clear()
    assert calls == ["a@x", "a@x", "b@x"]


# --- İnceleme bulguları: kapalı panelde eski değer geri gelmez, kapanırken yazılan kaybolmaz ---

@pytest.fixture
def kayitli_uygulama():
    """Ekip kayıtlı açılış; ayar kayıtları ``saved`` listesine düşer."""
    import streamlit
    saved = []
    fakes = _fakes(save_app_settings=lambda settings, *a, **k: saved.append(dict(settings)) or True)
    streamlit.cache_resource.clear()
    with patch.dict("os.environ", {"DATABASE_URL": ""}), patch.multiple(db, create=True, **fakes):
        yield _app, saved
    streamlit.cache_resource.clear()


def test_kapali_panelde_kutudan_secilen_ay_ok_tusunun_eski_ayina_donmez(kayitli_uygulama):
    app, saved = kayitli_uygulama
    at = app()
    at.run()
    # Açmadan iki kez ileri ok: ok, ay kutusunun anahtarına doğrudan yazar.
    at.button(key="month_next").click().run()
    at.button(key="month_next").click().run()
    assert (at.session_state["yil_val"], at.session_state["ay_val"]) == (2026, 12)
    _ac_kapa(at)
    at.selectbox(key="ay_input_direct").set_value(3).run()
    _ac_kapa(at)
    for _ in range(3):
        at.run()
        assert (at.session_state["yil_val"], at.session_state["ay_val"]) == (2026, 3)
    at.button(key="month_next").click().run()
    assert (at.session_state["yil_val"], at.session_state["ay_val"]) == (2026, 4)
    at.run()
    assert [e.value for e in at.exception] == []
    assert saved and (saved[-1]["year"], saved[-1]["month"]) == (2026, 4)
    _ac_kapa(at)
    assert at.selectbox(key="ay_input_direct").value == 4


def test_kapali_panelde_elle_girilen_ucret_varsayilana_donmez(kayitli_uygulama):
    app, saved = kayitli_uygulama
    at = app()
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "ucret")
    at.number_input(key="w_nobet_ucreti_val").set_value(250.0).run()
    _ac_kapa(at)
    for _ in range(3):
        at.run()
        assert at.session_state["nobet_ucreti_val"] == 250.0
    assert saved and saved[-1]["hourly_rate"] == 250.0
    _ac_kapa(at)
    assert at.number_input(key="w_nobet_ucreti_val").value == 250.0


def test_en_az_nobet_panelden_gecince_uc_sekiz_kalir(uygulama):
    at = uygulama("Ayşe")
    at.session_state["limits_text"] = "Ayşe:3-8"
    at.run()
    assert at.session_state["limits_text"] == "Ayşe:3-8"
    assert [e.value for e in at.exception] == []


def test_ayarlar_kapanirken_yazilan_ekip_ve_kutular_kaybolmaz(kayitli_uygulama):
    """Enter/Tab'a basmadan doğrudan başlığa tıklanınca kutu değerleri aynı çalışmada gelir."""
    app, saved = kayitli_uygulama
    at = app()
    at.run()
    _ac_kapa(at)
    _ikili_ekle(at, "birlikte", "Ali", "Can")  # Ekle düğmesi hemen kaydeder
    _bolum_ac(at, "yerler")
    rows = at.session_state["_ekip_rows"]
    at.text_input(key=f"w_ekip_ad_{rows - 1}").input("Ece")
    at.number_input(key="w_ekip_max_0").set_value(5)
    at.text_input(key="w_role_names_text").input("AYB, GYB")
    hk = next(t.key for t in at.text_input if str(t.key).startswith("w_holiday_text_"))
    at.text_input(key=hk).input("3,4")
    _ac_kapa(at)  # hepsi kapanma tıklamasıyla aynı çalışmada
    at.run()
    assert not _acik(at)
    assert at.session_state["isimler_text"] == "Ali, Ayşe, Can, Deniz, Ece"
    assert at.session_state["limits_text"] == "Ali:0-5"
    assert at.session_state["together_pairs_text"] == "Ali-Can"
    assert at.session_state["role_names_text"] == "AYB, GYB"
    assert at.session_state["holidays_by_period"]["2026-10"] == "3,4"
    assert saved and saved[-1]["team"] == "Ali, Ayşe, Can, Deniz, Ece"
    _ac_kapa(at)
    assert [at.text_input(key=f"w_ekip_ad_{i}").value for i in range(5)] == ["Ali", "Ayşe", "Can", "Deniz", "Ece"]
    assert _ikili_var(at, "birlikte", "Ali", "Can")


# --- Kapanma çalışmasında kutu anahtarlarına yazılmaz (yeni kişi/görev kutusu tıklama sanılmaz) ---

def test_yeni_kisi_yazilip_kapatilinca_sonra_isaretlenen_ikili_kalir(uygulama):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    rows = at.session_state["_ekip_rows"]
    at.text_input(key=f"w_ekip_ad_{rows - 1}").input("Ece")
    _ac_kapa(at)  # yaz + kapat aynı çalışmada
    _ac_kapa(at)
    _ikili_ekle(at, "yasak", "Ali", "Ece")
    assert at.session_state["forbidden_pairs_text"] == "Ali-Ece"
    _ac_kapa(at)
    at.run()
    assert at.session_state["forbidden_pairs_text"] == "Ali-Ece"
    _ac_kapa(at)
    assert at.session_state["forbidden_pairs_text"] == "Ali-Ece"
    assert _ikili_var(at, "yasak", "Ali", "Ece")
    at.run()
    assert at.session_state["forbidden_pairs_text"] == "Ali-Ece"


@pytest.mark.parametrize("ayni_calismada", [True, False])
def test_ad_degisikligiyle_tasinan_ikili_kaldirilinca_geri_gelmez(uygulama, ayni_calismada):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _ikili_ekle(at, "yasak", "Ali", "Can")
    at.text_input(key="w_ekip_ad_0").input("Alp")
    if not ayni_calismada:
        at.run()
    _ac_kapa(at)
    at.button(key="ad_ayni_kisi").click().run()  # "Aynı kişi mi?" sorusu
    _ac_kapa(at)
    assert at.session_state["forbidden_pairs_text"] == "Alp-Can"
    assert _ikili_var(at, "yasak", "Alp", "Can")
    _ikili_sil(at, "yasak", "Alp", "Can")
    assert at.session_state["forbidden_pairs_text"] == ""
    _ac_kapa(at)
    at.run()
    _ac_kapa(at)
    at.run()
    assert at.session_state["forbidden_pairs_text"] == ""
    assert not _ikili_var(at, "yasak", "Alp", "Can")


def test_gorev_adlari_yazilip_kapatilinca_sabit_gorev_silinmez(uygulama):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "yerler")
    at.text_input(key="w_role_names_text").input("AYB, GYB")
    _ac_kapa(at)  # yaz + kapat aynı çalışmada
    _ac_kapa(at)
    _bolum_ac(at, "sabit")
    at.multiselect(key="w_sabit_gorev::AYB").select("Ali").run()
    assert at.session_state["fixed_roles"] == {"Ali": "AYB"}
    _ac_kapa(at)
    at.run()
    assert at.session_state["fixed_roles"] == {"Ali": "AYB"}
    _ac_kapa(at)
    assert at.session_state["fixed_roles"] == {"Ali": "AYB"}
    assert at.multiselect(key="w_sabit_gorev::AYB").value == ["Ali"]


def test_kapali_panelde_kutu_anahtari_saklanmaz(uygulama):
    """Kapalıyken ayar kutularının anahtarları oturumda kalmaz (kod da yazmaz)."""
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _ikili_ekle(at, "yasak", "Ali", "Can")
    _bolum_ac(at, "yerler")
    at.text_input(key="w_role_names_text").input("AYB, GYB").run()
    _bolum_ac(at, "sabit")
    at.multiselect(key="w_sabit_gorev::GYB").select("Can").run()
    _ac_kapa(at)
    at.button(key="month_next").click().run()
    at.run()
    prefixes = ("w_ekip_", "w_yasak", "w_birlikte", "w_sabit_gorev::", "w_holiday_text_", "w_unvan_val",
                "w_riskli_birim_val", "w_nobet_ucreti_val", "w_role_names_text", "w_balance_history",
                "yil_input_direct", "ay_input_direct", "kisi_slider_direct")
    keys = list(at.session_state.keys())
    assert "forbidden_pairs_text" in keys
    left = [k for k in keys if str(k).startswith(prefixes)]
    assert left == []
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"
    assert at.session_state["fixed_roles"] == {"Can": "GYB"}


def test_kesilen_kapanma_tekrarlaninca_yasak_ikili_silinmez(uygulama):
    """Kapanma çalışması kutuları unuttuktan sonra kesilirse sonraki çalışma kapanmayı
    tekrarlar; tarayıcının yeniden gönderdiği eski kutu değeri tıklama sanılmamalı."""
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _ikili_ekle(at, "yasak", "Ali", "Can")
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"
    at.session_state["settings_expanded"] = False
    at.session_state["_ayarlar_kapaniyor"] = True
    for k in ("_yasak_shown", "_birlikte_shown", "_sabit_shown", "_ekip_source"):
        if k in at.session_state:
            del at.session_state[k]
    at.run()
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"


def test_ikili_ekle_dugmesi_yalniz_iki_ayri_kisiyle_ve_bir_kez_calisir(uygulama):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "yasak")
    assert at.button(key="w_yasak_ekle").disabled  # kimse seçilmedi
    at.selectbox(key="w_yasak_a").select("Ali")
    at.selectbox(key="w_yasak_b").select("Ali").run()
    assert at.button(key="w_yasak_ekle").disabled  # aynı kişi
    at.selectbox(key="w_yasak_b").select("Can").run()
    assert not at.button(key="w_yasak_ekle").disabled
    at.button(key="w_yasak_ekle").click().run()
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"
    # Eklenince seçimler boşalır; ters sırayla seçilen aynı ikili tekrar eklenemez.
    assert at.selectbox(key="w_yasak_a").value is None and at.selectbox(key="w_yasak_b").value is None
    at.selectbox(key="w_yasak_a").select("Can")
    at.selectbox(key="w_yasak_b").select("Ali").run()
    assert at.button(key="w_yasak_ekle").disabled
    # Birlikte listesi ayrıdır; ikinci ikili sıralı yazılır.
    _ikili_ekle(at, "birlikte", "Deniz", "Ayşe")
    assert at.session_state["together_pairs_text"] == "Ayşe-Deniz"
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"


def test_ekipte_olmayan_kayitli_ikili_listede_kalir_ve_ekleme_onu_silmez(uygulama):
    at = uygulama()
    at.session_state["forbidden_pairs_text"] = "Ali-Can, Ali-Zeynep"
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "yasak")
    assert _ikili_var(at, "yasak", "Ali", "Can") and not _ikili_var(at, "yasak", "Ali", "Zeynep")
    _ikili_ekle(at, "yasak", "Ayşe", "Deniz")
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can, Ali-Zeynep, Ayşe-Deniz"
    _ikili_sil(at, "yasak", "Ali", "Can")
    assert at.session_state["forbidden_pairs_text"] == "Ali-Zeynep, Ayşe-Deniz"


def test_ikili_aya_ozel_kalir(uygulama):
    at = uygulama()
    at.run()
    _ac_kapa(at)
    _ikili_ekle(at, "yasak", "Ali", "Can")
    at.button(key="month_next").click().run()
    assert at.session_state["ay_val"] == 11
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"  # yeni aya kopyalanır
    _ikili_sil(at, "yasak", "Ali", "Can")
    _ikili_ekle(at, "yasak", "Ayşe", "Deniz")
    at.button(key="month_prev").click().run()
    assert at.session_state["ay_val"] == 10
    assert at.session_state["forbidden_pairs_text"] == "Ali-Can"
    assert _ikili_var(at, "yasak", "Ali", "Can") and not _ikili_var(at, "yasak", "Ayşe", "Deniz")


# --- Ad değişikliği mi, yeni kişi mi (S1) ------------------------------------------

def _satira_yeni_ad_yaz(at, satir, ad):
    at.run()
    _ac_kapa(at)
    at.text_input(key=f"w_ekip_ad_{satir}").input(ad).run()
    assert [e.value for e in at.exception] == []


def test_satira_yeni_ad_yazilinca_sorulur_ve_cevaba_kadar_ekip_degismez(uygulama):
    at = uygulama()
    _satira_yeni_ad_yaz(at, 1, "Fatma")
    # Sormadan ad düzeltmesi sayılmaz: Ayşe'nin geçmişi Fatma'ya geçmez.
    assert not at.session_state["name_aliases"] if "name_aliases" in at.session_state else True
    assert at.session_state["isimler_text"] == "Ali, Ayşe, Can, Deniz"
    assert any("Aynı kişi mi" in w.value for w in at.warning)
    assert at.text_input(key="w_ekip_ad_1").value == "Ayşe"
    at.run()
    assert at.session_state["isimler_text"] == "Ali, Ayşe, Can, Deniz"
    assert any("Aynı kişi mi" in w.value for w in at.warning)


def test_yeni_kisi_cevabinda_gecmis_devredilmez(uygulama):
    at = uygulama()
    _satira_yeni_ad_yaz(at, 1, "Fatma")
    at.button(key="ad_yeni_kisi").click().run()
    assert [e.value for e in at.exception] == []
    assert at.session_state["isimler_text"] == "Ali, Fatma, Can, Deniz"
    assert not (at.session_state["name_aliases"] if "name_aliases" in at.session_state else {})
    assert "Ayşe" not in at.session_state["schedule_bool"].index
    assert not any("Aynı kişi mi" in w.value for w in at.warning)
    at.run()
    assert at.session_state["isimler_text"] == "Ali, Fatma, Can, Deniz"
    assert not (at.session_state["name_aliases"] if "name_aliases" in at.session_state else {})


def test_ayni_kisi_cevabinda_ad_duzeltmesi_uygulanir(uygulama):
    at = uygulama()
    _satira_yeni_ad_yaz(at, 1, "Ayşegül")
    at.button(key="ad_ayni_kisi").click().run()
    assert [e.value for e in at.exception] == []
    assert at.session_state["isimler_text"] == "Ali, Ayşegül, Can, Deniz"
    assert at.session_state["name_aliases"] == {"Ayşe": "Ayşegül"}
    assert "Ayşegül" in at.session_state["schedule_bool"].index
    assert not any("Aynı kişi mi" in w.value for w in at.warning)


def test_vazgecince_eski_ad_kalir(uygulama):
    at = uygulama()
    _satira_yeni_ad_yaz(at, 1, "Fatma")
    at.button(key="ad_vazgec").click().run()
    assert at.session_state["isimler_text"] == "Ali, Ayşe, Can, Deniz"
    assert at.text_input(key="w_ekip_ad_1").value == "Ayşe"
    assert not any("Aynı kişi mi" in w.value for w in at.warning)


def test_gorev_yeri_sayilari_yazilinca_gunluk_kisi_toplam_olur(uygulama):
    at = uygulama(team=", ".join(f"K{i}" for i in range(12)))
    at.run()
    _ac_kapa(at)
    _bolum_ac(at, "yerler")
    at.text_input(key="w_role_names_text").input("AYB:5, GYB:2").run()
    assert [e.value for e in at.exception] == []
    assert at.session_state["kisi_sayisi_val"] == 7
    assert at.session_state["rol_isimleri"] == ["AYB 1", "AYB 2", "AYB 3", "AYB 4", "AYB 5", "GYB 1", "GYB 2"]
    assert not any(box.key == "kisi_slider_direct" for box in at.slider)
    # Yazım silinince kaydırıcı geri gelir; 7 kaydırıcı üst sınırı 5'e iner.
    at.text_input(key="w_role_names_text").input("").run()
    assert [e.value for e in at.exception] == []
    assert at.slider(key="kisi_slider_direct").value == 5
