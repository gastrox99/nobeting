"""Sayfa çalışması içinde tek bağlantı (db.begin_run_connection): gerçek PostgreSQL ile.

Canlıda her yeni bağlantı ~1 sn sürdüğü için açılıştaki okumalar aynı bağlantıyı
paylaşır; ama bu bir havuz değil: çalışma bitince ya da boşta kalınca kapanır,
bozulan bağlantı atılır. TEST_DATABASE_URL tanımlı değilse atlanır.
"""

import os
import threading
import time

import psycopg2
import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

import db  # noqa: E402


@pytest.fixture(autouse=True)
def test_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    yield
    db.end_run_connection()


def _backend_pid(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT pg_backend_pid()")
        return cur.fetchone()[0]


def test_paylasim_yokken_her_cagri_kendi_baglantisini_acar_ve_kapatir():
    first = db._connect()
    first.close()
    second = db._connect()
    try:
        assert first.closed and second is not first
    finally:
        second.close()


def test_calisma_icinde_okumalar_tek_baglantiyi_paylasir_sonda_kapanir():
    db.begin_run_connection()
    first = db._connect()
    pid = _backend_pid(first)
    first.close()
    assert not first.closed                       # paylaşılan bağlantı açık kalır
    second = db._connect()
    assert second is first and _backend_pid(second) == pid
    second.close()
    db.end_run_connection()
    assert first.closed
    third = db._connect()                         # çalışma bitti: yine ayrı bağlantı
    try:
        assert third is not first
    finally:
        third.close()


def test_ic_ice_cagri_paylasilan_baglantiyi_almaz():
    db.begin_run_connection()
    outer = db._connect()
    inner = db._connect()
    try:
        assert inner is not outer
    finally:
        inner.close()
        outer.close()
    assert inner.closed and not outer.closed


def test_hatali_sorgu_sonrakini_bozmaz_ve_oturum_ayari_tasinmaz():
    db.begin_run_connection()
    conn = db._connect()
    conn.set_session(isolation_level=psycopg2.extensions.ISOLATION_LEVEL_REPEATABLE_READ, readonly=True)
    with pytest.raises(psycopg2.Error):
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM olmayan_tablo")
    conn.close()
    again = db._connect()
    try:
        assert again is conn
        with again, again.cursor() as cur:            # salt okunur kalsaydı yazamazdı
            cur.execute("CREATE TEMP TABLE tek_baglanti_deneme (x int)")
            cur.execute("INSERT INTO tek_baglanti_deneme VALUES (1)")
    finally:
        again.close()


def test_kopan_baglanti_atilir_sonraki_okuma_yenisini_acar():
    db.begin_run_connection()
    conn = db._connect()
    pid = _backend_pid(conn)
    conn.close()
    killer = psycopg2.connect(TEST_DB)
    killer.autocommit = True
    with killer.cursor() as cur:                     # Neon uyuyunca bağlantının kopması gibi
        cur.execute("SELECT pg_terminate_backend(%s)", (pid,))
    killer.close()
    conn = db._connect()
    with pytest.raises(psycopg2.Error):
        _backend_pid(conn)
    conn.close()
    fresh = db._connect()
    try:
        assert fresh is not conn and _backend_pid(fresh) != pid
    finally:
        fresh.close()


def test_bosta_kalan_baglanti_kendiliginden_kapanir(monkeypatch):
    monkeypatch.setattr(db, "RUN_CONNECTION_IDLE_SECONDS", 0)
    db.begin_run_connection()
    conn = db._connect()
    conn.close()
    deadline = time.monotonic() + 5
    while not conn.closed and time.monotonic() < deadline:
        time.sleep(0.2)
    assert conn.closed


def test_biten_is_parcaciginin_baglantisi_kapanir():
    box = {}

    def run():
        db.begin_run_connection()
        box["conn"] = db._connect()
        box["conn"].close()                        # st.stop gibi: end_run_connection çağrılmadı

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    deadline = time.monotonic() + 3  # boşta kalma süresinden (5 sn) önce
    while not box["conn"].closed and time.monotonic() < deadline:
        time.sleep(0.2)
    assert box["conn"].closed


def test_calisma_sonunda_olcum_doner():
    db.begin_run_connection()
    for _ in range(2):
        conn = db._connect()
        _backend_pid(conn)
        conn.close()
    olcum = db.end_run_connection()
    assert olcum["uses"] == 2 and len(olcum["connect_ms"]) == 1   # iki okuma, tek bağlantı
    # Her okumanın adı ve süresi (ms) kayda girer: hangi okumanın yavaş olduğu görülsün.
    assert [name for name, _ in olcum["reads"]] == ["test_calisma_sonunda_olcum_doner"] * 2
    assert all(isinstance(ms, int) and ms >= 0 for _, ms in olcum["reads"])
    assert 0 < olcum["db_seconds"] <= olcum["page_seconds"]
    assert db.end_run_connection() is None                         # çalışma yoksa ölçüm yok


# --- Okuma tek ağ turu (14 Kasım 2026, K1) ---
# Paylaşılan bağlantıda her okuma BEGIN + SELECT + ROLLBACK diye üç tur gidiyordu
# (canlıda tur ~145 ms). Okuma işlem açmamalı; yazma yine tek işlemde kalmalı.

def _status(conn):
    return conn.info.transaction_status


def test_paylasilan_baglantida_okuma_islem_acmaz():
    db.begin_run_connection()
    conn = db._connect()
    _backend_pid(conn)
    # İşlem açılmadıysa BEGIN gitmemiş, close() da ROLLBACK göndermez: okuma tek tur.
    assert _status(conn) == psycopg2.extensions.TRANSACTION_STATUS_IDLE
    conn.close()


def _uzman_sahibi():
    import uuid
    return f"tek-tur-{uuid.uuid4().hex[:10]}@example.com"


def _sil(owner):
    conn = psycopg2.connect(TEST_DB)
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM schedules WHERE owner = %s", (owner,))
    conn.close()


def test_surumlu_okuma_tek_sorgu_ve_islem_acmaz(monkeypatch):
    # 28 Kasım 2026 (A0): ay okuması BEGIN + 3 SELECT + ROLLBACK = 5 tur gidiyordu
    # (canlıda ~0,74 sn). Kayıt, nöbetler ve sürüm tek sorguda gelmeli.
    import pandas as pd
    assert db.init_db(), db.get_last_error()
    owner = _uzman_sahibi()
    frame = pd.DataFrame(False, index=["Ali", "Ayşe"], columns=["1 Per", "2 Sal"])
    frame.at["Ayşe", "2 Sal"] = True
    try:
        saved = {}
        assert db.save_schedule("Otomatik_2026_10", 2026, 10, ["Ali", "Ayşe"], frame, owner=owner,
                                expected_version=db.FORCE, version_out=saved)
        sorgular = []

        class Sayan(db.RealDictCursor):
            def execute(self, query, *args, **kwargs):
                sorgular.append(query)
                return super().execute(query, *args, **kwargs)

        monkeypatch.setattr(db, "RealDictCursor", Sayan)
        db.begin_run_connection()
        box = {}
        team, schedule, *_ = db.load_schedule("Otomatik_2026_10", 2026, 10, owner=owner, version_out=box,
                                              raise_on_error=True)
        assert len(sorgular) == 1
        assert team == ["Ali", "Ayşe"] and list(schedule.index[schedule["2 Sal"]]) == ["Ayşe"]
        # Sürüm, kaydetmenin verdiğiyle ve ayrı sürüm okumasıyla aynı.
        assert box["version"] == saved["version"] == db.get_schedule_version("Otomatik_2026_10", 2026, 10, owner=owner)
        conn = db._connect()
        try:
            assert _status(conn) == psycopg2.extensions.TRANSACTION_STATUS_IDLE   # işlem açık kalmadı
            with conn.cursor() as cur:
                cur.execute("SELECT current_setting('transaction_isolation'), current_setting('transaction_read_only')")
                assert cur.fetchone() == ("read committed", "off")
        finally:
            conn.close()
    finally:
        _sil(owner)


def test_paylasilan_baglantida_yarida_kalan_kayit_hicbir_sey_yazmaz(monkeypatch):
    import pandas as pd
    assert db.init_db(), db.get_last_error()
    owner = _uzman_sahibi()
    frame = pd.DataFrame(False, index=["Ali", "Ayşe"], columns=["1 Per"])
    frame.at["Ali", "1 Per"] = True
    try:
        assert db.save_schedule("Otomatik_2026_10", 2026, 10, ["Ali", "Ayşe"], frame, owner=owner, expected_version=db.FORCE)
        db.begin_run_connection()

        def boom(*a, **k):                       # eski satırlar silindikten sonra hata
            raise psycopg2.OperationalError("yarıda koptu")

        monkeypatch.setattr(db, "execute_values", boom)
        other = frame.copy()
        other.at["Ali", "1 Per"], other.at["Ayşe", "1 Per"] = False, True
        assert db.save_schedule("Otomatik_2026_10", 2026, 10, ["Ali", "Ayşe"], other, owner=owner, expected_version=db.FORCE) is False
        monkeypatch.undo()
        monkeypatch.setenv("DATABASE_URL", TEST_DB)
        db.end_run_connection()
        _, saved, *_ = db.load_schedule("Otomatik_2026_10", 2026, 10, owner=owner)
        assert list(saved.index[saved["1 Per"]]) == ["Ali"]      # eski kayıt olduğu gibi
    finally:
        _sil(owner)


def test_olcumde_okuma_adi_ic_yardimci_degil_disaridan_cagrilan_fonksiyondur():
    db.begin_run_connection()
    db.list_team_requests("olcum-test@example.com")             # _rows / _with_schema_repair içinden açar
    assert [name for name, _ in db.end_run_connection()["reads"]] == ["list_team_requests"]


def test_paylasim_linki_ve_onceki_aylar_tek_sorgu(monkeypatch):
    # 28 Kasım 2026 (A0): ikisi de açılışta iki sorgu (iki tur) gidiyordu.
    import pandas as pd
    assert db.init_db(), db.get_last_error()
    owner = _uzman_sahibi()
    frame = pd.DataFrame(False, index=["Ali", "Ayşe"], columns=["1 Per", "2 Cum"])
    frame.at["Ayşe", "2 Cum"] = True
    try:
        assert db.save_schedule("Otomatik_2026_10", 2026, 10, ["Ali", "Ayşe"], frame, owner=owner,
                                pref_df=pd.DataFrame(0, index=frame.index, columns=frame.columns),
                                expected_version=db.FORCE)
        token = db.create_share_link(owner, 0, 0)
        assert db.set_month_published(owner, 2026, 10, True)
        sorgular = []

        class Sayan(db.RealDictCursor):
            def execute(self, query, *args, **kwargs):
                sorgular.append(query)
                return super().execute(query, *args, **kwargs)

        monkeypatch.setattr(db, "RealDictCursor", Sayan)
        db.begin_run_connection()
        published = set()
        assert db.get_share_link(owner, 0, 0, published) == token
        assert published == {(2026, 10)}
        assert len(sorgular) == 1
        assert db.get_share_link(owner + ".yok", 0, 0, set()) is None

        sorgular.clear()
        loaded, prefs = db.load_auto_saved_assignments([(2026, 10), (2026, 9)], owner=owner, include_preferences=True)
        assert len(sorgular) == 1
        assert set(loaded) == {(2026, 10)} and set(prefs) == {(2026, 10)}
        assert list(loaded[(2026, 10)].index) == ["Ali", "Ayşe"]
        assert loaded[(2026, 10)].at["Ayşe", "2 Cum"] and not loaded[(2026, 10)].at["Ali", "2 Cum"]
        assert prefs[(2026, 10)]
    finally:
        db.delete_all_share_links(owner)
        conn = psycopg2.connect(TEST_DB)
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM published_months WHERE owner = %s", (owner,))
        conn.close()
        _sil(owner)


# --- Yarıda kesilen çalışmanın bağlantısı (9 Aralık 2026, K10) ---
# Açılışta tarayıcı deposu bileşeni yanıt verince ilk çalışma yarıda kesilir ve
# aynı iş parçacığında yeniden başlar. Boştaki bağlantı kapatılıp yenisi açılıyordu
# (canlıda ~1 sn). Yalnız boşta ve işlem dışı bağlantı devredilir; biten çalışma
# yine kapatır, boşta kalma süresi (5 sn) aynen geçerli.

def test_yarida_kesilen_calismanin_bosta_baglantisi_yeni_calismaya_devredilir():
    db.begin_run_connection()
    first = db._connect()
    pid = _backend_pid(first)
    first.close()                                  # okuma bitti; sonra çalışma kesildi
    db.begin_run_connection()                      # aynı iş parçacığında yeni çalışma
    second = db._connect()
    try:
        assert second is first and not first.closed and _backend_pid(second) == pid
    finally:
        second.close()
    olcum = db.end_run_connection()
    assert olcum["connect_ms"] == [] and olcum["uses"] == 1   # yeni bağlantı açılmadı
    assert first.closed                                        # biten çalışma kapatır


def test_islem_icinde_kalan_baglanti_devredilmez():
    db.begin_run_connection()
    first = db._connect()
    with first.cursor() as cur:
        cur.execute("BEGIN")
        cur.execute("SELECT 1")
    first.close()
    db.begin_run_connection()
    assert first.closed                           # yarım işlem yeni çalışmaya taşınmaz
    second = db._connect()
    try:
        assert second is not first
    finally:
        second.close()


def test_kullanimdaki_baglanti_devredilmez():
    db.begin_run_connection()
    first = db._connect()                          # close() çağrılmadan çalışma kesildi
    db.begin_run_connection()
    second = db._connect()
    try:
        assert second is not first
    finally:
        second.close()
        first.close()
