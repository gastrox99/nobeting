# -*- coding: utf-8 -*-
import os
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
import pandas as pd
from io import StringIO
import json
import re
import hashlib
import inspect
import threading
import time
import traceback
from datetime import date, datetime, timedelta, timezone

from nobet_kalicilik import otomatik_kayit_adi

_last_error = None

# Yalnızca bunlar "veritabanı hatası" sayılır; geri kalanı (TypeError vb.) bir
# kod hatasıdır ve "veritabanına yazılamıyor" diye gizlenmeden yukarı iletilir.
_DB_ERRORS = (psycopg2.Error, OSError)

# Sürüm denetimi olmadan yazmak için açıkça verilen değer (yedekten geri yükleme,
# test verisi). ``None`` artık "denetleme" değil, "sürüm bilinmiyor" demektir.
FORCE = "!force"
_MISSING = object()


def _database_url():
    """Read the URL at connect time, not at import time.

    On Streamlit Cloud the value comes from the app's Secrets; reading it on
    every connect means a newly added DATABASE_URL works without a stale
    module-level copy.
    """
    url = os.getenv('DATABASE_URL')
    if url:
        return url
    try:
        import streamlit as st
        url = st.secrets.get('DATABASE_URL')
    except Exception:
        url = None
    return url or None


def is_database_configured():
    """True when a DATABASE_URL is set (reachable or not)."""
    return bool(_database_url())


# Neon uykudan uyanırken ilk bağlantı düşebiliyor; bağlantı hatasında bu kadar
# bekleyip bir kez daha denenir (testler kısaltır).
CONNECT_RETRY_DELAY = 1.0


def _open(**kwargs):
    """Yeni bağlantı açar; bağlantı hatasında (OperationalError) bir kez yeniden dener."""
    try:
        return psycopg2.connect(_database_url(), connect_timeout=10, **kwargs)
    except psycopg2.OperationalError as exc:
        _log_error("Connect (yeniden deneniyor)", exc)
        time.sleep(CONNECT_RETRY_DELAY)
        return psycopg2.connect(_database_url(), connect_timeout=10, **kwargs)


# --- Bir sayfa çalışması içinde tek bağlantı (havuz değil) ---
# Canlıda her yeni bağlantı ~1 sn sürüyor (şifreleme + parola, uzak bölge). Sayfa
# çalışması begin_run_connection() ile başlarsa o iş parçacığındaki okumalar aynı
# bağlantıyı kullanır; end_run_connection() ya da RUN_CONNECTION_IDLE_SECONDS boşta
# kalınca kapanır. Çalışmalar arasında açık bağlantı kalmaz (Neon uyuyunca açık
# kalan bağlantı bozuluyordu); tek istisna, yarıda kesilen çalışmanın boştaki
# bağlantısının hemen ardından aynı iş parçacığında başlayan çalışmaya geçmesi.
# Hata veren bağlantı atılır, sonraki okuma yenisini açar.
RUN_CONNECTION_IDLE_SECONDS = 5
_run_lock = threading.Lock()
_run_conns = {}  # iş parçacığı -> {"conn", "in_use", "last_used"}
_run_closer = None


class _RunConnection(psycopg2.extensions.connection):
    def close(self):
        with _run_lock:
            entry = _run_conns.get(threading.get_ident())
            shared = entry is not None and entry["conn"] is self
        if shared and not self.closed:
            try:
                # Okuma işlemi açık kalmasın; bir okumanın oturum ayarı sonrakine geçmesin.
                # İşlem yoksa rollback ağa gitmez; ayar değişmediyse set_session çağrılmaz.
                self.rollback()
                if self.isolation_level is not None or self.readonly is not None:
                    self.set_session(isolation_level="DEFAULT", readonly="DEFAULT")
                self.autocommit = True
                with _run_lock:
                    entry["in_use"], entry["last_used"] = False, time.monotonic()
                    _count_use(entry, entry["last_used"])
                return
            except psycopg2.Error:
                pass
        if shared:
            with _run_lock:
                entry["conn"], entry["in_use"] = None, False
                _count_use(entry, time.monotonic())
        super().close()


def _count_use(entry, now):
    """Biten okumanın süresini ölçüme ekler (_run_lock tutulurken çağrılır)."""
    entry["db_seconds"] += now - entry["since"]
    entry["reads"].append((entry["name"], round((now - entry["since"]) * 1000)))


def _caller_name():
    """_connect'i çağıran db fonksiyonunun adı; iç yardımcılar (_rows gibi) atlanır."""
    frame = inspect.currentframe().f_back.f_back
    for _ in range(4):
        if frame.f_back is None or not frame.f_code.co_name.startswith("_"):
            break
        frame = frame.f_back
    return frame.f_code.co_name


def _close_quietly(conn):
    if conn is not None:
        try:
            psycopg2.extensions.connection.close(conn)
        except Exception:  # kapanırken hata: bağlantı zaten kullanılmıyor
            pass


def _run_closer_loop():
    """Boşta kalan bağlantıyı kapatır; iş parçacığı bitmiş çalışmayı listeden çıkarır."""
    global _run_closer
    while True:
        time.sleep(1)
        now = time.monotonic()
        conns = []
        with _run_lock:
            alive = {_t.ident for _t in threading.enumerate()}
            for _tid, _e in list(_run_conns.items()):
                if _e["in_use"] and _tid in alive:
                    continue
                if _tid not in alive or now - _e["last_used"] > RUN_CONNECTION_IDLE_SECONDS:
                    conns.append(_e["conn"])
                    _e["conn"] = None
                if _tid not in alive:
                    del _run_conns[_tid]
            if not _run_conns:
                _run_closer = None
        for conn in conns:
            _close_quietly(conn)
        if _run_closer is None:
            return


def begin_run_connection():
    """Bu iş parçacığındaki okumalar bundan sonra tek bağlantıyı paylaşır."""
    global _run_closer
    with _run_lock:
        old = _run_conns.pop(threading.get_ident(), None)
        # Yarıda kesilen çalışmanın (açılışta tarayıcı deposu yanıtı) boştaki bağlantısı
        # yeni çalışmaya geçer; yeniden açmak canlıda ~1 sn. Boşta kalma kuralı aynen geçerli.
        keep, last_used = None, time.monotonic()
        if (old and not old["in_use"] and old["conn"] is not None and not old["conn"].closed
                and old["conn"].info.transaction_status == psycopg2.extensions.TRANSACTION_STATUS_IDLE):
            keep, last_used, old = old["conn"], old["last_used"], None
        _run_conns[threading.get_ident()] = {
            "conn": keep, "in_use": False, "last_used": last_used,
            # Ölçüm (uygulama kayıtlarına yazılır): çalışma başı, veritabanında geçen süre, okuma sayısı, bağlantı açma süreleri.
            "started": time.monotonic(), "since": 0.0, "db_seconds": 0.0, "uses": 0, "connect_ms": [],
            "name": "", "reads": [],  # okuma başına (fonksiyon adı, ms)
        }
        if _run_closer is None:
            _run_closer = threading.Thread(target=_run_closer_loop, name="db-run-closer", daemon=True)
            _run_closer.start()
    _close_quietly(old and old["conn"])


def end_run_connection():
    """Sayfa çalışması bitti: paylaşılan bağlantı kapanır.

    Ölçümü döner: {"page_seconds", "db_seconds", "uses", "connect_ms", "reads"}; çalışma başlamadıysa None."""
    with _run_lock:
        old = _run_conns.pop(threading.get_ident(), None)
    _close_quietly(old and old["conn"])
    if old is None:
        return None
    return {
        "page_seconds": time.monotonic() - old["started"], "db_seconds": old["db_seconds"],
        "uses": old["uses"], "connect_ms": old["connect_ms"], "reads": old["reads"],
    }


def _connect():
    """Bağlantı verir; çağıran işi bitince ``close()`` der.

    Havuz yok. Sayfa çalışması begin_run_connection() dediyse aynı çalışmadaki
    okumalar tek bağlantıyı paylaşır (``close()`` onu açık bırakır); iç içe
    çağrı ya da paylaşım yoksa her çağrı kendi bağlantısını açar.
    """
    tid = threading.get_ident()
    with _run_lock:
        entry = _run_conns.get(tid)
        claim = entry is not None and not entry["in_use"]
        if claim:
            entry["in_use"], entry["since"] = True, time.monotonic()
            entry["uses"] += 1
            entry["name"] = _caller_name()
            if entry["conn"] is not None and not entry["conn"].closed:
                return entry["conn"]
    if not claim:
        return _open()
    try:
        conn = _open(connection_factory=_RunConnection)
        # Okuma tek tur gitsin (BEGIN/ROLLBACK yok). Yazmalar ``with conn:`` ile
        # yine tek işlemde: psycopg2 2.9'dan beri autocommit'te de BEGIN/COMMIT gönderir.
        conn.autocommit = True
    except Exception:
        with _run_lock:
            entry["in_use"] = False
            _count_use(entry, time.monotonic())
        raise
    with _run_lock:
        entry["connect_ms"].append(round((time.monotonic() - entry["since"]) * 1000))
        if _run_conns.get(tid) is entry:
            entry["conn"] = conn
    # Bu arada çalışma bittiyse bağlantı listede yoktur; close() onu gerçekten kapatır.
    return conn


def ping_db():
    """Uyandırma bağlantısı: veritabanına şu an ulaşılabiliyorsa True.

    Bağlantının açılması (parola doğrulaması veritabanında yapılır) ulaşıldığını
    gösterir; ayrıca sorgu gönderilmez (açılışta bir gidiş-dönüş az)."""
    conn = None
    try:
        conn = _connect()
        return True
    except _DB_ERRORS as e:
        _log_error("Ping", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def _describe_error(exc):
    """One-line, password-free reason for the UI."""
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    message = re.sub(r'(://[^:/@\s]+):[^@\s]+@', r'\1:***@', message)
    message = re.sub(r'(?i)(password\s*=\s*)\S+', r'\1***', message)
    return message[:200]


def _log_error(action, exc):
    """Sunucu günlüğüne şifresiz hata satırı yazar; Ayarlar'daki «Son hatalar» için tabloya da koyar."""
    print(f"{action} error: {_describe_error(exc)}")
    _record_error(action, exc)


def log_unexpected(action, exc):
    """Kod hatasının tam izini (şifresiz) sunucu günlüğüne yazar."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print(f"{action} beklenmeyen hata (sürüm {_code_version()}):\n"
          + re.sub(r'(://[^:/@\s]+):[^@\s]+@', r'\1:***@', text))
    _record_error(action, exc)


# Ayarlar > «Son hatalar» yalnızca bu kadar en yeni hatayı gösterir.
ERROR_LOG_KEEP = 20


def _record_error(action, exc):
    """Hatayı error_log tablosuna yazar, en yeni ERROR_LOG_KEEP kaydı tutar.

    Yalnızca günlüğe yardımcıdır: yazamazsa sessizce vazgeçer (asıl işlem bozulmaz,
    hata kaydı hata üretmez). Bağlantı hataları yazılmaz; veritabanına zaten ulaşılamıyor.
    """
    if isinstance(exc, psycopg2.OperationalError) or not _database_url():
        return
    conn = None
    try:
        conn = psycopg2.connect(_database_url(), connect_timeout=3)
        with conn, conn.cursor() as cur:
            # Aynı hata 10 dakika içinde tekrar gelirse yeniden yazılmaz (sayfa her
            # yenilenince aynı satır 20 kaydı doldurmasın).
            text = f"{type(exc).__name__}: {_describe_error(exc)}"
            cur.execute(
                "INSERT INTO error_log (created_tr, version, action, message) "
                "SELECT to_char(now() AT TIME ZONE 'Europe/Istanbul', 'YYYY-MM-DD HH24:MI'), %s, %s, %s "
                "WHERE NOT EXISTS (SELECT 1 FROM error_log WHERE action = %s AND message = %s "
                "AND created_at > now() - interval '10 minutes')",
                (_code_version()[:80], str(action)[:120], text, str(action)[:120], text),
            )
            cur.execute(
                "DELETE FROM error_log WHERE id NOT IN (SELECT id FROM error_log ORDER BY id DESC LIMIT %s)",
                (ERROR_LOG_KEEP,),
            )
    except Exception:  # hata kaydı yazılamadıysa yapılacak bir şey yok
        pass
    finally:
        if conn is not None:
            conn.close()


def list_recent_errors():
    """Son hatalar, yeniden eskiye; veritabanından okunamazsa None."""
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT created_tr, version, action, message FROM error_log ORDER BY id DESC LIMIT %s",
                (ERROR_LOG_KEEP,),
            )
            return [dict(row) for row in cur.fetchall()]
    except _DB_ERRORS as e:
        print(f"Son hatalar okunamadı: {_describe_error(e)}")
        return None
    finally:
        if conn is not None:
            conn.close()


def _code_version():
    """Diskteki kodun kısa etiketi (nobet_tazele.py); günlükte hangi kodla hata alındığı görünsün."""
    try:
        from nobet_tazele import code_version
        return code_version()
    except Exception:  # sürüm okunamazsa hata kaydı yine yazılsın
        return "?"


def get_last_error():
    """Why the last init_db() failed, or None."""
    return _last_error


# init_db aynı anda birden çok oturumda çalışınca CREATE TABLE IF NOT EXISTS
# "duplicate key ... pg_type" ile düşebiliyordu; hazırlık bu kilitle sıraya girer.
_INIT_LOCK_KEY = 7_160_455_243_001


def init_db():
    """Initialize database schema"""
    global _last_error
    conn = None
    if not _database_url():
        _last_error = "DATABASE_URL tanımlı değil (Streamlit Secrets'a ekleyin)"
        return False
    try:
        conn = _connect()
        with conn:  # auto-commit on success, rollback on exception
            with conn.cursor() as cur:
                cur.execute('SELECT pg_advisory_xact_lock(%s)', (_INIT_LOCK_KEY,))
                # Create schedules table
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS schedules (
                        id SERIAL PRIMARY KEY,
                        name VARCHAR(255) NOT NULL,
                        year INT NOT NULL,
                        month INT NOT NULL,
                        team_members TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(name, year, month)
                    )
                ''')

                # Create schedule_data table
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS schedule_data (
                        id SERIAL PRIMARY KEY,
                        schedule_id INT NOT NULL REFERENCES schedules(id) ON DELETE CASCADE,
                        person VARCHAR(255) NOT NULL,
                        day_col VARCHAR(50) NOT NULL,
                        assigned BOOLEAN DEFAULT FALSE,
                        UNIQUE(schedule_id, person, day_col)
                    )
                ''')

                # Add pref_json column if it doesn't exist (safe migration)
                cur.execute('''
                    ALTER TABLE schedules ADD COLUMN IF NOT EXISTS pref_json TEXT
                ''')

                # Add settings_json column if it doesn't exist (safe migration)
                cur.execute('''
                    ALTER TABLE schedules ADD COLUMN IF NOT EXISTS settings_json TEXT
                ''')

                # Add role assignment rows if they don't exist (safe migration)
                cur.execute('''
                    ALTER TABLE schedules ADD COLUMN IF NOT EXISTS rows_liste_json TEXT
                ''')

                # Team list and settings, so a page reload restores them.
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS app_settings (
                        key VARCHAR(320) PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                cur.execute('''
                    ALTER TABLE app_settings ALTER COLUMN key TYPE VARCHAR(320)
                ''')
                # Son kaydı yapan cihaz/oturum: çakışma uyarısında gösterilir.
                cur.execute('ALTER TABLE app_settings ADD COLUMN IF NOT EXISTS writer VARCHAR(200)')
                cur.execute('ALTER TABLE schedules ADD COLUMN IF NOT EXISTS writer VARCHAR(200)')

                # Per-user data (Google login): each schedule belongs to an
                # owner e-mail. '' is the single-user / pre-login data.
                cur.execute('''
                    ALTER TABLE schedules ADD COLUMN IF NOT EXISTS owner VARCHAR(320) NOT NULL DEFAULT ''
                ''')
                cur.execute('''
                    ALTER TABLE schedules DROP CONSTRAINT IF EXISTS schedules_name_year_month_key
                ''')
                cur.execute('''
                    CREATE UNIQUE INDEX IF NOT EXISTS schedules_owner_name_year_month_key
                    ON schedules (owner, name, year, month)
                ''')

                # Read-only share links: one per owner and month. year=0,
                # month=0 is the permanent link that shows every month.
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS share_links (
                        token VARCHAR(64) PRIMARY KEY,
                        owner VARCHAR(320) NOT NULL DEFAULT '',
                        year INT NOT NULL,
                        month INT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (owner, year, month)
                    )
                ''')

                # Ekibe yayınlanan aylar: yayınlanmamış ayın listesi paylaşım
                # bağlantısında görünmez. Tablo ilk kurulurken o güne dek paylaşılan
                # aylar yayınlanmış sayılır; mevcut bağlantılar bozulmaz.
                cur.execute("SELECT to_regclass('published_months') IS NULL")
                _first_published = cur.fetchone()[0]
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS published_months (
                        owner VARCHAR(320) NOT NULL DEFAULT '',
                        year INT NOT NULL,
                        month INT NOT NULL,
                        published_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (owner, year, month)
                    )
                ''')
                if _first_published:
                    cur.execute('''
                        INSERT INTO published_months (owner, year, month)
                        SELECT DISTINCT s.owner, s.year, s.month FROM schedules AS s
                        WHERE s.name LIKE 'Otomatik\\_%'
                    ''')

                cur.execute("""
                    CREATE TABLE IF NOT EXISTS schedule_history (
                        id BIGSERIAL PRIMARY KEY, schedule_id INT NOT NULL REFERENCES schedules(id) ON DELETE CASCADE,
                        changed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                        actor TEXT NOT NULL, digest TEXT NOT NULL, payload JSONB NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS history_lookup ON schedule_history(schedule_id,id DESC);
                    ALTER TABLE published_months ADD COLUMN IF NOT EXISTS snapshot JSONB;
                    ALTER TABLE published_months ADD COLUMN IF NOT EXISTS receipts JSONB;
                    CREATE TABLE IF NOT EXISTS calendar_feeds (
                        owner TEXT NOT NULL, person TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
                        binding TEXT NOT NULL, id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY
                    );
                    -- Eski bağlantıların özetlerini koru, kişi başına tek kayıt sınırını kaldır.
                    DO $migration$
                    BEGIN
                        IF NOT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid='calendar_feeds'::regclass
                                       AND attname='id' AND NOT attisdropped) THEN
                            ALTER TABLE calendar_feeds DROP CONSTRAINT calendar_feeds_pkey;
                            ALTER TABLE calendar_feeds ADD COLUMN id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY;
                        END IF;
                    END $migration$;
                    CREATE INDEX IF NOT EXISTS calendar_feed_person ON calendar_feeds(owner, person);
                    ALTER TABLE published_months ADD COLUMN IF NOT EXISTS swap_offer JSONB;
                    CREATE TABLE IF NOT EXISTS request_windows (
                        owner TEXT NOT NULL, year INT NOT NULL, month INT NOT NULL,
                        first_day DATE NOT NULL, last_day DATE NOT NULL,
                        CHECK (first_day <= last_day), PRIMARY KEY (owner, year, month)
                    );
                    CREATE TABLE IF NOT EXISTS drive_health (
                        owner TEXT PRIMARY KEY, sent_at TIMESTAMPTZ NOT NULL, source_tr TEXT NOT NULL
                    )
                """)
                # Bir kez, taslak düzenlenmeden önce eski yayınları ve ilk sürümü dondur.
                cur.execute(f"""
                    INSERT INTO schedule_history(schedule_id, actor, digest, payload)
                    SELECT s.id, 'İlk kayıt', {_SCHEDULE_CONTENT_EXPR}, {_PAYLOAD}
                    FROM schedules s WHERE NOT EXISTS
                      (SELECT 1 FROM schedule_history h WHERE h.schedule_id=s.id)
                """)
                cur.execute("""
                    UPDATE published_months p SET snapshot=(
                        SELECT h.payload FROM schedules s JOIN schedule_history h ON h.schedule_id=s.id
                        WHERE s.owner=p.owner AND s.year=p.year AND s.month=p.month
                          AND s.name='Otomatik_' || s.year || '_' || lpad(s.month::text,2,'0')
                        ORDER BY h.id DESC LIMIT 1)
                    WHERE p.snapshot IS NULL
                """)

                # Uygulamada saklanan yedekler: her ay için tek yedek (Yedekle
                # tuşu) ve geri yüklemeden önceki hâlin tek kopyası (year=0).
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS backup_snapshots (
                        id SERIAL PRIMARY KEY,
                        owner VARCHAR(320) NOT NULL DEFAULT '',
                        year INTEGER NOT NULL,
                        month INTEGER NOT NULL,
                        created_tr VARCHAR(16) NOT NULL,
                        reason VARCHAR(40) NOT NULL,
                        summary VARCHAR(255) NOT NULL,
                        data TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                cur.execute('''
                    CREATE INDEX IF NOT EXISTS backup_snapshots_owner_idx
                    ON backup_snapshots (owner, reason, year, month)
                ''')

                # Paylaşım linkinden gelen ekip talepleri: kişi başına ayda tek
                # bekleyen talep (yeniden gönderilen eskisinin yerine geçer).
                # Liste sahibi onaylayınca ya da reddedince silinmez, durumu
                # yazılır ('approved'/'rejected'); ekip üyesi sonucu linkte görür.
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS team_requests (
                        id SERIAL PRIMARY KEY,
                        owner VARCHAR(320) NOT NULL DEFAULT '',
                        year INTEGER NOT NULL,
                        month INTEGER NOT NULL,
                        person VARCHAR(255) NOT NULL,
                        days_json TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (owner, year, month, person)
                    )
                ''')
                cur.execute('''
                    ALTER TABLE team_requests
                    ADD COLUMN IF NOT EXISTS status VARCHAR(16) NOT NULL DEFAULT 'pending'
                ''')
                cur.execute('ALTER TABLE team_requests ADD COLUMN IF NOT EXISTS decided_at TIMESTAMP')

                # Diğer ekibin (uzman) o aya ait listesi: Dışa aktar > «Uzman listesi ile
                # birleştir»e yüklenen Excel'in okunan günleri; ayda tek liste.
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS uzman_lists (
                        owner VARCHAR(320) NOT NULL DEFAULT '',
                        year INTEGER NOT NULL,
                        month INTEGER NOT NULL,
                        file_name VARCHAR(255) NOT NULL,
                        days_json TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (owner, year, month)
                    )
                ''')

                # Ayarlar > «Son hatalar»: en yeni 20 hata (sunucu günlüğü kısa sürede siliniyor).
                cur.execute('''
                    CREATE TABLE IF NOT EXISTS error_log (
                        id SERIAL PRIMARY KEY,
                        created_tr VARCHAR(16) NOT NULL,
                        version VARCHAR(80) NOT NULL DEFAULT '',
                        action VARCHAR(120) NOT NULL,
                        message TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
        _last_error = None
        return True
    except Exception as e:
        _log_error("Database init", e)
        _last_error = _describe_error(e)
        return False
    finally:
        if conn is not None:
            conn.close()

# init_db'nin içeriğinden türeyen sürüm: tablo eklenince değişir. Uygulama
# veritabanını sunucu başına bir kez hazırlıyor; Streamlit Cloud yeni kodu
# sunucuyu yeniden başlatmadan çekince yeni tablo kurulmuyordu (ekip
# talepleri "kaydedilemedi" hatası). Sürüm değişince hazırlık yeniden çalışır.
try:
    SCHEMA_VERSION = hashlib.sha1(inspect.getsource(init_db).encode("utf-8")).hexdigest()[:12]
except (OSError, TypeError):
    SCHEMA_VERSION = "bilinmiyor"


# Şema hazırlığı ya da uyandırma başarısız olan oturum bu kadar saniye sonra yeniden dener.
DB_RETRY_SECONDS = 30


def prepare_schema(shared, session, schema_version, init_fn=None, error_fn=None, now=None, retry_after=None, ping_fn=None):
    """Şemayı sunucu başına bir kez hazırlar; bu oturum veritabanını kullanabiliyorsa True.

    ``shared`` sunucudaki tüm oturumların ortak sözlüğü, ``session`` bu oturumun
    durumu. Başarı bayrağı yalnızca True yönünde değişir: geç biten başka bir
    oturumun hatası, hazırlanmış şemayı "hazır değil" yapamaz. Başarısız olan
    oturum ``retry_after`` saniye sonra yeniden dener (eskiden oturum boyunca
    denemiyordu).

    Şema zaten hazırsa yeni oturum önce ``ping_fn`` ile tek bir uyandırma
    bağlantısı açar (Neon uyuyor olabilir). Ulaşılamazsa False döner ve
    ``session["_db_unreachable"]`` True olur: çağıran diğer okumaları atlar
    (her biri ayrı ayrı zaman aşımı beklemesin). Yeniden deneme aynı süreyle.
    """
    init_fn = init_fn or init_db
    error_fn = error_fn or get_last_error
    now = time.time() if now is None else now
    retry_after = DB_RETRY_SECONDS if retry_after is None else retry_after
    if shared.get("ready"):
        if ping_fn is None or session.get("_db_awake"):
            return True
        tried = session.get("_db_wake_attempted")
        if isinstance(tried, (int, float)) and now - tried < retry_after:
            return False
        session["_db_wake_attempted"] = now
        awake = bool(ping_fn())
        session["_db_awake"] = awake
        session["_db_unreachable"] = not awake
        return awake
    attempted = session.get("_db_init_attempted")
    if isinstance(attempted, tuple) and attempted[0] == schema_version and now - attempted[1] < retry_after:
        return False
    session["_db_init_attempted"] = (schema_version, now)
    if init_fn():
        shared["ready"] = True
        shared["error"] = None
        # Hazırlık bu oturumda bağlandı: ayrıca uyandırmaya gerek yok.
        session["_db_awake"] = True
        session["_db_unreachable"] = False
    elif not shared.get("ready"):
        # Bu sırada başka bir oturum hazırlığı bitirdiyse hatası bayrağı ezmesin.
        shared["error"] = error_fn()
    return bool(shared.get("ready"))


def _is_missing_schema(exc):
    return isinstance(exc, (psycopg2.errors.UndefinedTable, psycopg2.errors.UndefinedColumn))


def _with_schema_repair(action, run):
    """run() tablo/sütun eksik diye düşerse şemayı kurup bir kez daha dener."""
    try:
        return run()
    except Exception as e:
        if not _is_missing_schema(e):
            raise
        _log_error(f"{action} (şema eksik, kuruluyor)", e)
        if not init_db():
            raise
        return run()


def settings_key(owner=""):
    """app_settings row key for a user ('' = single-user mode)."""
    return f"user:{owner}" if owner else "default"


class CorruptRecord(Exception):
    """Kaydın bir bölümü okunamıyor (bozuk JSON ya da beklenmeyen biçim).

    ``fields``: okunamayan alanlar (ör. ["pref_json"], ayarlar için ["app_settings"]).
    Sessizce boş sayılsaydı ilk kayıt boş hâlini yazar, veri kalıcı olarak giderdi.
    """

    def __init__(self, fields):
        super().__init__(", ".join(fields) + " çözümlenemedi")
        self.fields = list(fields)


def _report_corrupt(fields, corrupt_out, raise_on_error, what):
    """Bozuk alanları bildirir: ``corrupt_out`` listesine ekler ya da ``CorruptRecord``.

    ``corrupt_out`` verilmişse sağlam kısımlar normal döner (çağıran bozuk alanı
    gösterir ve o kaydın üzerine yazmaz). Yalnızca ``raise_on_error`` ise istisna
    yükseltilir; ikisi de yoksa (paylaşım sayfası) alan eskisi gibi boş sayılır.
    """
    if not fields:
        return
    _log_error(what, CorruptRecord(fields))
    if corrupt_out is not None:
        corrupt_out.extend(fields)
    elif raise_on_error:
        raise CorruptRecord(fields)


class VersionUnknown(Exception):
    """Kaydın bu oturumdaki sürümü bilinmiyor (okunamadı): denetimsiz yazılmaz."""


def _check_expected(expected_version, what):
    if expected_version is _MISSING:
        raise TypeError(f"{what}: expected_version zorunlu (denetimsiz yazma için db.FORCE)")
    if expected_version is None:
        raise VersionUnknown(what)


# Kayıt bir kilidi en fazla bu kadar bekler: işlemin ortasında ölen bir istemci
# (deploy sırasında kapanan sunucu) kilidi tutarsa kayıt takılmaz, temiz bir
# "yazılamıyor" hatasına döner.
LOCK_TIMEOUT = "8s"


def _lock_key(cur, *parts):
    """Aynı kayda yazan işlemleri sıraya sokar (satır yokken FOR UPDATE kilitlemez)."""
    # Tek gidiş-dönüş: iki komut aynı istekte gider.
    cur.execute("SET LOCAL lock_timeout = %s; SELECT pg_advisory_xact_lock(hashtext(%s))",
                (LOCK_TIMEOUT, "/".join(str(p) for p in parts)))


# Biten ay bu kadar gün sonra kendiliğinden kilitlenir; kilit "açık aylar" listesiyle kalkar.
LOCK_GRACE_DAYS = 5


class MonthLocked(Exception):
    """Ay kilitli (bitmesinden ``LOCK_GRACE_DAYS`` gün geçti, kullanıcı açmadı); yazılmadı."""

    def __init__(self, year, month):
        super().__init__(f"{year}-{month:02d}")
        self.year = year
        self.month = month


def _today():
    return datetime.now(timezone(timedelta(hours=3))).date()


def month_is_locked(year, month, open_months, today=None):
    """Ay bitiminden ``LOCK_GRACE_DAYS`` gün geçtiyse ve ayın anahtarı ("2026-09") açık aylarda yoksa True."""
    today = today or _today()
    next_first = date(year + (month == 12), month % 12 + 1, 1)
    if today < next_first + timedelta(days=LOCK_GRACE_DAYS):
        return False
    return f"{int(year):04d}-{int(month):02d}" not in (open_months or [])


def _open_months(cur, owner):
    """Kayıtlı ayarlardaki açık aylar (okunamazsa boş: kilitli kalır)."""
    cur.execute("SELECT value FROM app_settings WHERE key = %s", (settings_key(owner),))
    row = cur.fetchone()
    try:
        months = json.loads(row[0]).get("open_months") if row else None
    except (TypeError, ValueError, AttributeError):
        return []
    return months if isinstance(months, list) else []


class SaveConflict(Exception):
    """Kayıt başka bir oturumda (ör. telefon) bu oturum okuduktan sonra değişmiş.

    ``writer`` ve ``saved_at``: kaydı son yapan cihaz/oturum ve zamanı (biliniyorsa).
    """

    def __init__(self, name, writer=None, saved_at=None):
        super().__init__(name)
        self.writer = writer
        self.saved_at = saved_at


def _version_text(moment):
    """Eski sürüm biçimi (son değişiklik zamanı); açık oturumlar bunu tutuyor olabilir."""
    return moment.isoformat() if moment is not None else ""


# Sürüm, kaydın içeriğinin özetidir ("h:..."), zamanı değil. Böylece başka bir
# oturum (ör. güncellemeden sonra yeniden çalışan telefon sekmesi) aynı içeriği
# yeniden yazınca sahte "başka yerde değiştirilmiş" uyarısı çıkmaz; içerik
# gerçekten değiştiyse yine durdurulur.
_SCHEDULE_CONTENT_EXPR = '''md5(concat_ws(chr(29),
        s.team_members, coalesce(s.pref_json, '-'), coalesce(s.settings_json, '-'),
        coalesce(s.rows_liste_json, '-'),
        coalesce((
            SELECT string_agg(d.person || chr(31) || d.day_col || chr(31) || d.assigned::text, chr(30)
                              ORDER BY d.person, d.day_col)
            FROM schedule_data AS d WHERE d.schedule_id = s.id
        ), '-')
    ))'''
_SCHEDULE_CONTENT_SQL = f'''
    SELECT {_SCHEDULE_CONTENT_EXPR}
    FROM schedules AS s WHERE s.id = %s
'''  # nosec B608 - sabit ifade, değer parametreli


_PAYLOAD = """jsonb_build_object('team_members',s.team_members, 'pref_json',s.pref_json,
    'settings_json',s.settings_json, 'rows_liste_json',s.rows_liste_json,
    'data_rows',coalesce((SELECT jsonb_agg(jsonb_build_array(d.person,d.day_col,d.assigned) ORDER BY d.id)
                 FROM schedule_data d WHERE d.schedule_id=s.id), '[]'::jsonb))"""


HISTORY_KEEP = 50   # ay başına saklanan taslak sürümü; eskiler aynı sorguda silinir


def _record_history(cur, schedule_id, writer):
    # Aynı içerik ikinci bir sürüm oluşturmaz. Sürüm hesabıyla aynı ağ turu.
    cur.execute(f"""
        WITH current_row AS MATERIALIZED (
            SELECT s.id, {_SCHEDULE_CONTENT_EXPR} digest, {_PAYLOAD} payload
            FROM schedules s WHERE s.id=%s
        ), recorded AS (
            INSERT INTO schedule_history(schedule_id, actor, digest, payload)
            SELECT id, %s, digest, payload FROM current_row r
            WHERE digest IS DISTINCT FROM
                (SELECT h.digest FROM schedule_history h WHERE h.schedule_id=r.id ORDER BY h.id DESC LIMIT 1)
            RETURNING 1
        ), pruned AS (
            -- Yeni satır bu sorguda görünmez: eski satırlardan HISTORY_KEEP-1 tanesi kalır.
            DELETE FROM schedule_history WHERE schedule_id=%s AND EXISTS (SELECT 1 FROM recorded)
              AND id <= (SELECT h.id FROM schedule_history h WHERE h.schedule_id=%s
                         ORDER BY h.id DESC OFFSET %s LIMIT 1)
        ) SELECT digest FROM current_row
    """, (schedule_id, writer or "Kayıt", schedule_id, schedule_id, max(HISTORY_KEEP - 1, 0)))
    return f"h:{cur.fetchone()[0]}"


def _metadata(query, args):
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(query, args)
            return cur.fetchall()
    finally:
        conn.close()


def drive_health(owner):
    return _metadata("SELECT sent_at AT TIME ZONE 'Europe/Istanbul',source_tr FROM drive_health WHERE owner=%s", (owner,))


def month_history(owner, year, month, revision=None):
    fields = "h.payload" if revision is not None else "h.id,h.changed_at AT TIME ZONE 'Europe/Istanbul',h.actor"
    return _metadata(f"""SELECT {fields} FROM schedule_history h JOIN schedules s ON s.id=h.schedule_id
        WHERE s.owner=%s AND s.year=%s AND s.month=%s AND s.name=%s
        AND (%s::bigint IS NULL OR h.id=%s) ORDER BY h.id DESC""",
        (owner, year, month, otomatik_kayit_adi(year, month), revision, revision))


def restore_revision(owner, year, month, revision, expected_version, writer):
    row = month_history(owner, year, month, revision)
    if not row:
        return False
    p = row[0][0]
    try:
        team = json.loads(p["team_members"])
    except (TypeError, ValueError):
        team = [v.strip() for v in p["team_members"].split(",") if v.strip()]
    cells = p.get("data_rows") or []
    frame = pd.DataFrame(False, index=team, columns=list(dict.fromkeys(c for _, c, _ in cells)))
    for person, col, value in cells:
        frame.at[person, col] = value
    prefs = pd.DataFrame(json.loads(p["pref_json"])) if p["pref_json"] else None
    return save_schedule(otomatik_kayit_adi(year, month), year, month, team, frame, prefs,
                         json.loads(p["settings_json"] or "null"), json.loads(p["rows_liste_json"] or "null"),
                         owner, expected_version=expected_version, writer=f"#{revision} geri alındı · {writer}"[:200])


def _schedule_content_version(cur, schedule_id):
    cur.execute(_SCHEDULE_CONTENT_SQL, (schedule_id,))
    row = cur.fetchone()
    return f"h:{row[0]}" if row else ""


def _settings_content_version(value):
    return "h:" + hashlib.md5(value.encode("utf-8")).hexdigest()


def get_schedule_version(name, year, month, owner=""):
    """Kaydın içerik sürümü (metin); kayıt yoksa "", okunamazsa None.

    Uygulama sürümü artık ``load_schedule(version_out=...)`` ile içerikle aynı
    okumadan alır; bu fonksiyon testler ve teşhis içindir.
    """
    conn = None
    try:
        conn = _connect()
        with conn.cursor() as cur:
            cur.execute(
                'SELECT id FROM schedules WHERE owner = %s AND name = %s AND year = %s AND month = %s',
                (owner, name, year, month),
            )
            row = cur.fetchone()
            return _schedule_content_version(cur, row[0]) if row else ""
    except _DB_ERRORS as e:
        _log_error("Get schedule version", e)
        return None
    finally:
        if conn is not None:
            conn.close()


def get_settings_version(owner=""):
    """Ekip ve ayarlar kaydının içerik sürümü; kayıt yoksa "", okunamazsa None.

    Uygulama sürümü ``load_app_settings(version_out=...)`` ile alır; bu
    fonksiyon testler ve teşhis içindir.
    """
    conn = None
    try:
        conn = _connect()
        with conn.cursor() as cur:
            cur.execute('SELECT value FROM app_settings WHERE key = %s', (settings_key(owner),))
            row = cur.fetchone()
        return _settings_content_version(row[0]) if row else ""
    except _DB_ERRORS as e:
        _log_error("Get settings version", e)
        return None
    finally:
        if conn is not None:
            conn.close()


def save_schedule(name, year, month, team_members, schedule_df, pref_df=None, settings_dict=None, rows_liste=None, owner="", expected_version=_MISSING, version_out=None, writer=None, approvals=()):
    """Save a schedule to database.

    ``expected_version`` (``get_schedule_version`` çıktısı) verilirse ve kayıt
    bu sürümden sonra değişmişse hiçbir şey yazılmaz ve ``SaveConflict``
    yükseltilir (eski bir sekme yeni değişikliklerin üzerine yazmasın). Kayıttaki
    içerik yazılacak içerikle zaten aynıysa çakışma sayılmaz.
    ``version_out`` bir sözlükse yeni sürüm ``version_out["version"]`` olur.

    ``expected_version`` zorunludur: ``None`` (sürüm okunamadı) ``VersionUnknown``
    yükseltir; denetimsiz yazmak için ``FORCE`` verilir. Bir alan JSON'a
    çevrilemezse hiçbir şey yazılmaz ve hata yukarı iletilir (eskiden alan
    sessizce NULL yazılıyor, tercihler/kilitler siliniyordu).
    Ay kilitliyse (``month_is_locked``) hiçbir şey yazılmaz ve ``MonthLocked`` yükseltilir.
    Veritabanı hatasında False döner; kod hataları yukarı iletilir.
    """
    _check_expected(expected_version, name)
    # Önce serileştir: hata olursa bağlantı açılmadan, hiçbir şey yazılmadan durur.
    team_str = json.dumps(list(team_members))
    pref_json = pref_df.to_json() if pref_df is not None else None
    settings_json_str = json.dumps(settings_dict) if settings_dict is not None else None
    # Serialize the displayed role assignments so manual swaps survive reloads.
    rows_liste_json = json.dumps(rows_liste, ensure_ascii=False) if rows_liste is not None else None
    conn = None
    try:
        conn = _connect()
        with conn:  # auto-commit on success, rollback on exception
            with conn.cursor() as cur:
                _lock_key(cur, "schedules", owner, name, year, month)
                # Süresi dolmamış ay hiç kilitli olamaz: açık aylar yalnız gerekirse okunur.
                if month_is_locked(year, month, []) and month_is_locked(year, month, _open_months(cur, owner)):
                    raise MonthLocked(year, month)
                # Beklenmeyen içerik sürümü; yazılan içerik de buna eşit değilse çakışmadır.
                conflict_version = None
                conflict_by = (None, None)
                if expected_version != FORCE:
                    # Satırı kilitleyip sürümü denetle: aynı anda iki oturum yazmasın.
                    cur.execute(
                        "SELECT id, updated_at, writer, updated_at AT TIME ZONE current_setting('TimeZone') FROM schedules "
                        "WHERE owner = %s AND name = %s AND year = %s AND month = %s FOR UPDATE",
                        (owner, name, year, month),
                    )
                    current = cur.fetchone()
                    current_version = _schedule_content_version(cur, current[0]) if current else ""
                    if expected_version not in (current_version, _version_text(current[1] if current else None)):
                        conflict_version = current_version
                        conflict_by = (current[2], current[3]) if current else (None, None)
                for rid, ry, rm, days in approvals:
                    if (ry, rm) != (year, month):
                        raise SaveConflict(name)
                    cur.execute("""
                        UPDATE team_requests SET status='approved', decided_at=CURRENT_TIMESTAMP
                        WHERE owner=%s AND id=%s AND year=%s AND month=%s
                          AND status='pending' AND days_json::jsonb=%s::jsonb
                    """, (owner, rid, year, month, json.dumps(days)))
                    if cur.rowcount != 1:
                        raise SaveConflict(name)
                # Insert or update schedule
                cur.execute('''
                    INSERT INTO schedules (name, year, month, team_members, pref_json, settings_json, rows_liste_json, owner, updated_at, writer)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, %s)
                    ON CONFLICT (owner, name, year, month) DO UPDATE
                        SET updated_at = CURRENT_TIMESTAMP,
                            team_members = EXCLUDED.team_members,
                            pref_json = EXCLUDED.pref_json,
                            settings_json = EXCLUDED.settings_json,
                            rows_liste_json = EXCLUDED.rows_liste_json,
                            writer = EXCLUDED.writer
                    RETURNING id
                ''', (name, year, month, team_str, pref_json, settings_json_str, rows_liste_json, owner, writer))

                schedule_id = cur.fetchone()[0]

                # Delete old data for this schedule
                cur.execute('DELETE FROM schedule_data WHERE schedule_id = %s', (schedule_id,))

                # Insert schedule data (tek toplu sorgu)
                rows = [
                    (schedule_id, person, col, bool(schedule_df.at[person, col]))
                    for person in schedule_df.index
                    for col in schedule_df.columns
                ]
                if rows:
                    # Tek INSERT: varsayılan sayfa 100 satır, 434 satırda 5 gidiş-dönüş ediyordu.
                    execute_values(cur, '''
                        INSERT INTO schedule_data (schedule_id, person, day_col, assigned)
                        VALUES %s
                    ''', rows, page_size=len(rows))
                saved_version = _record_history(cur, schedule_id, writer)
                if conflict_version is not None and conflict_version != saved_version:
                    # Başka yerde farklı içerik yazılmış: geri al (with conn), üzerine yazma.
                    raise SaveConflict(name, *conflict_by)

        if version_out is not None:
            version_out["version"] = saved_version
        return True
    except _DB_ERRORS as e:
        _log_error("Save schedule", e)
        return False
    finally:
        if conn is not None:
            conn.close()

def _decode_team(raw):
    """Kayıttaki ekip: yeni kayıtlarda JSON listesi, eskilerde virgüllü metin."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return [m.strip() for m in raw.split(',') if m.strip()]


def _own_names(raw_settings):
    """Ayın kaydındaki ``own_names`` (bkz. ``nobet_core.own_alias_names``); okunamazsa boş."""
    try:
        own = json.loads(raw_settings or "null")["own_names"]
    except (ValueError, TypeError, KeyError):
        return {}
    return own if isinstance(own, dict) else {}


def load_schedule(name, year, month, raise_on_error=False, owner="", include_preferences=True,
                  version_out=None, corrupt_out=None, published_only=False):
    """Load a schedule from database.
    Returns (team_members, schedule_df, pref_df, settings_dict, rows_liste).
    pref_df, settings_dict, and rows_liste are None when not saved.

    ``raise_on_error`` is intended for interactive callers that need to
    distinguish a missing schedule from a database failure. The default keeps
    the legacy tuple-on-error behavior for non-interactive callers.
    ``include_preferences=False`` tercih (izin/müsait değil) verisini okumaz;
    yalnızca nöbetlere ihtiyaç duyan paylaşım sayfası için.

    ``version_out`` bir sözlükse içerikle aynı anda (aynı anlık görüntüden)
    okunan sürüm ``version_out["version"]`` olur; kayıt yoksa "" ve önceki en
    yakın kayıtlı ay ``version_out["previous"]`` olur: ((yıl, ay), ekip, own_names) ya da None.

    Okunamayan alan (``pref_json``, ``settings_json``, ``rows_liste_json``):
    ``corrupt_out`` bir listeyse alan adı ona eklenir ve alan ``None`` döner,
    geri kalanı normal okunur; liste yoksa ``raise_on_error`` ile ``CorruptRecord``
    yükseltilir, ikisi de yoksa alan sessizce ``None`` sayılır (paylaşım sayfası).
    """
    conn = None

    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            previous = None
            # Kayıt, nöbet hücreleri ve sürüm tek sorguda: tek ağ turu (canlıda ~0,15 sn) ve
            # tek ifade olduğu için hepsi aynı anlık görüntüden; arada yazılan kayıt karışmaz.
            if published_only:
                cur.execute("""SELECT snapshot, published_at, swap_offer FROM published_months
                    WHERE owner=%s AND year=%s AND month=%s AND snapshot IS NOT NULL""", (owner, year, month))
                record = cur.fetchone()
                schedule_row = record["snapshot"] if record else None
            else:
                # Ay kayıtlı değilse aynı sorgu önceki en yakın kayıtlı ayı getirir (ek ağ turu yok).
                cur.execute(rf'''
                SELECT s.*, s.year*12+s.month AS ay_sirasi, {_SCHEDULE_CONTENT_EXPR} AS content_version,
                    (SELECT json_agg(json_build_array(d.person, d.day_col, d.assigned)
                                     ORDER BY d.person, d.day_col)
                     FROM schedule_data AS d WHERE d.schedule_id = s.id) AS data_rows
                FROM schedules AS s WHERE s.owner = %s AND ((s.name = %s AND s.year = %s AND s.month = %s)
                    OR (s.name LIKE 'Otomatik\_%%' AND s.year*12+s.month < %s))
                ORDER BY s.year DESC, s.month DESC LIMIT 1
            ''', (owner, name, year, month, year * 12 + month if version_out is not None else 0))  # nosec B608 - sabit ifade, değerler parametreli

                schedule_row = cur.fetchone()
                if schedule_row and schedule_row.get("ay_sirasi", year * 12 + month) != year * 12 + month:
                    previous, schedule_row = schedule_row, None
            if not schedule_row:
                if version_out is not None:
                    version_out["version"] = ""
                    # Kaydı olmayan ay, kendinden önceki en yakın kayıtlı ayın ekibiyle başlar.
                    version_out["previous"] = previous and (
                        (previous["year"], previous["month"]),
                        _decode_team(previous["team_members"]), _own_names(previous["settings_json"]))
                return None, None, None, None, None  # finally still runs — conn will be closed

            # Decode team_members — try JSON first (new format), fall back to comma split (legacy)
            team_members = _decode_team(schedule_row['team_members'])

            corrupt = []

            # Decode pref_df if available
            pref_df = None
            raw_pref = schedule_row.get('pref_json') if include_preferences else None
            if raw_pref:
                try:
                    # pandas 3 treats a bare string as a file path, so the
                    # saved JSON must be wrapped in a file-like object.
                    pref_df = pd.read_json(StringIO(raw_pref))
                    # "1", "2" gibi rakamdan oluşan isimler sayıya dönüşmesin.
                    pref_df.index = pref_df.index.map(str)
                    pref_df.columns = pref_df.columns.map(str)
                except Exception:
                    pref_df = None
                    corrupt.append("pref_json")

            # Decode settings_dict if available
            settings_dict = None
            raw_settings = schedule_row.get('settings_json')
            if raw_settings:
                try:
                    settings_dict = json.loads(raw_settings)
                except Exception:
                    settings_dict = None
                if not isinstance(settings_dict, dict):
                    settings_dict = None
                    corrupt.append("settings_json")

            # Decode role assignment rows if available. Older records do not have
            # this value, so callers can fall back to automatic role generation.
            rows_liste = None
            raw_rows_liste = schedule_row.get('rows_liste_json')
            if raw_rows_liste:
                try:
                    decoded_rows = json.loads(raw_rows_liste)
                except Exception:
                    decoded_rows = None
                if isinstance(decoded_rows, list) and all(isinstance(row, dict) for row in decoded_rows):
                    rows_liste = decoded_rows
                else:
                    corrupt.append("rows_liste_json")

            _report_corrupt(corrupt, corrupt_out, raise_on_error, "Load schedule")

        data_rows = schedule_row['data_rows']
        if version_out is not None:
            version_out["version"] = f"h:{schedule_row['content_version']}"
        if not data_rows:
            return team_members, None, pref_df, settings_dict, rows_liste

        # Reconstruct dataframe
        schedule_dict = {}
        for person, day_col, assigned in data_rows:

            if day_col not in schedule_dict:
                schedule_dict[day_col] = {}
            schedule_dict[day_col][person] = assigned

        df = pd.DataFrame(schedule_dict, index=team_members)
        if published_only:
            df.attrs["publication_stamp"] = record["published_at"]
            df.attrs["swap_offer"] = record["swap_offer"]
        return team_members, df, pref_df, settings_dict, rows_liste

    except Exception as e:
        if isinstance(e, _DB_ERRORS + (json.JSONDecodeError, CorruptRecord)):
            if not isinstance(e, CorruptRecord):
                _log_error("Load schedule", e)
        else:
            log_unexpected("Load schedule", e)
        if raise_on_error:
            raise
        return None, None, None, None, None
    finally:
        if conn is not None:
            conn.close()


def load_auto_saved_assignments(periods, owner="", include_preferences=False, published_only=False):
    """Otomatik kayıtlı ayların nöbetlerini tek bağlantıda okur.

    ``periods``: [(yıl, ay), ...]. Dönen değer {(yıl, ay): DataFrame};
    satırlar o ayın ekibi, sütunlar nöbet olan günler (True/False).
    Kaydı olmayan ay yer almaz. Hata olursa yukarı iletilir.
    ``include_preferences`` ise (çizelgeler, {(yıl, ay): kayıtlı tercih
    JSON'u}) döner; müsait değil günleri bundan sayılır.
    """
    wanted = {otomatik_kayit_adi(year, month): (year, month) for year, month in periods}
    if not wanted:
        return ({}, {}) if include_preferences else {}
    if published_only:
        # Yıl özetini tek tutarlı okumayla, yalnız yayımlanmış kayıtlardan üret.
        rows = _metadata("""SELECT year, month, snapshot FROM published_months
            WHERE owner=%s AND (year,month) IN %s AND snapshot IS NOT NULL""", (owner, tuple(wanted.values())))
        frames, preferences = {}, {}
        for y, m, payload in rows:
            raw = payload["team_members"]
            try:
                team = json.loads(raw)
            except (ValueError, TypeError):
                team = [p.strip() for p in raw.split(",") if p.strip()]
            cells = payload.get("data_rows") or []
            frame = pd.DataFrame(False, index=team, columns=list(dict.fromkeys(c for _, c, _ in cells)))
            for person, col, assigned in cells:
                frame.at[person, col] = assigned
            frame.attrs["own_names"] = _own_names(payload.get("settings_json"))
            frames[y, m] = frame
            preferences[y, m] = payload.get("pref_json")
        return (frames, preferences) if include_preferences else frames
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Ay başına tek satır, nöbetler json_agg ile: tek ağ turu (canlıda ~0,15 sn).
            # Tercih JSON'u büyük; satır ay başına tek olduğu için çoğalmaz.
            pref_column = f""", s.pref_json, s.settings_json, {_SCHEDULE_CONTENT_EXPR} AS digest,
                (SELECT p.snapshot->'data_rows' FROM published_months p
                 WHERE p.owner=s.owner AND p.year=s.year AND p.month=s.month) AS published_cells,
                (SELECT p.snapshot->>'pref_json' FROM published_months p
                 WHERE p.owner=s.owner AND p.year=s.year AND p.month=s.month) AS published_preferences,
                (SELECT md5(p.snapshot::text) FROM published_months p
                 WHERE p.owner=s.owner AND p.year=s.year AND p.month=s.month) AS public_digest""" if include_preferences else ""
            cur.execute(f'''
                SELECT s.name, s.year, s.month, s.team_members{pref_column},
                    (SELECT json_agg(json_build_array(d.person, d.day_col) ORDER BY d.id)
                     FROM schedule_data AS d WHERE d.schedule_id = s.id AND d.assigned) AS cells
                FROM schedules AS s
                WHERE s.owner = %s AND s.name = ANY(%s)
            ''', (owner, list(wanted)))  # nosec B608 - sabit sütun adı, değerler parametreli
            rows = cur.fetchall()
    finally:
        if conn is not None:
            conn.close()

    preferences = {}
    teams, cells, versions = {}, {}, {}
    for row in rows:
        period = wanted.get(row['name'])
        if period is None or period != (row['year'], row['month']):
            continue
        if include_preferences:
            preferences[period] = row.get('pref_json')
        try:
            team = json.loads(row['team_members'])
        except (json.JSONDecodeError, TypeError):
            team = [m.strip() for m in str(row['team_members'] or '').split(',') if m.strip()]
        versions[period] = {"version": "h:" + str(row.get("digest", "")),
                            "own_names": _own_names(row.get("settings_json")),
                            "public_digest": row.get("public_digest"),
                            "published_preferences": row.get("published_preferences"),
                            "published_cells": [(p,c) for p,c,b in row.get("published_cells") or [] if b]}
        teams[period] = [str(member) for member in team] if isinstance(team, list) else []
        cells[period] = [(person, day_col) for person, day_col in row['cells'] or []]

    result = {}
    for period, team in teams.items():
        people = list(dict.fromkeys(team + [person for person, _ in cells[period]]))
        columns = list(dict.fromkeys(day_col for _, day_col in cells[period]))
        frame = pd.DataFrame(False, index=people, columns=columns, dtype=bool)
        for person, day_col in cells[period]:
            frame.at[person, day_col] = True
        if include_preferences:
            frame.attrs.update(versions[period])
        result[period] = frame
    return (result, preferences) if include_preferences else result


def save_app_settings(settings, owner="", expected_version=_MISSING, version_out=None, writer=None):
    """Save the team list and settings as one JSON document.

    ``expected_version`` ve ``version_out`` için ``save_schedule`` açıklamasına bakın;
    sürüm farklıysa ``SaveConflict`` yükseltilir; ``None`` ``VersionUnknown``.
    """
    _check_expected(expected_version, "settings")
    value = json.dumps(settings, ensure_ascii=False)
    saved_version = _settings_content_version(value)
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                _lock_key(cur, "app_settings", settings_key(owner))
                if expected_version != FORCE:
                    cur.execute("SELECT value, updated_at, writer, updated_at AT TIME ZONE current_setting('TimeZone') FROM app_settings WHERE key = %s FOR UPDATE", (settings_key(owner),))
                    current = cur.fetchone()
                    known = (
                        (_settings_content_version(current[0]), _version_text(current[1])) if current else ("",)
                    )
                    # Başka yerde aynı ayarlar yazılmışsa (ör. iki sekme) çakışma sayılmaz.
                    if expected_version not in known and saved_version not in known:
                        raise SaveConflict("settings", *((current[2], current[3]) if current else ()))
                cur.execute('''
                    INSERT INTO app_settings (key, value, updated_at, writer)
                    VALUES (%s, %s, CURRENT_TIMESTAMP, %s)
                    ON CONFLICT (key) DO UPDATE
                        SET value = EXCLUDED.value,
                            updated_at = CURRENT_TIMESTAMP,
                            writer = EXCLUDED.writer
                ''', (settings_key(owner), value, writer))
        if version_out is not None:
            version_out["version"] = saved_version
        return True
    except _DB_ERRORS as e:
        _log_error("Save settings", e)
        return False
    finally:
        if conn is not None:
            conn.close()


# Bir sahibin bu ayki ve sonraki aylardaki kayıtlı ekipleri. ``{owner}``: sahibin SQL ifadesi;
# tek parametre ``active_from()``.
ACTIVE_TEAMS_SQL = r"""(SELECT json_agg(json_build_array(t.team_members, t.settings_json) ORDER BY t.year, t.month) FROM schedules t
    WHERE t.owner={owner} AND t.name LIKE 'Otomatik\_%%' AND t.year*12+t.month >= %s)"""


def active_teams(raw):
    """``ACTIVE_TEAMS_SQL`` sonucu: [(ekip, own_names), ...]."""
    return [(_decode_team(team), _own_names(settings)) for team, settings in raw or []]


def active_from():
    today = _today()
    return today.year * 12 + today.month


def load_app_settings(owner="", raise_on_error=False, version_out=None, corrupt_out=None, active_teams_out=None):
    """Return saved settings as a dict, or None when nothing is saved yet.

    ``version_out`` bir sözlükse okunan değerin sürümü (aynı okumadan) oraya yazılır.
    Kayıt okunamıyorsa (bozuk JSON ya da sözlük değil) ``load_schedule``'daki gibi:
    ``corrupt_out`` listesine "app_settings" eklenip ``None`` döner, liste yoksa
    ``raise_on_error`` ile ``CorruptRecord`` yükseltilir. Sürüm her durumda ham
    değerden hesaplanır: onaylı boşaltmadan sonraki kayıt çakışma denetimiyle yazar.
    ``active_teams_out`` bir listeyse bu ay ve sonraki ayların ekipleri aynı okumadan eklenir
    (paylaşım sayfası, bkz. ``nobet_core.with_active_people``).
    """
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if active_teams_out is not None:
                cur.execute(f"SELECT value, {ACTIVE_TEAMS_SQL.format(owner='%s')} AS teams"  # nosec B608 - sabit ifade
                            " FROM app_settings WHERE key = %s", (owner, active_from(), settings_key(owner)))
            else:
                cur.execute('SELECT value FROM app_settings WHERE key = %s', (settings_key(owner),))
            row = cur.fetchone()
        if not row:
            if version_out is not None:
                version_out["version"] = ""
            return None
        if version_out is not None:
            version_out["version"] = _settings_content_version(row['value'])
        try:
            settings = json.loads(row['value'])
        except (json.JSONDecodeError, TypeError):
            settings = None
        if not isinstance(settings, dict):
            _report_corrupt(["app_settings"], corrupt_out, raise_on_error, "Load settings")
            return None
        if active_teams_out is not None:
            active_teams_out.extend(active_teams(row["teams"]))
        return settings
    except Exception as e:
        if isinstance(e, _DB_ERRORS + (CorruptRecord,)):
            if not isinstance(e, CorruptRecord):
                _log_error("Load settings", e)
        else:
            log_unexpected("Load settings", e)
        if raise_on_error:
            raise
        return None
    finally:
        if conn is not None:
            conn.close()


def create_share_link(owner, year, month):
    """Create (or replace) the month's share token; the old link stops working."""
    import secrets as _secrets
    token = _secrets.token_urlsafe(16)
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                cur.execute('''
                    INSERT INTO share_links (token, owner, year, month)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (owner, year, month) DO UPDATE
                        SET token = EXCLUDED.token, created_at = CURRENT_TIMESTAMP
                ''', (token, owner, year, month))
        return token
    except Exception as e:
        _log_error("Create share link", e)
        return None
    finally:
        if conn is not None:
            conn.close()


def get_share_link(owner, year, month, published_out=None):
    """The month's current share token, or None.

    ``published_out`` (küme) verilirse sahibin yayınlanmış ayları (yıl, ay) aynı
    bağlantıda ona eklenir; açılışta ayrı bir okuma gerekmez."""
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Bağlantı ve yayınlanmış aylar tek sorguda: tek ağ turu (canlıda ~0,15 sn).
            cur.execute('''
                SELECT (SELECT token FROM share_links WHERE owner = %s AND year = %s AND month = %s) AS token,
                    (SELECT json_agg(json_build_array(year, month)) FROM published_months WHERE owner = %s AND snapshot IS NOT NULL)
                        AS published
            ''', (owner, year, month, owner))
            row = cur.fetchone()
            if published_out is not None:
                published_out.update((y, m) for y, m in row['published'] or [])
        return row['token']
    except Exception as e:
        _log_error("Get share link", e)
        return None
    finally:
        if conn is not None:
            conn.close()


def delete_all_share_links(owner):
    """Close every share link of the owner (the permanent one and old monthly ones)."""
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                cur.execute('DELETE FROM share_links WHERE owner = %s', (owner,))
        return True
    except Exception as e:
        _log_error("Delete share links", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def publication_receipts(owner, year, month):
    rows = _metadata("""SELECT published_at, receipts FROM published_months
        WHERE owner=%s AND year=%s AND month=%s AND snapshot IS NOT NULL""", (owner, year, month))
    return (rows[0][0], rows[0][1] or {}) if rows else (None, {})


def acknowledge(owner, year, month, stamp, person):
    """Seçili adın beyanı. Yeni yayın eski ekrandan onaylanamaz."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("""UPDATE published_months SET receipts =
                jsonb_build_object(%s::text, to_char(clock_timestamp() AT TIME ZONE 'Europe/Istanbul',
                                                        'DD.MM.YYYY HH24:MI')) || coalesce(receipts,'{}'::jsonb)
                WHERE owner=%s AND year=%s AND month=%s AND published_at=%s AND snapshot IS NOT NULL""",
                (person, owner, year, month, stamp))
            return cur.rowcount == 1
    finally:
        conn.close()


def request_window(owner, year, month):
    rows = _metadata("""SELECT first_day, last_day FROM request_windows
        WHERE owner=%s AND year=%s AND month=%s""", (owner, year, month))
    return rows[0] if rows else None


def set_request_window(owner, year, month, first, last):
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            _lock_key(cur, "request_window", owner, year, month)
            if first is None and last is None:
                cur.execute("DELETE FROM request_windows WHERE owner=%s AND year=%s AND month=%s",
                            (owner, year, month))
            else:
                cur.execute("""INSERT INTO request_windows(owner, year, month, first_day, last_day)
                    VALUES (%s,%s,%s,%s,%s) ON CONFLICT(owner, year, month)
                    DO UPDATE SET first_day=excluded.first_day, last_day=excluded.last_day""",
                    (owner, year, month, first, last))
        return True
    finally:
        conn.close()


def publication_rows(owner, year, month):
    """Sadece son iki yayın. Önceki taslağın tercihlerini veya ücretlerini taşımaz."""
    rows = _metadata("""SELECT snapshot->>'previous_rows', snapshot->>'rows_liste_json'
        FROM published_months WHERE owner=%s AND year=%s AND month=%s""", (owner,year,month))
    if not rows:
        return None, None
    return tuple(json.loads(v) if v else None for v in rows[0])


def set_month_published(owner, year, month, published, expected_version=FORCE, neighbors=None):
    """Ayı ekibe yayınlar ya da yayından kaldırır; başarılıysa True."""
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                if published:
                    for (y, m), expected in sorted({**(neighbors or {}), (year, month): expected_version}.items()):
                        name = otomatik_kayit_adi(y, m)
                        _lock_key(cur, "schedules", owner, name, y, m)
                        cur.execute("SELECT id FROM schedules WHERE owner=%s AND name=%s AND year=%s AND month=%s FOR UPDATE",
                                    (owner, name, y, m))
                        row = cur.fetchone()
                        if isinstance(expected, tuple):
                            expected, public_digest = expected
                            cur.execute("SELECT md5(snapshot::text) FROM published_months WHERE owner=%s AND year=%s AND month=%s FOR UPDATE",
                                        (owner, y, m))
                            public = cur.fetchone()
                            if public_digest != (public[0] if public else None):
                                return False
                        if (y, m) == (year, month) and not row:
                            return False
                        if expected != FORCE and expected != (_schedule_content_version(cur, row[0]) if row else ""):
                            return False
                    cur.execute(f"""
                        INSERT INTO published_months(owner,year,month,snapshot) VALUES (%s,%s,%s,
                           (SELECT {_PAYLOAD} FROM schedules s WHERE s.owner=%s AND s.year=%s AND s.month=%s AND s.name=%s))
                        ON CONFLICT(owner,year,month) DO UPDATE SET
                          snapshot=EXCLUDED.snapshot || jsonb_build_object('previous_rows',
                              published_months.snapshot->'rows_liste_json'),
                          receipts=NULL, swap_offer=NULL, published_at=clock_timestamp()
                    """, (owner, year, month, owner, year, month, otomatik_kayit_adi(year, month)))
                else:
                    cur.execute(
                        'DELETE FROM published_months WHERE owner = %s AND year = %s AND month = %s',
                        (owner, year, month),
                    )
        return True
    except Exception as e:
        _log_error("Set month published", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def list_shared_months(owner, with_published=False):
    """Months the share page can show: [(year, month, updated_tr), ...] in order.

    Only the auto-saved month records that have at least one shift count.
    ``updated_tr`` is the last save time in Turkey time (datetime), or None.
    ``with_published`` adds a fourth value: whether the owner published the month.
    Errors return [].
    """
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # updated_at is stored in the session's time zone without a zone.
            cur.execute('''
                SELECT s.name, s.year, s.month,
                       (coalesce(p.published_at,s.updated_at) AT TIME ZONE current_setting('TimeZone'))
                           AT TIME ZONE 'Europe/Istanbul' AS updated_tr,
                       p.snapshot IS NOT NULL AS published
                FROM schedules AS s LEFT JOIN published_months p USING(owner,year,month)
                WHERE s.owner = %s AND s.name LIKE 'Otomatik\\_%%'
                  AND (p.snapshot IS NOT NULL OR EXISTS (
                      SELECT 1 FROM schedule_data AS d WHERE d.schedule_id = s.id AND d.assigned
                  ))
                ORDER BY s.year, s.month
            ''', (owner,))
            rows = cur.fetchall()
        return [
            (row['year'], row['month'], row['updated_tr'], row['published']) if with_published
            else (row['year'], row['month'], row['updated_tr'])
            for row in rows
            if row['name'] == otomatik_kayit_adi(row['year'], row['month'])
        ]
    except Exception as e:
        _log_error("List shared months", e)
        return []
    finally:
        if conn is not None:
            conn.close()


def resolve_share_token(token, raise_on_error=False):
    """(owner, year, month) for a valid token, else None; (owner, 0, 0) is the permanent link.

    ``raise_on_error`` ile veritabanı hatası yukarı iletilir: paylaşım sayfası
    "bağlantı geçersiz" yerine "veritabanına ulaşılamıyor" diyebilsin.
    """
    if not token or not isinstance(token, str) or len(token) > 64:
        return None
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute('SELECT owner, year, month FROM share_links WHERE token = %s', (token,))
            row = cur.fetchone()
        return (row['owner'], row['year'], row['month']) if row else None
    except Exception as e:
        _log_error("Resolve share link", e)
        if raise_on_error:
            raise
        return None
    finally:
        if conn is not None:
            conn.close()


# Girişsiz sayfadan doldurulabildiği için bir sahibin bekleyen talepleri sınırlıdır.
TEAM_REQUEST_LIMIT = 200
# Bir linkte 10 dakikada en fazla bu kadar farklı talep satırı yazılabilir (güncelleme sayılmaz).
TEAM_REQUEST_BURST_LIMIT = 40


def submit_team_request(owner, year, month, person, days_by_kind, *, completed=False, no_request=False):
    """Günler ve yanıt işaretleri birlikte kaydedilir. Boş yanıt önceki bir talebi silemez."""
    days = {k: v for k, v in days_by_kind.items() if k not in ("_done", "onceki")}
    if (no_request and (days or completed)) or (not no_request and not days):
        return "error"
    if completed:
        days["_done"] = True

    def _run():
        conn = _connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    _lock_key(cur, "request_window", owner, year, month)
                    cur.execute('''SELECT (clock_timestamp() AT TIME ZONE 'Europe/Istanbul')::date
                        BETWEEN first_day AND last_day FROM request_windows
                        WHERE owner=%s AND year=%s AND month=%s''', (owner, year, month))
                    window = cur.fetchone()
                    if window and not window[0]:
                        return "closed"
                    cur.execute('''
                        SELECT COUNT(*) FROM team_requests
                        WHERE owner = %s AND status = 'pending'
                          AND NOT (year = %s AND month = %s AND person = %s)
                    ''', (owner, year, month, person))
                    if cur.fetchone()[0] >= TEAM_REQUEST_LIMIT:
                        return "limit"
                    cur.execute('''
                        SELECT COUNT(*) FROM team_requests
                        WHERE owner = %s AND created_at > CURRENT_TIMESTAMP - interval '10 minutes'
                          AND NOT (year = %s AND month = %s AND person = %s)
                    ''', (owner, year, month, person))
                    if cur.fetchone()[0] >= TEAM_REQUEST_BURST_LIMIT:
                        return "wait"
                    if no_request:
                        cur.execute('''INSERT INTO team_requests (owner, year, month, person, days_json, status)
                            VALUES (%s, %s, %s, %s, '{}', 'no_request')
                            ON CONFLICT (owner, year, month, person) DO NOTHING''', (owner, year, month, person))
                        return "ok" if cur.rowcount else "changed"
                    cur.execute('''
                        INSERT INTO team_requests (owner, year, month, person, days_json)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (owner, year, month, person) DO UPDATE
                            -- Onaylı talep güncellenirse onaylı günler "onceki" altında
                            -- saklanır: yeni hâl onaylanınca eski günler tercihlerden kalkar.
                            SET days_json = CASE
                                    WHEN team_requests.status = 'approved' THEN (EXCLUDED.days_json::jsonb
                                        || jsonb_build_object('onceki', team_requests.days_json::jsonb - 'onceki' - '_done'))::text
                                    WHEN team_requests.status IN ('pending', 'rejected') AND team_requests.days_json::jsonb ? 'onceki'
                                        THEN (EXCLUDED.days_json::jsonb
                                        || jsonb_build_object('onceki', team_requests.days_json::jsonb -> 'onceki'))::text
                                    ELSE EXCLUDED.days_json END,
                                created_at = CURRENT_TIMESTAMP,
                                status = 'pending', decided_at = NULL
                    ''', (owner, year, month, person, json.dumps(days)))
            return "ok"
        finally:
            conn.close()

    try:
        return _with_schema_repair("Submit team request", _run)
    except Exception as e:
        _log_error("Submit team request", e)
        return "error"


def list_team_requests(owner, raise_on_error=False, include_decided=False):
    """Bekleyen talepler, eskiden yeniye: [{id, year, month, person, days, created_tr,
    status, decided_tr}, ...]. ``include_decided`` onaylanan/reddedilenleri de getirir."""
    def _rows():
        conn = _connect()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute('''
                    SELECT id, year, month, person, days_json, status,
                           (created_at AT TIME ZONE current_setting('TimeZone'))
                               AT TIME ZONE 'Europe/Istanbul' AS created_tr,
                           (decided_at AT TIME ZONE current_setting('TimeZone'))
                               AT TIME ZONE 'Europe/Istanbul' AS decided_tr
                    FROM team_requests WHERE owner = %s AND (%s OR status = 'pending')
                    ORDER BY created_at, id
                ''', (owner, bool(include_decided)))
                return cur.fetchall()
        finally:
            conn.close()

    try:
        rows = _with_schema_repair("List team requests", _rows)
        result = []
        for row in rows:
            try:
                days = json.loads(row['days_json'])
            except (TypeError, ValueError):
                days = {}
            result.append({
                "id": row['id'], "year": row['year'], "month": row['month'],
                "person": row['person'], "days": days if isinstance(days, dict) else {},
                "created_tr": row['created_tr'],
                "status": row['status'], "decided_tr": row['decided_tr'],
            })
        return result
    except Exception as e:
        _log_error("List team requests", e)
        if raise_on_error:
            raise
        return []


TEAM_REQUEST_STATUSES = ("approved", "rejected")


def decide_team_request(owner, request_id, status, days=None):
    """Talebi onaylandı/reddedildi olarak işaretler (ekip üyesi linkte görür).

    ``days`` verilirse yalnız talep hâlâ bekliyor ve içeriği ``days`` ise yazılır
    (ekran çizildikten sonra üye talebini güncellediyse eski hâl onaylanmasın);
    yazılmadıysa False döner.
    """
    if status not in TEAM_REQUEST_STATUSES:
        raise ValueError(f"Geçersiz talep durumu: {status}")
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                if days is None:
                    cur.execute('''
                        UPDATE team_requests SET status = %s, decided_at = CURRENT_TIMESTAMP
                        WHERE owner = %s AND id = %s
                    ''', (status, owner, request_id))
                    return True
                cur.execute('''
                    UPDATE team_requests SET status = %s, decided_at = CURRENT_TIMESTAMP
                    WHERE owner = %s AND id = %s AND status = 'pending' AND days_json::jsonb = %s::jsonb
                ''', (status, owner, request_id, json.dumps(days)))
                return cur.rowcount == 1
    except Exception as e:
        _log_error("Decide team request", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def delete_team_request(owner, request_id):
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                cur.execute('DELETE FROM team_requests WHERE owner = %s AND id = %s', (owner, request_id))
        return True
    except Exception as e:
        _log_error("Delete team request", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def save_uzman_list(owner, year, month, file_name, days):
    """Ayın uzman listesini (gün → iki ad) yazar; önceki listenin yerine geçer.

    Ay kilitliyse hiçbir şey yazılmaz ve ``MonthLocked`` yükseltilir.
    Veritabanı hatasında False döner.
    """
    days_json = json.dumps({str(int(g)): list(adlar) for g, adlar in days.items()}, ensure_ascii=False)
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                if month_is_locked(year, month, []) and month_is_locked(year, month, _open_months(cur, owner)):
                    raise MonthLocked(year, month)
                cur.execute('''
                    INSERT INTO uzman_lists (owner, year, month, file_name, days_json, updated_at)
                    VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (owner, year, month) DO UPDATE
                        SET file_name = EXCLUDED.file_name, days_json = EXCLUDED.days_json,
                            updated_at = CURRENT_TIMESTAMP
                ''', (owner, year, month, str(file_name)[:255], days_json))
        return True
    except MonthLocked:
        raise
    except Exception as e:
        _log_error("Save uzman list", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def load_uzman_list(owner, year, month):
    """Ayın kayıtlı uzman listesi ``(dosya adı, {gün: (ad1, ad2)})``; yoksa ya da okunamazsa None."""
    conn = None
    try:
        conn = _connect()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, days_json FROM uzman_lists WHERE owner = %s AND year = %s AND month = %s",
                (owner, year, month),
            )
            row = cur.fetchone()
        if not row:
            return None
        return row[0], {int(g): tuple(adlar) for g, adlar in json.loads(row[1]).items()}
    except Exception as e:
        _log_error("Load uzman list", e)
        return None
    finally:
        if conn is not None:
            conn.close()


def export_owner_data(owner=""):
    """Kullanıcının tüm çizelgelerini ve ayarlarını okur (yedek için).

    Dönen değer (ayarlar, çizelgeler). Her çizelgede ayın yayın durumu
    (``published``) ve uzman listesi (``uzman``) de vardır. Paylaşım bağlantıları
    ve talepler yedeğe girmez. Hata olursa yukarı iletilir.
    """
    conn = None
    try:
        conn = _connect()
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            cur.execute('SELECT value FROM app_settings WHERE key = %s', (settings_key(owner),))
            settings_row = cur.fetchone()
            cur.execute('''
                SELECT id, name, year, month, team_members, pref_json, settings_json, rows_liste_json
                FROM schedules WHERE owner = %s ORDER BY year, month, name
            ''', (owner,))
            schedules = [dict(row) for row in cur.fetchall()]
            cur.execute('''
                SELECT d.schedule_id, d.person, d.day_col, d.assigned
                FROM schedule_data AS d JOIN schedules AS s ON s.id = d.schedule_id
                WHERE s.owner = %s ORDER BY d.schedule_id, d.id
            ''', (owner,))
            cell_rows = cur.fetchall()
            cur.execute('SELECT year, month, snapshot FROM published_months WHERE owner = %s', (owner,))
            published = {(row['year'], row['month']): row['snapshot'] for row in cur.fetchall()}
            cur.execute('SELECT year, month, file_name, days_json FROM uzman_lists WHERE owner = %s', (owner,))
            uzman_rows = cur.fetchall()
    finally:
        if conn is not None:
            conn.close()

    uzman = {}
    for row in uzman_rows:
        try:
            uzman[(row['year'], row['month'])] = {"file_name": row['file_name'], "days": json.loads(row['days_json'])}
        except (TypeError, ValueError):
            pass  # okunamayan uzman listesi yedeğe boş girer
    settings = None
    if settings_row:
        try:
            settings = json.loads(settings_row['value'])
        except (TypeError, ValueError):
            settings = None
    cells = {}
    for row in cell_rows:
        cells.setdefault(row['schedule_id'], []).append((row['person'], row['day_col'], bool(row['assigned'])))
    for schedule in schedules:
        schedule['cells'] = cells.get(schedule.pop('id'), [])
        _period = (schedule['year'], schedule['month'])
        schedule['published'] = _period in published
        schedule['publication'] = published.get(_period)
        schedule['uzman'] = uzman.get(_period)
    return (settings if isinstance(settings, dict) else None), schedules


def restore_owner_data(backup, owner="", skipped_out=None, include_locked=False,
                       include_publication=False, published_kept_out=None):
    """Doğrulanmış yedeği (nobet_core.parse_backup) kullanıcının verisine yazar.

    Yedekteki aylar mevcut kayıtların üzerine yazılır, yedekte olmayan aylara
    dokunulmaz. Kilitli geçmiş aylar (``month_is_locked``) yazılmaz; ``skipped_out``
    listesine (yıl, ay) olarak eklenir; ``include_locked`` verilirse onlar da
    yazılır (kilit durumu değişmez). Ayarlardaki açık aylar listesi yedekten
    alınmaz (kilit durumu değişmesin). Yedekteki ayların uzman listesi ve yayın
    durumu da yedekteki hâline döner; ancak şu an yayında olan bir aya
    ``include_publication`` verilmedikçe dokunulmaz (ekip yayındaki listeyi görmeye
    devam eder) ve bu ay ``published_kept_out`` listesine (yıl, ay) olarak eklenir.
    Yayın kopyası olmayan eski yedekler yayına hiç dokunmaz. Hepsi tek işlemde
    yazılır: bir hata olursa hiçbir şey değişmez. Hata olursa yukarı iletilir.
    """
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                _open = _open_months(cur, owner)
                for item in backup.get("schedules") or []:
                    if not include_locked and month_is_locked(item["year"], item["month"], _open):
                        if skipped_out is not None:
                            skipped_out.append((item["year"], item["month"]))
                        continue
                    cur.execute('''
                        INSERT INTO schedules (name, year, month, team_members, pref_json, settings_json, rows_liste_json, owner, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                        ON CONFLICT (owner, name, year, month) DO UPDATE
                            SET updated_at = CURRENT_TIMESTAMP,
                                team_members = EXCLUDED.team_members,
                                pref_json = EXCLUDED.pref_json,
                                settings_json = EXCLUDED.settings_json,
                                rows_liste_json = EXCLUDED.rows_liste_json
                        RETURNING id
                    ''', (
                        item["name"], item["year"], item["month"],
                        json.dumps(item["team"], ensure_ascii=False),
                        json.dumps(item["preferences"], ensure_ascii=False) if item["preferences"] is not None else None,
                        json.dumps(item["settings"], ensure_ascii=False) if item["settings"] is not None else None,
                        json.dumps(item["rows"], ensure_ascii=False) if item["rows"] is not None else None,
                        owner,
                    ))
                    schedule_id = cur.fetchone()[0]
                    cur.execute('DELETE FROM schedule_data WHERE schedule_id = %s', (schedule_id,))
                    assigned = set(item["assigned"])
                    rows = [
                        (schedule_id, person, day, (person, day) in assigned)
                        for person in item["team"] for day in item["days"]
                    ]
                    if rows:
                        execute_values(cur, '''
                            INSERT INTO schedule_data (schedule_id, person, day_col, assigned)
                            VALUES %s
                        ''', rows, page_size=len(rows))
                    _record_history(cur, schedule_id, "Yedekten geri yükleme")
                    # Yayın durumu ve uzman listesi de yedekteki hâline döner (eski yedekte yoksa dokunulmaz).
                    _key = (owner, item["year"], item["month"])
                    # Yayın kopyası olmayan eski yedek ("published": true) yayını bilemez: dokunma.
                    _known = "published" in item and (item.get("publication") or not item["published"])
                    cur.execute('SELECT 1 FROM published_months WHERE owner = %s AND year = %s AND month = %s', _key)
                    _is_published = cur.fetchone() is not None
                    if not _known or (_is_published and not include_publication):
                        if _is_published and published_kept_out is not None:
                            published_kept_out.append((item["year"], item["month"]))
                    elif item["published"]:
                        cur.execute('''
                            INSERT INTO published_months (owner, year, month, snapshot) VALUES (%s, %s, %s, %s)
                            ON CONFLICT (owner, year, month) DO UPDATE
                                SET snapshot = EXCLUDED.snapshot, receipts = NULL, swap_offer = NULL,
                                    published_at = CURRENT_TIMESTAMP
                        ''', (*_key, json.dumps(item['publication'])))
                    else:
                        cur.execute(
                            'DELETE FROM published_months WHERE owner = %s AND year = %s AND month = %s', _key)
                    if "uzman" in item:
                        if item["uzman"]:
                            cur.execute('''
                                INSERT INTO uzman_lists (owner, year, month, file_name, days_json, updated_at)
                                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                                ON CONFLICT (owner, year, month) DO UPDATE
                                    SET file_name = EXCLUDED.file_name, days_json = EXCLUDED.days_json,
                                        updated_at = CURRENT_TIMESTAMP
                            ''', (*_key, item["uzman"]["file_name"],
                                  json.dumps(item["uzman"]["days"], ensure_ascii=False)))
                        else:
                            cur.execute(
                                'DELETE FROM uzman_lists WHERE owner = %s AND year = %s AND month = %s', _key)
                if backup.get("settings") is not None:
                    # Açık aylar (kilit durumu) yedeğin zamanına dönmez; bugünkü hâli kalır.
                    settings = {key: value for key, value in backup["settings"].items() if key != "open_months"}
                    if _open:
                        settings["open_months"] = _open
                    # Ücret PIN'leri de bugünkü hâliyle kalır (ekibe verilen PIN eskiye dönmez).
                    # Ayar kaydı hiç yoksa (yeni veritabanı) yedektekiler kullanılır.
                    cur.execute("SELECT value FROM app_settings WHERE key = %s", (settings_key(owner),))
                    _row = cur.fetchone()
                    if _row is not None:
                        settings.pop("share_pins", None)
                        try:
                            _pins = json.loads(_row[0]).get("share_pins")
                        except (TypeError, ValueError, AttributeError):
                            _pins = None
                        if _pins:
                            settings["share_pins"] = _pins
                    cur.execute('''
                        INSERT INTO app_settings (key, value, updated_at)
                        VALUES (%s, %s, CURRENT_TIMESTAMP)
                        ON CONFLICT (key) DO UPDATE
                            SET value = EXCLUDED.value,
                                updated_at = CURRENT_TIMESTAMP
                    ''', (settings_key(owner), json.dumps(settings, ensure_ascii=False)))
        return True
    finally:
        if conn is not None:
            conn.close()


def save_backup_snapshot(owner, year, month, created_tr, reason, summary, data):
    """Yedeği uygulamada saklar; aynı tür ve ay için önceki yedeğin yerine geçer.

    ``created_tr``: Türkiye saatiyle "YYYY-AA-GG SS:DD". Hata olursa
    yukarı iletilir.
    """
    conn = None
    try:
        conn = _connect()
        with conn:
            with conn.cursor() as cur:
                cur.execute('''
                    DELETE FROM backup_snapshots
                    WHERE owner = %s AND reason = %s AND year = %s AND month = %s
                ''', (owner, reason[:40], year, month))
                cur.execute('''
                    INSERT INTO backup_snapshots (owner, year, month, created_tr, reason, summary, data)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                ''', (owner, year, month, created_tr, reason[:40], summary[:255], data))
        return True
    finally:
        if conn is not None:
            conn.close()


def list_backup_snapshots(owner=""):
    """Kullanıcının uygulamadaki yedekleri, en yeni ay önce (içerik hariç)."""
    conn = None
    try:
        conn = _connect()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute('''
                SELECT id, year, month, created_tr, reason, summary, LENGTH(data) AS size
                FROM backup_snapshots WHERE owner = %s ORDER BY year DESC, month DESC, id DESC
            ''', (owner,))
            return [dict(row) for row in cur.fetchall()]
    finally:
        if conn is not None:
            conn.close()


def load_backup_snapshot(snapshot_id, owner=""):
    """Bir yedeğin içeriği (JSON metni); başka kullanıcınınki okunmaz."""
    conn = None
    try:
        conn = _connect()
        with conn.cursor() as cur:
            cur.execute(
                'SELECT data FROM backup_snapshots WHERE id = %s AND owner = %s',
                (snapshot_id, owner),
            )
            row = cur.fetchone()
            return row[0] if row else None
    finally:
        if conn is not None:
            conn.close()


def swap_offer(owner, year, month, stamp=None):
    rows = _metadata("""SELECT published_at, swap_offer FROM published_months
                     WHERE owner=%s AND year=%s AND month=%s""", (owner, year, month))
    if rows and (stamp is None or rows[0][0] == stamp):
        return rows[0][1]


def swap_action(owner, year, month, action, offer_id=None, person=None, digest=None, cells=None):
    """Her yayın için tek açık becayiş. Kararlar aynı satırda sırayla işlenir."""
    import secrets
    key = owner, year, month
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("""SELECT swap_offer, snapshot->'data_rows',
                        (clock_timestamp() AT TIME ZONE 'Europe/Istanbul')::date
                        FROM published_months WHERE owner=%s AND year=%s AND month=%s
                        AND snapshot IS NOT NULL FOR UPDATE""", key)
            row = cur.fetchone()
            if not row:
                return None
            offer, rows, today = row
            if action == "send":
                if offer or not cells or len(cells) != 2:
                    return None
                (a, x), (b, y) = cells
                shifts = {(p, c) for p, c, active in rows if active}
                if (a == b or x == y or (a, x) not in shifts or (b, y) not in shifts
                        or (a, y) in shifts or (b, x) in shifts):
                    return None
                offer = {"id": secrets.token_hex(16), "cells": cells, "votes": {}}
            elif not offer or offer["id"] != offer_id:
                return None
            if action != "cancel":
                people = [p for p, c in offer["cells"]]
                if any(date(year, month, int(c.split()[0])) <= today for p, c in offer["cells"]):
                    return None
                cur.execute("SELECT value FROM app_settings WHERE key=%s FOR SHARE", (settings_key(owner),))
                settings = cur.fetchone()
                pins = (json.loads(settings[0]).get("share_pins") or {}) if settings else {}
                if not all(pins.get(p) for p in people):
                    return None
                version = hashlib.sha256(json.dumps([pins[p] for p in people]).encode()).hexdigest()
                votes = offer["votes"]
                if action == "send":
                    offer["pin_version"] = version
                elif version != offer["pin_version"] or "no" in votes.values():
                    return None
                elif action in ("yes", "no"):
                    if person not in people or person in votes or pins[person] != digest:
                        return None
                    votes[person] = action
                elif action != "take" or not all(votes.get(p) == "yes" for p in people):
                    return None
            value = None if action in ("take", "cancel") else json.dumps(offer)
            cur.execute("""UPDATE published_months SET swap_offer=%s
                           WHERE owner=%s AND year=%s AND month=%s""", (value, *key))
            return offer
    finally:
        conn.close()


# Yüklendiği andaki dosya zamanı: nobet_tazele.py bu farklılaşınca modülü yeniden
# yükler (Streamlit Cloud yeni kodu çekse de eski modül hafızada kalabiliyordu).
# En sonda: yükleme yarıda hata verirse damga eski kalır, sonraki çalışma yeniden dener.
_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
