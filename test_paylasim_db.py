"""Kalıcı paylaşım bağlantısı: gerçek PostgreSQL ile.

TEST_DATABASE_URL tanımlı değilse atlanır (GitHub'daki "Testler" iş akışı
geçici bir PostgreSQL açıp bu değişkeni verir). Gerçek veritabanının adresini
buraya vermeyin: testler kendi sahip adlarıyla kayıt yazar ve siler.
"""

import os
import uuid
from datetime import datetime, timedelta

import pandas as pd
import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

import db  # noqa: E402
from nobet_core import TR_AY_ADLARI, now_tr  # noqa: E402


@pytest.fixture(autouse=True)
def test_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    assert db.init_db(), db.get_last_error()


@pytest.fixture
def owner():
    name = f"paylasim-test-{uuid.uuid4().hex[:10]}@example.com"
    yield name
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM schedules WHERE owner = %s", (name,))
        cur.execute("DELETE FROM share_links WHERE owner = %s", (name,))
        cur.execute("DELETE FROM published_months WHERE owner = %s", (name,))
        cur.execute("DELETE FROM request_windows WHERE owner = %s", (name,))
        cur.execute("DELETE FROM app_settings WHERE key = %s", (db.settings_key(name),))
        cur.execute("DELETE FROM team_requests WHERE owner = %s", (name,))
    conn.close()


def _save(owner, year, month, assigned=True, name=None):
    schedule = pd.DataFrame(False, index=["Ali", "Ayşe"], columns=["1 Per", "2 Cum"])
    if assigned:
        schedule.at["Ali", "1 Per"] = True
    assert db.save_schedule(name or f"Otomatik_{year}_{month:02d}", year, month,
                            ["Ali", "Ayşe"], schedule, owner=owner, expected_version=db.FORCE)


def test_kalici_baglanti_tum_aylari_acar(owner):
    token = db.create_share_link(owner, 0, 0)
    assert db.resolve_share_token(token) == (owner, 0, 0)
    assert db.get_share_link(owner, 0, 0) == token


def test_paylasilan_aylar_yalniz_nobeti_olan_otomatik_kayitlar(owner):
    _save(owner, 2026, 11)
    _save(owner, 2026, 9)
    _save(owner, 2026, 10, assigned=False)       # boş ay görünmez
    _save(owner, 2026, 12, name="Elle kayıt")    # otomatik olmayan kayıt görünmez
    months = db.list_shared_months(owner)
    assert [(y, m) for y, m, _ in months] == [(2026, 9), (2026, 11)]
    updated = months[-1][2]
    # Kayıt zamanı Türkiye saatine çevrilir.
    now = now_tr().replace(tzinfo=None)
    assert isinstance(updated, datetime)
    assert abs(updated - now) < timedelta(minutes=5)


def test_baska_kullanicinin_aylari_gorunmez(owner):
    _save(owner, 2026, 11)
    assert db.list_shared_months(owner + ".baska") == []


def test_tum_baglantilar_kapanir(owner):
    monthly = db.create_share_link(owner, 2026, 10)
    permanent = db.create_share_link(owner, 0, 0)
    assert db.resolve_share_token(monthly) == (owner, 2026, 10)
    assert db.delete_all_share_links(owner)
    assert db.resolve_share_token(monthly) is None
    assert db.resolve_share_token(permanent) is None


def test_ekip_talebi_yeniden_gonderilince_yerine_gecer_ve_silinir(owner):
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [5, 6]}) == "ok"
    assert db.submit_team_request(owner, 2026, 12, "Ali", {"kacin": [1]}) == "ok"
    requests = db.list_team_requests(owner)
    assert [(r["person"], r["month"], r["days"]) for r in requests] == [
        ("Ali", 11, {"izin": [5, 6]}), ("Ali", 12, {"kacin": [1]}),
    ]
    assert db.list_team_requests(owner + ".baska") == []
    # Başka kullanıcının talebi silinemez.
    assert db.delete_team_request(owner + ".baska", requests[0]["id"])
    assert len(db.list_team_requests(owner)) == 2
    assert db.delete_team_request(owner, requests[0]["id"])
    assert [r["month"] for r in db.list_team_requests(owner)] == [12]


def test_onaylanan_ve_reddedilen_talep_durumu_saklanir(owner):
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"izin": [5]}) == "ok"
    ali, ayse = db.list_team_requests(owner)
    assert ali["status"] == "pending" and ali["decided_tr"] is None
    assert db.decide_team_request(owner, ali["id"], "approved")
    assert db.decide_team_request(owner, ayse["id"], "rejected")
    # Yönetici listesinde artık görünmezler; kişi sonucu görür.
    assert db.list_team_requests(owner) == []
    decided = {r["person"]: r for r in db.list_team_requests(owner, include_decided=True)}
    assert decided["Ali"]["status"] == "approved" and decided["Ali"]["decided_tr"] is not None
    assert decided["Ayşe"]["status"] == "rejected"
    assert decided["Ali"]["days"] == {"tercih": [3]}
    # Başka kullanıcının talebi işaretlenemez.
    assert db.submit_team_request(owner, 2026, 12, "Can", {"kacin": [1]}) == "ok"
    can = db.list_team_requests(owner)[0]
    assert db.decide_team_request(owner + ".baska", can["id"], "rejected")
    assert db.list_team_requests(owner)[0]["status"] == "pending"
    with pytest.raises(ValueError):
        db.decide_team_request(owner, can["id"], "silindi")
    # Yeni talep yeniden onaya düşer.
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [7]}) == "ok"
    pending = [(r["person"], r["month"], r["days"]) for r in db.list_team_requests(owner)]
    assert ("Ali", 11, {"izin": [7], "onceki": {"tercih": [3]}}) in pending


def test_karara_baglanan_talep_siniri_doldurmaz(owner, monkeypatch):
    monkeypatch.setattr(db, "TEAM_REQUEST_LIMIT", 1)
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"tercih": [3]}) == "limit"
    assert db.decide_team_request(owner, db.list_team_requests(owner)[0]["id"], "approved")
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"tercih": [3]}) == "ok"


def test_eski_talep_tablosuna_durum_sutunu_eklenir(owner):
    _drop_team_requests()
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE team_requests (
                id SERIAL PRIMARY KEY, owner VARCHAR(320) NOT NULL DEFAULT '',
                year INTEGER NOT NULL, month INTEGER NOT NULL, person VARCHAR(255) NOT NULL,
                days_json TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (owner, year, month, person))
        """)
        cur.execute("INSERT INTO team_requests (owner, year, month, person, days_json) "
                    "VALUES (%s, 2026, 11, 'Ali', '{\"tercih\": [3]}')", (owner,))
    conn.close()
    assert db.init_db()
    [old] = db.list_team_requests(owner)
    assert old["status"] == "pending" and old["days"] == {"tercih": [3]}


def test_ekip_talebi_siniri(owner, monkeypatch):
    monkeypatch.setattr(db, "TEAM_REQUEST_LIMIT", 2)
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Can", {"tercih": [3]}) == "limit"
    # Kendi bekleyen talebini güncellemek sınıra takılmaz.
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [4]}) == "ok"


def test_ekran_goruntusundeki_talep_kaydedilir(owner):
    # Canlıdaki hata: Kasım, Kaçın=9, Müsait Değil=5-8.
    from nobet_core import parse_team_request
    days, errors = parse_team_request({"kacin": "9", "musait_degil": "5-8"}, 2026, 11, datetime(2026, 10, 20).date())
    assert errors == []
    assert db.submit_team_request(owner, 2026, 11, "Ayşe Yılmaz", days) == "ok"
    assert db.list_team_requests(owner)[0]["days"] == {"kacin": [9], "musait_degil": [5, 6, 7, 8]}


def _drop_team_requests():
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS team_requests")
    conn.close()


def test_tablo_eksikse_talep_gonderilince_kurulur(owner):
    # Streamlit Cloud yeni kodu sunucuyu yeniden başlatmadan çekince
    # init_db çalışmıyor, yeni tablo oluşmuyordu.
    _drop_team_requests()
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"kacin": [9]}) == "ok"
    assert [r["person"] for r in db.list_team_requests(owner)] == ["Ali"]


def test_tablo_eksikse_liste_bos_doner_ve_kurulur(owner):
    _drop_team_requests()
    assert db.list_team_requests(owner, raise_on_error=True) == []
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [3]}) == "ok"


def test_sema_surumu_init_db_ile_degisir():
    assert db.SCHEMA_VERSION != "bilinmiyor" and len(db.SCHEMA_VERSION) == 12


def _talebi_eskit(owner, saniye):
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("UPDATE team_requests SET created_at = created_at - %s * interval '1 second' WHERE owner = %s",
                    (saniye, owner))
    conn.close()


def test_ayni_talep_hemen_guncellenebilir(owner, monkeypatch):
    monkeypatch.setattr(db, "TEAM_REQUEST_BURST_LIMIT", 1)
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [4]}) == "ok"
    assert [r["days"] for r in db.list_team_requests(owner)] == [{"izin": [4]}]


def test_kisa_surede_cok_talep_yazilamaz(owner, monkeypatch):
    monkeypatch.setattr(db, "TEAM_REQUEST_BURST_LIMIT", 2)
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"tercih": [3]}) == "ok"
    assert db.submit_team_request(owner, 2026, 11, "Can", {"tercih": [3]}) == "wait"
    _talebi_eskit(owner, 11 * 60)
    assert db.submit_team_request(owner, 2026, 11, "Can", {"tercih": [3]}) == "ok"


def test_ekranda_gorulen_talep_degistiyse_karar_yazilmaz(owner):
    """Üye talebini güncellerken yönetici eski hâli onaylarsa/reddederse karar yazılmaz."""
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [10, 11, 12]}) == "ok"
    shown = db.list_team_requests(owner)[0]
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [20, 21, 22]}) == "ok"
    for status in ("approved", "rejected"):
        assert not db.decide_team_request(owner, shown["id"], status, days=shown["days"])
    now = db.list_team_requests(owner)[0]
    assert now["status"] == "pending" and now["days"] == {"izin": [20, 21, 22]}
    assert db.decide_team_request(owner, now["id"], "approved", days=now["days"])
    assert db.list_team_requests(owner) == []


def test_onaylanmis_talep_guncellenince_onceki_gunler_saklanir(owner):
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [10, 11, 12]}) == "ok"
    first = db.list_team_requests(owner)[0]
    assert db.decide_team_request(owner, first["id"], "approved", days=first["days"])
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"izin": [20, 21, 22]}) == "ok"
    again = db.list_team_requests(owner)[0]
    assert again["days"] == {"izin": [20, 21, 22], "onceki": {"izin": [10, 11, 12]}}
    # Onaydan önce bir kez daha değişirse onaylı hâl yine korunur.
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"kacin": [25]}) == "ok"
    assert db.list_team_requests(owner)[0]["days"] == {"kacin": [25], "onceki": {"izin": [10, 11, 12]}}
    # Onaylanınca bir sonraki güncellemede yalnız son onaylanan hâl "önceki" olur.
    third = db.list_team_requests(owner)[0]
    assert db.decide_team_request(owner, third["id"], "approved", days=third["days"])
    assert db.submit_team_request(owner, 2026, 11, "Ali", {"tercih": [3]}) == "ok"
    assert db.list_team_requests(owner)[0]["days"] == {"tercih": [3], "onceki": {"kacin": [25]}}
    # Reddedilen talebin günleri işlenmediği için "önceki" sayılmaz.
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"izin": [5]}) == "ok"
    ayse = [r for r in db.list_team_requests(owner) if r["person"] == "Ayşe"][0]
    assert db.decide_team_request(owner, ayse["id"], "rejected", days=ayse["days"])
    assert db.submit_team_request(owner, 2026, 11, "Ayşe", {"izin": [6]}) == "ok"
    assert [r for r in db.list_team_requests(owner) if r["person"] == "Ayşe"][0]["days"] == {"izin": [6]}


def test_yeni_ay_yayinlanmamis_baslar_yayinla_ve_kaldir(owner):
    _save(owner, 2026, 11)
    assert db.list_shared_months(owner, with_published=True)[0][3] is False
    assert db.set_month_published(owner, 2026, 11, True)
    assert db.set_month_published(owner, 2026, 11, True)      # ikinci basış zararsız
    assert db.list_shared_months(owner, with_published=True)[0][3] is True
    assert db.set_month_published(owner, 2026, 11, False)
    assert db.list_shared_months(owner, with_published=True)[0][3] is False


def test_yayin_baska_kullanici_ve_baska_ay_icin_gecerli_degil(owner):
    _save(owner, 2026, 10)
    _save(owner, 2026, 11)
    db.set_month_published(owner, 2026, 10, True)
    assert [(y, m, p) for y, m, _, p in db.list_shared_months(owner, with_published=True)] == [
        (2026, 10, True), (2026, 11, False)]
    assert db.list_shared_months(owner + ".baska", with_published=True) == []


def test_baglanti_okumasi_yayinlanan_ayları_birlikte_getirir(owner):
    token = db.create_share_link(owner, 0, 0)
    assert not db.set_month_published(owner, 2026, 11, True)
    _save(owner, 2026, 11)
    assert db.set_month_published(owner, 2026, 11, True)
    out = set()
    assert db.get_share_link(owner, 0, 0, out) == token
    assert out == {(2026, 11)}


def test_tablo_ilk_kurulurken_mevcut_aylar_yayinlanmis_sayilir(owner):
    """Eski bağlantılar bozulmasın: tablo yoksa kurulurken o güne dek kaydedilen aylar yayınlanır."""
    _save(owner, 2026, 9)
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("DROP TABLE published_months")
    conn.close()
    assert db.init_db(), db.get_last_error()
    assert [(y, m, p) for y, m, _, p in db.list_shared_months(owner, with_published=True)] == [(2026, 9, True)]
    # Sonraki init_db yayından kaldırılan ayı yeniden yayınlamaz.
    db.set_month_published(owner, 2026, 9, False)
    assert db.init_db(), db.get_last_error()
    assert db.list_shared_months(owner, with_published=True)[0][3] is False


def test_reddedilen_guncellemeden_sonra_eski_onayli_gunler_hayalet_kalmaz(owner):
    # K15/R13: onaylı A, güncelleme B reddedildi, sonra C gönderilip onaylanınca A günleri tercihlerde kalıyordu.
    from nobet_core import apply_team_request

    def mine():
        return next(r for r in db.list_team_requests(owner, include_decided=True) if r["person"] == "Ali")

    assert db.submit_team_request(owner, 2026, 12, "Ali", {"izin": [3, 4]}) == "ok"
    r = mine()
    assert db.decide_team_request(owner, r["id"], "approved", days=r["days"])
    pref = pd.DataFrame(0, index=["Ali"], columns=[f"{g} X" for g in range(1, 32)])
    pref, _ = apply_team_request(pref, "Ali", {"izin": [3, 4]})
    assert db.submit_team_request(owner, 2026, 12, "Ali", {"izin": [10]}) == "ok"
    r = mine()
    assert db.decide_team_request(owner, r["id"], "rejected", days=r["days"])
    assert db.submit_team_request(owner, 2026, 12, "Ali", {"izin": [20]}) == "ok"
    pref, _ = apply_team_request(pref, "Ali", mine()["days"])
    assert [i + 1 for i, v in enumerate(pref.loc["Ali"]) if v] == [20]


def test_taslak_yayini_degistirmez_ve_gecmis_geri_alinir(owner):
    name = "Otomatik_2026_11"
    _save(owner, 2026, 11)
    first = db.month_history(owner, 2026, 11)[0][0]
    version = db.get_schedule_version(name, 2026, 11, owner)
    assert db.set_month_published(owner, 2026, 11, True, expected_version=version)
    _save(owner, 2026, 11, assigned=False)
    assert not db.set_month_published(owner, 2026, 11, True, expected_version=version)
    assert db.load_schedule(name, 2026, 11, owner=owner, published_only=True, raise_on_error=True)[1].at["Ali", "1 Per"]
    assert not db.load_schedule(name, 2026, 11, owner=owner)[1].at["Ali", "1 Per"]
    frames, _ = db.load_auto_saved_assignments([(2026, 11)], owner, True)
    attrs = frames[2026, 11].attrs
    shared = db.load_auto_saved_assignments([(2026, 11), (2026, 12)], owner, published_only=True)
    assert set(shared) == {(2026, 11)} and shared[2026, 11].at["Ali", "1 Per"]
    assert attrs["published_cells"] == [("Ali", "1 Per")]
    assert not db.month_history(owner+"x", 2026, 11, first)
    assert db.restore_revision(owner, 2026, 11, first, attrs["version"], "deneme")
    assert db.load_schedule(name, 2026, 11, owner=owner)[1].at["Ali", "1 Per"]
    assert len(db.month_history(owner, 2026, 11)) == 3


def test_komsu_ayin_yayini_degisti(owner):
    _save(owner, 2026, 11)
    _save(owner, 2026, 12)
    frames, _ = db.load_auto_saved_assignments([(2026, 11), (2026, 12)], owner, True)
    neighbors = {(2026, 12): (frames[2026, 12].attrs["version"], None)}
    assert db.set_month_published(owner, 2026, 12, True)
    assert not db.set_month_published(owner, 2026, 11, True, frames[2026, 11].attrs["version"], neighbors)


def test_talep_degistiginde_tum_onaylar_geri_alinir(owner):
    for person in ("Ali", "Ayşe"):
        assert db.submit_team_request(owner, 2026, 11, person, {"izin": [2]}) == "ok"
    reqs = db.list_team_requests(owner)
    approvals = [(r["id"], 2026, 11, r["days"]) for r in reqs]
    assert db.submit_team_request(owner, 2026, 11, reqs[-1]["person"], {"izin": [3]}) == "ok"
    frame = pd.DataFrame(False, index=["Ali", "Ayşe"], columns=["2 Pzt"])
    with pytest.raises(db.SaveConflict):
        db.save_schedule("Otomatik_2026_11", 2026, 11, list(frame.index), frame,
                         owner=owner, expected_version="", approvals=approvals)
    assert len(db.list_team_requests(owner)) == 2
    assert not db.month_history(owner, 2026, 11)


def test_yayini_yenileme_ve_geri_alma_tercih_kilit_ve_gorevleri_ayirir(owner):
    name = "Otomatik_2026_12"
    team, col = ["Ali", "Ece"], "1 Sal"
    box = {"version": ""}
    for person in team:
        frame = pd.DataFrame(False, index=team, columns=[col])
        frame.at[person, col] = True
        prefs = frame.astype(int)
        rows = [{"Tarih": "01.12.2026 Sal", "AYB": person}]
        assert db.save_schedule(name, 2026, 12, team, frame, prefs,
                                {"locked": [[person, col]]}, rows, owner, box["version"], box, "Deneme")
        assert db.set_month_published(owner, 2026, 12, True, box["version"])
    history = db.month_history(owner, 2026, 12)
    assert len(history) == 2 and history[0][2] == "Deneme"
    assert db.restore_revision(owner, 2026, 12, history[-1][0], box["version"], "Deneme")
    for published, person in [(False, "Ali"), (True, "Ece")]:
        _, shift, pref, settings, rows = db.load_schedule(name, 2026, 12, owner=owner, published_only=published)
        assert shift.at[person, col] and pref.at[person, col] == 1
        assert settings["locked"] == [[person, col]] and rows[0]["AYB"] == person


def test_fark_yalniz_iki_yayini_karsilastirir(owner):
    def save(person):
        frame = pd.DataFrame(True,index=[person],columns=["1 Sal"])
        assert db.save_schedule("Otomatik_2026_12",2026,12,[person],frame,
            rows_liste=[{"Tarih":"01.12.2026","Yer":person}],owner=owner,expected_version=db.FORCE)
    save("Ali")
    assert db.set_month_published(owner,2026,12,True)
    save("Taslak")
    assert db.publication_rows(owner,2026,12)[0] is None
    save("Ece")
    assert db.set_month_published(owner,2026,12,True)
    save("Yeni")
    assert [r[0]["Yer"] for r in db.publication_rows(owner,2026,12)] == ["Ali","Ece"]
    assert db.publication_rows(owner+"x",2026,12) == (None,None)


def test_okudum_yayina_ve_sahibe_bagli(owner):
    _save(owner, 2026, 12)
    assert db.set_month_published(owner, 2026, 12, True)
    stamp, seen = db.publication_receipts(owner, 2026, 12)
    assert not seen
    assert not db.acknowledge(owner+"x", 2026, 12, stamp, "Ali")
    assert db.acknowledge(owner, 2026, 12, stamp, "Ali")
    assert db.acknowledge(owner, 2026, 12, stamp, "Ece")
    assert set(db.publication_receipts(owner, 2026, 12)[1]) == {"Ali","Ece"}
    assert db.set_month_published(owner, 2026, 12, True)
    assert not db.acknowledge(owner, 2026, 12, stamp, "Ali")
    assert not db.publication_receipts(owner, 2026, 12)[1]


def test_talep_takvimi(owner):
    today = now_tr().date()
    tomorrow = today + timedelta(days=1)
    def send():
        return db.submit_team_request(owner, 2027, 1, "Ali", {"izin":[10]})
    assert db.request_window(owner, 2027, 1) is None
    assert db.set_request_window(owner, 2027, 1, tomorrow, tomorrow)
    assert send() == "closed"
    assert not db.list_team_requests(owner)
    assert db.set_request_window(owner, 2027, 1, today, today)
    assert send() == "ok"
    assert db.set_request_window(owner, 2027, 1, today-timedelta(days=2), today-timedelta(days=1))
    assert send() == "closed"
    assert db.request_window(owner+"x", 2027, 1) is None
    assert db.set_request_window(owner, 2027, 1, None, None)
    assert send() == "ok"


def test_ekip_ekraninda_takvim_ve_okudum(owner):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from nobet_core import request_open_months

    today = now_tr().date()
    year, month = request_open_months(today)[1]
    assert db.save_app_settings({"team": "Ali, Ayşe"}, owner=owner, expected_version=db.FORCE)
    _save(owner, year, month)
    assert db.set_month_published(owner, year, month, True)
    yesterday = today - timedelta(days=1)
    db.set_request_window(owner, year, month, yesterday, yesterday)
    at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=90)
    at.query_params["paylas"] = db.create_share_link(owner, 0, 0)
    at.run()
    at.selectbox(key="paylasim_kisi").select("Ali").run()
    assert not at.exception
    assert any("dönemi sona erdi" in item.value for item in at.info)
    assert not at.text_input
    assert db.publication_receipts(owner, year, month)[1] == {}
    next(b for b in at.button if b.label == "Bu yayını okudum").click().run()
    assert not at.exception
    assert set(db.publication_receipts(owner, year, month)[1]) == {"Ali"}
    db.set_request_window(owner, year, month, today, today)
    at.run()
    assert any("Bugün son gün" in item.value for item in at.info)
    assert at.text_input


def test_yonetici_takvim_ve_okudum(owner):
    from streamlit.testing.v1 import AppTest

    _save(owner, 2027, 1)
    assert db.set_month_published(owner, 2027, 1, True)
    stamp, _ = db.publication_receipts(owner, 2027, 1)
    assert db.acknowledge(owner, 2027, 1, stamp, "Ali")
    at = AppTest.from_string(
        f"from nobet_talepler import _period_controls\n_period_controls({owner!r}, 2027, 1, ['Ali', 'Ayşe'])"
    ).run()
    at.toggle[0].set_value(True).run()
    assert "Ali" in at.caption[-2].value and "Ayşe" in at.caption[-1].value
    today = now_tr().date()
    at.date_input[1].set_value(today - timedelta(days=1))
    at.button[0].click().run()
    assert at.error and db.request_window(owner, 2027, 1) is None
    at.date_input[1].set_value(today)
    at.button[0].click().run()
    assert db.request_window(owner, 2027, 1) == (today, today)
    at.button[1].click().run()
    assert not at.exception
    assert db.request_window(owner, 2027, 1) is None


def test_becayis_iki_pin_ve_ayni_yayin(owner):
    frame = pd.DataFrame([[True, False], [False, True]], index=["Ali", "Ece"], columns=["1 Per", "2 Cum"])
    assert db.save_schedule("Otomatik_2099_01", 2099, 1, list(frame.index), frame,
                            owner=owner, expected_version=db.FORCE)
    k = owner, 2099, 1
    assert db.set_month_published(*k, True)
    cells = [["Ali", "1 Per"], ["Ece", "2 Cum"]]
    def send():
        return db.swap_action(*k, "send", cells=cells)
    assert not send()
    assert db.save_app_settings({"share_pins": {"Ali":"a", "Ece":"e"}}, owner=owner, expected_version=db.FORCE)
    assert not db.swap_action(*k, "send", cells=[["Ali","2 Cum"],["Ece","1 Per"]])
    offer = send()
    assert not send()
    def reply(person, pin, vote="yes"):
        return db.swap_action(*k, vote, offer["id"], person, pin)
    assert not reply("Ali", "e")
    assert not reply("X", "x")
    assert reply("Ali", "a")
    assert not reply("Ali", "a")
    assert not db.swap_action(*k, "take", offer["id"])
    assert reply("Ece", "e", "no")
    assert not db.swap_action(*k, "take", offer["id"])
    assert db.swap_action(*k, "cancel", offer["id"])
    old = offer
    offer = send()
    assert not db.swap_action(*k, "yes", old["id"], "Ali", "a")
    assert reply("Ece", "e") and reply("Ali", "a")
    assert db.swap_action(*k, "take", offer["id"])
    assert not db.swap_action(*k, "take", offer["id"])
    offer = send()
    assert db.set_month_published(*k, True)
    assert not reply("Ali", "a")


def test_becayis_ekip_ekrani(owner):
    from streamlit.testing.v1 import AppTest
    from nobet_pin import pin_ozeti

    frame = pd.DataFrame([[True, False], [False, True]], index=["Ali", "Ece"], columns=["1 Per", "2 Cum"])
    from nobet_core import request_open_months
    year, month = request_open_months(now_tr().date())[1]
    k = owner, year, month
    assert db.save_schedule(f"Otomatik_{year}_{month:02d}", year, month, list(frame.index), frame,
                            owner=owner, expected_version=db.FORCE)
    assert db.set_month_published(*k, True)
    pins = {"Ali": pin_ozeti("1234"), "Ece": pin_ozeti("5678")}
    assert db.save_app_settings({"share_pins": pins, "team":"Ali, Ece"}, owner=owner, expected_version=db.FORCE)
    assert db.swap_action(*k, "send", cells=[["Ali","1 Per"],["Ece","2 Cum"]])
    token = db.create_share_link(owner, 0, 0)
    from pathlib import Path
    for person, pin, choice in [("Ali", "1234", "✅ Kabul et"), ("Ece", "5678", "❌ Reddet")]:
        at = AppTest.from_file(str(Path(__file__).with_name("nobet.py")), default_timeout=90)
        at.query_params["paylas"] = token
        at.run()
        at.selectbox(key="paylasim_kisi").select(person).run()
        assert not any(b.label in ("✅ Kabul et", "❌ Reddet") for b in at.button)
        # PIN'siz yalnız teklifin varlığı söylenir (eskiden sayfanın altında, kapalı bölümdeydi).
        assert any("bekleyen bir becayiş" in i.value for i in at.info)
        at.text_input(key="pin_giris_" + person).set_value(pin)
        next(b for b in at.button if b.label == "Aç").click().run()
        assert not at.exception
        assert any(f"{TR_AY_ADLARI[month]}" in t.value for t in at.text if t.value.startswith("Becayiş"))
        next(b for b in at.button if b.label == choice).click().run()
        assert not at.exception
        assert not any("bekleyen bir becayiş" in i.value for i in at.info)
    assert db.swap_offer(*k)["votes"] == {"Ali":"yes", "Ece":"no"}


def test_bekleyen_becayis_yalniz_yanit_vermeyen_kisiye_ve_suresi_dolmadan():
    from datetime import date
    from nobet_paylasim import swap_waiting

    offer = {"cells": [["Ali", "10 Per"], ["Ece", "12 Cum"]], "votes": {}}
    today = date(2027, 1, 5)
    assert swap_waiting(offer, "Ali", 2027, 1, today)
    assert not swap_waiting(offer, "Can", 2027, 1, today)
    assert not swap_waiting(None, "Ali", 2027, 1, today)
    assert not swap_waiting(offer, "Ali", 2027, 1, date(2027, 1, 10))
    assert not swap_waiting(dict(offer, votes={"Ali": "yes"}), "Ali", 2027, 1, today)
    assert swap_waiting(dict(offer, votes={"Ali": "yes"}), "Ece", 2027, 1, today)
    assert not swap_waiting(dict(offer, votes={"Ali": "no"}), "Ece", 2027, 1, today)


def test_yonetici_onayli_becayisi_sadece_taslaga_alir(owner):
    from streamlit.testing.v1 import AppTest
    from test_planlama import fixture
    from nobet_planlama import solve

    f, args = fixture()
    k = owner, 2099, 1
    assert db.save_schedule("Otomatik_2099_01", 2099, 1, list(f.index), f,
                            owner=owner, expected_version=db.FORCE)
    assert db.set_month_published(*k, True)
    pins = {p: p + "_ozet" for p in f.index}
    assert db.save_app_settings({"share_pins": pins}, owner=owner, expected_version=db.FORCE)
    new, _ = solve(f, "Becayiş", swap=("C", f.columns[2]), **args)
    cells = [[p, c] for c in f for p in f.index if f.at[p, c] and not new.at[p, c]]
    offer = db.swap_action(*k, "send", cells=cells)
    for p, c in cells:
        assert db.swap_action(*k, "yes", offer["id"], p, pins[p])
    at = AppTest.from_string(f"""
from test_planlama import fixture
from nobet_planlama import pending_swap
f, args = fixture()
args["period"] = (2099, 1)
pending_swap({owner!r}, f, args, lambda *_: None)
""", default_timeout=30).run()
    next(b for b in at.button if b.label.startswith("Kuralları denetle")).click().run()
    assert not at.exception
    assert at.session_state["schedule_bool"].equals(new)
    # INC-2: teklif, taslak kaydedilmeden kapanmaz (kayıt olmazsa takas kaybolmasın).
    assert db.swap_offer(*k) is not None
    pending = at.session_state["swap_take_pending"]
    assert pending[:2] == (k, offer["id"])
    from nobet_planlama import finish_pending_swap

    class _State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    # Başka ayın kaydı ya da takası taşımayan (Geri alınmış) taslak teklifi kapatmaz.
    for period, frame in (((2099, 2), new), ((2099, 1), f)):
        state = _State(swap_take_pending=pending)
        finish_pending_swap(state, owner, period, frame)
        assert db.swap_offer(*k) is not None and "swap_take_pending" not in state
    state = _State(swap_take_pending=pending)
    finish_pending_swap(state, owner, (2099, 1), new)
    assert db.swap_offer(*k) is None
    assert state["swap_applied"] == k
    assert db.load_schedule("Otomatik_2099_01", 2099, 1, owner=owner, published_only=True)[1].equals(f)


def test_yanit_durumlari(owner):
    today = now_tr().date()
    yesterday = today - timedelta(days=1)
    def send(days=None, **flags):
        return db.submit_team_request(owner, 2027, 1, "Ali", days or {}, **flags)
    days = {"izin": [10]}
    assert send(no_request=True) == "ok"
    assert not db.list_team_requests(owner)
    assert db.list_team_requests(owner, include_decided=True)[0]["status"] == "no_request"
    assert send(days, completed=True) == "ok"
    assert send(no_request=True) == "changed"
    assert db.list_team_requests(owner)[0]["days"]["_done"]
    assert send(days) == "ok"
    r = db.list_team_requests(owner)[0]
    assert r["days"] == days
    assert db.decide_team_request(owner, r["id"], "approved", days=days)
    assert send(no_request=True) == "changed"
    assert db.set_request_window(owner, 2027, 1, yesterday, yesterday)
    assert send(days, completed=True) == "closed"
    assert send(no_request=True) == "closed"


def test_ekip_formu_yanit(owner):
    from streamlit.testing.v1 import AppTest
    from nobet_core import request_open_months
    today = now_tr().date()
    year, month = request_open_months(today)[1]
    at = AppTest.from_string(f"""
from nobet_paylasim import _render_request_form
_render_request_form({owner!r}, "Ali")
""", default_timeout=60).run()
    def click(label):
        next(b for b in at.button if label in b.label).click().run()
        assert not at.exception
    click("Talebim yok")
    assert not db.list_team_requests(owner)
    assert any("Talebim yok" in s.value for s in at.success)
    at.text_input[0].input("7")
    click("Tamamladım")
    assert db.list_team_requests(owner)[0]["days"]["_done"]
    at.text_input[0].input("8")
    click("Talebi güncelle")
    assert "_done" not in db.list_team_requests(owner)[0]["days"]
    yesterday = today - timedelta(days=1)
    assert db.set_request_window(owner, year, month, yesterday, yesterday)
    at.text_input[0].input("9")
    click("Talebi güncelle")
    assert not at.text_input
    assert [8] in db.list_team_requests(owner)[0]["days"].values()


def test_taslak_gecmisi_sinirli_kalir(owner, monkeypatch):
    # Her taslak değişikliği tam kopya yazıyordu ve hiç silinmiyordu; veritabanı sınırsız büyürdü.
    monkeypatch.setattr(db, "HISTORY_KEEP", 3)
    for i in range(8):
        _save(owner, 2026, 11, assigned=i % 2 == 0)
    history = db.month_history(owner, 2026, 11)
    assert len(history) == 3
    newest = db.month_history(owner, 2026, 11, history[0][0])[0][0]
    assert not any(on for _person, _day, on in newest["data_rows"])   # en yeni sürüm kalır
