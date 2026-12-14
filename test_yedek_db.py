"""Yedek bölümü: gerçek PostgreSQL ile indirme, geri yükleme ve uygulama içi yedekler.

TEST_DATABASE_URL tanımlı değilse atlanır (GitHub'daki "Testler" iş akışı
geçici bir PostgreSQL açıp bu değişkeni verir). Gerçek veritabanının adresini
buraya vermeyin: testler kendi sahip adlarıyla kayıt yazar ve siler.
"""

import json
import os
import uuid

import pandas as pd
import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

import db  # noqa: E402
from nobet_core import (  # noqa: E402
    SNAPSHOT_BEFORE_RESTORE,
    SNAPSHOT_DAILY,
    SNAPSHOT_MANUAL,
    backup_summary,
    backup_to_bytes,
    build_backup,
    month_backup,
    parse_backup,
)


@pytest.fixture(autouse=True)
def test_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    assert db.init_db(), db.get_last_error()


@pytest.fixture
def owner():
    name = f"yedek-test-{uuid.uuid4().hex[:10]}@example.com"
    yield name
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM schedules WHERE owner = %s", (name,))
        cur.execute("DELETE FROM backup_snapshots WHERE owner = %s", (name,))
        cur.execute("DELETE FROM app_settings WHERE key = %s", (db.settings_key(name),))
    conn.close()


DAYS = ["1 Per", "2 Cum", "3 Cmt"]
TEAM = ["Ali", "Ayşe", "Can"]


def _save_month(owner, year, month, assigned, team=TEAM):
    schedule = pd.DataFrame(False, index=team, columns=DAYS)
    for person, day in assigned:
        schedule.at[person, day] = True
    prefs = pd.DataFrame(0, index=team, columns=DAYS)
    prefs.at[team[0], DAYS[0]] = 3
    rows = [{"Tarih": f"{i + 1} gün", "AYB": person} for i, (person, _) in enumerate(assigned)]
    settings = {"locked": [list(assigned[0])] if assigned else [], "hidden": {}}
    assert db.save_schedule(
        f"Otomatik_{year}_{month:02d}", year, month, team, schedule,
        pref_df=prefs, settings_dict=settings, rows_liste=rows, owner=owner, expected_version=db.FORCE,
    )


def _assigned(owner, year, month):
    _, schedule, _, _, _ = db.load_schedule(f"Otomatik_{year}_{month:02d}", year, month, owner=owner)
    if schedule is None:
        return None
    return {(person, day) for person in schedule.index for day in schedule.columns if schedule.at[person, day]}


def _full_backup(owner):
    settings, schedules = db.export_owner_data(owner=owner)
    parsed, errors = parse_backup(backup_to_bytes(build_backup(settings, schedules)))
    assert errors == []
    return parsed


def test_indirilen_yedek_baska_hesaba_aynen_geri_yuklenir(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per"), ("Can", "3 Cmt")])
    _save_month(owner, 2026, 10, [("Ayşe", "2 Cum")])
    assert db.save_app_settings({"isimler_text": "Ali, Ayşe, Can", "kisi_sayisi": 2}, owner=owner, expected_version=db.FORCE)

    backup = _full_backup(owner)
    assert backup_summary(backup) == "2 ay (Eylül 2026 – Ekim 2026), ekip ve ayarlar"

    other = owner.replace("yedek-test", "yedek-hedef")
    try:
        assert db.restore_owner_data(backup, owner=other)
        # JSON metinleri farklı yazılabilir (ör. "ş" ya da kaçışlı); içerik aynı olmalı.
        assert {**_full_backup(other), "created_at": ""} == {**backup, "created_at": ""}
        _, _, prefs, month_settings, rows = db.load_schedule("Otomatik_2026_09", 2026, 9, owner=other)
        assert int(prefs.at["Ali", "1 Per"]) == 3
        assert month_settings["locked"] == [["Ali", "1 Per"]]
        assert rows[0] == {"Tarih": "1 gün", "AYB": "Ali"}
    finally:
        conn = db._connect()
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM schedules WHERE owner = %s", (other,))
            cur.execute("DELETE FROM app_settings WHERE key = %s", (db.settings_key(other),))
        conn.close()


def test_geri_yukleme_yalnizca_yedekteki_aylari_degistirir(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    backup = _full_backup(owner)
    _save_month(owner, 2026, 9, [("Can", "2 Cum")])
    _save_month(owner, 2026, 11, [("Ayşe", "3 Cmt")])

    assert db.restore_owner_data(backup, owner=owner)
    assert _assigned(owner, 2026, 9) == {("Ali", "1 Per")}
    # Yedekte olmayan aya dokunulmaz.
    assert _assigned(owner, 2026, 11) == {("Ayşe", "3 Cmt")}


def test_ekip_degisince_eski_kisinin_hucreleri_kalmaz(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")], team=["Ali", "Ayşe"])
    backup = _full_backup(owner)
    _save_month(owner, 2026, 9, [("Zeki", "3 Cmt")], team=["Ali", "Ayşe", "Zeki"])

    assert db.restore_owner_data(backup, owner=owner)
    team, schedule, _, _, _ = db.load_schedule("Otomatik_2026_09", 2026, 9, owner=owner)
    assert team == ["Ali", "Ayşe"]
    assert set(schedule.index) == {"Ali", "Ayşe"}
    assert _assigned(owner, 2026, 9) == {("Ali", "1 Per")}


def test_yarida_kalan_geri_yukleme_hicbir_seyi_degistirmez(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    _save_month(owner, 2026, 10, [("Ali", "1 Per")])
    backup = _full_backup(owner)
    backup["schedules"][0]["assigned"] = [("Can", "3 Cmt")]
    # İkinci ay veritabanı hatasına yol açar (yıl sayı değil).
    backup["schedules"][1]["year"] = "bozuk"

    with pytest.raises(Exception):
        db.restore_owner_data(backup, owner=owner)
    assert _assigned(owner, 2026, 9) == {("Ali", "1 Per")}


def test_ay_yedegi_her_ay_icin_tek_ve_uzerine_yazar(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    _save_month(owner, 2026, 10, [("Ayşe", "2 Cum")])

    def take(year, month, created):
        settings, schedules = db.export_owner_data(owner=owner)
        bk = month_backup(build_backup(settings, schedules), year, month)
        db.save_backup_snapshot(owner, year, month, created, SNAPSHOT_MANUAL,
                                backup_summary(bk), backup_to_bytes(bk).decode("utf-8"))

    take(2026, 9, "2026-09-30 10:00")
    take(2026, 10, "2026-10-31 10:00")
    _save_month(owner, 2026, 9, [("Can", "3 Cmt")])
    take(2026, 9, "2026-10-01 09:00")

    snaps = db.list_backup_snapshots(owner=owner)
    assert [(s["year"], s["month"], s["created_tr"]) for s in snaps] == [
        (2026, 10, "2026-10-31 10:00"), (2026, 9, "2026-10-01 09:00"),
    ]
    september = next(s for s in snaps if s["month"] == 9)
    parsed, errors = parse_backup(db.load_backup_snapshot(september["id"], owner=owner).encode("utf-8"))
    assert errors == []
    assert parsed["settings"] is None
    assert [item["name"] for item in parsed["schedules"]] == ["Otomatik_2026_09"]
    assert set(parsed["schedules"][0]["assigned"]) == {("Can", "3 Cmt")}


def test_geri_yukleme_oncesi_kopya_tek_ve_ay_yedeklerinden_ayri(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    payload = backup_to_bytes(_full_backup_raw(owner)).decode("utf-8")
    db.save_backup_snapshot(owner, 2026, 9, "2026-10-01 09:00", SNAPSHOT_MANUAL, "1 ay", payload)
    db.save_backup_snapshot(owner, 0, 0, "2026-10-02 09:00", SNAPSHOT_BEFORE_RESTORE, "1 ay", payload)
    db.save_backup_snapshot(owner, 0, 0, "2026-10-03 09:00", SNAPSHOT_BEFORE_RESTORE, "1 ay", payload)

    snaps = db.list_backup_snapshots(owner=owner)
    assert sorted((s["reason"], s["created_tr"]) for s in snaps) == [
        (SNAPSHOT_BEFORE_RESTORE, "2026-10-03 09:00"), (SNAPSHOT_MANUAL, "2026-10-01 09:00"),
    ]


def test_gunluk_kopya_son_7_gunu_tutar_ve_geri_yuklenir(owner):
    from datetime import date, timedelta

    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    payload = backup_to_bytes(_full_backup_raw(owner)).decode("utf-8")
    db.save_backup_snapshot(owner, 2026, 9, "2026-10-01 09:00", SNAPSHOT_MANUAL, "1 ay", payload)
    db.save_backup_snapshot(owner, 0, 0, "2026-10-01 09:00", SNAPSHOT_BEFORE_RESTORE, "1 ay", payload)
    # Nobet_yedek.take_daily_snapshot gibi: haftanın günü yer (year=0, month=1..7).
    for offset in range(9):
        day = date(2026, 10, 1) + timedelta(days=offset)
        db.save_backup_snapshot(owner, 0, day.isoweekday(), f"{day.isoformat()} 08:00",
                                SNAPSHOT_DAILY, "1 ay", payload)

    snaps = db.list_backup_snapshots(owner=owner)
    daily = sorted(s["created_tr"][:10] for s in snaps if s["reason"] == SNAPSHOT_DAILY)
    assert daily == [f"2026-10-{d:02d}" for d in range(3, 10)]
    # Ay yedeği ve geri yükleme öncesi kopya günlük kopyalardan etkilenmez.
    assert sorted(s["reason"] for s in snaps if s["reason"] != SNAPSHOT_DAILY) == [
        SNAPSHOT_BEFORE_RESTORE, SNAPSHOT_MANUAL,
    ]

    _save_month(owner, 2026, 9, [("Can", "3 Cmt")])
    newest = next(s for s in snaps if s["reason"] == SNAPSHOT_DAILY and s["created_tr"].startswith("2026-10-09"))
    parsed, errors = parse_backup(db.load_backup_snapshot(newest["id"], owner=owner).encode("utf-8"))
    assert errors == []
    db.restore_owner_data(parsed, owner=owner)
    assert _assigned(owner, 2026, 9) == {("Ali", "1 Per")}


def test_baska_kullanicinin_yedegi_gorunmez_ve_okunmaz(owner):
    db.save_backup_snapshot(owner, 2026, 9, "2026-10-01 09:00", SNAPSHOT_MANUAL, "1 ay", "{}")
    snap_id = db.list_backup_snapshots(owner=owner)[0]["id"]
    stranger = "yabanci-" + owner
    assert db.list_backup_snapshots(owner=stranger) == []
    assert db.load_backup_snapshot(snap_id, owner=stranger) is None
    assert db.load_backup_snapshot(snap_id, owner=owner) == "{}"


def test_yedek_dosyasi_json_olarak_okunabilir(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    data = json.loads(backup_to_bytes(_full_backup_raw(owner)))
    assert data["format"] == "nobeting-yedek"
    assert data["schedules"][0]["team"] == TEAM
    assert data["schedules"][0]["days"] == DAYS


def _full_backup_raw(owner):
    settings, schedules = db.export_owner_data(owner=owner)
    return build_backup(settings, schedules)


def _published(owner):
    shared = db.list_shared_months(owner, with_published=True)
    return {(row[0], row[1]) for row in shared if row[3]}


def _cleanup_extras(*owners):
    conn = db._connect()
    with conn, conn.cursor() as cur:
        for name in owners:
            cur.execute("DELETE FROM published_months WHERE owner = %s", (name,))
            cur.execute("DELETE FROM uzman_lists WHERE owner = %s", (name,))
    conn.close()


def test_yedek_yayin_durumunu_ve_uzman_listesini_tasir(owner):
    # K3d: yedekte yayın bilgisi ve uzman listesi yoktu; yeni veritabanında hepsi "yayınlanmamış" oluyordu.
    other = owner.replace("yedek-test", "yedek-hedef")
    try:
        _save_month(owner, 2026, 9, [("Ali", "1 Per")])
        _save_month(owner, 2026, 10, [("Ayşe", "2 Cum")])
        assert db.set_month_published(owner, 2026, 9, True)
        assert db.save_uzman_list(owner, 2026, 9, "uzman_eylul.xlsx", {1: ("Dr. A", "Dr. B")})
        backup = _full_backup(owner)
        item = {(s["year"], s["month"]): s for s in backup["schedules"]}
        assert item[(2026, 9)]["published"] is True and item[(2026, 10)]["published"] is False
        assert item[(2026, 9)]["uzman"] == {"file_name": "uzman_eylul.xlsx", "days": {"1": ["Dr. A", "Dr. B"]}}
        assert item[(2026, 10)]["uzman"] is None

        assert db.restore_owner_data(backup, owner=other)
        assert _published(other) == {(2026, 9)}
        assert db.load_uzman_list(other, 2026, 9) == ("uzman_eylul.xlsx", {1: ("Dr. A", "Dr. B")})
        assert db.load_uzman_list(other, 2026, 10) is None

        # Aynı hesapta: sonradan değişen yayın ve uzman listesi yedekteki hâline döner
        # (şu an yayında olan ay yalnız "yayını da döndür" seçilince yayından kalkar).
        assert db.set_month_published(owner, 2026, 9, False)
        assert db.set_month_published(owner, 2026, 10, True)
        assert db.save_uzman_list(owner, 2026, 10, "yeni.xlsx", {2: ("Dr. C", "Dr. D")})
        assert db.restore_owner_data(backup, owner=owner, include_publication=True)
        assert _published(owner) == {(2026, 9)}
        assert db.load_uzman_list(owner, 2026, 10) is None
    finally:
        _cleanup_extras(owner, other)
        conn = db._connect()
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM schedules WHERE owner = %s", (other,))
        conn.close()


def test_eski_yedek_yayin_ve_uzman_listesine_dokunmaz(owner):
    try:
        _save_month(owner, 2026, 9, [("Ali", "1 Per")])
        backup = _full_backup(owner)
        for item in backup["schedules"]:
            item.pop("published", None)
            item.pop("uzman", None)
        assert db.set_month_published(owner, 2026, 9, True)
        assert db.save_uzman_list(owner, 2026, 9, "u.xlsx", {1: ("Dr. A", "Dr. B")})
        assert db.restore_owner_data(backup, owner=owner)
        assert _published(owner) == {(2026, 9)}
        assert db.load_uzman_list(owner, 2026, 9) is not None
    finally:
        _cleanup_extras(owner)


def _published_rows(owner, year, month):
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("SELECT snapshot->'rows_liste_json' FROM published_months WHERE owner=%s AND year=%s AND month=%s",
                    (owner, year, month))
        row = cur.fetchone()
    conn.close()
    return None if row is None else row[0]


def test_yayin_kopyasi_olmayan_eski_yedek_yayini_kaldirmaz(owner):
    # 12 Ara öncesi yedeklerde "published": true var, yayın kopyası yok. Yayın sessizce siliniyordu.
    try:
        _save_month(owner, 2026, 9, [("Ali", "1 Per")])
        assert db.set_month_published(owner, 2026, 9, True)
        backup = _full_backup(owner)
        for item in backup["schedules"]:
            item.pop("publication", None)
        for publication in (False, True):
            kept = []
            assert db.restore_owner_data(backup, owner=owner, include_publication=publication,
                                         published_kept_out=kept)
            assert _published(owner) == {(2026, 9)}
            assert kept == [(2026, 9)]
    finally:
        _cleanup_extras(owner)


def test_yayindaki_ay_varsayilan_olarak_korunur_ve_bildirilir(owner):
    try:
        _save_month(owner, 2026, 9, [("Ali", "1 Per")])
        _save_month(owner, 2026, 10, [("Ali", "1 Per")])
        assert db.set_month_published(owner, 2026, 9, True)
        backup = _full_backup(owner)            # yedekte Eylül yayında (Ali), Ekim yayında değil
        _save_month(owner, 2026, 9, [("Can", "1 Per")])
        assert db.set_month_published(owner, 2026, 9, True)   # şimdi Eylül yayını: Can
        assert db.set_month_published(owner, 2026, 10, True)
        now_9 = _published_rows(owner, 2026, 9)

        kept = []
        assert db.restore_owner_data(backup, owner=owner, published_kept_out=kept)
        assert _assigned(owner, 2026, 9) == {("Ali", "1 Per")}      # taslak yedekten
        assert _published_rows(owner, 2026, 9) == now_9             # ekibin gördüğü yayın değişmedi
        assert _published(owner) == {(2026, 9), (2026, 10)}
        assert sorted(kept) == [(2026, 9), (2026, 10)]

        kept = []
        assert db.restore_owner_data(backup, owner=owner, published_kept_out=kept, include_publication=True)
        assert _published_rows(owner, 2026, 9) != now_9             # yayın da yedekteki hâline döndü
        assert _published(owner) == {(2026, 9)}
        assert kept == []
    finally:
        _cleanup_extras(owner)


def test_bozuk_uzman_listesi_olan_yedek_reddedilir(owner):
    _save_month(owner, 2026, 9, [("Ali", "1 Per")])
    settings, schedules = db.export_owner_data(owner=owner)
    data = build_backup(settings, schedules)
    for bad in ({"file_name": "x", "days": {"40": ["A"]}}, {"file_name": "", "days": {}}, "yazı",
                {"file_name": "x", "days": {"1": "A"}}):
        data["schedules"][0]["uzman"] = bad
        parsed, errors = parse_backup(backup_to_bytes(data))
        assert parsed is None and errors, bad
    data["schedules"][0]["uzman"] = None
    data["schedules"][0]["published"] = "evet"
    parsed, errors = parse_backup(backup_to_bytes(data))
    assert parsed is None and errors


def test_surum_etiketi_once_islem_adini_gosterir():
    from datetime import datetime, timezone

    from nobet_yedek import _history_label
    when = datetime(2026, 12, 14, 13, 5, 9, tzinfo=timezone.utc)
    assert _history_label(7, when, "iPhone · Safari · oturum ab12cd · işlem: İyileştir") == \
        "#7 · 14.12.2026 13:05:09 · İyileştir · iPhone · Safari · oturum ab12cd"
    # İşlem adı olmayan eski kayıtlar olduğu gibi görünür.
    assert _history_label(3, when, "İlk kayıt") == "#3 · 14.12.2026 13:05:09 · İlk kayıt"
