"""Paylaşım sayfası tarayıcı testi: gerçek Streamlit, Chromium ve PostgreSQL ile.

TEST_DATABASE_URL tanımlı değilse atlanır (GitHub'daki "Testler" iş akışı
geçici bir PostgreSQL açıp bu değişkeni verir). Gerçek veritabanının adresini
buraya vermeyin: test kendi sahip adıyla kayıt yazar ve siler.
"""

import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from datetime import timedelta
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from nobet_core import TR_AY_ADLARI, TR_GUN_KISA, kisi_ucret_dokumu, now_tr, previous_period, tr_sayi  # noqa: E402
from nobet_pin import pin_ozeti  # noqa: E402
from test_browser_nobet import APP_DIR, _no_exception, _wait_idle  # noqa: E402

OWNER = f"paylasim-tarayici-{uuid.uuid4().hex[:8]}@example.com"


def _with_db(action):
    env_backup = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = TEST_DB
    try:
        import db
        assert db.init_db(), db.get_last_error()
        return action(db)
    finally:
        if env_backup is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = env_backup


def _save_month(db, year, month, days):
    """``days``: {gün: (AYB, GYB)}."""
    columns = [f"{d} {TR_GUN_KISA[pd.Timestamp(year, month, d).weekday()]}" for d in sorted(days)]
    team = sorted({name for pair in days.values() for name in pair})
    schedule = pd.DataFrame(False, index=team, columns=columns)
    rows = []
    for column, day in zip(columns, sorted(days)):
        for name in days[day]:
            schedule.at[name, column] = True
        weekday = column.split()[1]
        rows.append({"Tarih": f"{day:02d}.{month:02d}.{year} {weekday}", "AYB": days[day][0], "GYB": days[day][1]})
    assert db.save_schedule(f"Otomatik_{year}_{month:02d}", year, month, team, schedule,
                            rows_liste=rows, owner=OWNER, expected_version=db.FORCE)


def _seed(db):
    today = now_tr().date()
    tomorrow = today + timedelta(days=1)
    days = {today.day: ("Bugün Ali", "Bugün Ayşe")}
    if tomorrow.month == today.month:
        days[tomorrow.day] = ("Yarın Can", "Yarın Deniz")
    if today.day > 1:
        days[1] = ("Geçmiş Ece", "Geçmiş Fatma")
    _save_month(db, today.year, today.month, days)
    prev_year, prev_month = previous_period(today.year, today.month)
    _save_month(db, prev_year, prev_month, {
        3: ("Önceki Gül", "Önceki Hasan"),
        **{_d: ("Ücret Ali", "Ücret Veli") for _d in range(5, 28, 2)},
    })
    assert db.save_app_settings(
        {"team": "Bugün Ali, Talep Ali, Ücret Ali", "title": "Tabip", "risky_unit": True,
         "share_pins": {"Ücret Ali": pin_ozeti("2468"), "Talep Ali": pin_ozeti("1357")}},
        owner=OWNER, expected_version=db.FORCE)
    # Yayınlanmamış ay linkte görünmez; testler görünür hâli sınar.
    for _y, _m in ((today.year, today.month), (prev_year, prev_month)):
        assert db.set_month_published(OWNER, _y, _m, True)
    return {
        "today": today, "tomorrow_in_month": tomorrow.month == today.month,
        "previous": (prev_year, prev_month),
        "permanent": db.create_share_link(OWNER, 0, 0),
        "monthly": db.create_share_link(OWNER, prev_year, prev_month),
    }


def _cleanup(db):
    conn = db._connect()
    with conn, conn.cursor() as cur:
        cur.execute("DELETE FROM schedules WHERE owner = %s", (OWNER,))
        cur.execute("DELETE FROM share_links WHERE owner = %s", (OWNER,))
        cur.execute("DELETE FROM published_months WHERE owner = %s", (OWNER,))
        cur.execute("DELETE FROM team_requests WHERE owner = %s", (OWNER,))
        cur.execute("DELETE FROM app_settings WHERE key = %s", (db.settings_key(OWNER),))
    conn.close()


@pytest.fixture(scope="module")
def shared():
    data = _with_db(_seed)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": TEST_DB, "GIRISSIZ_KULLANIM": "1"}
    server = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "nobet.py",
            "--server.port", str(port), "--server.address", "127.0.0.1",
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=APP_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Streamlit exited: {server.stderr.read().decode()[-3000:]}")
            try:
                with urlopen(f"{url}/_stcore/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(0.2)
        else:
            raise TimeoutError("Streamlit did not become ready")
        yield url, data
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
        server.stderr.close()
        _with_db(_cleanup)


def _open(playwright, url):
    browser = playwright.chromium.launch(
        headless=True, executable_path=os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium"),
        args=["--no-sandbox"],
    )
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(url)
    page.get_by_text("Adil Nöbet", exact=True).wait_for()
    _wait_idle(page)
    return browser, page


def _choose(page, name, all_rows=True, list_tab=True):
    """Açılışta sorulan adı seçer, liste sekmesine geçer; istenirse tüm listeyi açar."""
    _wait_idle(page, 1.0)
    page.get_by_placeholder("Adını seç", exact=True).press("ArrowDown")
    page.get_by_role("option", name=name, exact=True).click()
    _wait_idle(page)
    if list_tab:
        page.get_by_role("tab", name="📋 Nöbet Listesi").click()
        _wait_idle(page)
    if all_rows:
        page.get_by_text("Tüm listeyi göster", exact=True).click()
        _wait_idle(page)


def _enter_pin(page, pin):
    page.get_by_text("🔒 Ücretim ve yıllık özetim").click()
    page.locator("input[type=password]").fill(pin)
    page.get_by_role("button", name="Aç").click()
    _wait_idle(page)


def test_ucret_pin_olmadan_ve_yanlis_pinle_acilmaz(shared):
    url, data = shared
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            # PIN'i hiç tanımlanmamış kişi: ücret ve yıl özeti yok, nöbet listesi var.
            _choose(page, "Bugün Ali", all_rows=False)
            page.get_by_text("Telefon takvimime ekle", exact=False).click()
            page.get_by_role("button", name="Yeni abonelik bağlantısı oluştur").click()
            page.locator("code").filter(has_text="/takvim/").first.wait_for()
            page.get_by_text("🔒 Ücretim ve yıllık özetim").click()
            expect(page.get_by_text("liste sahibinden PIN isteyin")).to_be_visible()
            expect(page.get_by_text("💰 Tahmini nöbet ücretim")).to_have_count(0)
            expect(page.get_by_text("yılım")).to_have_count(0)
            expect(page.locator("[data-testid='stDataFrame']")).to_have_count(1)
        finally:
            browser.close()
        # Başkasının PIN'i açmaz; beş yanlıştan sonra kilitlenir (sayaç yalnız o kişiye aittir).
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Talep Ali", all_rows=False)
            page.get_by_text("🔒 Ücretim ve yıllık özetim").click()
            for _ in range(5):
                page.locator("input[type=password]").fill("2468")
                page.get_by_role("button", name="Aç").click()
                _wait_idle(page, 0.5)
            expect(page.get_by_text("Çok fazla yanlış deneme")).to_be_visible()
            expect(page.get_by_text("💰 Tahmini nöbet ücretim")).to_have_count(0)
        finally:
            browser.close()


def test_dogru_pin_cihazda_hatirlanir_sahte_cerez_acmaz(shared):
    url, data = shared
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Ücret Ali", all_rows=False)
            _enter_pin(page, "2468")
            expect(page.get_by_text("📆")).to_have_count(1)
            # Liste sekmesi PIN'den sonra da açık kalır (sayfa ilk sekmeye dönmez).
            expect(page.get_by_role("tab", name="📋 Nöbet Listesi")).to_have_attribute("aria-selected", "true")
            # Yenileyince (aynı çerezle) PIN yeniden sorulmaz.
            page.reload()
            page.get_by_text("Adil Nöbet", exact=True).wait_for()
            _wait_idle(page, 1.0)
            page.get_by_role("tab", name="📋 Nöbet Listesi").click()
            _wait_idle(page)
            expect(page.get_by_text("🔒 Ücretim ve yıllık özetim")).to_have_count(0)
            expect(page.get_by_text("📆")).to_have_count(1)
            expect(page.get_by_text("Telefon takvimime ekle", exact=False)).to_be_visible()
            expect(page.get_by_text("Takvim aboneliği ve becayiş için", exact=False)).to_have_count(0)
            # Çerezi bozuk bir değerle değiştirmek ücreti açmaz.
            for cookie in page.context.cookies():
                if cookie["name"].startswith("nobet_pin_"):
                    page.context.add_cookies([{**cookie, "value": "0" * 32}])
            page.reload()
            page.get_by_text("Adil Nöbet", exact=True).wait_for()
            _wait_idle(page, 1.0)
            page.get_by_role("tab", name="📋 Nöbet Listesi").click()
            _wait_idle(page)
            expect(page.get_by_text("🔒 Ücretim ve yıllık özetim")).to_be_visible()
            expect(page.get_by_text("💰 Tahmini nöbet ücretim")).to_have_count(0)
        finally:
            browser.close()


def test_once_ad_sorulur_sonra_kendi_nobetleri(shared):
    url, data = shared
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _no_exception(page)
            expect(page.get_by_text("Nöbetlerini görmek ve talep göndermek için adını seç.")).to_be_visible()
            expect(page.locator("[data-testid='stDataFrame']")).to_have_count(0)
            _choose(page, "Bugün Ali", all_rows=False)
            _no_exception(page)
            grid = page.locator("[data-testid='stDataFrame']")
            expect(grid).to_contain_text("Bugün Ali")
            if data["tomorrow_in_month"]:
                expect(grid).not_to_contain_text("Yarın Can")
            # Bugünkü nöbeti "Sıradaki nöbetin" kartında; tarih kısa yazılır.
            expect(page.get_by_text("Sıradaki nöbetin")).to_be_visible()
            expect(page.get_by_text("bugün · AYB · Bugün Ayşe ile", exact=False)).to_be_visible()
        finally:
            browser.close()


def test_kalici_baglanti_bu_ayi_acar_ve_ay_degistirilir(shared):
    url, data = shared
    today = data["today"]
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Bugün Ali")
            _no_exception(page)
            expect(page.get_by_text("Son güncelleme:")).to_be_visible()
            expect(page.get_by_text("Bugün nöbetçi")).to_be_visible()
            expect(page.get_by_text("Bugün Ali (AYB) · Bugün Ayşe (GYB)")).to_be_visible()
            if data["tomorrow_in_month"]:
                expect(page.get_by_text("Yarın Can (AYB) · Yarın Deniz (GYB)")).to_be_visible()
            grid = page.locator("[data-testid='stDataFrame']")
            expect(grid).to_contain_text("Bugün Ali")
            expect(grid).not_to_contain_text("Önceki Gül")

            prev_year, prev_month = data["previous"]
            _wait_idle(page, 1.0)
            page.get_by_role("combobox", name="Ay:").press("ArrowDown")
            page.get_by_role("option", name=f"{TR_AY_ADLARI[prev_month]} {prev_year}").click()
            _wait_idle(page)
            _no_exception(page)
            expect(grid).to_contain_text("Önceki Gül")
            # Geçmiş ayda bugün/yarın kutusu çıkmaz.
            expect(page.get_by_text("Bugün nöbetçi")).to_have_count(0)
        finally:
            browser.close()


def test_eski_aylik_baglanti_calismaya_devam_eder(shared):
    url, data = shared
    prev_year, prev_month = data["previous"]
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['monthly']}")
        try:
            _choose(page, "Bugün Ali")
            _no_exception(page)
            expect(page.get_by_text(f"{TR_AY_ADLARI[prev_month]} {prev_year}")).to_be_visible()
            expect(page.locator("[data-testid='stDataFrame']")).to_contain_text("Önceki Gül")
            # Aylık bağlantıda ay seçimi yok.
            expect(page.get_by_text("Ay:", exact=True)).to_have_count(0)
        finally:
            browser.close()


def test_talep_gonderilir_ve_onay_bekler(shared):
    url, data = shared
    today = data["today"]
    next_year, next_month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Talep Ali", all_rows=False, list_tab=False)
            # Ad seçilince önce talep sekmesi açılır; varsayılan ay sonraki ay.
            expect(page.get_by_role("tab", name="📝 Talep Gönder")).to_have_attribute("aria-selected", "true")
            expect(page.get_by_role("combobox", name="Hangi ay:")).to_have_value(f"{TR_AY_ADLARI[next_month]} {next_year}")
            page.get_by_label("👍 Nöbet istediğim günler (Tercih)").fill("3,5")
            page.get_by_label("🏖️ İzinli olduğum günler (İzin)").fill("5-7,abc")
            page.get_by_role("button", name="📨 Talebi gönder").click()
            _wait_idle(page)
            _no_exception(page)
            expect(page.get_by_text("Talep gönderilmedi:")).to_be_visible()
            assert _with_db(lambda db: db.list_team_requests(OWNER)) == []

            # Canlıdaki hata: sunucu yeniden başlamadan yeni kod gelince tablo
            # kurulmamıştı ve her talep "kaydedilemedi" diyordu.
            import psycopg2
            conn = psycopg2.connect(TEST_DB)
            with conn, conn.cursor() as cur:
                cur.execute("DROP TABLE team_requests")
            conn.close()
            page.get_by_label("🏖️ İzinli olduğum günler (İzin)").fill("10-12")
            page.get_by_role("button", name="📨 Talebi gönder").click()
            _wait_idle(page)
            _no_exception(page)
            expect(page.get_by_text("Talebin iletildi")).to_be_visible()
            requests = _with_db(lambda db: db.list_team_requests(OWNER))
            assert [(r["person"], r["year"], r["month"], r["days"]) for r in requests] == [
                ("Talep Ali", next_year, next_month, {"tercih": [3, 5], "izin": [10, 11, 12]}),
            ]
            # Liste sekmesi yerinde durur.
            page.get_by_role("tab", name="📋 Nöbet Listesi").click()
            expect(page.get_by_text("listesinde nöbetin yok")).to_be_visible()

            # Sayfa yeniden açılınca ad telefonda saklı olduğu için hazır gelir;
            # bekleyen talep kutularda durur ve güncellenince yerine geçer.
            page.reload()
            page.get_by_role("tab", name="📝 Talep Gönder").wait_for()
            _wait_idle(page)
            _no_exception(page)
            page.get_by_role("tab", name="📝 Talep Gönder").click()
            expect(page.get_by_label("👍 Nöbet istediğim günler (Tercih)")).to_have_value("3,5")
            expect(page.get_by_label("🏖️ İzinli olduğum günler (İzin)")).to_have_value("10-12")
            expect(page.get_by_role("button", name="📨 Talebi gönder")).to_have_count(0)
            page.get_by_label("🏖️ İzinli olduğum günler (İzin)").fill("20")
            page.get_by_role("button", name="🔄 Talebi güncelle").click()
            _wait_idle(page)
            _no_exception(page)
            expect(page.get_by_text("Talebin iletildi")).to_be_visible()
            requests = _with_db(lambda db: db.list_team_requests(OWNER))
            assert [(r["person"], r["days"]) for r in requests] == [
                ("Talep Ali", {"tercih": [3, 5], "izin": [20]}),
            ]

            # Yönetici karar verince talep sahibi sonucu görür.
            month_text = f"{TR_AY_ADLARI[next_month]} {next_year}"
            for status, text in (("approved", f"{month_text} talebin onaylandı"),
                                 ("rejected", f"{month_text} talebin reddedildi")):
                _with_db(lambda db: db.decide_team_request(OWNER, requests[0]["id"], status))
                page.reload()
                page.get_by_role("tab", name="📝 Talep Gönder").wait_for()
                _wait_idle(page)
                _no_exception(page)
                expect(page.get_by_text(text)).to_be_visible()
                expect(page.get_by_text("onay bekleyen talebin")).to_have_count(0)
                expect(page.get_by_role("button", name="📨 Talebi gönder")).to_be_visible()
        finally:
            browser.close()


def test_kisi_yalniz_kendi_ucret_dokumunu_gorur(shared):
    url, data = shared
    today = data["today"]
    prev_year, prev_month = data["previous"]
    expected = kisi_ucret_dokumu(
        range(5, 28, 2), prev_year, prev_month, {"title": "Tabip", "risky_unit": True}, None, "Ücret Ali")
    assert expected["toplam"] > 0
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Ücret Ali", all_rows=False)
            _wait_idle(page, 1.0)
            _enter_pin(page, "2468")
            page.get_by_role("combobox", name="Ay:").press("ArrowDown")
            page.get_by_role("option", name=f"{TR_AY_ADLARI[prev_month]} {prev_year}").click()
            _wait_idle(page)
            _no_exception(page)
            title = f"💰 Tahmini nöbet ücretim: {tr_sayi(expected['toplam'])} ₺"
            page.get_by_text(title).click()
            _wait_idle(page)
            expect(page.get_by_text("12 nöbet = 288 saat")).to_be_visible()
            expect(page.get_by_text("Tabip, riskli birim (%50)")).to_be_visible()
            pay_table = page.locator("[data-testid='stExpander'] [data-testid='stDataFrame']")
            expect(pay_table).to_contain_text("Gece (20-08)")
            expect(pay_table).to_contain_text(f"{tr_sayi(expected['satirlar']['gece'][1])} ₺")
            # Tüm liste açılsa da yalnız kendi ücreti görünür.
            page.get_by_text("Tüm listeyi göster", exact=True).click()
            _wait_idle(page)
            expect(page.get_by_text("💰 Tahmini nöbet ücretim")).to_have_count(1)
        finally:
            browser.close()


def test_takvim_aboneligi_ve_iptal(shared):
    url, data = shared
    with sync_playwright() as p:
        browser, page = _open(p, f"{url}/?paylas={data['permanent']}")
        try:
            _choose(page, "Ücret Ali", all_rows=False)
            expect(page.get_by_text("Telefon takvimime ekle", exact=False)).to_be_visible()
            expect(page.get_by_text("📅 Bu ayı indir (.ics) · Tek seferlik", exact=True)).to_be_visible()
            page.get_by_text("Telefon takvimime ekle", exact=False).click()
            expect(page.get_by_text("Aboneliklerimi yönet", exact=True)).to_have_count(0)
            page.get_by_role("button", name="Yeni abonelik bağlantısı oluştur").click()
            link = page.locator("code").filter(has_text="/takvim/").first
            _wait_idle(page)
            link.wait_for(state="visible")
            feed = link.text_content().strip()
            assert feed.startswith(url + "/takvim/")
            anonymous = p.request.new_context()
            response = anonymous.get(feed)
            assert response.status == 200
            assert response.text().count("BEGIN:VEVENT") == 12
            assert "Birlikte: Ücret Veli" in response.text().replace("\r\n ", "")
            _enter_pin(page, "2468")
            page.get_by_text("Aboneliklerimi yönet", exact=True).click()
            page.get_by_role("button", name="Abonelik bağlantısını iptal et").click()
            page.get_by_text("Bağlantı kapatıldı.", exact=False).wait_for()
            assert anonymous.get(feed).status == 404
            anonymous.dispose()
        finally:
            browser.close()
