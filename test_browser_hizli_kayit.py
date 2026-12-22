"""Hızlı art arda tıklamada yanlış "başka yerde değiştirilmiş" uyarısı çıkmamalı.

Gerçek Streamlit, Chromium ve PostgreSQL ile çalışır; TEST_DATABASE_URL
tanımlı değilse atlanır. Telefonda hücrelere hızlıca dokunmak, kaydın hemen
ardından gelen yeniden çalıştırmayla betiği kesiyordu: veri yazılıyor ama
oturumdaki sürüm güncellenmiyor, sonraki kayıt kendi kaydını "başka yerde
değişmiş" sanıyordu.
"""

import contextlib
import os
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import pytest

# TEST_DATABASE_URL yoksa test_browser_yedek içe aktarılırken bu dosya da atlanır.
from test_browser_yedek import _cell, _open_app, _toggle, app_url  # noqa: F401  (fixture)
from test_browser_nobet import APP_DIR, _day_button, _no_exception, _wait_idle

TEAM = "Hızlı Ali, Hızlı Ayşe, Hızlı Can"


def test_hizli_tiklamada_kayit_cakismasi_cikmaz(app_url):  # noqa: F811
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, TEAM)
        try:
            _wait_idle(page)
            # Önceki çalışma bitmeden yeni dokunuşlar: her biri betiği yarıda keser.
            for round_ in range(4):
                for day in range(10):
                    _day_button(page, "Hızlı Ali", day).click(no_wait_after=True)
                    time.sleep(0.05 * (round_ + 1))
            _wait_idle(page)
            # Ardından tek tek yapılan değişikliklerin her biri de kaydedilmeli.
            _toggle(page, "Hızlı Ayşe", 0, "✓")
            _toggle(page, "Hızlı Can", 1, "✓")
            _toggle(page, "Hızlı Ayşe", 0, "·")
            text = page.locator("body").inner_text()
            assert "başka bir yerde" not in text
            assert "kaydedilemedi" not in text
            _no_exception(page)
            ali = [_cell(page, "Hızlı Ali", day) for day in range(10)]
            # Sayfa yenilenince son hâl veritabanından aynen gelmeli.
            page.reload()
            _wait_idle(page)
            page.get_by_text("✏️ Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.0)
            assert [_cell(page, "Hızlı Ali", day) for day in range(10)] == ali
            assert _cell(page, "Hızlı Ayşe", 0) == "·"
            assert _cell(page, "Hızlı Can", 1) == "✓"
        finally:
            browser.close()


def test_art_arda_dokunuslarin_hepsi_islenir(app_url):  # noqa: F811
    """Önceki çizim bitmeden gelen dokunuşlar tek çalıştırmada birleşir; hepsi işlenmeli.

    Eskiden ilk basılan düğme işlenip sayfa hemen baştan çiziliyor, aynı
    çalıştırmadaki diğer dokunuşlar sessizce kayboluyordu.
    """
    from playwright.sync_api import sync_playwright
    team = "Dokunuş Ali, Dokunuş Ayşe, Dokunuş Can"
    days = [0, 2, 4, 6, 8]
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, team)
        try:
            _wait_idle(page)
            for _ in range(2):
                for day in days:
                    _day_button(page, "Dokunuş Ayşe", day).click(no_wait_after=True)
                    time.sleep(0.25)
                _wait_idle(page)
                _no_exception(page)
                expected = "✓" if _ == 0 else "·"
                assert [_cell(page, "Dokunuş Ayşe", day) for day in days] == [expected] * len(days)
            # Son hâl veritabanına da aynen yazılmış olmalı.
            for day in days:
                _day_button(page, "Dokunuş Ayşe", day).click(no_wait_after=True)
                time.sleep(0.25)
            _wait_idle(page)
            page.reload()
            _wait_idle(page)
            page.get_by_text("✏️ Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.0)
            assert [_cell(page, "Dokunuş Ayşe", day) for day in days] == ["✓"] * len(days)
        finally:
            browser.close()


def test_basili_tutulan_hucre_yeniden_cizimde_kaybolmaz(app_url):  # noqa: F811
    """Parmak hücreye basılıyken sayfa yeniden çizilirse dokunuş yine de işlenmeli.

    Yeniden çizim tabloyu baştan kurduğundan, basılan düğme bırakılmadan
    yerinden sökülüyor ve tarayıcı o tıklamayı hiç göndermiyordu. Telefonda
    uzun dokunuşta ya da sunucu yavaşken (CI) arada bir dokunuş kayboluyordu.
    Yeniden çizimi sunucudan gelen gerçek bir ikinci dokunuşla tetikleriz.
    """
    from playwright.sync_api import sync_playwright
    team = "Basılı Ali, Basılı Ayşe, Basılı Can"
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, team)
        try:
            _wait_idle(page)
            target = _day_button(page, "Basılı Ayşe", 0)
            target.scroll_into_view_if_needed()
            original = target.element_handle()
            box = target.bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            assert original.evaluate("""b => {
                const r = b.getBoundingClientRect();
                return b.contains(document.elementFromPoint(r.x+r.width/2, r.y+r.height/2));
            }""")
            page.mouse.down()
            # Başka bir hücre için dokunuşu sayfanın kendi yoluyla gönderir; sunucu işleyip tabloyu yeniden çizer.
            before = page.evaluate("document.querySelector('.nobet-grid').__html")
            page.evaluate("""() => {
                const host = document.querySelector('.nobet-grid').parentElement;
                const { data, setTriggerValue } = host.__nobet;
                setTriggerValue('taps', [{ id: 'dis-1', p: data.people[1], c: data.cols[2],
                                           mode: data.mode, period: data.period }]);
            }""")
            # Yeni tablo geldi: ya çizildi ya da (düzeltmeden sonra) basış bitene kadar bekletildi.
            page.wait_for_function(
                """(before) => {
                    const host = document.querySelector('.nobet-grid').parentElement;
                    return host.__repaint === true || host.__nobet.data.html !== before;
                }""", arg=before,
            )
            # Üstte bir uyarı satırı belirse bile ilk hücre seçilmeli.
            page.locator(".nobet-grid").evaluate("e => e.style.transform = 'translateY(48px)'")
            page.mouse.up()
            page.locator(".nobet-grid").evaluate("e => e.style.transform = ''")
            _wait_idle(page)
            assert original.evaluate("button => button.isConnected")
            assert [_cell(page, "Basılı Ayşe", day) for day in (0, 2)] == ["✓", "✓"]
            _no_exception(page)
        finally:
            browser.close()


def _saved_preferences():
    """Girişsiz kullanıcının en son kaydedilen tercih tablosu (kişi -> gün -> kod)."""
    import json
    import os

    from test_browser_yedek import TEST_DB
    env_backup = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = TEST_DB
    try:
        import db
        conn = db._connect()
        with conn, conn.cursor() as cur:
            cur.execute("SELECT pref_json FROM schedules WHERE owner = '' ORDER BY updated_at DESC LIMIT 1")
            row = cur.fetchone()
        conn.close()
    finally:
        if env_backup is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = env_backup
    return json.loads(row[0]) if row and row[0] else {}


def _pref_button(page, person, day_index):
    row = page.locator(".st-key-preference-grid [data-testid='stHorizontalBlock']").filter(
        has=page.locator("b", has_text=person)
    ).first
    return row.locator(":scope > [data-testid='stColumn']").nth(day_index + 1).get_by_role("button")


def _pref_code(person, day_index):
    prefs = _saved_preferences()
    days = list(prefs)
    return prefs[days[day_index]].get(person, 0) if days else 0


def test_tercihler_toplu_kaydedilir(app_url):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright
    person = "Tercih Ali"
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, f"{person}, Tercih Ayşe, Tercih Can")
        try:
            _wait_idle(page)
            # Kayıtlı bir başlangıç: çizelgede bir değişiklik hemen kaydedilir.
            _toggle(page, "Tercih Ayşe", 5, "✓")
            page.get_by_text("🎨 Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            page.get_by_role("button", name="🟩Tercih").click()
            _wait_idle(page, 1.0)
            for day in (0, 1):
                _pref_button(page, person, day).click()
                expect(_pref_button(page, person, day)).to_have_text("T")
            _wait_idle(page, 1.0)
            # Her dokunuşta yazılmaz; kaydedilmedi notu ve Kaydet tuşu görünür.
            expect(page.get_by_text("Tercih değişiklikleri henüz kaydedilmedi")).to_be_visible()
            assert _pref_code(person, 0) == 0
            page.get_by_role("button", name="💾 Tercihleri Kaydet").click()
            _wait_idle(page, 1.0)
            expect(page.get_by_text("Tercih değişiklikleri henüz kaydedilmedi")).to_have_count(0)
            assert (_pref_code(person, 0), _pref_code(person, 1)) == (1, 1)
            # Nöbet Ata moduna geçmek bekleyen tercihleri kaydeder.
            _pref_button(page, person, 2).click()
            expect(_pref_button(page, person, 2)).to_have_text("T")
            _wait_idle(page, 1.0)
            assert _pref_code(person, 2) == 0
            page.get_by_text("✏️ Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.0)
            assert _pref_code(person, 2) == 1
            text = page.locator("body").inner_text()
            assert "başka bir yerde" not in text and "kaydedilemedi" not in text
            _no_exception(page)
        finally:
            browser.close()


def test_kaydedilmemis_tercihler_yenilemede_kaybolmaz(app_url):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright
    person = "Bekleyen Ali"
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, f"{person}, Bekleyen Ayşe, Bekleyen Can")
        try:
            _wait_idle(page)
            _toggle(page, "Bekleyen Ayşe", 5, "✓")
            page.get_by_text("🎨 Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            page.get_by_role("button", name="🟥İzin").click()
            _wait_idle(page, 1.0)
            for day in (0, 1):
                _pref_button(page, person, day).click()
                expect(_pref_button(page, person, day)).to_have_text("İ")
            _wait_idle(page, 1.5)
            expect(page.get_by_text("Tercih değişiklikleri henüz kaydedilmedi")).to_be_visible()
            assert _pref_code(person, 0) == 0
            # Kaydetmeden yenile: işaretler tarayıcıdan geri gelir ve kaydedilir.
            page.reload()
            _wait_idle(page)
            assert (_pref_code(person, 0), _pref_code(person, 1)) == (3, 3)
            page.get_by_text("🎨 Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            expect(_pref_button(page, person, 0)).to_have_text("İ")
            expect(page.get_by_text("Tercih değişiklikleri henüz kaydedilmedi")).to_have_count(0)
            # Kaydedildikten sonra yenilemek aynı tercihleri bir daha uygulamaz.
            page.get_by_role("button", name="⬜Nötr").click()
            _wait_idle(page, 1.0)
            _pref_button(page, person, 0).click()
            expect(_pref_button(page, person, 0)).to_have_text("·")
            page.get_by_role("button", name="💾 Tercihleri Kaydet").click()
            _wait_idle(page, 1.5)
            page.reload()
            _wait_idle(page)
            assert _pref_code(person, 0) == 0
            text = page.locator("body").inner_text()
            assert "başka bir yerde" not in text and "kaydedilemedi" not in text
            _no_exception(page)
        finally:
            browser.close()


def _start_slow_db_proxy(target_url, one_way_ms):
    """Veritabanına giden her pakete gecikme ekleyen yerel aracı; yeni adresi döner.

    Canlıda veritabanı uzakta (Frankfurt); kayıt yaklaşık bir saniye sürüyor.
    Yereldeki anlık veritabanında hızlı dokunuş kaydın ortasına denk gelmiyordu.
    """
    import asyncio
    import threading
    from urllib.parse import urlsplit

    target = urlsplit(target_url)
    delay = one_way_ms / 1000
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    async def pipe(reader, writer):
        queue = asyncio.Queue()

        async def read():
            while True:
                data = await reader.read(65536)
                await queue.put((time.monotonic() + delay, data))
                if not data:
                    return

        async def write():
            while True:
                due, data = await queue.get()
                await asyncio.sleep(max(0, due - time.monotonic()))
                if not data:
                    writer.close()
                    return
                writer.write(data)
                await writer.drain()

        await asyncio.gather(read(), write(), return_exceptions=True)

    async def handle(client_reader, client_writer):
        server_reader, server_writer = await asyncio.open_connection(target.hostname, target.port or 5432)
        await asyncio.gather(pipe(client_reader, server_writer), pipe(server_reader, client_writer),
                             return_exceptions=True)

    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.start_server(handle, "127.0.0.1", port))
        ready.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    ready.wait(5)
    return target._replace(netloc=f"{target.netloc.rsplit('@', 1)[0]}@127.0.0.1:{port}").geturl()


@pytest.fixture(scope="module")
def slow_db_app_url():
    from test_browser_yedek import TEST_DB, _clear_anonymous_data
    _clear_anonymous_data()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": _start_slow_db_proxy(TEST_DB, 75), "GIRISSIZ_KULLANIM": "1"}
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "nobet.py", "--server.port", str(port),
         "--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=APP_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                with urlopen(f"{url}/_stcore/health", timeout=1):
                    break
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(0.2)
        else:
            raise TimeoutError("Streamlit did not become ready")
        yield url
    finally:
        server.terminate()
        server.wait(timeout=10)
        _clear_anonymous_data()


def test_kayit_surerken_dokunmak_cakisma_uyarisi_vermez(slow_db_app_url):
    """Kayıt sürerken gelen dokunuş yeni bir çalıştırma başlatır; ikisi aynı sürümle yazıp çakışmamalı.

    Streamlit'in "hızlı yeniden çalıştırma" ayarı açıkken yeni dokunuş, önceki
    çalıştırma veritabanına yazarken ikinci bir çalıştırmayı hemen başlatıyordu.
    İkincisi ilkinin henüz güncellemediği sürümle yazıp kendi kaydını "başka bir
    yerde değiştirilmiş" sanıyordu (uyarıdaki iki oturum numarası aynıydı).
    """
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, slow_db_app_url, "Yarış Ali, Yarış Ayşe, Yarış Can")
        try:
            _wait_idle(page)
            _toggle(page, "Yarış Ayşe", 5, "✓")
            for day in range(3):
                _day_button(page, "Yarış Ali", day).click(no_wait_after=True)
                time.sleep(0.3)  # ilk kayıt veritabanında sürerken
                _day_button(page, "Yarış Can", day).click(no_wait_after=True)
                _wait_idle(page, 1.0)
                text = page.locator("body").inner_text()
                assert "başka bir yerde" not in text, f"{day}. turda sahte çakışma"
            assert "kaydedilemedi" not in text
            _no_exception(page)
            page.reload()
            _wait_idle(page)
            page.get_by_text("✏️ Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.0)
            # Hepsi kaydedilmiş olmalı (ardışık günler kural işaretiyle görünebilir).
            for person in ("Yarış Ali", "Yarış Can"):
                assert "·" not in [_cell(page, person, day) for day in range(3)]
        finally:
            browser.close()


@contextlib.contextmanager
def _settings_save_held():
    """Ayar kaydını veritabanında bekletir: uzak veritabanında süren kaydın yerini tutar."""
    import psycopg2
    from test_browser_yedek import TEST_DB
    conn = psycopg2.connect(TEST_DB)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM app_settings FOR UPDATE")
            yield conn
    finally:
        conn.close()


def _wait_save_blocked():
    """Kayıt veritabanında kilit bekleyene kadar bekler."""
    import psycopg2
    from test_browser_yedek import TEST_DB
    conn = psycopg2.connect(TEST_DB)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            for _ in range(80):
                cur.execute("SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                            "AND datname = current_database()")
                if cur.fetchone()[0]:
                    return
                time.sleep(0.05)
        raise AssertionError("Kayıt başlamadı")
    finally:
        conn.close()


def _saved_limits():
    import json
    import psycopg2
    from test_browser_yedek import TEST_DB
    conn = psycopg2.connect(TEST_DB)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT value FROM app_settings")
            return json.loads(cur.fetchone()[0]).get("limits", "")
    finally:
        conn.close()


def _open_with_limits(playwright, app_url, team):  # noqa: F811
    """Üç kişinin hafta sonu sınırı 3 olan sayfa; bağlantısı testten koparılabilir."""
    from test_browser_yedek import _clear_anonymous_data, _launch
    _clear_anonymous_data()
    browser = _launch(playwright)
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.add_init_script("""
        const Real = window.WebSocket;
        window.__sockets = [];
        window.WebSocket = class extends Real {
            constructor(...args) { super(...args); window.__sockets.push(this); }
        };
    """)
    page.goto(app_url)
    page.get_by_text("⚙️ Ayarlar").wait_for()
    _wait_idle(page)
    name = page.get_by_role("textbox", name="1. kişi", exact=True)
    if not name.is_visible():
        page.get_by_text("⚙️ Ayarlar").click()
    name.fill(team)
    name.press("Tab")
    _wait_idle(page, 1.0)
    for i in (1, 2, 3):
        _set_weekend(page, i, "3")
        _wait_idle(page, 1.0)
    assert _saved_limits().count(":3") == 3
    return browser, page


def _set_weekend(page, row, value):
    box = page.get_by_role("spinbutton", name=f"{row}. kişi en fazla hafta sonu", exact=True)
    box.fill(value)
    box.press("Tab")


def test_kayit_surerken_baglanti_kopunca_ayar_cakismasi_cikmaz(app_url):  # noqa: F811
    """Telefonda bağlantı kayıt sürerken bir an kopup gelirse uygulama kendi kaydıyla çakışmamalı.

    Yeniden bağlanan sayfa, eski çalıştırma hâlâ veritabanına yazarken yenisini
    başlatıyordu; yenisi eski sürümle yazıp "başka bir yerde değiştirilmiş" sanıyor
    ve ondan sonraki hiçbir ayar kaydedilmiyordu.
    """
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser, page = _open_with_limits(playwright, app_url, "Kopuk Ali, Kopuk Ayşe, Kopuk Can")
        try:
            with _settings_save_held():
                _set_weekend(page, 1, "")
                _wait_save_blocked()
                _set_weekend(page, 2, "")
                time.sleep(0.3)
                page.evaluate("window.__sockets.at(-1).close()")
                page.wait_for_function("window.__sockets.at(-1).readyState === 1 && window.__sockets.length > 1")
                time.sleep(3)  # yeni çalıştırma kayda ulaşsın
            _wait_idle(page)
            assert "başka bir yerde" not in page.locator("body").inner_text()
            assert _saved_limits() == "Kopuk Can:0-999:3"
            _no_exception(page)
        finally:
            browser.close()


def test_kayit_surerken_geri_alinan_sinir_da_kaydedilir(app_url):  # noqa: F811
    """Bir sayı yazılıp kaydı sürerken silinirse silme de kaydedilmeli.

    Kayıt bitince gelen dokunuş betiği kesiyor, "son kaydedilen" eski kalıyordu;
    eski hâle dönüş "değişiklik yok" sayılıp veritabanında yazılan sayı duruyordu.
    """
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser, page = _open_with_limits(playwright, app_url, "Geri Ali, Geri Ayşe, Geri Can")
        try:
            with _settings_save_held():
                _set_weekend(page, 1, "5")
                _wait_save_blocked()
                _set_weekend(page, 1, "3")
                time.sleep(0.5)
            _wait_idle(page)
            assert _saved_limits().splitlines()[0] == "Geri Ali:0-999:3"
        finally:
            browser.close()


def test_sinirlari_temizle_tek_dokunusta_hepsini_bosaltir(app_url):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright
    with sync_playwright() as playwright:
        browser, page = _open_with_limits(playwright, app_url, "Temiz Ali, Temiz Ayşe, Temiz Can")
        try:
            most = page.get_by_role("spinbutton", name="2. kişi en fazla nöbet", exact=True)
            most.fill("5")
            most.press("Tab")
            _wait_idle(page, 1.0)
            assert "Temiz Ayşe:0-5:3" in _saved_limits()
            page.get_by_role("button", name="Sınırları temizle").click()
            _wait_idle(page, 1.0)
            for i in (1, 2, 3):
                for kind in ("nöbet", "hafta sonu"):
                    expect(page.get_by_role("spinbutton", name=f"{i}. kişi en fazla {kind}", exact=True)).to_have_value("")
            expect(page.get_by_role("textbox", name="2. kişi", exact=True)).to_have_value("Temiz Ayşe")
            expect(page.get_by_role("button", name="Sınırları temizle")).to_be_disabled()
            assert _saved_limits() == ""
            _no_exception(page)
        finally:
            browser.close()
