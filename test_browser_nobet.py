"""Browser regression for manual assignment totals.

Run with: python -m pytest test_browser_nobet.py -v
Requires Playwright and Chromium (set CHROMIUM_EXECUTABLE if not on PATH).
"""

import csv
import io
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect, sync_playwright


APP_DIR = Path(__file__).resolve().parent
PERSON = "Browser Test Ali"


@pytest.fixture(scope="module")
def app_url():
    # Run an independent server with no database so existing saved schedules
    # cannot change the initial count or overwrite a real user's data.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": ""}
    server = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "nobet.py",
            "--server.port", str(port), "--server.address", "127.0.0.1",
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=APP_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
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
            except (URLError, TimeoutError):
                time.sleep(0.2)
        else:
            raise TimeoutError("Streamlit did not become ready")
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
        server.stderr.close()


def displayed_total(page):
    """Copy the visible Nöbet Yükü grid and read its Toplam column."""
    page.get_by_role("tab", name="Analiz", exact=True).click()
    heading = page.get_by_text("Nöbet Yükü", exact=True)
    table = heading.locator("xpath=following::div[@data-testid='stDataFrame'][1]")
    table.scroll_into_view_if_needed()
    # Glide renders the table to a canvas, not HTML cells. Its scroll surface
    # supports select-all/copy of the displayed cells as tab-separated text.
    table.locator(".dvn-scroller").click(position={"x": 120, "y": 55})
    table.locator("[data-testid='data-grid-canvas']").focus()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.press("ControlOrMeta+C")
    text = page.evaluate("navigator.clipboard.readText()")
    rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
    # The copied grid has no header; column 0 is the index and column 1 is
    # Toplam (see the Nöbet Yükü dataframe in nobet.py).
    person_row = next(row for row in rows if row and row[0] == PERSON)
    assert len(person_row) > 1, f"Grid copy did not include Toplam: {text!r}"
    page.get_by_role("tab", name="Tablo", exact=True).click()
    return int(person_row[1])


def wait_for_total(page, expected):
    deadline = time.monotonic() + 10
    actual = None
    while time.monotonic() < deadline:
        actual = displayed_total(page)
        if actual == expected:
            return
        time.sleep(0.2)
    assert actual == expected, f"Nöbet Yükü Toplam remained {actual}, expected {expected}"


def test_manual_assignment_updates_visible_total_without_simulation(app_url):
    browser_path = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, executable_path=browser_path,
            args=["--no-sandbox"],
        )
        try:
            context = browser.new_context(
                accept_downloads=True, viewport={"width": 1600, "height": 1000},
                permissions=["clipboard-read", "clipboard-write"],
            )
            page = context.new_page()
            _goto(page, app_url)
            _set_team(page, f"{PERSON}, Browser Test Ayşe")
            # Streamlit hides the native radio input; click its visible label.
            page.get_by_text("Nöbet Ata/Kaldır", exact=True).click()

            grid = page.locator(".st-key-schedule-grid")
            row = grid.locator("[data-testid='stHorizontalBlock']").filter(
                has=page.locator("b", has_text=PERSON)
            ).first
            first_day = row.locator(":scope > [data-testid='stColumn']").nth(1).get_by_role("button")
            baseline = displayed_total(page)
            assert baseline == 0
            assert first_day.inner_text() == "·"
            first_day.click()
            first_day.get_by_text("✓").wait_for()
            wait_for_total(page, baseline + 1)
            first_day.click()
            first_day.get_by_text("·").wait_for()
            wait_for_total(page, baseline)
        finally:
            browser.close()

def _open_app(playwright, app_url, team, color_scheme="light"):
    browser_path = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    browser = playwright.chromium.launch(headless=True, executable_path=browser_path, args=["--no-sandbox"])
    page = browser.new_context(viewport={"width": 1600, "height": 1000}, color_scheme=color_scheme).new_page()
    _goto(page, app_url)
    _set_team(page, team)
    page.get_by_text("Nöbet Ata/Kaldır", exact=True).click()
    return browser, page


def _goto(page, app_url):
    """Sayfayı açar ve ilk çizimin bitmesini bekler.

    Ayarlar paneli açılışta kısa bir an kapalı çizilip sonra açılıyor; o arada
    "görünmüyor" deyip başlığa tıklamak açılacak paneli kapatırdı
    (test_browser_yedek._open_app ile aynı bekleme).
    """
    page.goto(app_url)
    page.get_by_text("Ayarlar", exact=True).wait_for()
    _wait_idle(page)


# Ayarlar'ın katlanan bölümleri: kutu adı -> bölüm başlığının başı (başlık düğmesi içindekini söyler).
_BOLUMLER = {
    "🩺 Ünvan:": "💰 Ücret: ",
    "💰 Saat Ücreti (TL):": "💰 Ücret: ",
    "🏷️ Görev yerleri:": "🏷️ Görev yerleri: ",
    "Yasak: kişi 1": "🚫 Birlikte çalışamayanlar: ",
    "Birlikte: kişi 1": "🤝 Birlikte çalışmak isteyenler: ",
}


def _bolum_basligi(page, oneki):
    return page.get_by_text(re.compile("^" + re.escape(oneki))).first


def _liste_ac(page, combobox, secenek):
    """Açılır listeyi ok tuşuyla açar. Bölüm açıldıktan sonra çalışma bitene kadar beklenir;
    tek deneme yapılır (yeniden deneme gerçek bir kaybolan dokunuşu gizlerdi)."""
    _wait_idle(page, 1.0)
    combobox.press("ArrowDown")
    page.get_by_role("option", name=secenek).wait_for()


def _bolumu_ac(page, box, oneki):
    """Kutu görünmüyorsa bölüm başlığına tıklar (Ayarlar açık olmalı)."""
    baslik = _bolum_basligi(page, oneki)
    baslik.wait_for()
    try:  # bölüm önceden açıksa kutu birazdan çizilir; başlığa tıklamak onu kapatırdı
        box.wait_for(timeout=1500)
        return
    except PlaywrightTimeoutError:
        pass
    for _ in range(3):
        if box.is_visible():
            return
        baslik.click()
        try:
            box.wait_for(timeout=3000)
        except PlaywrightTimeoutError:
            pass
    box.wait_for()


def _settings_box(page, role, name):
    """Ayarlar paneli ekip girilince kapanır; gerekirse açıp alanı döndür.

    Panelin açık/kapalı durumu sunucuda tutulur: sayfa ilk yüklenirken (içi henüz
    çizilmeden) başlığa tıklamak açık gelecek paneli kapatırdı, önce çizim beklenir.
    Ücret, Görev yerleri ve ikili kuralları katlı bölümlerde durur: panel açıkken de alan
    görünmez, bu yüzden panelin açıklığı bölüm başlığından anlaşılır.
    """
    box = page.get_by_role(role, name=name)
    page.get_by_text("Ayarlar", exact=True).wait_for()
    oneki = _BOLUMLER.get(name)
    if oneki:
        baslik = _bolum_basligi(page, oneki)
        if not baslik.is_visible():
            _wait_idle(page, 1.0)
            if not baslik.is_visible():
                page.get_by_text("Ayarlar", exact=True).click()
        _bolumu_ac(page, box, oneki)
        return box
    if not box.is_visible():
        _wait_idle(page, 1.0)
        if not box.is_visible():
            page.get_by_text("Ayarlar", exact=True).click()
    box.wait_for()
    return box


def _team_box(page, row):
    return page.get_by_role("textbox", name=f"{row}. kişi", exact=True)


def _team_values(page):
    _settings_box(page, "textbox", "1. kişi")
    values = []
    while _team_box(page, len(values) + 1).count():
        values.append(_team_box(page, len(values) + 1).input_value())
    return [v for v in values if v]


def _set_team(page, team, rename_answer="Yeni kişi"):
    """Ekip tablosunu verilen listeye getirir: boşsa virgüllü liste son satıra
    yapıştırılır, doluysa satırlar tek tek düzeltilir, fazla satırlar silinir."""
    names = [n.strip() for n in team.split(",") if n.strip()]
    current = _team_values(page)
    if not current:
        box = _team_box(page, 1)
        box.fill(team)
        box.press("Tab")
        _wait_idle(page, 1.5)
        return
    for i, name in enumerate(names, start=1):
        box = _team_box(page, i)
        if box.input_value() != name:
            box.fill(name)
            box.press("Tab")
            _wait_idle(page, 1.5)
            _answer_rename(page, rename_answer)
    while _team_box(page, len(names) + 1).count() and _team_box(page, len(names) + 1).input_value():
        box = _team_box(page, len(names) + 1)
        box.fill("")
        box.press("Tab")
        _wait_idle(page, 1.5)


def _answer_rename(page, answer):
    """Satıra başka ad yazılınca çıkan "Aynı kişi mi?" sorusunu (varsa) cevaplar."""
    button = page.locator(".st-key-ad-degisikligi-sorusu").get_by_role("button", name=answer)
    if button.count():
        button.first.click()
        _wait_idle(page, 1.5)


def _no_exception(page):
    assert page.locator("[data-testid='stException']").count() == 0, \
        page.locator("[data-testid='stException']").first.inner_text()


def _wait_idle(page, seconds=3.0):
    """Sayfa yeniden çizimi bitene kadar bekle; sürekli çalışıyorsa hata ver."""
    status = page.locator("[data-testid='stStatusWidget']")
    deadline = time.monotonic() + 20
    quiet_since = None
    while time.monotonic() < deadline:
        if status.count() and status.first.is_visible():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= seconds:
            return
        time.sleep(0.1)
    raise AssertionError("Sayfa durmadan yeniden çiziliyor (sonsuz döngü?)")


def _day_button(page, person, day_index):
    row = page.locator(".st-key-schedule-grid [data-testid='stHorizontalBlock']").filter(
        has=page.locator("b", has_text=person)
    ).first
    return row.locator(":scope > [data-testid='stColumn']").nth(day_index + 1).get_by_role("button")


def test_excel_yukleme_bir_kez_islenir_ve_dongu_olmaz(app_url, tmp_path):
    import pandas as pd
    from datetime import datetime
    now = datetime.now()
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    path = tmp_path / "liste.xlsx"
    pd.DataFrame({
        "Tarih": [f"01.{month:02d}.{year}"],
        "Görev1": [PERSON],
        "Görev2": ["-"],
    }).to_excel(path, sheet_name="Günlük Liste", index=False)

    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, f"{PERSON}, Browser Test Ayşe")
        try:
            assert page.locator("[data-testid='stException']").count() == 0
            page.locator("summary", has_text="Excel’den yükle").click()
            page.locator("[data-testid='stFileUploader'] input[type=file]").set_input_files(str(path))
            page.get_by_text("Diğer günler korunacak").wait_for(timeout=20000)
            assert _day_button(page, PERSON, 0).inner_text() != "✓"
            page.get_by_role("button", name="Taslağa uygula").click()
            page.get_by_text("gün taslağa işlendi").wait_for(timeout=20000)
            _wait_idle(page)
            assert _day_button(page, PERSON, 0).inner_text() == "✓"
            # Dosya kutuda dururken elle yapılan değişiklik Excel'le ezilmemeli.
            page.keyboard.press("Escape")
            second = _day_button(page, "Browser Test Ayşe", 1)
            second.click()
            second.get_by_text("✓").wait_for()
            _wait_idle(page)
            assert _day_button(page, "Browser Test Ayşe", 1).inner_text() == "✓"
            assert page.locator("[data-testid='stException']").count() == 0
        finally:
            browser.close()


def test_isim_duzeltilince_nobetler_korunur(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Rename Ali, Rename Ayşe")
        try:
            first = _day_button(page, "Rename Ali", 0)
            first.click()
            first.get_by_text("✓").wait_for()
            _wait_idle(page)
            _set_team(page, "Rename Ali Can, Rename Ayşe", rename_answer="Aynı kişi")
            _wait_idle(page)
            _no_exception(page)
            assert _day_button(page, "Rename Ali Can", 0).inner_text() == "✓"
        finally:
            browser.close()


def test_ekip_satir_satir_siralaninca_nobetler_yer_degistirmez(app_url):
    # Maymun bulgusu: satırlar tek tek yeniden yazılırken ara adımlar ad
    # değişikliği sanılıyor, nöbetler başka kişiye geçiyordu.
    team = ["Sıra Ali", "Sıra Ayşe", "Sıra Can", "Sıra Deniz"]
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, ", ".join(team))
        try:
            for day, person in enumerate(team):
                button = _day_button(page, person, day)
                button.click()
                button.get_by_text("✓").wait_for()
                _wait_idle(page, 1.5)
            _set_team(page, "Sıra Deniz, Sıra Ali, Sıra Ayşe, Sıra Can")
            _no_exception(page)
            for day, person in enumerate(team):
                cells = [_day_button(page, person, d).inner_text() for d in range(len(team))]
                assert cells == ["✓" if d == day else "·" for d in range(len(team))], (person, cells)
        finally:
            browser.close()


def test_simulasyon_takvim_ve_analiz_karanlik_modda_hatasiz(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Sim Ali, Sim Ayşe, Sim Can, Sim Deniz, Sim Ece",
                                  color_scheme="dark")
        try:
            page.get_by_role("button", name="Liste oluştur").click()
            _wait_idle(page)
            _no_exception(page)
            page.get_by_role("tab", name="Takvim").click()
            _wait_idle(page, 1.0)
            page.get_by_role("combobox", name="Kişiye göre filtrele:").click()
            page.get_by_role("option", name="Sim Ali").click()
            page.keyboard.press("Escape")  # Çoklu seçim menüsü açıkken sekmeler erişim ağacından gizlenir.
            page.get_by_text("Tercih Başarısı").wait_for()
            _wait_idle(page)
            _no_exception(page)
            page.get_by_role("tab", name="Analiz", exact=True).click()
            page.get_by_text("Nöbet Yükü", exact=True).wait_for()
            page.get_by_text("Tercih Özeti", exact=True).wait_for()
            _no_exception(page)
            # Günlük Liste sekmesi kaldırıldı; görev yeri takvimde değişir.
            assert page.get_by_role("tab", name="📋 Günlük Liste").count() == 0
        finally:
            browser.close()


def test_ayni_gorev_adi_numaralanir_ve_uzak_yil_secilir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Rol Ali, Rol Ayşe, Rol Can")
        try:
            # Ekip girişinin yeniden çizimi bitmeden yazılan görev adı CI'da kayboluyordu.
            _wait_idle(page)
            roles = _settings_box(page, "textbox", "🏷️ Görev yerleri:")
            roles.fill("AYB, AYB")
            roles.press("Enter")
            page.get_by_text("AYB → AYB 2").wait_for()
            year = _settings_box(page, "spinbutton", "📅 Yıl")
            year.fill("2031")
            year.press("Enter")
            _wait_idle(page)
            _no_exception(page)
        finally:
            browser.close()


def test_buyuk_ekip_hizli_duzenleme_modunda_acilir(app_url):
    team = ", ".join(f"Büyük {i}" for i in range(20))
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, team)
        try:
            page.get_by_text("hızlı düzenleme modunda").wait_for()
            _wait_idle(page)
            _no_exception(page)
        finally:
            browser.close()


def _whatsapp_first_day(page):
    page.get_by_text("📤 Dışa aktar").click()
    page.get_by_text("Diğer biçimler ve WhatsApp metni").click()
    code = page.locator("[data-testid='stPopoverBody'] [data-testid='stCode']").first
    code.wait_for()
    line = code.inner_text().splitlines()[2]
    page.keyboard.press("Escape")
    return line


def test_ekip_degisince_nobet_ve_gorev_yerleri_korunur(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Ek Ali, Ek Ayşe, Ek Can")
        try:
            for person in ("Ek Ali", "Ek Ayşe", "Ek Can"):
                cell = _day_button(page, person, 0)
                cell.click()
                cell.get_by_text("✓").wait_for()
                _wait_idle(page)
            # Görev sayısından fazla atanan kişi listede "Ek 1" olarak görünür.
            assert "Ek 1: Ek Can" in _whatsapp_first_day(page)

            # Ekipten çıkan kişinin nöbeti saklanır, geri yazılınca döner.
            _set_team(page, "Ek Ali, Ek Ayşe")
            _wait_idle(page)
            _set_team(page, "Ek Ali, Ek Ayşe, Ek Can")
            _wait_idle(page)
            _no_exception(page)
            assert _day_button(page, "Ek Can", 0).inner_text() == "✓"

            # Elle değiştirilen görev yerleri, ekibe biri eklenince korunur.
            cell = _day_button(page, "Ek Can", 0)
            cell.click()
            cell.get_by_text("·").wait_for()
            _wait_idle(page)
            page.get_by_role("tab", name="Takvim").click()
            page.locator(".st-key-cal_swap_1 button, [class*='st-key-cal_swap_1'] button").first.click()
            _wait_idle(page)
            before = _whatsapp_first_day(page)
            _set_team(page, "Ek Ali, Ek Ayşe, Ek Can, Ek Deniz")
            _wait_idle(page)
            _no_exception(page)
            assert _whatsapp_first_day(page) == before
        finally:
            browser.close()


def test_ayar_kutulari_art_arda_duzenlenebilir(app_url):
    # Eskiden art arda yapılan iki düzenlemeden ikincisi sessizce geri dönüyordu.
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Kutu 1")
        try:
            for team in ("Kutu 1, Kutu 2", "Kutu 1, Kutu 2, Kutu 3", "Kutu 1"):
                _set_team(page, team)
                _wait_idle(page)
                assert ", ".join(_team_values(page)) == team
            for roles in ("A, B", "C, D"):
                box = _settings_box(page, "textbox", "🏷️ Görev yerleri:")
                box.fill(roles)
                box.press("Enter")
                _wait_idle(page)
                assert _settings_box(page, "textbox", "🏷️ Görev yerleri:").input_value() == roles
            _no_exception(page)
        finally:
            browser.close()


def test_ayarlar_kapanirken_yazilan_isim_ve_ucret_kaybolmaz(app_url):
    # Enter/Tab'a basmadan doğrudan "Ayarlar" başlığına tıklanınca yazılan
    # kaybolmamalı; kapalı panelde ay oku ve yeniden çizimler ücreti eskiye döndürmemeli.
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Kapa Ali, Kapa Ayşe")
        try:
            _team_values(page)
            _team_box(page, 3).fill("Kapa Can")
            page.get_by_text("Ayarlar", exact=True).click()
            _wait_idle(page)
            assert not _team_box(page, 1).is_visible()
            _settings_box(page, "textbox", "1. kişi")
            _wait_idle(page)  # tablo satır satır çizilir; hepsi gelsin
            assert _team_values(page) == ["Kapa Ali", "Kapa Ayşe", "Kapa Can"]
            _settings_box(page, "spinbutton", "💰 Saat Ücreti (TL):").fill("275")
            page.get_by_text("Ayarlar", exact=True).click()
            _wait_idle(page)
            page.get_by_role("button", name="›").click()
            _wait_idle(page)
            page.get_by_role("button", name="‹").click()
            _wait_idle(page)
            _settings_box(page, "spinbutton", "💰 Saat Ücreti (TL):")
            _wait_idle(page)
            assert float(_settings_box(page, "spinbutton", "💰 Saat Ücreti (TL):").input_value()) == 275
            assert _team_values(page) == ["Kapa Ali", "Kapa Ayşe", "Kapa Can"]
            _no_exception(page)
        finally:
            browser.close()


def test_gecmis_ay_kilitli_acilip_tekrar_kilitlenir(app_url):
    # Açılış ayı gelecek aydır; üç ay geri gidince bitmesinin üzerinden 5 günden fazla geçmiş bir aya gelinir.
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Kilit Ali, Kilit Ayşe")
        try:
            assert page.get_by_role("button", name="🔓 Kilidi aç").count() == 0
            for _ in range(3):
                page.get_by_role("button", name="‹").click()
                _wait_idle(page)
            expect(page.get_by_role("button", name="🔓 Kilidi aç")).to_be_visible()
            expect(page.get_by_text("Bu ay kilitli", exact=False).first).to_be_visible()
            expect(page.locator(".st-key-grid-actions")).not_to_be_visible()
            page.get_by_role("button", name="🔓 Kilidi aç").click()
            _wait_idle(page)
            expect(page.get_by_role("button", name="🔒 Kilitle")).to_be_visible()
            page.get_by_role("button", name="🔒 Kilitle").click()
            _wait_idle(page)
            expect(page.get_by_role("button", name="🔓 Kilidi aç")).to_be_visible()
            _no_exception(page)
        finally:
            browser.close()


def test_unvan_secilince_saat_ucreti_gelir_ve_elle_degisir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Ücret Ali, Ücret Ayşe")
        try:
            unvan = _settings_box(page, "combobox", "🩺 Ünvan:")
            _wait_idle(page, 1.0)
            # Yoğun makinede ilk ok tuşu yutulabilir; liste açılana kadar birkaç kez dene.
            option = page.get_by_role("option", name="Tabip", exact=True)
            for _ in range(4):
                unvan.press("ArrowDown")
                try:
                    option.wait_for(timeout=5000)
                    break
                except PlaywrightTimeoutError:
                    page.keyboard.press("Escape")
            option.click()
            _wait_idle(page)
            rate = lambda: float(_settings_box(page, "spinbutton", "💰 Saat Ücreti (TL):").input_value())
            auto = rate()
            assert 200 < auto < 400
            # Katsayı ve saat ücreti ayrıntıları açık yazı (iç içe katlanan kutu yok).
            expect(page.get_by_text("damga vergisi düşülmüş", exact=False)).to_be_visible()
            # Elle yazılan ücret sonraki yeniden çizimlerde korunur.
            box = _settings_box(page, "spinbutton", "💰 Saat Ücreti (TL):")
            box.fill("300")
            box.press("Tab")
            _wait_idle(page)
            _set_team(page, "Ücret Ali, Ücret Ayşe, Ücret Can")
            _wait_idle(page)
            assert rate() == 300
            expect(page.get_by_text("Ücret elle değiştirildi", exact=False)).to_be_visible()
            # Riskli birim seçilince ücret yeniden otomatik hesaplanır (%50).
            page.get_by_text("Riskli birim (%50 artırımlı)").click()
            _wait_idle(page)
            assert abs(rate() - auto * 1.5) < 0.05
            _no_exception(page)
        finally:
            browser.close()


def _pair_add(page, kind, first, second):
    """İki kişiyi seçip Ekle der (kind: Yasak / Birlikte). İlgili bölüm kapalıysa açılır."""
    bolum = "yasak" if kind == "Yasak" else "birlikte"
    _settings_box(page, "combobox", f"{kind}: kişi 1")
    for number, who in ((1, first), (2, second)):
        box = page.get_by_role("combobox", name=f"{kind}: kişi {number}", exact=True)
        box.scroll_into_view_if_needed()
        box.click()
        page.get_by_role("option", name=who, exact=True).click()
        _wait_idle(page, 1.0)
    page.locator(f".st-key-cift-{bolum}").get_by_role("button", name="➕ Ekle").click()
    _wait_idle(page, 1.5)


def _pair_row(page, first, second):
    return page.get_by_role("button", name=f"✕ {first} + {second}", exact=True)


def test_yasak_ikili_capraz_tablodan_ve_limit_ekip_tablosundan_girilir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Ayar Ali, Ayar Ayşe, Ayar Can, Ayar Deniz")
        try:
            _settings_box(page, "textbox", "1. kişi")
            _pair_add(page, "Yasak", "Ayar Ali", "Ayar Ayşe")
            # Eklenen ikili listede görünür; tıklayınca kalkar.
            expect(_pair_row(page, "Ayar Ali", "Ayar Ayşe")).to_have_count(1)
            _pair_add(page, "Yasak", "Ayar Can", "Ayar Deniz")
            expect(_pair_row(page, "Ayar Can", "Ayar Deniz")).to_have_count(1)
            _pair_row(page, "Ayar Can", "Ayar Deniz").click()
            _wait_idle(page, 1.5)
            expect(_pair_row(page, "Ayar Can", "Ayar Deniz")).to_have_count(0)
            expect(_pair_row(page, "Ayar Ali", "Ayar Ayşe")).to_have_count(1)
            # Birlikte çalışmak isteyenler ayrı listede; yasak listesini etkilemez.
            _pair_add(page, "Birlikte", "Ayar Can", "Ayar Deniz")
            expect(_pair_row(page, "Ayar Can", "Ayar Deniz")).to_have_count(1)
            expect(_pair_row(page, "Ayar Ali", "Ayar Ayşe")).to_have_count(1)

            most = page.get_by_role("spinbutton", name="3. kişi en fazla nöbet", exact=True)
            assert most.input_value() == ""
            most.fill("2")
            most.press("Tab")
            _wait_idle(page, 1.5)
            weekend = page.get_by_role("spinbutton", name="3. kişi en fazla hafta sonu", exact=True)
            weekend.fill("0")
            weekend.press("Tab")
            _wait_idle(page, 1.5)
            assert page.get_by_role("spinbutton", name="3. kişi en fazla nöbet", exact=True).input_value() == "2"
            assert weekend.input_value() == "0"
            # Son satır boş durur; isim yazılınca altına yeni satır açılır.
            _team_box(page, 5).fill("Ayar Ece")
            _team_box(page, 5).press("Tab")
            _wait_idle(page, 1.5)
            expect(_team_box(page, 6)).to_have_value("")
            # İsim değiştirmek limitleri ve yasak ikiliyi de taşır.
            _team_box(page, 1).fill("Ayar Alican")
            _team_box(page, 1).press("Tab")
            _wait_idle(page, 1.5)
            page.get_by_role("button", name="Aynı kişi (adı düzeltildi)").click()
            _wait_idle(page, 1.5)
            expect(_pair_row(page, "Ayar Alican", "Ayar Ayşe")).to_have_count(1)
            page.get_by_role("button", name="Liste oluştur").click()
            _wait_idle(page)
            _no_exception(page)
            # Yasak ikili ve limit hiçbir uyarı olmadan uygulanır.
            expect(page.get_by_text("ekip listesinde olmayan")).to_have_count(0)
            expect(page.get_by_text("Kişisel limit sorunları")).to_have_count(0)
        finally:
            browser.close()


def test_iyilestir_dugmesi_listeyi_iyilestirir_ve_geri_alinir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "İyi Ali, İyi Ayşe, İyi Can, İyi Deniz, İyi Ece, İyi Fatma")
        try:
            improve = page.get_by_role("button", name="İyileştir", exact=True)
            # Boş listede iyileştirilecek bir şey yok.
            expect(improve).to_be_disabled()
            page.get_by_role("button", name="Liste oluştur").click()
            _wait_idle(page)
            expect(improve).to_be_enabled()
            improve.click()
            result = page.get_by_text("Liste iyileştirildi").or_(page.get_by_text("Daha iyi bir liste bulunamadı"))
            expect(result.first).to_be_visible(timeout=30000)
            _wait_idle(page)
            _no_exception(page)
            if page.get_by_text("Liste iyileştirildi").count():
                expect(page.get_by_role("button", name="Geri", exact=True)).to_be_enabled()
                page.get_by_role("button", name="Geri", exact=True).click()
                _wait_idle(page)
                _no_exception(page)
        finally:
            browser.close()


def test_tercihler_toplu_tablo_ve_whatsapp_metni(app_url):
    team = "Toplu Ali, Toplu Ayşe, Toplu Can"
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, team)
        try:
            _wait_idle(page)
            page.get_by_text("📝 Tercihler").click()
            expect(page.locator("[data-testid='stPopoverBody']").get_by_text("işaretli tercih, kaçınma")).to_be_visible()
            page.keyboard.press("Escape")
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            page.get_by_role("button", name="🟥İzin").click()
            _wait_idle(page, 1.0)
            pref_row = page.locator(".st-key-preference-grid [data-testid='stHorizontalBlock']").filter(
                has=page.locator("b", has_text="Toplu Ayşe")
            ).first
            for day in (1, 2):
                button = pref_row.locator(":scope > [data-testid='stColumn']").nth(day).get_by_role("button")
                button.click()
                expect(button).to_have_text("İ")
            _wait_idle(page, 1.0)
            page.get_by_text("📝 Tercihler").click()
            code = page.locator("[data-testid='stPopoverBody'] [data-testid='stCode']").first
            code.wait_for()
            text = code.inner_text()
            assert "*Toplu Ayşe* — İzin: 1-2" in text, text
            assert "*Toplu Ali* — talep yok" in text, text
            expect(page.get_by_role("link", name="💬 WhatsApp'ta gönder")).to_be_visible()
            _no_exception(page)
        finally:
            browser.close()


def test_hizli_giris_telefonda_tek_satir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Tek Satır Ali, Tek Satır Ayşe")
        try:
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            page.set_viewport_size({"width": 390, "height": 844})
            _wait_idle(page, 0.5)
            page.get_by_text("Hızlı giriş: kişi + günler").click()
            _wait_idle(page, 1.0)
            boxes = [
                page.locator(".st-key-quick_entry_person").get_by_role("combobox").bounding_box(),
                page.get_by_role("textbox", name="Günler").bounding_box(),
                page.locator(".st-key-quick_entry_kind").get_by_role("combobox").bounding_box(),
                page.get_by_role("button", name="Uygula").bounding_box(),
            ]
            # Kişi · Günler · Tür · Uygula aynı satırda, soldan sağa ve ekrana sığıyor.
            centers = [b["y"] + b["height"] / 2 for b in boxes]
            assert max(centers) - min(centers) < 6, boxes
            assert all(a["x"] + a["width"] <= b["x"] + 1 for a, b in zip(boxes, boxes[1:])), boxes
            assert boxes[-1]["x"] + boxes[-1]["width"] <= 390, boxes
            _no_exception(page)
        finally:
            browser.close()


def test_hizli_giriste_kisi_degisince_gunler_temizlenir(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Hızlı Giriş Ali, Hızlı Giriş Ayşe")
        try:
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            page.get_by_text("Hızlı giriş: kişi + günler").click()
            days = page.get_by_role("textbox", name="Günler")
            days.fill("3-8")
            # Uygula'ya basmadan kişi değişirse önceki kişinin günleri kutuda kalmamalı.
            _wait_idle(page, 1.0)
            page.locator(".st-key-quick_entry_person").get_by_role("combobox").click()
            page.get_by_role("option", name="Hızlı Giriş Ayşe").click()
            _wait_idle(page, 1.0)
            expect(page.get_by_role("textbox", name="Günler")).to_have_value("")
            # Uygula'dan sonra da kutu boşalır; tür seçimi korunur.
            page.locator(".st-key-quick_entry_kind").get_by_role("combobox").click()
            page.get_by_role("option", name="Müsait Değil").click()
            page.get_by_role("textbox", name="Günler").fill("2-4")
            page.get_by_role("button", name="Uygula").click()
            _wait_idle(page, 1.0)
            expect(page.get_by_text("Hızlı Giriş Ayşe: 3 gün Müsait Değil")).to_be_visible()
            expect(page.get_by_role("textbox", name="Günler")).to_have_value("")
            expect(page.locator(".st-key-quick_entry_kind").get_by_role("combobox")).to_have_value("Müsait Değil")
            _no_exception(page)
        finally:
            browser.close()


def test_sabit_gorev_yeri_secilen_kisiyi_o_goreve_koyar(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Sabit Ali, Sabit Ayşe, Sabit Can")
        try:
            _wait_idle(page)
            roles = _settings_box(page, "textbox", "🏷️ Görev yerleri:")
            roles.fill("AYB, GYB")
            roles.press("Enter")
            _wait_idle(page)
            _bolumu_ac(page, page.locator(".st-key-sabit-gorev").get_by_role("combobox", name="GYB"), "📌 Sabit görev yeri: ")
            _liste_ac(page, page.locator(".st-key-sabit-gorev").get_by_role("combobox", name="GYB"), "Sabit Ali")
            page.get_by_role("option", name="Sabit Ali").click()
            page.keyboard.press("Escape")
            _wait_idle(page)
            for person in ("Sabit Ali", "Sabit Ayşe"):
                cell = _day_button(page, person, 0)
                cell.click()
                cell.get_by_text("✓").wait_for()
                _wait_idle(page)
            _no_exception(page)
            assert "GYB: Sabit Ali" in _whatsapp_first_day(page)
            # Başka göreve seçilince oraya taşınır ve bu ayın listesi hemen düzelir.
            _wait_idle(page, 1.0)
            _liste_ac(page, page.locator(".st-key-sabit-gorev").get_by_role("combobox", name="AYB"), "Sabit Ali")
            page.get_by_role("option", name="Sabit Ali").click()
            _wait_idle(page, 1.0)
            page.keyboard.press("Escape")
            _wait_idle(page)
            _no_exception(page)
            assert "AYB: Sabit Ali" in _whatsapp_first_day(page)
        finally:
            browser.close()


_WS_COUNTER = """() => {
  const W = window.WebSocket;
  window.__wsMessages = 0;
  window.WebSocket = function (...args) {
    const ws = new W(...args);
    ws.addEventListener('message', () => { window.__wsMessages += 1; });
    return ws;
  };
  window.WebSocket.prototype = W.prototype;
  Object.assign(window.WebSocket, W);
}"""


def test_renk_secimi_sayfanin_tamamini_yeniden_cizmez(app_url):
    """Tercih rengi seçmek yalnız renk düğmelerini yeniler (telefonda ~3 sn sürüyordu)."""
    browser_path = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=browser_path, args=["--no-sandbox"])
        try:
            context = browser.new_context(viewport={"width": 1600, "height": 1000})
            context.add_init_script(f"({_WS_COUNTER})()")
            page = context.new_page()
            _goto(page, app_url)
            _set_team(page, "Renk Ali, Renk Ayşe")
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.5)
            palette = page.locator(".st-key-paint-palette")
            # Tam sayfa çizimi yüzlerce mesaj gönderir; ölçüt için önce birini say.
            before = page.evaluate("window.__wsMessages")
            page.get_by_text("Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.5)
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.5)
            full_rerun = (page.evaluate("window.__wsMessages") - before) / 2
            assert full_rerun > 200

            before = page.evaluate("window.__wsMessages")
            palette.get_by_role("button", name="🟥İzin").click()
            expect(palette.locator("[data-testid='stBaseButton-primary']")).to_have_text("🟥İzin")
            _wait_idle(page, 1.5)
            palette_messages = page.evaluate("window.__wsMessages") - before
            assert palette_messages < 60, (palette_messages, full_rerun)

            # Seçilen renk hücreye işlenir.
            cell = page.locator(".st-key-preference-grid [data-testid='stHorizontalBlock']").filter(
                has=page.locator("b", has_text="Renk Ali")
            ).first.locator(":scope > [data-testid='stColumn']").nth(1).get_by_role("button")
            cell.click()
            cell.get_by_text("İ").wait_for()
            _no_exception(page)
        finally:
            browser.close()


def test_tercih_tablosunda_kural_panelleri_yok(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Test Ali, Test Ece, Test Can")
        try:
            page.get_by_text("Tercih Belirle", exact=True).click()
            _wait_idle(page, 1.0)
            for label in ("Kişisel nöbet sınırları", "Haftalık çalışma kuralları"):
                expect(page.get_by_text(label, exact=True)).to_have_count(0)
            _no_exception(page)
        finally:
            browser.close()


def test_liste_islemleri_mobil_ve_masaustu(app_url):
    with sync_playwright() as playwright:
        browser, page = _open_app(playwright, app_url, "Test Ali, Test Ece")
        try:
            day = _day_button(page, "Test Ali", 0)
            day.click()
            expect(day).to_have_text("✓")
            # Hücre önce güncellenebilir. Eski ve yeni kontrol panelleri kısa süre birlikte kalır.
            _wait_idle(page)
            link = page.get_by_role("link", name="Listeyi düzenle", exact=True)
            expect(link).to_have_count(0)
            expect(page.locator('a[href="#liste-ayarlari"]')).to_have_count(0)
            for width in (1600, 390):
                page.set_viewport_size({"width": width, "height": 844})
                bar = page.locator(".st-key-grid-actions")
                create = bar.get_by_role("button", name="Liste oluştur", exact=True)
                reset = bar.get_by_role("button", name="Sıfırla", exact=True)
                expect(create).to_be_visible()
                for button in (create, reset):
                    box = button.bounding_box()
                    assert 0 <= box["x"] and box["x"] + box["width"] <= width + 1
                reset.click()
                expect(day).to_have_text("✓")
                if width == 1600:
                    page.get_by_role("button", name="Vazgeç", exact=True).click()
                    expect(reset).to_be_visible()
                    expect(day).to_have_text("✓")
                else:
                    # Seçenekler çıkar çıkmaz basılan tıklama tarayıcıda yutulabiliyor
                    # (sunucuya hiç gitmiyor; yerelde 8 denemede 4 kez). Kök neden
                    # çözülmedi; bu bekleme onu gidermez, yalnız insanın uyarıyı okuyup
                    # basma süresini taklit eder. Veri kaybı yok: seçenekler ekranda kalır.
                    _wait_idle(page)
                    page.get_by_role("button", name="Yalnız nöbetleri sil").click()
                    expect(day).to_have_text("·", timeout=15000)
                    bar.get_by_role("button", name="Geri", exact=True).click()
                    expect(day).to_have_text("✓", timeout=15000)
            _no_exception(page)
        finally:
            browser.close()
