"""Baştan sona liste testi: gerçek Streamlit, Chromium ve PostgreSQL ile.

Yol: liste oluştur -> bir nöbeti elle ekle -> sayfayı yeniden aç -> Excel, CSV,
PNG indir -> yazdırma çıktısı (PDF). Elle yapılan değişiklik yeniden açılışta
ve indirilen dosyaların hepsinde görünmeli. Uygulamada ayrı bir PDF indirme
düğmesi yok; PDF, sayfanın kendi "Yazdır (A4)" çıktısıdır (tarayıcı PDF'e yazdırır).

TEST_DATABASE_URL tanımlı değilse atlanır (test_browser_yedek.py ile aynı kural);
girişsiz kullanıcının ("") kayıtlarını siler, gerçek veritabanı adresini vermeyin.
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
from urllib.error import URLError
from urllib.request import urlopen

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from test_browser_nobet import APP_DIR, _day_button, _no_exception, _wait_idle  # noqa: E402
from test_browser_yedek import _clear_anonymous_data  # noqa: E402

# Nöbetli hücre simgeleri (nobet_core.PREFERENCE_GRID_STATES): ✓ nöbet, ! kaçınılan gün,
# × izinli/müsait olmayan gün, 🔺 kural dışı (ör. dinlenme aralığı) nöbet.
NOBET_SIMGELERI = {"✓", "!", "×", "🔺"}
TEAM = ["Uç Ali", "Uç Ayşe", "Uç Can", "Uç Deniz", "Uç Ece"]


@pytest.fixture(scope="module")
def app_url():
    _clear_anonymous_data()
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
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
        server.stderr.close()
        _clear_anonymous_data()


def _open(playwright, app_url, team=None):
    browser = playwright.chromium.launch(
        headless=True, executable_path=os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium"),
        args=["--no-sandbox"],
    )
    page = browser.new_context(
        accept_downloads=True, viewport={"width": 1600, "height": 1000},
    ).new_page()
    page.goto(app_url)
    page.get_by_text("Ayarlar", exact=True).wait_for()
    _wait_idle(page)
    if team:
        box = page.get_by_role("textbox", name="1. kişi", exact=True)
        if not box.is_visible():
            page.get_by_text("Ayarlar", exact=True).click()
        box.fill(", ".join(team))
        box.press("Tab")
        _wait_idle(page, 1.5)
    page.get_by_text("Nöbet Ata/Kaldır", exact=True).click()
    _wait_idle(page, 1.0)
    return browser, page


def _nobetler(page):
    """Ekrandaki tablodan {gün numarası (1'den): {kişiler}} (nöbetli hücreler)."""
    gunler = {}
    for kisi in TEAM:
        row = page.locator(".st-key-schedule-grid [data-testid='stHorizontalBlock']").filter(
            has=page.locator("b", has_text=kisi)
        ).first
        simgeler = row.locator(":scope > [data-testid='stColumn']").get_by_role("button").all_inner_texts()
        for gun, simge in enumerate(simgeler, start=1):
            if simge.strip() in NOBET_SIMGELERI:
                gunler.setdefault(gun, set()).add(kisi)
    return gunler


def _indir(page, dugme):
    with page.expect_download() as bilgi:
        dugme.click()
    return bilgi.value


def _kisiler(metin):
    """Bir hücredeki adları ayırır (hücrede bir ya da birkaç kişi olabilir)."""
    return {kisi for kisi in TEAM if kisi in str(metin or "")}


def test_liste_olustur_elle_degistir_yeniden_ac_ve_indir(app_url, tmp_path):
    import openpyxl

    with sync_playwright() as playwright:
        browser, page = _open(playwright, app_url, TEAM)
        try:
            # 1) Liste oluştur.
            page.get_by_role("button", name="Liste oluştur").click()
            _wait_idle(page)
            _no_exception(page)
            olusan = _nobetler(page)
            assert olusan, "Liste oluşturulunca ekranda hiç nöbet yok"

            # 2) Elle değiştir: Uç Ali'nin nöbeti olmayan ilk güne bir nöbet ekle.
            gun_sayisi = max(olusan)
            # Dinlenme aralığına takılan günler 🔺 görünür ve elle eklenmeyebilir:
            # düz "·" görünen (sorunsuz) ilk gün seçilir.
            bos_gun = next(
                g for g in range(1, gun_sayisi + 1)
                if _day_button(page, "Uç Ali", g - 1).inner_text().strip() == "·"
            )
            dugme = _day_button(page, "Uç Ali", bos_gun - 1)
            dugme.click()
            expect(dugme).to_have_text(re.compile("[✓!×🔺]"))
            _wait_idle(page, 1.5)
            beklenen = {g: set(k) for g, k in olusan.items()}
            beklenen.setdefault(bos_gun, set()).add("Uç Ali")
            assert _nobetler(page) == beklenen
            _no_exception(page)

            # 3) Sayfayı yeniden aç: kayıt aynen gelir.
            page.reload()
            _wait_idle(page)
            page.get_by_text("Nöbet Ata/Kaldır", exact=True).click()
            _wait_idle(page, 1.0)
            assert _nobetler(page) == beklenen, "Yeniden açılınca elle değişiklik kayboldu"
            assert page.locator("[data-testid='stException']").count() == 0

            # 4) Excel: Günlük Liste sayfasındaki adlar ekrandaki tabloyla aynı.
            page.get_by_role("button", name="📤 Dışa aktar").click()
            excel_dugmesi = page.get_by_role("button", name="📊 Excel")
            excel_dugmesi.wait_for()
            indirme = _indir(page, excel_dugmesi)
            assert re.fullmatch(r"nobet_\d{4}_\d{2}\.xlsx", indirme.suggested_filename)
            yol = tmp_path / indirme.suggested_filename
            indirme.save_as(yol)
            kitap = openpyxl.load_workbook(yol, data_only=True)
            assert {"Günlük Liste", "Nöbet Yükü", "Ücret Özeti"} <= set(kitap.sheetnames)
            satirlar = list(kitap["Günlük Liste"].iter_rows(values_only=True))
            baslik, govde = satirlar[0], satirlar[1:]
            assert baslik[0] == "Tarih"
            assert len(govde) == gun_sayisi
            excel_gunleri = {}
            for gun, satir in enumerate(govde, start=1):
                adlar = set().union(*(_kisiler(h) for h in satir[1:])) if len(satir) > 1 else set()
                if adlar:
                    excel_gunleri[gun] = adlar
            assert excel_gunleri == beklenen, "Excel'deki liste ekrandaki tabloyla aynı değil"
            assert "Uç Ali" in excel_gunleri[bos_gun]

            # 5) CSV: aynı liste.
            csv_dugmesi = page.get_by_role("button", name="📄 CSV")
            if not csv_dugmesi.is_visible():
                page.get_by_text("Diğer biçimler ve WhatsApp metni").click()
            indirme = _indir(page, csv_dugmesi)
            yol = tmp_path / indirme.suggested_filename
            indirme.save_as(yol)
            tablo = list(csv.reader(io.StringIO(yol.read_text(encoding="utf-8-sig"))))
            assert [satir[0] for satir in tablo[:1]] == ["Tarih"]
            csv_gunleri = {g: _kisiler(" ".join(satir[1:])) for g, satir in enumerate(tablo[1:], start=1)}
            csv_gunleri = {g: k for g, k in csv_gunleri.items() if k}
            assert csv_gunleri == beklenen, "CSV'deki liste ekrandaki tabloyla aynı değil"

            # 6) PNG: geçerli bir resim.
            indirme = _indir(page, page.get_by_role("button", name="🖼️ Resim (PNG)"))
            yol = tmp_path / indirme.suggested_filename
            indirme.save_as(yol)
            veri = yol.read_bytes()
            assert veri[:8] == b"\x89PNG\r\n\x1a\n" and len(veri) > 5000
            _no_exception(page)

            # 7) Yazdırma çıktısı (PDF): sayfa yazdırma biçiminde elle eklenen adı da içerir.
            page.keyboard.press("Escape")
            _wait_idle(page, 1.0)
            page.emulate_media(media="print")
            pdf_yolu = tmp_path / "nobet.pdf"
            pdf_yolu.write_bytes(page.pdf(format="A4", landscape=True, print_background=True))
            import pdfplumber
            with pdfplumber.open(pdf_yolu) as pdf:
                pdf_metni = "\n".join((s.extract_text() or "") for s in pdf.pages)
            # Her kişinin satırındaki toplam ve nöbet işareti sayısı ekrandakiyle aynı olmalı.
            for kisi in TEAM:
                satir = next((s for s in pdf_metni.splitlines() if s.startswith(kisi + " ")), None)
                assert satir is not None, f"Yazdırma çıktısında {kisi} satırı yok"
                beklenen_sayi = sum(kisi in k for k in beklenen.values())
                parcalar = satir[len(kisi):].split()
                assert int(parcalar[0]) == beklenen_sayi, f"Yazdırma çıktısında {kisi} toplamı: {satir}"
                assert sum(p in NOBET_SIMGELERI for p in parcalar) == beklenen_sayi, f"Yazdırma çıktısında {kisi}: {satir}"
        finally:
            browser.close()
