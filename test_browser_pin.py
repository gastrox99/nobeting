"""Ücret PIN'leri yönetimi tarayıcı testi: Paylaş penceresinde PIN üretilir, ayarlara özet olarak kaydedilir.

TEST_DATABASE_URL tanımlı değilse atlanır. Uygulama girişsiz çalışır ve girişsiz
kullanıcının ("") kayıtlarını siler; gerçek veritabanının adresini buraya vermeyin.
"""

import json
import os
import re
import time

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("TEST_DATABASE_URL tanımlı değil", allow_module_level=True)

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from nobet_pin import pin_dogru  # noqa: E402
from test_browser_nobet import _no_exception, _wait_idle  # noqa: E402
from test_browser_yedek import _open_app, app_url  # noqa: E402,F401  (modül fikstürü)


def _saved_pins():
    env_backup = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = TEST_DB
    try:
        import db
        conn = db._connect()
        with conn, conn.cursor() as cur:
            cur.execute("SELECT value FROM app_settings WHERE key = %s", (db.settings_key(""),))
            row = cur.fetchone()
        conn.close()
        return row[0] if row else ""
    finally:
        if env_backup is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = env_backup


def test_pin_uretilir_bir_kez_gorunur_ve_ozet_olarak_kaydedilir(app_url):  # noqa: F811
    with sync_playwright() as p:
        browser, page = _open_app(p, app_url, "Pin Ali, Pin Ayşe")
        try:
            page.get_by_role("button", name="🔗 Paylaş").click()
            page.get_by_role("button", name="🔗 Bağlantı oluştur").click()
            _wait_idle(page)
            page.get_by_text("🔐 Ücret PIN'leri").click()
            expect(page.get_by_text("PIN'i olmayan 2 kişiye üret")).to_be_visible()
            page.get_by_role("button", name="🔑 PIN'i olmayan 2 kişiye üret").click()
            _wait_idle(page)
            _no_exception(page)
            shown = dict(re.findall(r"(Pin \w+)\W+(\d{4})", page.locator("[data-testid=stAlert]").filter(has_text="Yeni PIN'ler").inner_text()))
            assert set(shown) == {"Pin Ali", "Pin Ayşe"}, shown
            # Ayarlar kısa süre içinde kendiliğinden kaydedilir; kayıtta PIN'in kendisi değil özeti durur.
            raw = ""
            for _ in range(40):
                raw = _saved_pins()
                if '"share_pins"' in raw:
                    break
                time.sleep(0.5)
            pins = json.loads(raw)["share_pins"]
            for name, pin in shown.items():
                assert pin_dogru(pin, pins[name])
                assert f'"{pin}"' not in raw
            # Gizle düğmesi PIN'leri ekrandan kaldırır; kayıtlı özetler durur.
            page.get_by_role("button", name="🙈 PIN'leri gizle").click()
            _wait_idle(page)
            expect(page.get_by_text("Yeni PIN'ler")).to_have_count(0)
            # Aynı PIN iki kişiye verilemez (biri diğerinin ücretini açardı); kişi seçili "Pin Ali".
            page.get_by_label("PIN (boşsa rastgele üretilir)").fill(shown["Pin Ayşe"])
            page.get_by_role("button", name="🔑 PIN ata").click()
            _wait_idle(page)
            expect(page.get_by_text("Bu PIN Pin Ayşe adlı kişide var")).to_be_visible()
        finally:
            browser.close()
