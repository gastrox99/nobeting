"""İki cihaz: birinde yalnız başka aya bakmak, öbüründeki ayar kaydını durdurmamalı.

Gerçek Streamlit, Chromium ve PostgreSQL ile çalışır; TEST_DATABASE_URL
tanımlı değilse atlanır. Telefon yalnızca sonraki aya geçince ayar kaydına o ayın
dört aylık kaydı (sınır, yasak, birlikte, sabit görev) eklenir; bilgisayarda bu
ayın sınırı değiştirilince eskiden "başka bir yerde değiştirilmiş" uyarısı çıkıyor
ve değişiklik kaydedilmiyordu (27 Kas R3, 9 Ara K7).
"""

from playwright.sync_api import sync_playwright

# TEST_DATABASE_URL yoksa test_browser_yedek içe aktarılırken bu dosya da atlanır.
from test_browser_yedek import _launch, app_url  # noqa: F401  (fixture)
from test_browser_nobet import _no_exception, _settings_box, _wait_idle

TEAM = "Cihaz Ali, Cihaz Ayşe, Cihaz Can"


def _new_device(browser, app_url):  # noqa: F811
    page = browser.new_context(viewport={"width": 1600, "height": 1000}).new_page()
    page.goto(app_url)
    page.get_by_text("Ayarlar", exact=True).wait_for()
    _wait_idle(page)
    return page


def _most(page):
    return _settings_box(page, "spinbutton", "1. kişi en fazla nöbet")


def test_baska_aya_bakmak_diger_cihazin_ayar_kaydini_durdurmaz(app_url):  # noqa: F811
    with sync_playwright() as playwright:
        browser = _launch(playwright)
        try:
            bilgisayar = _new_device(browser, app_url)
            box = _settings_box(bilgisayar, "textbox", "1. kişi")
            box.fill(TEAM)
            box.press("Tab")
            _wait_idle(bilgisayar, 1.5)

            # Telefon kayıtlı ekiple açılır ve yalnızca sonraki aya bakar.
            telefon = _new_device(browser, app_url)
            telefon.get_by_role("button", name="›").click()
            _wait_idle(telefon, 1.5)
            _no_exception(telefon)

            # Bilgisayar (hâlâ ilk ayda) bir kişinin sınırını değiştirir.
            _most(bilgisayar).fill("4")
            _most(bilgisayar).press("Tab")
            _wait_idle(bilgisayar, 1.5)
            text = bilgisayar.locator("body").inner_text()
            assert "başka bir yerde" not in text
            _no_exception(bilgisayar)

            # Değişiklik veritabanına yazılmış olmalı: yenileyince geri gelir.
            bilgisayar.reload()
            bilgisayar.get_by_text("Ayarlar", exact=True).wait_for()
            _wait_idle(bilgisayar)
            assert _most(bilgisayar).input_value() == "4"

            # Telefon da (eski sürümle) kendi ayının sınırını değiştirebilmeli; iki
            # cihazın değişikliği de korunur.
            _most(telefon).fill("2")
            _most(telefon).press("Tab")
            _wait_idle(telefon, 1.5)
            assert "başka bir yerde" not in telefon.locator("body").inner_text()
            telefon.reload()
            telefon.get_by_text("Ayarlar", exact=True).wait_for()
            _wait_idle(telefon)
            assert _most(telefon).input_value() == "2"
            telefon.get_by_role("button", name="‹").click()
            _wait_idle(telefon, 1.5)
            assert _most(telefon).input_value() == "4"
            _no_exception(telefon)
        finally:
            browser.close()
