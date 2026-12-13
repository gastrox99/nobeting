"""Canlı siteyi açar; uykudaysa uyandırır, açılmazsa hata verir (iş akışı kırmızı olur)."""
import sys
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

URL = "https://nobeting-n3t8zgwcucrj9fgmo5eswn.streamlit.app"
UYANDIR = "get this app back up"
HATA = ("Internal server error", "Error running app", "This app has encountered an error")

with sync_playwright() as p:
    sayfa = p.chromium.launch().new_page()
    sayfa.goto(URL, timeout=120_000)
    # Uyku ekranı ana belgede ya da Streamlit'in iç çerçevesinde olabilir.
    sayfa.wait_for_timeout(10_000)
    for hedef in [sayfa, *sayfa.frames]:
        dugme = hedef.get_by_role("button", name=UYANDIR, exact=False)
        if dugme.count():
            print("Site uykudaydı, uyandırılıyor.")
            dugme.first.click()
            break
    try:
        sayfa.frame_locator("iframe").first.locator("[data-testid='stApp']").wait_for(timeout=240_000)
    except Exception:
        sayfa.locator("[data-testid='stApp']").wait_for(timeout=60_000)
    # Uygulama içeriği iç çerçevede olduğundan hata metni tüm çerçevelerde aranır.
    govde = "\n".join(f.inner_text("body") for f in [sayfa.main_frame, *sayfa.frames[1:]])
    if any(h in govde for h in HATA):
        print("Sayfada hata metni var.")
        sys.exit(1)
    print("Site açıldı.")

    # Çerezsiz ve hiçbir kullanıcının özel bağlantısını içermeyen deneme.
    origins = [URL]
    for frame in sayfa.frames:
        addr = urlsplit(frame.url)
        if addr.scheme == "https" and (addr.hostname or "").endswith((".streamlit.app", ".streamlitusercontent.com")):
            origin = "https://" + addr.hostname
            if origin not in origins and frame.locator("[data-testid='stApp']").count():
                origins.append(origin)
    for origin in origins:
        client = p.request.new_context()
        try:
            probe = client.get(origin + "/takvim/kontrol.ics", timeout=30000)
            if probe.status == 404 and probe.headers.get("x-nobeting-calendar") == "1":
                print(f"Takvim servisi çerezsiz istek alıyor. {origin}")
            else:
                mime = probe.headers.get("content-type", "").split(";")[0]
                print(f"::warning::Takvim servisi doğrulanamadı. HTTP {probe.status} {mime} {origin}")
        except Exception:
            print("::warning::Takvim servisine ulaşılamadı.")
        finally:
            client.dispose()
