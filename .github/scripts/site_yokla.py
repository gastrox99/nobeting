"""Canlı siteyi açar; uykudaysa uyandırır, açılmazsa hata verir (iş akışı kırmızı olur)."""
import sys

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
    for base in (URL + "/~/+", URL):
        client = p.request.new_context()
        try:
            sample = client.get(base + "/takvim/ornek.ics", timeout=15000, max_redirects=0)
            mime = sample.headers.get("content-type", "").split(";")[0]
            print(f"Takvim örneği {base} HTTP {sample.status} {mime}")
            invalid = client.get(base + "/takvim/kontrol.ics", timeout=15000, max_redirects=0)
            print(f"Geçersiz adres HTTP {invalid.status}")
            expected = ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Nobeting//TR\r\n"
                        "BEGIN:VEVENT\r\nUID:kontrol@nobeting\r\nDTSTAMP:20260101T000000Z\r\n"
                        "DTSTART;VALUE=DATE:20260101\r\nDTEND;VALUE=DATE:20260102\r\n"
                        "SUMMARY:Nöbet (Örnek)\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n").encode()
            print(f"Örnek içerik doğrulandı: {sample.body() == expected}")
            if (sample.status == 200 and mime == "text/calendar"
                    and sample.body() == expected and invalid.status == 404):
                print(f"Takvim servisi çerezsiz istek alıyor. {base}")
                break
        except Exception:
            print("Takvim servisine ulaşılamadı.")
        finally:
            client.dispose()
    else:
        sys.exit("Takvim servisi doğrulanamadı.")
