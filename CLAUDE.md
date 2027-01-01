# nobeting için çalışma kuralları

Bu dosya, bu depoda kod yazan yapay zekâ asistanı (Claude) içindir.
Genel ilkeler Andrej Karpathy'nin yapay zekâyla kodlamadaki sık hatalara dair
gözlemlerinden uyarlanmıştır (kaynak: github.com/multica-ai/andrej-karpathy-skills, MIT).

## Proje

- Nöbet listesi hazırlayan Streamlit uygulaması ("Adil Nöbet"). Python 3.12.
- Canlı site Streamlit Community Cloud'da, `main` dalından otomatik yayınlanır:
  `main`'e giren her şey birkaç dakika içinde kullanıcıya ulaşır.
- Veritabanı Neon PostgreSQL; bağlantı `DATABASE_URL` ile (Streamlit Secrets).
  Şifreler ve `.streamlit/secrets.toml` depoya asla girmez.
- Replit artık kullanılmıyor; Replit'e özgü dosya veya ayar eklenmez.
- Kullanıcı yazılımcı değil, hekim. Açıklamalar sade Türkçe; teknik terim
  gerekiyorsa tek cümleyle açıklanır.

## Korunacak davranışlar

- Kullanıcının günlük kullanımı en fazla 8 kişi ve iki birim (iki rol sütunu); birim
  ayrımı bozulmamalı. Kod daha geniş destekler: ekipte en fazla 50 kişi
  (`validate_inputs`), günde en fazla 12 nöbetçi (`MAX_PEOPLE_PER_SHIFT`) ve
  ikiden fazla görev yeri (`normalize_role_places`). Değişiklikler bu sınırlarda da
  bozulmamalı; 8 kişi/2 birim varsayımıyla kod yazılmaz.
- Nöbetler arası en az aralık "aradaki nöbetsiz gün" sayısı olarak yorumlanır;
  bu yorum değiştirilmez.
- Algoritma (`nobet_algoritma.py`, `nobet_iyilestir.py`, `nobet_adalet.py`, `nobet_dengeleme.py`,
  `nobet_kurallar.py`, `nobet_gecmis.py`, `nobet_uretim.py`, `nobet_planlama.py`; `nobet_core.py` yeniden
  dışa aktarır), veri kaydetme (`db.py`) ve takvim aboneliği (`nobet_abonelik.py`) en hassas yerlerdir; buradaki değişiklikler en küçük hâliyle yapılır.
- Adalet önceliği (kullanıcı kararı, 14 Aralık 2026, issue #279): önce aylık toplam eşitliği,
  sonra hafta sonu eşitliği, sonra yük; tercihler mümkün olduğunca karşılanır; Cuma en sonda.
  Ağırlıklar `nobet_adalet.WEIGHTS`; sıra kullanıcıya sorulmadan değiştirilmez.
- Site `nobet.py` içindeki `st.App` ile açılır; arayüz `nobet_ui.py`'dedir. Kişisel takvim
  adresi (`/takvim/<anahtar>.ics`, `nobet_abonelik.py`) bu açılış biçimine bağlıdır.
- Ücret, fazla mesai, gece ve bayram saatleri `UCRET_KURALLARI.md`'ye göre hesaplanır
  (haftalık Pzt–Paz, bayram saat saat, genel tatillerde %25 yok). Bu kurallar kullanıcı
  onaylıdır; ücretle ilgili her değişiklikten önce o dosya okunur, dosyada olmayan kural
  eklenmez, çelişki varsa kullanıcıya sorulur.

## 1. Kodlamadan önce düşün

- Varsayımlarını açıkça yaz. Emin değilsen tahmin yürütme, sor.
- İstek birden fazla şekilde anlaşılabiliyorsa seçenekleri göster, sessizce birini seçme.
- Daha basit bir yol varsa söyle; gerekiyorsa itiraz et.
- Bir şey anlaşılmıyorsa dur, neyin belirsiz olduğunu söyle.

## 2. Önce sadelik

- Sorunu çözen en az kod. İstenmeyen özellik, ayar veya "ileride lazım olur" esnekliği ekleme.
- Tek yerde kullanılan kod için soyutlama kurma.
- Olamayacak durumlar için hata yakalama yazma.
- 200 satır 50'ye inebiliyorsa kısalt. Ölçüt: deneyimli bir yazılımcı buna
  "gereğinden karmaşık" der mi?

## 3. Cerrahi değişiklik

- Yalnızca istenen yere dokun. Komşu kodu, yorumları veya biçimi "iyileştirme".
- Bozuk olmayanı yeniden düzenleme. Mevcut yazım tarzına uy.
- Alakasız ölü kod görürsen silme, raporda belirt.
- Kendi değişikliğinin kullanılmaz bıraktığı import/değişken/fonksiyonu temizle;
  önceden var olanlara dokunma.
- Ölçüt: değişen her satır doğrudan kullanıcının isteğine bağlanabilmeli.
- `nobet_ui.py` (eski `nobet.py`) toplu bölünmez. Tek istisna (kullanıcı kararı, Kasım 2026): bir düzeltme
  ya da özellik `nobet_ui.py`'nin bir bölümünü gerçekten değiştiriyorsa, o bölüm aynı işte
  kendi `nobet_*.py` dosyasına alınır; sonra maymun testi önerilir.

## 4. Hedefe dayalı çalışma

- İşi doğrulanabilir hedefe çevir: "hatayı düzelt" yerine
  "hatayı gösteren testi yaz, başarısız olduğunu gör, sonra geçir".
- Çok adımlı işlerde kısa bir plan yaz: `adım → nasıl doğrulanacak`.
- Değişiklikten önce ve sonra ilgili testler geçmeli.

## Değişiklik süreci

1. **Önce teşhis:** İlk adımda kodu değiştirme. Bulguları önem sırasıyla raporla
   (sorun ne, kullanıcı ekranda nasıl fark eder, düzeltilmezse ne olur).
   Neyin düzeltileceğine kullanıcı karar verir.
2. **Kanıt:** Hatayı bir test ya da çalıştırmayla göster. Üretilemiyorsa düzeltme;
   "şüphe, kanıtlanamadı" diye işaretle.
3. **Test:** Önce hatayı yakalayan test (başarısız), sonra düzeltme; yeni test ve
   tüm paket geçmeli. Testler `test_*.py`; tarayıcı testleri `test_browser_*.py`
   (Playwright + Chromium). Yerelde: `python -m pytest -p no:cacheprovider`.
4. **Ayrı dal, ayrı PR:** `main`'e doğrudan yazılmaz. Her değişiklik kendi dalında,
   küçük bir PR. CI ("Testler" iş akışı) geçince PR'ı Claude birleştirir;
   CI kırmızıysa birleştirilmez.
5. **Kapanış:** Ne düzeldi (kullanıcının göreceği şekilde), davranışta ne değişti,
   toplam test sayısı ve canlı sitede bir kez denenecek adımlar. Algoritma veya
   veri kaydetmeyi etkileyen büyük değişikliklerden sonra elle başlatılan
   "Maymun testi" iş akışını (yaklaşık 30 dk) öner.
6. **Riske göre inceleme:** Algoritma dosyaları, `db.py`, ücret, PIN/paylaşım/takvim aboneliği
   değişikliklerinde birleştirmeden önce `/code-review medium` ile ikinci bir inceleme yapılır;
   bulgular giderilmeden birleştirilmez. Yalnız metin ya da görünüm değişikliğinde testler yeter.
   Bilinen güvenlik kabulleri `docs/SECURITY.md`'dedir; incelemede yeniden "açık" sayılmaz.
7. **Paketleme:** Aynı ekranın küçük görünüm istekleri tek PR'da toplanır: iş yazıldıkça başlar,
   aynı ekrana gelen yeni istek henüz birleşmemiş açık PR'a eklenir. Hata, veri ve algoritma
   işleri her zaman ayrı PR'dır.

## Denge

Bu kurallar hızdan çok dikkati öne alır. Yazım hatası düzeltmek gibi önemsiz
işlerde sağduyu kullan; amaç pahalı hataları önlemek, basit işleri yavaşlatmak değil.

## Devir defteri

- Defter: `DEVIR.md`. Oturum başında, bağlam özetlendikten sonra ve kullanıcıya soru sormadan önce oku.
- Kullanıcı bir soruyu yanıtlayınca, karar verince veya bir şeyi reddedince sonraki işe geçmeden deftere yaz.
- Bir yol başarısız olunca veya aşama bitince defteri güncelle.
- Defterde yanıtı olan şeyi yeniden sorma. Ayrıntı için is-devri becerisini kullan.
- Bağlam özetlenince defteri `.claude/settings.json` içindeki SessionStart (compact) kancası otomatik yükler; kanca kaldırılmaz.
- Depo herkese açık: deftere kişi adı, Drive/Neon kimliği, paylaşım bağlantısı veya sır yazılmaz.
