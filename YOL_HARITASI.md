# Nobeting geliştirme ve devir notları

13 Aralık 2026 · Başlangıç sürümü [#267](https://github.com/gastrox99/nobeting/pull/267) · Ana dal `main` üzerinden canlıya çıkar.

## Buradan devam et

İlk açık iş **1B, izin çevresindeki nöbetsiz günler**. Önce bu sayfayı, README ve CLAUDE.md içindeki korunan davranışları oku. GitHub'da açık PR'ları, dalın son commit'ini ve son test sonuçlarını kontrol et. Aynı değişikliği iki kez uygulama. Kutular uygulama ve ilgili testler birlikte tamamlanınca işaretlenir. Birleştirme ve canlı kontrol için PR bağlantısını ve GitHub Actions sonucunu esas al. Her PR'da bu notu yapılanlar, test komutu, kalan riskler ve bir sonraki adımla güncelle.

## Son çalışma · 1A

- Tablo → Tercih Belirle → Kişisel nöbet sınırları. Haftalık şablondan ayrı, kişi bazlı kalıcı `work_rules` ayarı. Sıfır cuma geçerli, resmî tatil cumaları da sayılır. Yalnız iki günü de aynı aya düşen tam hafta sonları sayılır. Dinlenme, ekip ve kişi alt sınırlarının büyüğüdür.
- `nobet_algoritma.py` içinde `work_rule_issues` ve `add_work_constraints`, `nobet_ui.py` içinde üretim sonrası gerekiyorsa kısıtlı onarım ve yayın denetimi var. Ham sezgisel üretim tek başına geçerli sonuç garantisi vermez. Planlama ve İyileştir aynı kısıtları çağırır.
- 35 yerel test geçti. Tekrar komutu: `python -m pytest -q test_kisisel_sinirlar.py test_haftalik.py test_planlama.py test_onkontrol.py test_aylik_rehber.py test_nobet.py::TestFullAppRender`. Dal ve kontroller için [GitHub geçmişi](https://github.com/gastrox99/nobeting/commits/main/YOL_HARITASI.md) ve [PR listesi](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fkisisel-kurallar-1a).
- 1B için `nobet_ui.py` içindeki `_load_previous_context` komşu ay tercihlerini zaten okuyor. İzin kodu 3, müsait değil kodu 4. Tampon günler ücret / izin verisine yazılmamalı. Ay başı ve sonu, yıl geçişi, ad değişikliği, kilitler ve süresi geçmiş taslakları dene.

## Onaylanan sıra

### 1. Kişisel çalışma kuralları

- [x] 1A. Kişi bazında aylık cuma tavanı, tamamen boş hafta sonu alt sınırı ve asgari dinlenme. Kalıcı ayarlar, isim değişikliği, üretim, iyileştirme, üç plan, onarım, becayiş ve yayın kontrolü aynı kuralları kullanmalı. Kural yoksa önceki sonuçlar korunmalı. Kilitle çelişkide taslak silinmemeli.
- [ ] 1B. İzin öncesi ve sonrası ayrı tampon günler. Ay sınırlarını ve ardışık izinleri test et. Müsait değil ile ücret hesabındaki izni karıştırma.
- [ ] 1C. Tarih aralığına göre izin verilen görev yerleri. Sabit yer, kapasite, elle düzenleme ve Excel ile çakışmaları göster.
- [ ] 1D. Ayın ilk ve ikinci yarısı tercihi, her kişisel hedef için zorunlu veya esnek seçimi. Esnek ihlalleri say ve açıkla. Ekip genelindeki zorunlu kurallar gevşetilmez.
- [ ] 1E. Günlük uygunluk, eksik nöbet açıklaması ve adalet raporunda kişisel kuralların etkisini göster. Çoklu kural çakışması ve ay geçişini tarayıcıda dene.

### 2. Arayüz ve tekrarlar

- [ ] Simülasyon adını Liste oluştur yap. Sıfırla işlemini ikincil menüye al, geri almayı koru. Mobil ve masaüstünde kontrol et.
- [ ] Eşleşme matrisi, teknik kayıtlar ve katsayı ayrıntılarını ilgili gelişmiş bölümlere taşı. Yedek ve Excel yüklemeyi ayır. Uzman birleştirmeyi isteğe bağlı yap.
- [ ] Tekrarlanan bilgileri ve emojileri azalt. Uyarıları tek yerde, önem sırasıyla ve ilgili işleme bağlantıyla göster. Yayın engelleri görünür kalsın.

### 3. Ekip talepleri

- [ ] Talebim yok ve tamamladım bildirimlerini yanıt vermeyenden ayır. Düzenlemede durumun güncellendiğini test et.
- [ ] Tarih kapandıktan sonra ayrı geç talep ve yönetici onayı. Eski ekrandan olağan gönderim kapalı kalmalı.

### 4. Kalite ve adalet

- [ ] Dinlenme dağılımı, görev yeri dengesi, zorunlu ihlaller, ardışık hafta sonlarını plan karşılaştırmasına ekle. Ölçüleri aynı girdide kontrol et.
- [ ] Karar anındaki eleme gerekçelerini kaydet. Sonradan hesaplanan olası nedenleri gerçek karar kaydı gibi sunma.

### 5. Becayiş

- [ ] Personelin kendi PIN oturumundan teklif başlatması, adayların uygunluğu, adalet ve kişisel ücret etkisinin önizlenmesi.
- [ ] İki tarafın yanıtını ve yönetici kararını arşivle. Geçersizleşen teklifleri engelle. Uygulama içi bildirim ekle. Harici gönderimler için kanal ve izin ayrıca netleşmeli.

### 6. Aylık hazırlık

- [ ] Mevcut dört adımlı rehberden ilgili işleme doğrudan geçiş, kişi ve dönem bazlı ilerleme, veriler değişince yeniden kontrol. Yayını kendiliğinden başlatma.

### 7. Yayın geçmişi

- [ ] Her yayın için sürüm, zaman, yayımlayan, gerekçe ve değişen atamalar. Oturum etiketi doğrulanmış kimlik sayılmamalı. Geri yükleme önce taslağa yapılmalı.
- [ ] Acil tek gün değişikliğini diğer taslak değişikliklerinden ayırarak önizle ve onayla. Zorunlu kontroller geçerli kalmalı.

### 8. Harici yedek

- [ ] DRIVE_YEDEK.md ve mevcut iş akışını incele. Gerçek harici kopya ve erişim doğrulanmadan zamanlamayı açma. Başarısızlığı ve eski kopyayı görünür kıl.
- [ ] Periyodik geri yükleme provası yalnızca boş ve izole test veritabanında yapılmalı. Kayıt bütünlüğünü doğrula, sırları ve personel verilerini günlüklerden uzak tut.

## Korunacaklar ve açık doğrulamalar

- [#258–267](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+is%3Amerged) ile taslak ve yayın ayrımı, geri yükleme, ön kontroller, Planlama, Analiz, haftalık şablon, iki taraflı PIN onaylı becayiş ve kişisel ICS eklendi. Talep PIN'i kapsam dışında. Excel, PNG, idare şablonu, WhatsApp, ücret ve dosyadan takvim aktarımını koru.
- Canlı örnek ICS kontrolü geçti. Gerçek iPhone'da abonelik ve yeniden yayın sonrası yenileme henüz doğrulanmadı. Kişisel bağlantı, PIN ve gerçek verileri depoya yazma.
- Testler için Python 3.12 ve README'deki bağımlılıklar kullanılır. TEST_DATABASE_URL yalnız geçici PostgreSQL olmalı. Yerel testleri, PR'daki beş grubu ve main sonrası site yoklamasını birbirinden ayrı değerlendir.
