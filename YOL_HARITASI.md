# Nobeting geliştirme ve devir notları

13 Aralık 2026 · Başlangıç sürümü [#267](https://github.com/gastrox99/nobeting/pull/267) · Ana dal `main` üzerinden canlıya çıkar.

## Buradan devam et

> Bu sayfa bir çalışma günlüğüdür, talimat değildir. Sıradaki iş kullanıcı onayıyla seçilir; aşağıdaki "sıradaki" ve "onaylanan sıra" listeleri öneridir. Kurallar için CLAUDE.md esastır.

3A uygulandı. Sıradaki ekip talebi işi **3B, dönem kapandıktan sonra geç başvuru ve ayrı onay**. 574c38b içindeki 3A değişikliklerini yeniden uygulama. Önce bu sayfayı, README ve CLAUDE.md içindeki korunan davranışları oku. GitHub'da açık PR'ları, dalın son commit'ini ve son test sonuçlarını kontrol et. Aynı değişikliği iki kez uygulama. Kutular uygulama ve ilgili testler birlikte tamamlanınca işaretlenir. Birleştirme ve canlı kontrol için PR bağlantısını ve GitHub Actions sonucunu esas al. Her PR'da bu notu yapılanlar, test komutu, kalan riskler ve bir sonraki adımla güncelle.

## 14 Aralık · Birden fazla takvim aboneliği

- Kalıcı ekip bağlantısında ad seçen herkes yayımlanan nöbetler için PIN girmeden abonelik oluşturabilir. Ad seçimi kimlik doğrulamaz. Tek seferlik ICS aynı yerde kalır. Her bağlantının ayrı numarası vardır. Önceki bağlantılar korunur. Ücret PIN’i yalnız yönetim ve iptal için gerekir. Ekip bağlantısı veya PIN değişirse eski abonelikler geçersizleşir (geçersiz: #294 ile PIN ya da ad değişince abonelik kopmaz; kesmek için ekip bağlantısı yenilenir).
- `python -m pytest -q test_abonelik.py test_browser_paylasim.py test_nobet.py` ile PostgreSQL, tarayıcı ve modül yenilemeyi denetle. [PR ve testler](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Fcoklu-takvim). Yayından sonra örnek takvim adresini kontrol et. Telefonun yenileme sıklığı takvim uygulamasına bağlıdır.

## 14 Aralık · PIN sonrası takvim aboneliği

- PIN açılmışken abonelik seçeneği modülün geçici durumuna bağlı olarak gizlenebiliyordu. Görünüm her çalışmada yüklenen paylaşım modülünde. Tek seferlik ICS ve abonelik ayrıldı. Cloud üzerinde bağlantı üretmeden önce kişisel bilgi içermeyen örnek takvim doğrulanır.
- `python -m pytest -q test_abonelik.py test_tazele.py test_talepler.py` 36 geçti, PostgreSQL gerektiren 1 test yerelde atlandı. [Tarayıcı ve veritabanı kontrolleri](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Ftakvim-gorunur) doğru PIN, hatırlanan cihaz, bağlantı ve iptali kapsar. Gerçek cihazda eşitleme ayrıca doğrulanmalı.

## 14 Aralık · 3A ve takvim aboneliği

- Talebim yok onay beklemez ve eski kaydı silmez. Tamamladım günleri onaya yollar. Güncelleme işareti kaldırır. Hatırlatma yalnız yanıt beklenen kişilere gider. Eski talep formundaki kimlik seçimi korunur.
- Paylaş ve ekip sayfasında takvim aboneliğine ulaşma yolu gösterilir. Kişisel bağlantı için ücret PIN’i gerekir.
- `python -m pytest -q test_talepler.py test_acilis_okumalari.py test_abonelik.py test_yayin.py test_paylasim_db.py`. PostgreSQL kontrolleri geçici GitHub test veritabanında. [PR ve kontroller](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Fyanit-3a).

## 14 Aralık · Adalet ve iyileştirme

- [Kararlar ve kabul örnekleri](https://github.com/gastrox99/nobeting/issues/279) eski önceliklerin önüne geçer. Ekip talepleri 574c38b ayrı tutulur.
- [x] 1. Kurallar, dengeleme takasları, geçmiş hesapları, puanlar ve üretim girişleri ayrıldı. Eski importlar korundu. 10 sabit tohumda çizelge, puan ve ölçüler birebir karşılaştırıldı. Modül sırası canlı yükleme açısından önemli.
- Test komutu `python -m pytest -q test_nobet.py test_iyilestir.py test_esnek.py test_hiz.py test_planlama.py test_duzeltmeler.py test_tazele.py`. [PR ve kontroller](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Fadalet-ayrim).
- [x] 2. Aylık toplam, hafta sonu ve birleşik yük farkı üretimde ve CP-SAT içinde ortak. Geçmiş ayrı ölçülür. `python -m pytest -q test_adalet.py test_iyilestir.py`. İlk üç örnek 983c722 üzerinde başarısızdı.
- [x] 3. Kademeli zincir cezası ve düşük öncelikli ardışık hafta sonları. Elle izin ataması engellenir, müsait değil için açık onay istenir. Standart tabloda onay sorusu, büyük tabloda uyarıdan sonra hücreyi tekrar işaretleme. Manuel atama ve tablo testleri geçti.
- [x] 4. İyileştir süresinin en çok %10’u (en fazla 0,35 sn) ikili ve üçlü takaslara ayrıldı. Kurallar ve puan yeniden kontrol edilir. Uygun tek adaya ek nöbet ve aylık toplam önceliği dahil `python -m pytest -q test_adalet.py` 10/10 geçti.
- [x] 5. [PR #281](https://github.com/gastrox99/nobeting/pull/281) sentetik kıyas. `python -m pytest -q test_adalet.py` 12/12 ve `python -m pytest -q test_iyilestir.py test_esnek.py test_birlikte.py` 48/48 geçti. Bilinçli sıralama değişikliği nedeniyle test_altin.py özetleri yenilendi. Ücret hesabı değişmedi.

Aralık 2026 için 7 sentetik kişi, günde 2 nöbetçi, bir tam gün dinlenme, kişi başı rastgele 3 engelli gün, 0–9 tohumları, 15 simülasyon, 1 saniyelik İyileştir bütçesi. Eski sürüm 983c722. On listede de boş yer ve temel kural ihlali yok. Aylık toplam ve hafta sonu farkı iki sürümde de 1. Yük, toplam nöbet sayısına hafta sonu sayısı eklenerek ölçüldü.

| Ölçü | Önce | Sonra |
|---|---:|---:|
| Liste oluştur sonrası ortalama yük farkı | 1,9 | 1,0 |
| İyileştir sonrası ortalama yük farkı | 1,8 | 1,0 |
| Liste oluştur medyan süre (sn) | 0,090 | 0,073 |
| İyileştir medyan süre (sn, model kurma dahil) | 1,151 | 1,194 |

Süreler çalışma ortamına bağlıdır. Kısa takas araması tüm kombinasyonları garanti etmez. Birleştirme için son commit üzerindeki beş GitHub kontrolüne bakın. Canlı sitede kullanıcı listesiyle deneme yapılmadı.


## Tercih ekranını sadeleştirme

- İstek üzerine kişisel nöbet sınırları ve haftalık çalışma kuralları panelleri ile kontrol altındaki iki bağlantı kaldırıldı. Kayıtlı eski kuralları silme veya yeniden etkinleştirme. Tabloya önceden yazılmış tercihler, ekip dinlenmesi, izinler ve temel nöbet sayısı ayarları korunur. [Görev yeri düzeltmesi](https://github.com/gastrox99/nobeting/pull/277) ana dalda.
- `python -m pytest -q test_liste_kontrol.py test_esnek.py test_kisisel_sinirlar.py test_haftalik.py test_nobet.py::TestFullAppRender test_onkontrol.py test_izin_araligi.py test_tarihli_yer.py test_browser_nobet.py::test_tercih_tablosunda_kural_panelleri_yok test_browser_nobet.py::test_liste_islemleri_mobil_ve_masaustu`. [CI](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Ftercih-sade). Sıradaki ekip talepleri ayrı dalda. Yeni otomasyonları kendiliğinden devreye alma.

## 14 Aralık · Geçmiş ayların etkisi (#279)

- Bu ayın listesi ve ilk dengeleme geçmiş puanı olmadan oluşturulur. Geçmiş yalnız kalan fazla yükü paylaştırır. Eşit koşullardaki kişi satırları değişebilir. Kişisel sınırı, kilidi, komşu ay nöbeti veya ikili kuralı bulunan kişiler bu satır değişimine katılmaz.
- İyileştir eşit kategorilere geçmiş cezası vermez. Planlama aynı maliyette geçmişi kullanır. Dinlenme için önceki ayın son nöbeti yine hesaba katılır.
- `python -m pytest -q test_adalet.py` 16/16. İlk aday puanları, önceki 9–7 sonrasında 8–8, sabit nöbet, yasak çift ve aylık dağılım koruması test edildi. [PR ve kontroller](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Fgecmis-esitlik).

## Yayın düzeltmesi · 11 ve 25 Aralık örneği

- Tam kadrolu günlerde tabloyla uyuşmayan görev satırlarını önizleyip elle eşitle. Atamalar korunur. Eksik veya fazla kişi, kilit, kayıt ve yayın kontrolleri devam eder. Eşitleme yayın yapmaz.
- `python -m pytest -q test_liste_kontrol.py test_tarihli_yer.py test_yayin.py` ile çift yazılmış ve eski isimli iki gün, diğer günlerin korunması ve ayrı yayın onayı sınanır. Gerçek taslak incelenmedi. Sonraki iş 3A. [Kontroller](https://github.com/gastrox99/nobeting/pulls?q=head%3Acodex%2Fyer-esitle).

## Son çalışma · 2C

- [2B](https://github.com/gastrox99/nobeting/pull/274) ve [2C](https://github.com/gastrox99/nobeting/pull/275) ana dala alındı. 2C sonrası mobil ve masaüstü testi, hücre değişiminde eski ve yeni bağlantıyı aynı anda gördü. Test, sayfanın yeniden çizilmesini bekleyip bağlantının tek olduğunu, adresini ve tıklama sonucunu denetler. Uygulama davranışı değişmedi.

- Taslak kontrolleri tek bölümde. Önce yayın engelleri, ardından ön kontrol ve esnek sapmalar görünür. Eksik gün gerekçeleri açılabilir. Paylaş menüsü bu bölüme, bölüm de listeye ve ayarlara bağlanır. Kalıcı kayıt ve veri kaybı uyarıları işlem yanında kalır.
- Boş görev yerleri eksik nöbetle aynı uyarıyı verir. Atanan kişi ile görev satırı gerçekten farklıysa ek engel korunur. Yayın engellerinin tümü `render_toolbar` tarafından kontrol edilir. `render_checks` sadece gösterim içindir.
- `python -m pytest -q test_liste_kontrol.py test_esnek.py test_kisisel_sinirlar.py test_aylik_rehber.py test_onkontrol.py test_nobet.py::TestFullAppRender test_nobet.py::TestEksikSimulasyonHaberi test_yayin.py test_tarihli_yer.py test_browser_nobet.py::test_liste_islemleri_mobil_ve_masaustu`. [2C test ve birleştirme kaydı](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fliste-kontrol-2c).
- 3A için mevcut talep gönderimi ve durum ekranlarını birlikte incele. Daha önce verilmiş yanıtın düzenlenmesi, boş yanıt ve çoklu cihazdan aynı ayı açma davranışlarını test et.

## Önceki çalışma · 2B

- Sayfanın altındaki Yedek ve geri yükleme ile Excel’den yükle ayrıldı. Çevrimdışıyken yalnız Excel görünür. Dışa aktar → Uzman listesiyle birleştir açılmadan uzman kaydı okunmaz. Mevcut idare şablonu ve personel adları korunur.
- Analiz → Gelişmiş eşleşme analizi. Ayarlar → Gelişmiş · Teknik kayıtlar eski erişim şartlarını korur. Ücret altında katsayı ayrıntıları katlanır. Elle değişiklik ve eksik katsayı bildirimi görünür. Hesap kuralları değişmedi.
- Testler için `python -m pytest -q test_gelismis_arayuz.py test_uzman_birlestirme.py test_uzman_kayit_db.py test_yedek_db.py test_acilis_okumalari.py test_hata_kaydi.py test_excel_sisirme.py test_nobet.py::TestFullAppRender test_browser_yedek.py test_browser_nobet.py::test_excel_yukleme_bir_kez_islenir_ve_dongu_olmaz test_browser_nobet.py::test_unvan_secilince_saat_ucreti_gelir_ve_elle_degisir`. [2B kontrolleri](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fgelismis-2b).

## Önceki çalışma · [2A](https://github.com/gastrox99/nobeting/pull/273)

- Tablo → Liste oluştur. Aynı algoritma ve eski kayıt anahtarları kullanılır. Diğer → Sıfırla seçimi henüz veri silmez. Onay ayla sınırlıdır. Yalnız nöbetleri sil veya Tercih ve izinleri de sil seçenekleri geri alınabilir.
- `python -m pytest -q test_liste_islemleri.py test_browser_nobet.py::test_liste_islemleri_mobil_ve_masaustu test_browser_nobet.py::test_gecmis_ay_kilitli_acilip_tekrar_kilitlenir test_nobet.py::TestFullAppRender test_nobet.py::TestEksikSimulasyonHaberi`. Tarayıcı testi 390 ve 1600 piksel genişlikleri kullanır. [2A test ve birleştirme durumu](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fliste-islemleri-2a).

## Önceki çalışma · [1E](https://github.com/gastrox99/nobeting/pull/272)

- Takvim → 👥 ve eksik nöbet satırlarında izin, müsait olmama, izin çevresi, dönem ve ay geçişi dinlenmesi ayrılır. Esnek hedefler uygun kişiler listesinden kimseyi çıkarmaz. Yalnız adayın eklenmesiyle artacak sapmalar gösterilir. Analiz → Nöbet farkını açıkla bölümünde kişisel sınırla çakışan günler ve mevcut sapmalar sayılır. Bunlar son çizelge üzerinden yapılan hesaplar, algoritmanın karar anı kaydı tutulmuyor.
- Chromium'da aynı kişiye sıfır cuma ve esnek ikinci yarı seçip ay değiştiren test eklendi. Çalıştırmak için `python -m pytest -q test_browser_nobet.py::test_kisisel_kurallar_ay_degisiminde_korunur`. Diğer testler için `python -m pytest -q test_kural_etkisi.py test_kisisel_sinirlar.py test_yil.py test_izin_araligi.py test_onkontrol.py test_tarihli_yer.py test_esnek.py test_nobet.py::TestFullAppRender test_nobet.py::TestMissingDayExplanation test_nobet.py::TestUiCleanup`. [1E test ve birleştirme kaydı](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fkural-etkisi-1e).
- 2. adımda kullanıcıya görünen metinler ve test seçicileri birlikte değişmeli. Kalıcı anahtarları koru. Sıfırlama onayı, kilitli ay ve geri alma davranışını tarayıcıda doğrula.

## Önceki çalışma · [1D](https://github.com/gastrox99/nobeting/pull/271)

- Tablo → Tercih Belirle → Kişisel nöbet sınırları. Dönem 1–15 veya 16–ay sonu. Yeni dönem tercihi varsayılan olarak esnektir. Eski beş sınır zorunlu kalır. Altı hedef ayrı ayrı esnek seçilebilir. İzin günü, ekip dinlenmesi ve görev yerleri korunur.
- `work_rules` içinde seçili esnek alanlar `soft_` öneki taşır. İzin tamponları komşu aylarla hesaplanır. `add_work_constraints` cezaları ile `soft_issues` açıklamaları aynı birimleri sayar. Her fazla cuma, eksik tam hafta sonu, kısa dinlenme aralığı, dönem dışı veya izin tamponundaki nöbet ilgili hedef için bir sapmadır. Komşu ayda düzeltilmesi gereken nöbetler ayrıca belirtilir. Esnek sapmalar yayını durdurmaz. Onarımda en az değişiklik önceliği sürer.
- Testler için `python -m pytest -q test_esnek.py test_iyilestir.py test_planlama.py test_kisisel_sinirlar.py test_izin_araligi.py test_nobet.py::TestFullAppRender test_onkontrol.py test_tarihli_yer.py`. [1D testleri ve birleştirme durumu](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fesnek-hedefler-1d).
- 1E için `nobet_core.explain_missing_day` içinde genel müsait değil mesajından önce zorunlu dönem ve izin tamponunu ayır. Gerçek izin ve komşu ay dinlenmesini de doğru göster. Esnek tercihleri uygun kişileri elemeden göster. `nobet_analiz` bölümünde gözlenen sapmayla kararın nedenini karıştırma.

## Önceki çalışma · [1C](https://github.com/gastrox99/nobeting/pull/270)

- Ayarlar → Tarihli görev yeri kısıtları. İki tarih de dahil. Kurallar kişi bazında `place_rules` alanında tutulur ve aylar arasında geçerlidir. Çakışan kısıtlarla sabit görev yerinin kesişimi alınır. Geçerli yer kalmazsa o kişi yalnız ilgili günlerde atanamaz. Kural eklemek yayımlanmış listeyi değiştirmez.
- `nobet_core.dated_places` ve `fit_place_row` ile kişi ve yerleri eşleştir. `add_place_capacity` Planlama ve İyileştir için ortak kapasite kontrolüdür. Mevcut taslağın görev yerleri önizlemeden onayla düzeltilir. İhlal varsa takvimdeki değişim, Excel aktarımı ve yayın durur.
- 96 yerel test geçti. `python -m pytest -q test_tarihli_yer.py test_planlama.py test_nobet.py::TestFullAppRender test_kisisel_sinirlar.py test_tek_yer_gorunum.py test_excel_sisirme.py test_onkontrol.py test_sabit_yer_bazli.py test_gorev_yeri_sayilari.py test_nobet.py::TestStaleModuleRecovery test_nobet.py::TestUiCleanup`. Ayrıca 1.200 küçük senaryoda eşleştirme tüm olasılıklar ile karşılaştırıldı. [1C CI ve birleştirme kaydı](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Ftarihli-yer-1c).
- 1D için eski kişisel sınırların varsayılanı zorunlu kalmalı. `nobet_algoritma.add_work_constraints`, `work_rule_issues`, `nobet_planlama.solve`, `nobet_iyilestir.improve_schedule` ile son yayın mesajlarını birlikte ele al. Yumuşak hedefler yayın engeli olmamalı. İzin, ekip dinlenmesi ve birim kapasitesini asla esnetme.

## Önceki çalışma · [1B](https://github.com/gastrox99/nobeting/pull/269)

- Tablo → Tercih Belirle → Kişisel nöbet sınırları. İzin öncesi ve sonrası için ayrı ayrı 0–7 takvim günü belirlenebilir. 0 kapatır. Kural tüm aylara uygulanır. Ekip verileri değiştirilmeden yalnız atama uygunluğu hesaplanır.
- `nobet_core.leave_buffers` ve `nobet_ui._load_previous_context` komşu ayların taslak ve yayımlanmış izinlerini birlikte değerlendirir. İzin kodu 3, müsait değil 4. İkinci kod ek nöbetsiz gün oluşturmaz. Komşu aydaki nöbetle çakışmada o ayın taslağını ve yayınını kontrol et.
- Geçici PostgreSQL ile 68 yerel test geçti. `python -m pytest -q test_izin_araligi.py test_kisisel_sinirlar.py test_planlama.py test_koruma_db.py test_acilis_okumalari.py test_haftalik.py test_nobet.py::TestFullAppRender`. [1B test ve birleştirme kaydı](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fizin-araligi-1b).

## Önceki çalışma · [1A](https://github.com/gastrox99/nobeting/pull/268)

- Tablo → Tercih Belirle → Kişisel nöbet sınırları. Haftalık şablondan ayrı, kişi bazlı kalıcı `work_rules` ayarı. Sıfır cuma geçerli, resmî tatil cumaları da sayılır. Yalnız iki günü de aynı aya düşen tam hafta sonları sayılır. Dinlenme, ekip ve kişi alt sınırlarının büyüğüdür.
- `nobet_algoritma.py` içinde `work_rule_issues` ve `add_work_constraints`, `nobet_ui.py` içinde üretim sonrası gerekiyorsa kısıtlı onarım ve yayın denetimi var. Ham sezgisel üretim tek başına geçerli sonuç garantisi vermez. Planlama ve İyileştir aynı kısıtları çağırır.
- 35 yerel test geçti. Tekrar komutu: `python -m pytest -q test_kisisel_sinirlar.py test_haftalik.py test_planlama.py test_onkontrol.py test_aylik_rehber.py test_nobet.py::TestFullAppRender`. Dal ve kontroller için [GitHub geçmişi](https://github.com/gastrox99/nobeting/commits/main/YOL_HARITASI.md) ve [PR listesi](https://github.com/gastrox99/nobeting/pulls?q=is%3Apr+head%3Acodex%2Fkisisel-kurallar-1a).

## Onaylanan sıra

### 1. Kişisel çalışma kuralları

- [x] 1A. Kişi bazında aylık cuma tavanı, tamamen boş hafta sonu alt sınırı ve asgari dinlenme. Kalıcı ayarlar, isim değişikliği, üretim, iyileştirme, üç plan, onarım, becayiş ve yayın kontrolü aynı kuralları kullanmalı. Kural yoksa önceki sonuçlar korunmalı. Kilitle çelişkide taslak silinmemeli.
- [x] 1B. İzin öncesi ve sonrası ayrı tampon günler. Ay sınırlarını ve ardışık izinleri test et. Müsait değil ile ücret hesabındaki izni karıştırma.
- [x] 1C. Tarih aralığına göre izin verilen görev yerleri. Sabit yer, kapasite, elle düzenleme ve Excel ile çakışmaları göster.
- [x] 1D. Ayın ilk ve ikinci yarısı tercihi, her kişisel hedef için zorunlu veya esnek seçimi. Esnek ihlalleri say ve açıkla. Ekip genelindeki zorunlu kurallar gevşetilmez.
- [x] 1E. Günlük uygunluk, eksik nöbet açıklaması ve adalet raporunda kişisel kuralların etkisini göster. Çoklu kural çakışması ve ay geçişini tarayıcıda dene.

### 2. Arayüz ve tekrarlar

- [x] 2A. Simülasyon adını Liste oluştur yap. Sıfırla işlemini ikincil menüye al, geri almayı koru. Mobil ve masaüstünde kontrol et.
- [x] 2B. Eşleşme matrisi, teknik kayıtlar ve katsayı ayrıntılarını ilgili gelişmiş bölümlere taşı. Yedek ve Excel yüklemeyi ayır. Uzman birleştirmeyi isteğe bağlı yap.
- [x] 2C. Tekrarlanan bilgileri ve emojileri azalt. Uyarıları tek yerde, önem sırasıyla ve ilgili işleme bağlantıyla göster. Yayın engelleri görünür kalsın.

### 3. Ekip talepleri

- [x] Talebim yok ve tamamladım bildirimlerini yanıt vermeyenden ayır. Düzenlemede durumun güncellendiğini test et.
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
