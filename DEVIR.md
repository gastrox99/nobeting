# Devir defteri: nobeting (Adil Nöbet) · 1 Ocak 2027

Bu dosya iş sürerken güncel tutulur; CLAUDE.md "Devir defteri" bölümüne bakın. Yeni oturum,
özetten önce bunu okur. Burada yanıtı olan hiçbir şey kullanıcıya yeniden sorulmaz.
Depo herkese açık: kişi adı, Drive/Neon kimliği, paylaşım bağlantısı, sır yazılmaz.

Kaynak: projenin ana sohbeti 8 Ara 2026 – 30 Ara 2026 arası baştan sona tarandı; 39 başlığın
hepsi okundu (okunamayan yok; "İdare şablonunda kısa ad" ve "Sekiz rollü: ChatGPT sonrası"
başlıklarının ikisi de sonradan baştan sona okundu, yeni karar çıkmadı). Kullanıcının kendi sözü
esas alındı.

## 1. Hedef
Hekim kullanıcının ekibi için nöbet listesi hazırlayan Streamlit uygulaması "Adil Nöbet":
adil dağıtım, kişisel tercihler, ekip talepleri, ücret, Excel/PDF çıktısı, paylaşım ve takvim
aboneliği. Şu an gerçek kullanımda (Ocak 2027 listesi uygulamada hazırlanıyor). Amaç yeni özellik
değil: güvenilirlik, kullanıcının bulduğu pürüzleri düzeltmek.

## 2. Şu an neredeyiz
- Doğrulandı: `main` = #326 (ekip aya özel), 1018 test geçti, gece Maymun testi temiz (30 Ara,
  348 işlem). Drive gece yedeği çalışıyor (her gece 05:43 TR). Açık PR yok.
- Doğrulanmadı: kullanıcı #326'yı canlıda denedi mi (Aralık'ta silinmiş sanılan nöbetlerin geri
  görünmesi, Ocak'ta o kişinin olmaması). Ocak ücreti: katsayı açıklanana kadar "—".
- Bu oturumda kod değişmedi; yalnız bu defter ve CLAUDE.md bölümü eklendi.

## 3. Nerede
- Depo: github.com/gastrox99/nobeting (herkese açık). Canlı: Streamlit Community Cloud, `main`'den
  otomatik. Veritabanı Neon Postgres. Sırlar yalnız Streamlit Secrets ve GitHub Secrets'ta.
- Kurallar: CLAUDE.md, ücret için UCRET_KURALLARI.md, güvenlik kabulleri docs/SECURITY.md,
  Drive yedeği DRIVE_YEDEK.md. Beceriler: nobeting-kod-degisikligi, sekiz-rollu-inceleme.
- `main` korumalı (10 Ara): doğrudan push yok, yalnız PR; onay şartı ve zorunlu status check yok.
  CI "Testler" 5 parça (test (diger-N), test (tarayici-N)), ~8 dk. Maymun testi elle (~30 dk) ve
  her pazar 06:00 kendiliğinden; bulgu çıkarsa kırmızı olur.

## 4. Ne değişti (Aralık özeti; ayrıntı git geçmişinde)
İnceleme düzeltmeleri #221–#257; ChatGPT/Codex #258–#285 kabul edildi, uyum #286–#288, inceleme
düzeltmeleri #289–#307; kullanıcı geri bildirimleri #308–#318 (sınırları temizle, doğrudan Sıfırla,
yedek adları, talep ayına git, tablo sadeleşme, birlikte çalışma listesi, Ayarlar kapalı başlıklar,
"Görev yerlerine eşit dağıt"); #319 haftalık Maymun, #320 baştan sona liste testi, #321 güvenlik
belgesi + çalışma kuralları, #322 Drive gece yedeği, #323 abonelik notu, #324/#325 idare şablonu kısa
ad ve personel listesi Ayarlar'da, #326 ekip aya özel.

## 5. Yanıtlanmış sorular ve kararlar (yeniden sorma)
Her satır kullanıcının kendi yanıtıdır; tarih = söylediği gün.

**Çalışma şekli**
- Sırayla devam et, sormana gerek yok (9 Ara). Uzaktayken de sonuçları geldiği anda bildir (9 Ara).
- CI yeşil ve hata yoksa PR'ı sormadan birleştir; kırmızı/belirsizse dur ve sor (28 Eki, proje talimatı).
- Değişiklik süreci: önce teşhis/rapor, hata önce testle, her değişiklik ayrı dal + küçük PR (proje talimatı, 9 Ara).
- Küçük ekran işleri yazıldıkça başlar, aynı ekrana gelenler süren PR'a eklenir; biriktirme yok.
  Hata/veri/algoritma ayrı PR. Algoritma/db/ücret/PIN/paylaşım/abonelik: birleştirmeden önce
  `/code-review medium`; metin/görünümde testler yeter (24 Ara).
- `nobet_ui.py` tek başına bölünmez; büyük bir değişiklik bir bölüme dokunuyorsa o bölüm o işle
  ayrı modüle alınır (karar Kas 2026, 9 Ara'da yineledi). "Bölme"yi ayrı iş olarak önerme.
- Drive yedeği, deneme ortamı (ikinci Streamlit + Neon dalı): deneme ortamı "şimdilik dursun" (8 Ara).
  Drive yedeği kuruldu (25 Ara). Yedek: kullanıcı başına son 30 dosya, eskisi yalnız yeni yedek
  yazılınca silinir (25 Ara).
- Ücretli barındırma/Render önerme ("çok para", 3 Ara). Kişi kimliği ve hafif ekip ekranı sonraya.
- Kullanıcı hekim, yazılımcı değil; sesle yazar, yazım hatası olur; telefon 390 px Safari.
  Soruları kart olarak sormasını ister (kart yoksa numaralı seçenek).

**Ürün kararları**
- Öncelik (14 Ara, #279, eski "tercihler en önemli" satırını geçersiz kılar): aylık toplam eşitliği,
  sonra hafta sonu, sonra yük; tercihler mümkün olduğunca; Cuma en sonda. Sıra sorulmadan değişmez.
- ChatGPT/Codex değişiklikleri "hepsi kalsın, kurala uymuyorsa uyduralım" (14 Ara): becayiş,
  takvim aboneliği, aylık rehber, Planlama, yeni öncelik sırası kalıyor.
- Haftalık şablon paneli: kalıcı kapansın, kod temizlensin (14 Ara, "B"). Kişisel nöbet sınırları
  paneli ekrandan kaldırılmıştı.
- Sözcükler: "yayınla" (yayımla değil), "becayiş" (takas değil) (14 Ara). Genel metinlerde AYB/GYB'ye
  özel ad yok; düğme adı "Görev yerlerine eşit dağıt" (23–24 Ara).
- Görev yeri: aynı gün 5 kişi çıkınca ad sırası rastgele kalır; "AYB:5" yazımı yeter, ayrı düzen yok
  (9 Ara). Yer bazında sabit görev yeri yapıldı, "önemli" (9 Ara). Tek yer yazıp 3 kişi seçilirse tek
  yer sayılır (14 Ara). Yerler farklı büyüklükteyse dağıtım nöbet sayısına orantılı, sayıca eşit değil
  (23 Ara).
- Yedek: geri yükleme kilitli ayları da kutuyla geri yükleyebilir (varsayılan işaretsiz), yedeğe yayın
  durumu ve uzman listesi dahil, paylaşım linki ve talepler dışarıda (9 Ara "önerilerine göre").
- Ücret: UCRET_KURALLARI.md geçerli. 6 belge–kod farkı "önerine göre" çözüldü (9 Ara); 3 "Diğer
  Personel" saat ücreti formüldeki değere çevrildi (9 Ara). Ocak katsayısı yokken hekim dışı 11 ünvanda
  ücret "—" (9 Ara onay). Ocak/Şubat'ta ekip sayfasında geçen yılın özeti görünür.
- PIN denemesi iPhone'da gereksiz (9 Ara); PIN sayacı sıfırlanması yapılmayacak (9 Ara). Talep
  gönderirken PIN yok, yalnız ücret PIN'li.
- Talep onayı: toplu onay yapıldı, süre sınırı YOK (9 Ara).
- Ekip aya özel: kişi ekleme/çıkarma yalnız açık olan ayı etkiler, yeni ay önceki ayın ekibiyle
  başlar (29 Ara, kart yanıtı). Sınırlar aya özel.
- Tablo/görünüm (22 Ara): Temizle tuşu yalnız "en fazla nöbet/hafta sonu" sayılarını siler, isimler
  kalır; "Diğer" menüsü kalktı, Sıfırla doğrudan tuş (onay sorusu kalır); soluk M orta ton beğenildi;
  tablonun altındaki boşluk kalsın; alttaki Dışa aktar/Paylaş/Tercihler emojileri kullanıcı
  istemedikçe dokunulmaz. Birlikte çalışma tabloları "iki kişi seç + Ekle" listesi.
- Sadeleştirme uğruna özellik diplere gitmez: her şey açıklayıcı başlık altında; dört kişi kuralı ayrı
  başlıklar; sekiz gizli başlık maddesinin hepsi yapıldı (22 Ara).
- Takvim aboneliği notu: görev yeri ve birlikte nöbet tutanlar görünür (28 Ara kart; docs/SECURITY.md
  bunu kabul ediyor). Hatırlatma (bir gün önce 18:00) istenmedi/sorulmadı.
- Personel listesi Ayarlar'da kendi başlığı altında; idare şablonunda yalnız yerini söyleyen not
  (29 Ara). İdare şablonu kullanıcının kişisel işi; genel çıktı düz Excel + PDF (30 Kas).
- Yayın: Google girişi "Test" modunda kaldıkça yalnız eklenen hesaplar girer. "Yayında" moduna almak
  isterse önce haber verecek, izin listesi eklenir.
- Ayrılan personel: erişimi kesmek için ekipten çıkar + WhatsApp grubundan çıkar + Paylaş → Gelişmiş
  → "Yeni bağlantı oluştur"; takvim aboneliği kullananlar yeniden abone olur. Anonimleştirme
  şimdilik YOK (28 Kas; 24 Ara'da yeniden önerilmedi).

**İSTENMEYENLER (hâlâ geçerli)** ücretli barındırma/Render, ayrı mobil görünüm, simülasyon önizlemesi,
iOS uygulaması, tekrarlayan izin kuralları, ilk açılış rehberi, Cmt/Pzt ayrı dengeleme, DB bağlantı
havuzu, bordro karşılaştırma, talep takibinde son gün, "bugünden sonrasını yeniden düzenle", depoyu
özel yapma, yerelde çalıştırma/alan adı, Neon'u ABD'ye taşıma, Neon agent, "neden o gün yok"/"boş güne
yedek öner", uzman ekibine yeni özellik fikri, paylaşım linkinde günlere dokunarak talep.

**Proje talimatlarındaki ESKİ kalmış satırlar** (1 Oca 2027 kullanıcı kartta "İkisini de güncelle"
dedi; iki satırı Proje ayarlarında güncelliyor, başka satıra dokunulmaz. Kontrol 1 Oca): "kişisel tercihler EN önemli" öncelik sırası (14 Ara #279 ile
geçersiz) ve "Claude canlı DB'ye erişemez" (25 Ara'da Neon bağlayıcısı eklendi). Becayiş, takvim
aboneliği, haftalık şablon, aylık rehber bugünkü talimatın İSTENMEYENLER listesinde YOK. Eski
"Drive yedeği kullanıcıda" satırı talimatta değil, proje hafızasında (25 Ara'da kuruldu). Ayrıca:
"Cmt/Pzt dengesi > Cuma" sırası öncelik satırıyla birlikte eskidir; Maymun ~30 dk (beceri metninde ~50 dk).

## 6. Ne denendi, neden olmadı
- "Elle değişiklikten sonra alt tablolar güncellenmiyor" (10 Ara): üretilemedi, sayfa yenileyince
  düzeliyordu; kod değişmedi. Tekrarlarsa telefon mu, isim rozeti değişiyor mu, ekran görüntüsü.
- Sıfırla'ya çok hızlı basınca ilk dokunuş yutulabilir (22 Ara): neden bulunamadı, veri kaybı yok.
- Kararsız tarayıcı testi (9 Ara) arkasından gerçek bir hata çıkardı: basılı tutulan hücrede sayfa
  yenilenirse dokunuş kayboluyordu (#252). Testin tek nedeni bu olarak kanıtlanamadı; tekrar düşerse yeniden bak.
- Gemini'yi alt ajan bağlamak (9 Ara): bu ortamda araç yoktu.
- Branch protection'da status check seçmek (10 Ara): CI iş adları değişecekti, şimdilik seçilmedi.
- Bir başlıkta iki konu karışınca "olur" yanlış işe sayıldı (30 Eki): bir başlık = tek konu.

## 7. Bekleyen
- **7 Ocak:** "Memur katsayısı güncelleme" zamanlanmış görevi (nobet_ucret.py, Ocak/Temmuz). 12 ve
  20 Ocak katsayı kontrol görevleri var. Birleştirmeyi kullanıcı onaylar.
- Kullanıcıdan: #326'yı canlıda bir kez dene (Aralık/Ocak). Yeni PR öncesi Maymun önerisi kullanıcıda.
- İki personelin ayrılması: son nöbetten sonra yukarıdaki erişim kesme adımları (kullanıcı yapar).
- Bilinen küçük: koyu tema gri yazı okunurluğu; İyileştir aynı listede farklı sonuç verebilir
  (14 Ara'da düzeltilmedi). Telefonda açılış süresi yeniden ölçülmedi.
- Tasarım raporu /mnt/project-files/incelemeler/tasarim-tum-sekmeler-2026-12-22/rapor.md: madde 5 ve
  sonrası seçilmedi.

## 8. Sıradaki adım
Kullanıcı yeni bir sorun yazana kadar beklemek (Ocak listesini kullanıyor, bulduklarını yazacak).
Yazdığında: önce teşhis/kanıt, sonra ayrı dal + PR. 7 Ocak'ta katsayı görevi gelince UCRET_KURALLARI.md'yi
okuyarak ilerle.

## Başlık taramasından eklenenler (1 Oca 2027)
- 9 Ara K10: açılışta veritabanı bağlantısını iki çalıştırma arasında devretmek (#236) onaylandı;
  "bağlantı havuzu" reddi sürüyor (Neon uyuyunca açık bağlantı kopuyor).
- 9 Ara: ekip taleplerinde 2+ talep varsa "Hepsini onayla" düğmesi var; süre sınırı yok; ay kilitliyse kapalı.
- 22 Ara: bekleyen talepte aya git düğmesi (#311) için "3 uygundur" dendi; Dışa aktar'daki
  "X talep onay bekliyor" uyarısı bilerek kaldı; 1 Oca 2027 kullanıcı kartta "Kalsın" dedi (karar, kapandı).
- 24 Ara docs/SECURITY.md: "giriş izin listesi yok" ve "test modu" satırları kullanıcı kabulü
  kaydı olmadığı için belgeden çıkarıldı; kalan kabuller: PIN'siz talep, ekip linkiyle abonelik, 4 haneli PIN.
- 25 Ara: Drive yedeği her gece 2 dosya yazar; kırmızı olursa GitHub e-posta atar.
- 8 Ara zamanlanmış görevler: 7 Oca/7 Tem memur katsayısı, 12 ve 20 Oca kontrol, 1 Ara 2027 bayram
  tarihleri kontrolü; her biri PR'ı birleştirmeden kullanıcıya sorar.
- 9 Ara yedek kapsamı (K3d): yayın durumu + uzman listesi yedekte; paylaşım linki ve talepler hariç.
- 14 Ara (kullanıcı "önerilerim gibi"): geri yüklemede uyarı gösterilir, yayına dokunup dokunmama
  kullanıcının seçimi (varsayılan dokunma); PIN değişince eski takvim adresleri çalışır, iptal PIN ister;
  becayiş: önce hatalar düzelir, hekimin kendi başlatması sonra.
- 14 Ara KULLANICI: son Maymun "39 dk çok geçti" dedi. Süreyi dürüst söyle: çalışmalar 28–39 dk sürdü;
  test bulgu bulursa yeniden üretmek için +30 dk harcar (sınır 80 dk). "~30 dk" diye söz verme.
- 1 Oca 2027 KULLANICI: bu defteri her yanıttan hemen sonra güncelle, soru sormadan önce deftere bak.
  Bağlam özetlenince defteri otomatik yükleyen kanca `.claude/settings.json` içinde (SessionStart, compact).
