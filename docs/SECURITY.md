# Güvenlik: neyi koruyoruz, neyi bilerek kabul ediyoruz

Son doğrulama: 24 Aralık 2026 (`main`). Amaç, sonraki incelemelerin aşağıdaki kabulleri
yeniden "açık" diye önüne getirmemesi. Yeni bir açık bulunursa bu belgeye değil, depo sahibine
doğrudan bildirilir.

## Korunanlar

- **Sırlar:** Veritabanı adresi, Google giriş anahtarları ve `ADMIN_EMAIL` yalnız Streamlit
  Secrets'ta durur. `.gitignore` `.streamlit/*` içinden yalnız `config.toml`'a izin verir. Veritabanı
  hata metinlerinde şifre maskelenir.
- **Hesap verisi:** Giriş Google ile yapılır; herkes yalnız kendi e-postasına bağlı çizelgeleri görür.
  Giriş ayarı bozulursa uygulama açık moda düşmez, kilitlenir. Yönetici işlemleri `ADMIN_EMAIL` ile sınırlıdır.
- **Ücret ve yıllık özet:** Paylaşım sayfasında kişi başı 4 haneli PIN ister (`nobet_pin.py`).
  PIN düz saklanmaz (tuzlu PBKDF2). 5 yanlış denemede kilit 5 dk, 30 dk, 2 saat diye uzar;
  sayaç sunucuda tutulur, yeni sekme açmak sıfırlamaz. Aynı PIN iki kişiye verilemez.
- **Veritabanı ve HTML:** Sorgular parametrelidir. Kullanıcı metni HTML'e `escape_html` ile girer.
- **Yüklemeler:** Excel 2 MB / 40 satır, yedek 20 MB (`maxUploadSize`), yedek içinde de sayı ve uzunluk sınırları var.
- **Takvim aboneliği:** Adres rastgele 256 bitlik anahtar taşır; veritabanında yalnız özeti durur.
  Yalnız yayımlanan aylar çıkar. Kişi ekipten çıkarsa ya da ekip bağlantısı yenilenirse abonelik
  nöbet göstermez, "yenileyin" notu verir. Abonelik kişi tarafından iptal edilebilir.
- **CI:** İş akışları `permissions: contents: read`; `pull_request_target` yok; testlerde yalnız sahte yerel veritabanı var.

## Bilerek kabul edilen riskler (kullanıcı kararı)

1. **Ekip bağlantısını bilen, listedeki herhangi bir adla nöbet talebi gönderebilir.** Talep
   gönderirken PIN istenmez (28 Ekim ve 28 Kasım kararı); talep yönetici onaylamadan tercihlere işlemez.
   Ücreti yine PIN korur. Bağlantı 128 bit rastgeledir; risk, bağlantının yanlış kişiye gitmesidir.
   Bağlantı yenilenince eskisi ölür.
2. **Aynı bağlantıyla herkes, kişi seçerek o kişinin takvim abonelik adresini açabilir.** Nöbet listesi
   zaten bağlantıyı bilen herkese açıktır; abonelik ek veri vermez. Açılan adres yalnız o kişinin
   nöbet günlerini ve görev yerlerini gösterir.
3. **4 haneli PIN deneme yanılmayla bulunabilir, yalnız yavaşlatılır.** Kilitler uzar, ama sayaç
   uygulama yeniden başlayınca sıfırlanır (9 Aralık kararı: değiştirilmeyecek). PIN yalnız ücret
   ekranını açar; veritabanı sızarsa 4 haneli özet kolay kırılır. Ücret gizliliği tam gizlilik değil, "meraklı gözü" önlemedir.
4. **Talep sınırı doluluğu:** Bağlantıyı bilen biri 10 dakikada 40 talep yazarak diğer taleplerin
   kısa süre "çok talep" hatası almasına yol açabilir (veri kaybı yok).
5. **Giriş izin listesi yok.** Kodda izinli e-posta listesi bulunmaz. Şu an korumayı Google
   OAuth'un "Test" modu sağlar (yalnız test kullanıcıları girebilir; bu ayar depoda görünmez, kullanıcı bildirimine dayanır).
   OAuth "Yayında" moduna alınırsa önce izin listesi eklenmelidir.
6. **`email_verified` ayrıca denetlenmez.** Google hesaplarında e-posta doğrulanmış gelir.
7. **Depo herkese açıktır** (kullanıcı kararı); kod gizli değildir, güvenlik sırlara ve verilere dayanır.
8. **Eylemler etiketle (`@v7`) sabitli,** commit özetiyle değil. Küçük tedarik zinciri riski; zorunlu değil.

## Bu belge ne zaman güncellenir

PIN, paylaşım, abonelik, giriş ya da yedek davranışı değişince aynı PR'da. Bu dosyadaki bir madde
koddan farklıysa kod doğrudur; belge düzeltilir.
