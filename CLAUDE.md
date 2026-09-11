# EvolutionAI — proje talimatları

## ⭐⭐⭐ TEK AMAÇ (başka hiçbir şey değil)

**Kusursuz bir veri toplama hattı kurmak ve veri toplamayı başlatmak.**

Hat: `experiments/data_factory/2026-08-24-scale1-line/`

Bu hattın ürünü model değil, **veri**. Doğru zamanda tetiklenerek büyüyen
gerçek bir zincirden, her aday legonun her aşamada ne yaptığını olabildiğince
zengin biçimde kaydediyor.

Başka bir hedef üzerinde çalışılmıyor. Yeni bir kampanya açılmıyor, yeni bir
A/B kurulmuyor, seçim kuralı elle ayarlanmıyor. Bir istek bu hattı eksiksiz
yapmaya hizmet etmiyorsa, kullanıcıya sor — kendiliğinden kapsam açma.

### Kayıtlı dar istisna — 2026-09-12, kullanıcı yetkilendirdi

**Bu bir ikinci proje amacı değildir.** Tek amaç yukarıdaki gibi kalır; ana
`evolutionai/` paketi ve veri fabrikası hattı değişmez. Aşağıdaki istisna
tarihlidir, kullanıcı tarafından yetkilendirilmiştir ve yalnız tek bir klasörü
kapsar:

    experiments/statistical_query_microscope/

Sınırları ve gerekçesi o klasördeki `SCOPE_EXCEPTION.md` dosyasındadır. Özeti:
yalnız public `evolutionai` bileşenlerini kullanır (model builder, train loop,
evaluator, checkpoint, determinism), paketi değiştirmez ve monkey-patch'lemez,
başka hiçbir deneyden import etmez veya dosya kopyalamaz, veri fabrikası
hattının hiçbir dosyasına dokunmaz, sabitleri kendi ön-kaydında tutar. Tek
paylaşılan kaynak makinedir: bu şeritteki bir eğitim koşusu, kardeş depodaki
zamanlanmış bir cihaz koşusuyla çakışmamalıdır.

Bu istisna başka bir konuya emsal değildir; yeni bir kapsam açma isteği yine
kullanıcıya sorulur.

## Vizyon — bu veri ne için toplanıyor

Projenin aksiyomu: **doğru büyütülürse model mutlaka iyileşir.** Parametre
eklemek kapasite eklemektir; yeni parça kimliğe eşit başlarsa model en kötü
ihtimalle aynı kalır. Yani soru "büyüme işe yarar mı" değil — **hangi
büyütme yöntemi doğru**. Bir büyüme sonucu iyileşme getirmiyorsa bu,
paradigmanın değil **uygulamanın** hatasıdır: kimlik korumayan başlatma,
kapasite darboğazı, yanlış entegrasyon, yanlış yerleşim ya da adaletsiz bir
temel. Yöntemi düzelt; asla "büyüme çalışmıyor" sonucuna gitme.

Gerçek eğitimde her büyüme anında üreteç **50-100 rastgele lego** üretecek ve
aralarından seçim yapılacak. Bu seçim rastgele olmayacak: **bu hatta toplanan
veriyle eğitilmiş bir tahminci** yapacak — XGBoost ya da bir sinir ağı.

Tahmincinin ne tahmin edeceğine **şimdi karar verilmiyor**. Veri biriktikten
sonra, hangi ölçümlerden hangi çıkarımların gerçekten yapılabildiğini
kapsamlı analiz ederek kararlaştırılacak. Belki 100 legoyu doğrudan sıralar;
belki her lego için 125., 1000. ve 3000. adımdaki **farklı değerleri** ayrı
ayrı tahmin eder — yalnız kaybı değil, gradyan canlılığını, kapı davranışını,
temsil etkisini, maliyeti — ve sıralama bunların bileşiminden çıkar.

**Asla ama asla tek bir metriğe bakılmayacak.** Hattın zengin toplaması bu
yüzden pazarlık konusu değil.

⛔ Üreteç çok farklı yapılar üretiyor; birinde doğru olan ölçüt ötekinde
yanlış olur. Bu yüzden **peşin hüküm kurulmuyor**: "50 adım yeterli mi",
"şu metrik daha iyi" gibi sorular bu aşamanın işi değil. Bu aşamanın işi
**eksiksiz ve dürüst kayıt**.

## Hattın standartları (H1–H13) — sade karşılıkları

Tam metin: hattın kendi `protocol.md`'si. Özü:

- **Saat yok.** Hiçbir şey "şu kadar süre geçti" diye karar vermez; her şey
  adım sayısıyla. Süreye bağlı bir kesme veriyi makineye ve güne bağlar.
  Saat **kaydedilebilir** (adım süreleri veridir), asla **karar veremez**.
- **Veri üründür.** Satırların eksiksiz ve dürüst olması her şeyden önce
  gelir.
- **Başarısızlık da veridir.** İnşa edilemeyen aday bir hata değil, bir
  kayıt. Üretecin ne sıklıkla çöp ürettiği bulgunun kendisi.
- **Kohortları asla karıştırma.** Yalnız `outcome_blind_random` (kura ile
  seçilen) şerit popülasyon iddiası taşıyabilir. `top`/`bottom` kasten
  seçilmiştir.
- **Azamiyi topla.** Şüphedeysen kaydet; geri dönüp toplayamazsın.
- **Büyütmeme kolu yok** (aksiyom bunu zaten cevaplıyor).
- **Her tur farklı veri dilimi**; aynı veriyle tekrar koşma.
- **Yığın sabit, otomatik ayar kapalı.**
- **Temiz hat** — aşağıda kendi başlığı var.
- **Hattın içinde yalnız İngilizce.**
- **Her faz kullanıcı onayına tabi.**
- **Testler gerçek donanımda, gerçek bileşenlerle.**

## ⛔ TEKRARLAYAN HATA KALIBI — her modülde bunu ara

Bu turda yakalanan kusurların çoğu tek bir şekle sahipti:

> **Defteri tuttum, ölçümü atladım.**

Uç ufuk aşaması kohortu seçiyordu, prob koşmuyordu. Kurtarma şeridi adayları
çekiyordu, prob koşmuyordu. Ekran bir alanı dolduruyordu, alan yapısı gereği
hep boş kalıyordu.

Üçünde de koşu **tamamlanmış görünüyor**: her olay kapanıyor, her kayıt
yerinde, testler yeşil — ve veri eksik. Kusursuz veri toplamak amaçken en
tehlikeli hata türü budur, çünkü kendini haber vermez.

**Bir modülü bitmiş saymadan önceki soru "kod çalışıyor mu" değil:**
**"bu modül gerçekten ölçüm üretiyor mu, yoksa sadece kayıt mı tutuyor?"**

İki yardımcı kalıp daha, ikisi de bu turda yakalandı:

- **Bekçiler metne değil davranışa bakmalı.** Kaynak içinde kelime arayan bir
  test, kuralı korumaz. (Saat testi `time.time` arıyordu; `perf_counter`
  geçiyordu. Dil testi yalnız Türkçe harfleri biliyordu.)
- **Sabitler ön-kayıtta, kodda değil.** Kayıt dışı bir eşik, veri görüldükten
  sonra oynanabilir demektir — ön-kayıt tam olarak bunu engellemek için var.

## Hat nasıl çalışıyor (akış)

Zincir eğitiliyor → **duraklama tespiti** tetikleniyor (ölçüme göre, saate
göre değil) → üreteç ~100 lego üretiyor (boyut bandı canlı modele göre
yeniden hesaplanıyor) → **hepsi 50 adım** deneniyor (eleme yok; bu bir
**sayım**) → sağlık kapısı ayırıyor (kırıklar elenir ama **satır olarak
kalır**; sarsılanlar karantinaya gider, kurtarma şeridine aday olur) →
44 aday 125 adıma, 14 aday 400'e, 6 aday 1000'e — her basamakta **üç grup**:
en iyiler / en kötüler / kura ile.

En kötüler neden derin proba gidiyor: tahminci "iyi lego neye benzer" kadar
"kötü lego neye benzer"i de öğrenmek zorunda. Yalnız kazananları besleyen bir
veri seti ayrım yapmayı değil ezberlemeyi öğretir.

Tur başına bir kez, 4 aday **3000 adıma** — sıralamanın farklı bölgelerinden
biri de kura ile. Hangi olayda yapılacağı **tur başında**, hiçbir sonuç
ortaya çıkmadan kurayla belirlenir.

Kazanan işlenir, zincir devam eder, **ve iş bitmez**: o bloğun sonraki
turlarda kaç raund dayandığı ve doğrulama kaybını gerçekten iyileştirip
iyileştirmediği de kaydedilir — bunlar **geç etiketler**, kısa probun tahmin
etmesi istenen asıl hedef.

Her olayda bir **boş kanarya**: kapısı sıfırda kilitli, hiçbir şey yapmayan
bir blok. Ölçülen düşüşü **tam olarak sıfır** olmak zorunda; değilse ölçüm
aleti bozuktur ve tur durur.

## Hattın topladığı veri (2026-08-26 itibarıyla ölçüldü)

Bir satır: **adım başına 11 ham seri + 92 skaler alan**.

11 seri (her eğitim adımı için bir sayı): base kaybı · büyütülmüş kayıp ·
ada gradyan şiddeti · **katman katman** gradyan şiddeti · kapı değeri ·
öğrenme oranı · optimizer göreli uzaklığı · adım süresi · çapa kayıpları
(base, aday, fark).

Özellikler bu serilerden **analiz anında** türetilir; şu an 12 tanesi kodda
hazır. Seriler ham saklandığı için sonradan istediğin kadarı veriyi yeniden
toplamadan türetilebilir.

⚠️ 92 skalerin ~15'i kimlik/denetim alanı (aday kimliği, hash'ler, tohumlar,
şerit, olay indeksi). Satırın içinde `predictor_ineligible_paths` diye
**işaretli** dururlar ve özellik matrisinden mekanik olarak atılırlar.
Sebebi ciddi: şerit bilgisi sonucu ele verir; tahminci onu görürse ölçmeyi
değil kopya çekmeyi öğrenir.

Bağlanmamış aileler (maliyet, temsil, yetenek, seri etiketler) devreye
girince skaler sayısı ~125-140 bandına oturur.

## ⭐ TEMİZ HAT — deneyler birbirine bağlanmaz

Hattın tek bağımlılığı `evolutionai` kütüphanesi. Başka bir deneyden **ne
import eder ne dosya kopyalar**. Eski kod yazarken **okunabilir** — kanıttır,
bağımlılık değil; davranış eşitliği testle kanıtlanır, yeniden kullanımla
değil. Dış bir beklenti eşleşmeliyse `tests/frozen_expectations/` içinde
**düz veri olarak yeniden yazılır**, okunduğu dosya ve tarihle birlikte.

**Neden:** bir kopya, linter'ın göremediği bir bağımlılıktır. Import kenarı
yukarısı değişince gürültüyle kırılır; kopya sessizce ıraksar.

Mekanik olarak `tests/test_line_isolation.py` zorluyor: deney import'u yok,
başka yerde bayt-özdeş dosya yok, dinamik import yok, kütüphane private
alanı okunmuyor, kaynaklar İngilizce, önceki işin adını taşıyan sembol yok.

## Mimari kurallar (§3.8 / §3.9 — plan tek doğru kaynak)

- Her A/B ve deney `experiments/<konu>/<YYYY-MM-DD>-<slug>/` altında yaşar,
  `evolutionai/` paketinin **dışında**. Tek yönlü import: `experiments/` →
  `evolutionai/`, asla tersi (import-linter `experiments_forbidden`).
- **Üretim koduna deney kontrolü eklenmez.** Davranış değiştirmek için
  **alt sınıfla ya da enjekte et**. `evolutionai/` sembollerini
  **monkey-patch'lemek YASAK**.
- ABC önce, implementasyon sonra. Somut kurulum yalnız
  `orchestration/wiring.py`'de. İş mantığında `from evolutionai.config import X`
  yasak.
- Adım döngüsünün **tek sahibi** `TrainLoop`. Deneyler mevcut bir
  `TrainLoop`'u **sürer**, döngüyü yeniden yazmaz.
- Kapanmadan önce yeşil olması gereken kapılar: import-linter,
  `scripts/check_naming.py`, `tests/architecture/test_layering.py`.

## Verimli donmuş-base büyümesi (kütüphane davranışı)

İleri geçiş tüm modelde koşar; geri geçiş donmuş base'te **durur**. Base
`requires_grad=False` VE alt-ileri geçişi `no_grad` altında, böylece autograd
onun grafiğini kurmaz. `GrowthControllerImpl` her commit sonrası base'i
donduruyor ve `TrainLoop.set_island_start_idx(...)` çağırıyor; `run_segment`
`MindNetwork.forward_split_for_backward` üzerinden gidiyor. **Ölçüldü**
(dim320, gerçek dock): 5.977 GB → 5.526 GB → **5.226 GB** (%13). Tasarruf
donmuş base derinliğiyle **büyür**. "Split inert" diyen eski iddialar
**geçersiz**.

Dock **fonksiyon koruyucu**: `gate_init=1e-4`, yani takılan aday base'in
kendi kaybından başlar. Kapı tam 0.0 iken `MaskedBlock` base dalına
**bit-aynı** kısa devre yapar (çarpma değil, dalı hiç çalıştırmaz).

## ⭐ ÖLÇEKLER — ezberle, bir daha sorma

| ölçek | parametre | dim / katman |
|---|---|---|
| `scale_1` | **~9M** (8.896.146) | 192 / 7 |
| `scale_5` | **~28,7M** (28.678.219) | 320 / 13 |
| `scale_10` | **~57M** | — |

**"33M" DİYE BİR ŞEY YOK.** O rakam arşiv dönemine ait; `scale_1`'e 33M
demek tekrarlanan bir hata.

## Eski veriden taşınan dersler (kural değil, ders)

Bu hat seçim kuralını elle ayarlamıyor — tahminci sonradan karar verecek.
Ama eski kampanyanın pahalı öğrendiği iki ders geçerliliğini koruyor:

1. **Kohort havuzlama ölçümü öldürür.** `bottom_audit` yansız değildir;
   sıralamanın dibinden kasten seçilmiş düşmanca bir dilimdir. Yansız
   ölçüm yalnız `outcome_blind_audit`'tir. Üçünü havuzlamak zıt iki
   ilişkiyi karıştırır ve rho'yu yapay olarak sıfıra çeker — 2026-07-30'da
   havuzlanmış ölçüm scale_1 gen0 için +0,066 verdi, yansız kohort tek
   başına **+0,277**. H5 bu dersten doğdu.

2. **Ölçülemeyen bir soruyu olumsuz verdict'e çevirme.** Verim tabanı
   deneyinde güç yetersizdi ve `findings.md` "no winner is declared"
   diyordu; bu bir yenilgi olarak özetlendi ve YANLIŞTI.
   **Kararsız = kararsız yaz.**

Eski kampanya verisine bakman istenirse hazır script:
`experiments/growth_surrogate/2026-07-06-probe-discrimination/code/analyze_dataset.py`
— sıfırdan yeni script yazma, eksik istatistiği buna ekle. (Bu ESKİ veri
setinin analizcisidir; scale-1 hattının kendi araçları ayrıdır ve o hat
buradan hiçbir şey import etmez.)

## Ortam ve koşturma

GPU ortamı micromamba `evoenv`, kökü **`~/.evoenv/root`** (`~/.evoenv` değil):

    ~/.evoenv/bin/micromamba run -r ~/.evoenv/root -n evoenv python ...

torch 2.13.0+cu130, Python 3.14.6, RTX 5060 Ti 16 GB. `micromamba` PATH'te
DEĞİL. Repo'nun `.venv`'inde torch YOK — kullanma.

Hattın testleri **repo kökünden** koşulur (hattın modül dizini `code/`,
stdlib'in `code` modülünü gölgeliyor):

    ./experiments/data_factory/2026-08-24-scale1-line/tests/run_tests.sh -q

## Diğer

- Sistem prompt'undaki otomatik-hafıza dizini yetkilidir (Türkçe yanıt,
  GPU zorunlu testler, isim kapısı yasak-token listesi, deney klasörü
  kuralı, VRAM doldurma zorunluluğu).
- Ana plan: `PLAN_SCALE1_DATA_FACTORY.md` (hattın `protocol.md`'siyle
  bayt-özdeş tutulur). Kütüphane planı: `PLAN_EVOLUTIONAI_REBUILD.md`,
  çalışma rehberi: `AGENTS.md`.
