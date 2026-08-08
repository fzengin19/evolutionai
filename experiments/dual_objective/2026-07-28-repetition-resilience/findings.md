# Bulgular -- çift-hedefli ön-eğitim (AR + maskeli-difüzyon), tekrara dayanıklılık

Durum: **AŞAMA 0 (ön-kapı) koşuldu; ızgara henüz koşulmadı.**
Son güncelleme: 2026-07-28.

## Hipotez (ön-kayıtlı, `protocol.md`)

Küçük ve sabit bir veri dilimini defalarca gören bir model ezberler:
eğitim kaybı dibe inerken tutulan kayıp düzleşir/yükselir. Çift-hedefli
eğitim (AR + maskeli-difüzyon) bu ayrışmayı azaltmalıdır. Etki tekrara
özgü olmalı: düşük tekrar rejiminde kaybolmalı.

## Kurulan mekanizma (kod tarafı, doğrulandı)

`evolutionai/` altında **sıfır değişiklik**. Motor parçaları deneye
ithal edildi, deney çağıran taraf:

- Model `evolutionai.model.builder.ModelBuilder` ile kuruluyor.
- Çift-yönlü dikkat, `SoftmaxAttention` ALT-SINIFI (`DualModeAttention`)
  ve enjekte edilen `DualAxisRegistry` ile geliyor. `BaseAttention`'ın
  kendi belgelediği `is_causal` kancası örnek düzeyinde açılıp kapanıyor.
- MNTP difüzyon kaybı + `1/t` ağırlığı + tabakalı `t` örneklemesi
  `masked_diffusion.py` içinde.
- Hedef yönlendirmesi mikro-batch bazında; **ek ileri geçiş yok**.

### Doğruluk denetimi -- 14/14 GEÇTİ (RTX 5060 Ti, `code/check_modes.py`)

En kritik ikisi:
- **Registry sızıntısı:** `ModelBuilder`, enjekte edilen registry eksik
  cevap verirse sessizce varsayılana düşer ve her iki kol da nedensel
  softmax olurdu -- A/B garantili düz çıkardı, hata da vermezdi.
  `DualAxisRegistry.has` bunu kapatıyor; test 6/6 blokta doğruluyor.
- **Sızıntı testi:** çift-yönlü modda gelecekteki token'ı değiştirmek
  logitleri değiştiriyor (2,9e-01), nedensel modda **tam olarak 0**.

Ayrıca: MNTP hizalaması, `1/t` ölçeği (`ln(V)`), yönlendirme oranı,
gömme bağı ve `[MASK]` satırının her iki kolda da gradyan alması.

### Ölçülen maliyet (`results/mode_cost.json`)

Çift-yönlü mikro-adım nedensele göre **+%5,2** (50,1 vs 47,6 ms).
Nedensel SDPA maskeli yarıyı atladığı için beklenen yönde, ama küçük.
256 GPU'lu makale bu farkı raporlamak zorunda değil; tek GPU'da gerçek.

## Kaynak düzeltmeleri (fikrin geldiği hâline göre)

1. **α≈15/16 yanlıştı.** Makalenin Tablo 2'si: 1 tekrar → 63/64,
   32 tekrar → 3/4, **128 tekrar → 1/8**. Yüksek tekrarda difüzyon
   küçük bir yardımcı terim değil, çoğunluk hedeftir. Yanlış α ile
   koşulsaydı, etkinin en büyük olduğu rejimde yanlış karışım ölçülür
   ve "fark yok" sonucu YANLIŞ nedenle çıkardı.
2. **AR kaybının 2× ağırlıklandırılması v2 Ek B'de GERİ ÇEKİLDİ.**
   Hedef sade: `α·L_AR + (1−α)·L_MD`.
3. **Difüzyon başı MNTP.** Pozisyon `i` kendi maskesini değil, `i+1`'i
   tahmin ediyor. Bu, AR ve difüzyon modlarının tek bir `lm_head`'i ve
   tek bir çıktı hizasını paylaşmasını sağlıyor.

Ayrıntı ve doğrulanamayan noktalar: `results/paper_notes.md`.

## Konseyin tasarıma yaptırdığı değişiklikler

- **Ön-kapı (kill screen) zorunlu:** ızgaradan önce tek bir saf-AR koşusu
  ezber rejimine gerçekten girildiğini mekanik olarak kanıtlamalı.
- **İki kontrol kolu zorunlu:** `ar_thin` (aynı adım/LR, AR yalnız
  token'ların 1/8'ini görür) ve `ar_noise` (ucuz düzenlileştirici).
  Bunlar olmadan bir kazanç "çift-hedefe özgü" diye okunamaz.
- **`t` sınırlaması tahmin ediciyi değiştirir** → birincil koşu
  "sınırlandırılmış" etiketli, `t_min` kayda yazılıyor.
- **0,01 nat marjı makaleden gelmiyor** → tanımlayıcı eşik olarak etiketli.

## Sonuçlar

### Aşama 0 -- ön-kapı: 128 tekrar ÇÖKÜŞ NOKTASI ÇIKTI (kalibrasyon sonucu)

Kayıt: `results/kill_screen_reps128_partial.log` (saf AR, tohum 1,
dilim 384.000 token = 1.499 pencere, 16.384 token/adım).

| adım | tutulan CE | eğitim-probe CE | makas |
|---|---|---|---|
| 150 | 7,41 | 7,15 | +0,26 |
| **300** | **6,90** (minimum) | 5,84 | +1,05 |
| 600 | 8,16 | 3,28 | +4,88 |
| 900 | 9,33 | 1,46 | +7,88 |
| 1200 | 10,14 | 0,48 | +9,66 |
| 1650 | 10,94 | 0,06 | +10,87 |

Ezber kapısının dört koşulu da fazlasıyla sağlandı -- **ama sorun tam
tersi yönde:** `ln(26113) = 10,17`. Yani model 1200. adımdan sonra tutulan
küme üzerinde **düzgün dağılımdan bile kötü** hâle geliyor, eğitim
dilimini ise ezbere biliyor (CE 0,06). Bu bir aşırı-öğrenme *eğrisi*
değil, **çöküş zemini**.

Bu, konseyin uyardığı senaryodur: gömme-dışı-param / benzersiz-token
oranı 16,4 (makalede 1,4) olunca 128 tekrar, "hangi hedef daha dayanıklı"
sorusunun sorulabileceği bir rejim değil, hiçbir şeyin kurtaramadığı bir
yıkım rejimidir. Kollar burada karşılaştırılırsa sonuç, kimsenin
eğitmeyeceği bir rejim hakkında olur.

**Karar: aşama 1'in tekrar seviyesi 128'den DÜŞÜRÜLMELİ.** Koşu 1650.
adımda durduruldu (kalan 1350 adım yeni bilgi vermeyecekti, GPU
kullanıcının kendi eğitimiyle paylaşımlı).

Önerilen yeni nokta: **32 tekrar** -- makalenin Tablo 2'sinde doğrudan
tabloludur (optimal α = 3/4) ve dilim 1,536M token'a çıkar, oran 4,1'e
iner (makalenin ~3 katı, 12 katı değil). Bu, ezberin göründüğü ama
modelin yıkılmadığı aralığa denk gelmelidir; tek bir kalibrasyon koşusu
bunu doğrulamalıdır.

### Aşama 0b -- 32 tekrar kalibrasyonu: **KAPI GEÇTİ**

Kayıt: `results/kill_screen.json` + `results/kill_screen_reps32.log`.
Dilim 1.536.000 token (5.999 pencere), gerçekleşen AR tekrarı 32,0.

| adım | tutulan CE | eğitim-probe CE | makas |
|---|---|---|---|
| 150 | 7,40 | 7,36 | +0,03 |
| **750** | **5,81** (minimum) | 5,04 | +0,77 |
| 1500 | 6,44 | 3,28 | +3,15 |
| 2250 | 7,80 | 2,19 | +5,60 |
| 3000 | 8,67 | 1,73 | +6,94 |

Beş kapı koşulunun beşi de GEÇTİ. Önemli fark: `ln(V)=10,17` ve son
tutulan CE 8,67 -- yani model bozuluyor ama **çökmüyor**; ortada gerçek
bir aşırı-öğrenme EĞRİSİ var (belirgin minimum + sonrası yükseliş),
128 tekrardaki gibi bir zemin değil. Aşama 1'in noktası budur.

**Kısıt olarak kayda geçer:** dönüş noktası bütçenin %25'inde (750. adım).
Yani son-değer karşılaştırması ağırlıklı olarak "hangi kol daha yavaş
bozuluyor"u ölçer, "hangi kol daha iyi oluyor"u değil. Bu makalenin
iddiasının da tam olarak kendisidir, ama okuma böyle yapılmalıdır.

Performans notu: koşu **16,7 dk** (49.118 token/sn, tepe VRAM 1,2 GB).
İlk ölçümdeki ~5 kat yavaşlık GPU çekişmesi değil, mikro-batch döngüsü
içindeki `loss.item()` GPU→CPU senkronizasyonuydu; kaldırıldı.

### Aşama 1 -- yüksek tekrar (32) ızgarası: **ZAYIF GO**

15 koşu (5 kol × 3 tohum), `results/high_rep.jsonl` +
`results/high_rep_summary.json`. Birincil ölçüt: koşu SONUNDAKİ
tutulan-küme nedensel AR CE (düşük = iyi).

| kol | son CE | en iyi CE | en iyi adım | ezber makası | difüzyon CE |
|---|---|---|---|---|---|
| `ar_noise` (ucuz düzenlileştirici) | **5,872** | **5,618** | 1500 | 2,67 | 7,69 |
| `dual_paper` (α=3/4) | 6,219 | 5,700 | 1500 | 2,86 | **6,31** |
| `ar_thin` (aynı adım, az AR token) | 7,717 | 5,821 | 1000 | 5,37 | 10,67 |
| `dual_light` (α=63/64) | 8,370 | 5,800 | 900 | 6,48 | 7,72 |
| `ar` (KONTROL) | 8,687 | 5,812 | 750 | 6,95 | 11,43 |

Eşli farklar (tohum-eşli, 3 tohum, işaret testi birincil):

| karşılaştırma | ort. Δ (son CE) | işaret | ort. Δ (en iyi CE) |
|---|---|---|---|
| `dual_paper` − `ar` | **−2,468** | **3/3 dual** | −0,112 |
| `dual_paper` − `ar_thin` | **−1,497** | **3/3 dual** | — |
| `dual_paper` − `ar_noise` | **+0,347** | **0/3 dual** (kaybediyor) | +0,082 (3/3 kaybediyor) |
| `dual_light` − `ar` | −0,318 | 3/3 | −0,012 |
| `ar_thin` − `ar` | −0,971 | 3/3 | +0,009 |
| `ar_noise` − `ar` | −2,815 | 3/3 | −0,194 |

#### Okuma

1. **Çift-hedefli eğitim GERÇEKTEN ezberi geciktiriyor.** `ar`'a karşı
   −2,47 nat, 3/3. Ezber makası 6,95 → 2,86. Bu, ön-kayıtlı maddi
   eşiğin (0,01 nat) 250 katı. Etki sahte değil.
2. **Kazanç "daha az AR güncellemesi"nden gelmiyor.** `ar_thin` aynı
   adım/LR takvimiyle AR token'ların yalnız 3/4'ünü görür ve sadece
   −0,97 kazanır; `dual_paper` onu da 1,50 nat geçiyor (3/3). Yani
   difüzyon hedefi gerçekten bir şey yapıyor.
3. **AMA ucuz düzenlileştirici daha iyisini yapıyor.** `ar_noise`
   (girdi token'larının %15'ini rastgele token ile değiştir, gerisi
   düz nedensel AR) `dual_paper`'ı 0,35 nat geçiyor, 3/3 tohumda.
   Aynı sıralama "en iyi CE" ikincil okumasında da geçerli (+0,082, 3/3).
   → Ön-kayıtlı kurala göre bu **ZAYIF GO**: "dual, saf AR'ı yener"
   denebilir; **"çift-hedefli eğitime özgü bir kazanç" DENEMEZ.**
4. **Kullanıcının ilk sezgisi yanlışlandı.** `dual_light` (α=63/64,
   "küçük ağırlıklı yardımcı kayıp") yalnız −0,32 nat kazandırıyor --
   `dual_paper`'ın kazancının %13'ü. Yüksek tekrarda difüzyonun
   çoğunluk hedef olması ŞART; küçük bir yardımcı terim işe yaramıyor.
5. **Zirve kalitesi neredeyse hiç değişmiyor.** En iyi CE'ler 5,62-5,82
   arasında sıkışık. Yani bu rejimde hiçbir kol daha İYİ bir model
   yapmıyor; sadece **daha yavaş bozuluyorlar**. Kazancın tamamı
   eğrinin kuyruğunda.
6. **Yan kazanç:** `dual_paper` çift-yönlü doldurma yeteneği de
   kazanıyor (difüzyon CE 6,31 vs `ar` 11,43). Hiçbir kontrol kolunun
   bu yeteneği yok. Bizim ölçütümüz bunu ödüllendirmiyor, ama gerçek.

#### Bu sonucun kısıtları

- **Hiçbir hiperparametre bizim rejimimize göre ayarlanmadı.** α=3/4
  makalenin 470M/32B ölçeğinden; gürültü oranı p=0,15 keyfî seçildi.
  Dürüst ifade: *"ayarlanmamış varsayılanlarında ucuz gürültü ≥ dual"*.
  Adil bir devam, ikisini de taramak olurdu.
- **tokens/sn kollar arasında karşılaştırılamaz:** ızgara koşarken
  kullanıcının kendi eğitimi GPU'yu paylaşıyordu ve koşu sırasında
  bitti (`ar` çekişme altında, sonraki kollar serbest koştu). Geçerli
  maliyet ölçümü yalnız izole `results/mode_cost.json` (+%5,2).
  `ar_thin`'in 126k tok/sn değeri ayrıca sahtedir (atlanan mikro-batch'ler
  paydada sayılıyor).
- Dönüş noktası bütçenin %25-50'sinde; ölçülen şey ağırlıklı olarak
  "bozulma hızı".

### Aşama 2 -- düşük tekrar (~1 devir) ızgarası

Aşama 1 ayrıştığı için ön-kayıtlı kurala göre koşulur. Aşama 1'in
sonucundan sonra bu aşama DAHA da önemli hale geldi: 1 devirde
ezberlenecek bir şey yok, dolayısıyla bir düzenlileştirici
**zarar vermeli**. Ayırt edici soru:

- `ar_noise` düşük tekrarda zarar veriyor, `dual_paper` vermiyorsa →
  ikisi aynı şey değildir; dual'in ayrı bir değeri vardır.
- İkisi de zarar veriyorsa → ikisi de sadece düzenlileştirici, ve bizim
  veri-bol rejimimizde ikisi de gereksizdir.

**SONUÇ (15 koşu tamam, `results/low_rep_summary.json`):**

| kol | son CE | en iyi CE | ezber makası |
|---|---|---|---|
| `ar` (KONTROL) | **4,734** | 4,734 | 0,088 |
| `ar_thin` | 4,740 (+0,006) | 4,740 | 0,086 |
| `dual_paper` | 4,752 (**+0,018**) | 4,752 | 0,080 |
| `ar_noise` | 4,933 (**+0,199**) | 4,933 | 0,065 |

Her kolda "en iyi" = "son": 1 devirde eğri hiç dönmüyor, yani ezber yok.
Rejim doğru kurulmuş.

| karşılaştırma | ort. Δ | işaret |
|---|---|---|
| `dual_paper` − `ar` | +0,018 | 0/3 (ihmal edilebilir maliyet) |
| `ar_noise` − `ar` | **+0,199** | 0/3 (**gerçek zarar**) |
| `dual_paper` − `ar_noise` | **−0,181** | **3/3 dual** |

**Ayırt edici sonuç budur.** İki rejim yan yana:

| | `ar` | `dual_paper` | `ar_noise` |
|---|---|---|---|
| 1 devir (veri bol) | 4,734 | 4,752 (**+0,018**) | 4,933 (**+0,199**) |
| 32 tekrar (veri kıt) | 8,687 | 6,219 (**−2,468**) | 5,872 (**−2,815**) |

- Çift-hedefli eğitimin etkisi **tekrara özgüdür**: veri bolken bedeli
  neredeyse sıfır (0,018 nat), veri kıtken kazancı çok büyük (2,47 nat).
  Protokolün 2. alt sorusu böylece OLUMLU cevaplanmıştır.
- `ar_noise` ise **saf bir düzenlileştiricidir**: veri kıtken biraz daha
  iyi, ama veri bolken **11 kat daha pahalı** (0,199 vs 0,018 nat).
  Yani "ucuz numara" bedava değil; sadece bedeli başka rejimde ödeniyor.

## Karar (iki aşama tamam, ön-kayıtlı kural uygulandı)

**ZAYIF GO -- bugünkü hattımıza promote EDİLMEZ, ama ARŞİVLENİR:
kıtlık rejimi için ölçülmüş bir sigorta poliçesi.**

Çift-hedefli eğitim, tekrar rejiminde ezberi ölçülebilir ve büyük ölçüde
geciktiriyor (−2,47 nat, 3/3); bu kazanç "daha az güncelleme" artefaktı
değil (`ar_thin`'i de 1,50 nat geçiyor); ve etkisi **tekrara özgü**
(veri bolken bedeli 0,018 nat). Ama tek bir sayıya bakılırsa -- yüksek
tekrarda tutulan AR CE -- 3 satırlık bir girdi-gürültüsü
düzenlileştiricisi onu 0,35 nat geçiyor. Dual ayrıca çift-yönlü geçiş
maliyeti (+%5,2), `[MASK]` satırı ve mod-değiştirme makinesiyle geliyor.

**Bugün promote edilmemesinin sebebi budur; ama `ar_noise` de promote
edilemez**, çünkü bizim BUGÜNKÜ rejimimiz veri-bol ve orada 0,199 nat
zarar veriyor. Doğru okuma: ikisi de bugünün hattı için gereksiz;
TR tarafı kıtlığa girdiğinde ise **dual daha güvenli seçimdir**, çünkü
yanlış rejimde uygulanırsa bedeli 11 kat düşük.

Bu, "çift-hedefli eğitim işe yaramaz" DEĞİLDİR -- makalenin kendi
ölçeğinde (470M/32B, oran 1,4) sonuç pekâlâ farklı olabilir ve makale
küçük ölçek koşusu hiç yapmıyor. Bizim söyleyebileceğimiz: **bu ölçekte,
bu bütçede, ayarlanmamış varsayılanlarla, ucuz düzenlileştirici yeterli.**

Geri dönülürse ilk yapılacaklar (ön-kayıt dışı, gelecek iş):
1. α ve gürültü oranını İKİSİNİ birden bizim rejimimizde taramak
   (bugünkü karşılaştırma ikisi için de ayarlanmamış varsayılan).
2. Difüzyon yeteneğinin kendisini bir ürün hedefi sayacaksak
   (doldurma / düzenleme), o zaman ölçüt AR CE olmamalı.
3. GDN/KDA uzlaştırması: bugünkü kapsam dışı, ve bu sonuçtan sonra
   önceliği düşük.
