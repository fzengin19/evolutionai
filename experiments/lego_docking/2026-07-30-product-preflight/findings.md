# Bulgular — Ürün koşusu ön-uçuş ölçümleri (2026-07-30)

Bu klasör, `docs/plans/2026-07-30-urun-kosusu-plani.md`'nin dayandığı
sayıları **artefakta bağlamak** için açıldı. Üç ölçüm yapıldı; hepsi
salt-okunur veya saf kurulum, hiçbiri eğitim durumuna dokunmadı.

---

## B1 — Derinlik → parametre merdiveni (`depth_param_ladder.json`)

dim=448 · rank=320 · ffn_mult=3 sabit, yalnız derinlik değişken:

| katman | parametre | global softmax | hyper cross |
|---|---|---|---|
| 8 | 33.228.799 | 4 | 4 |
| 10 | 38.448.255 | 4 | 4 |
| 16 | 57.364.307 | 4 | 7 |
| 24 | 81.499.815 | 4 | 10 |

- **Sağlama geçti:** 16 katmandaki ölçüm, `base_run.py`'deki donmuş
  `expected_param_count = 57.364.307` ile **birebir** aynı. Ölçüm
  hattının kendi doğrulaması.
- 8→26 arası **her** derinlikte Genesis deseni 4 global softmax koruyor;
  hyper'lı derin kuyruk orantılı büyüyor. 10 katmanda düzen **çökmüyor**.
- ⚠️ Bu **betimleyicidir**, 10L≡16L eşdeğerlik kanıtı DEĞİLDİR.

## B2 — Gerçek büyüme merdiveni (`grown_param_ladder.json`)

B1 yanlış soruyu cevaplıyor: büyümüş model "D katmanlı Genesis base"
değil, "10 katmanlık base + N dock edilmiş Lego". Lego'nun iç katmanları
`LEGO_PRESETS`'ten gelir (mamba/softmax + swiglu), Genesis deseninden
değil. Kontrolcünün kendi kod yolundan ölçüldü:

| olay | preset | eklenen | toplam |
|---|---|---|---|
| 0 | — | — | 38.448.255 |
| 1 | A_seq (cold) | +6.231.681 | 44.679.936 |
| 4 | B_ctx (warm) | +6.624.129 | 64.159.875 |
| **7** | A_seq | +6.231.681 | **83.247.366** |

- Bir büyüme olayı = bir Lego = **2 iç katman**, ~6,2-6,6M.
- 7 olay → **83,2M** (24 katman). Plandaki ~80M hedefi **tutuyor**;
  ilk tahmin 81,5M'di, sapma %2.
- **Ama gerekçe yanlıştı:** hedef B1'den okunmuştu, yani "dock edilmiş
  Lego bir Genesis bloğu kadar tutar" varsayımı sessizce yapılmıştı.
  Şans eseri yakın çıktı; artık doğru yoldan ölçülü.

## B3 — 🔴 Gölge doyma denetimi (`shadow_saturation_replay.json`)

**Bu klasördeki en önemli bulgu.** Konsey `20260730-152917-council-769`,
planın en zayıf halkasının şu olduğunu söyledi: küçük bütçeli, zorlanmış
büyüme olayları **tesisatı** doğrular ama doyma dedektörünün **doğru anda
— ya da hiç — ateşleyip ateşlemediğini** doğrulamaz.

O denetim tek bir GPU saniyesi gerektirmedi: `runs/base/scale_5` gerçek,
tamamlanmış, **2,1 milyar token'lık** sıfırdan bir koşu ve telemetrisi her
val olayında üretim kuralının kendi koşul izini kaydetmiş.

### Sonuç: kural HİÇ ateşlemedi

| | scale_5 (2,1B token, 65 val olayı) |
|---|---|
| `rule_fired` | **0 / 65** |
| `cond_val_flat` | **0 / 65 True** ← tıkayan koşul |
| `cond_min_tokens` | 18 / 65 True |
| `cond_grad_balanced` | 56 / 65 True |
| son `sma_improvement` | 0,005696 (%0,57) |
| val_loss | 4,5458 → 3,4355 |

Tıkayan şey **düzlük koşulu**: eğri 2,1B token sonunda hâlâ (yavaşça)
iyileşiyor — iyileşme %0,57'ye inmiş ama "düz" sayılmamış. Yani kural,
gerçek bir koşuda **hiçbir zaman büyüme tetiklemezdi**.

### İkinci dedektör AYNI eğride ateşliyor

Aynı val eğrisi üzerinde `SlopeSaturationDetector` (kodda mevcut,
gönderilen varsayılan `slope_threshold=1e-3`) replay edildi:

| slope_threshold | ilk ateşleme |
|---|---|
| 1e-5 | hiç |
| 1e-4 | hiç |
| **1e-3 (varsayılan)** | **adım 48.000 · 1,57B token · val 3,4509** |
| 1e-2 | adım 15.000 · 0,49B token |
| 1e-1 | adım 6.000 · 0,20B token |

Yani kodda **davranışı birbirinden farklı iki doyma yolu** var: koşan
üretim kuralı hiç ateşlemiyor, gönderilen eşikli eğim dedektörü ~1,57B'de
ateşliyor.

### Plan için sonuç (üçü de bağlayıcı)

1. **Doyma yüklemi devralınamaz, SEÇİLİP İLAN EDİLMELİ.** Devralınırsa
   ürün koşusu günlerce koşup **sıfır büyüme olayı** üretebilir.
2. **Kanıta dayalı öneri:** `SlopeSaturationDetector(slope_threshold=1e-3)`
   — gerçek scale_5 eğrisinde ~1,57B token'da ateşliyor, ve bu **kodun
   kendi varsayılanı**, benim uydurduğum bir sayı değil.
3. **Yedek tetik zorunlu:** yüklem önceden ilan edilen bir token
   bütçesine kadar ateşlemezse, olay **planlı olarak** tetiklenir.
   Telemetri hangisinin tetiklediğini (*doğal* mı *yedek* mi) kaydeder —
   böylece koşu olaysız kalmaz, ama doğal zamanlamanın çalışıp
   çalışmadığını da **ölçmüş** oluruz. Konseyin "zorlanmış vs doğal
   eşdeğerlik boşluğu" itirazının cevabı budur.

### ⚠️ Ayrıca: `min_tokens_before_freeze = 8B` devralınamaz

`BASE_RUN_SPEC` ilk büyümeyi 8 milyar token'dan önce yasaklıyor.
Karşılaştırma için: scale_5 koşusu **toplam 2,1B**'de bitti. 20B bütçede
8B'lik bir taban, 7 olaya yer bırakmaz. Bu sayı `PRODUCT_RUN_SPEC`'te
**ölçüme göre** yeniden konmalı, base spec'inden devralınmamalı.

---

## B4 — P1 doğum kapısı: **GEÇTİ** (`p1_birth_gate.json`)

Kullanıcı kararı: bit-bit doğum abartı. Ama bit-biti tamamen bırakmak da
fazla olurdu — kapı `g=0`'a zorlanınca **bedava ve kesin** bir test var.
Dört parça, artan güçte:

| test | cold (A_seq) | warm (B_ctx) |
|---|---|---|
| **A** mekanizma — `g=0`'da bit-bit | ✅ | ✅ |
| **B** doğrusallık — sapma `g` ile orantılı mı | ✅ yayılım **3,1e-4** | ✅ yayılım **6,8e-4** |
| **C** gradyan yönlendirme | ✅ kapı grad 1,4e-3 · 26 lego param | ✅ kapı grad 6,9e-3 · 12 lego param |
| **D** CE kalibrasyonu | ✅ | ✅ |

**A**, bağımsız kurulmuş bir base'e karşı yapıldı — aynı sarmalayıcıyı
kendisiyle karşılaştırmak, sarmalayıcıdaki bir hatanın kendini götürmesine
izin verirdi (konsey Judge-7). Sonuç: **kimlikten sapmanın tek kaynağı,
bilinen ve kasıtlı kapı değeridir.**

**B**, kabul edilen kapı ölçeklerinde (`1e-4 … 1e-2`, üç mertebe) sapma/g
oranı cold'da 2,3820 / 2,3827 / 2,3820, warm'da 4,3154 / 4,3160 / 4,3158 /
4,3130 — **toleransın (%5) üç mertebe altında** bir tutarlılık. Harman
kapıda afin, sapma yalnız kapıdan geliyor.

**C**, B2 placebo-entegrasyon bug'ının doğrudan testi: kapı da lego
parametreleri de gradyan alıyor. Dock **ölü değil**.

### ⚠️ Bu testi yazarken İKİ kez yanıldım — ve ikisi de testin hatasıydı

1. İlk koşuda `g=1e-6`'yı kanıta dahil etmiştim. Oradaki sapma 2,7e-6,
   yani logitlerin float32 çözünürlüğünün (1,65e-7) yalnız **~16 katı** —
   yani **yuvarlama ölçüp doğrusallıksızlık sanmışım**. B "KALDI" verdi.
2. Düzeltmede düz bir `MIN_SNR = 20` koydum; hâlâ geçirgendi (SNR 27'de
   yuvarlama katkısı ~%4, tolerans ise %5).

**Nasıl düzeltilmedi:** eşiği gevşeterek. O, kaçındığımız hatanın ta
kendisi olurdu. **Nasıl düzeltildi:** kabul eşiği artık **toleranstan
türetiliyor** — `MIN_SNR = SNR_SAFETY / LINEARITY_REL_TOL` = 10/0,05 =
200. Gerekçe: yuvarlama hatası ~1/SNR olduğundan, yuvarlaması toleransla
kıyaslanabilir bir nokta o toleransı **test edemez**.

**Dürüstlük notu:** bu kural veriyi gördükten *sonra* kondu. Savunması:
(i) kural daha **SIKI** — daha çok nokta eleniyor; (ii) kabul/ret
toleransı %5'te **değişmedi**; (iii) önceden ilan edilmiş bir
büyüklükten türetildi, sonuca göre seçilmedi; (iv) **sonuç bu seçime
bağlı değil** — kabul edilen noktalar üç mertebeye yayılıp %0,03-0,07
içinde uyuşuyor, yani hangi makul eşik seçilse aynı hükme varılırdı.

**D'nin sınırı:** `|ΔCE|` tam olarak **0,000** çıktı — yani dock'un CE
etkisi float32 çözünürlüğünün altında. Test geçti ama **bilgi vermedi**;
`g=1e-4`'te dock'un kaybı ölçülebilir biçimde kıpırdatmadığını söylüyor,
o kadar. Gerçek kalibrasyon değeri Koşu A'da, eğitim sırasında ortaya
çıkacak.

---

## B5 — 🔴 P2: hepsi sığıyor, ama hız **5 kat** düşüyor (`p2_vram_throughput.json`)

Konsey (K4) interpolasyonu yasaklamıştı; her derinlik tek tek ölçüldü.
Üretim hassasiyet yolu (bf16 autocast), gerçek optimizatör (`sf_normuon`),
N=2 pencere, ve **sığan en büyük micro_batch**'e otomatik geri çekilme:

| olay | blok | param | eğitilebilir | mb | VRAM | tok/s | eklenen |
|---|---|---|---|---|---|---|---|
| 0 | 10 | 38,4M | %100 | 64 | 13,47 GB | **50.037** | — |
| 1 | 11 | 44,7M | %43,3 | 64 | 13,29 GB | **24.111** | cold |
| 2 | 12 | 51,3M | %44,8 | 64 | 13,95 GB | 22.983 | warm |
| 3 | 13 | 57,5M | %39,9 | 64 | 14,66 GB | **14.835** | cold |
| 4 | 14 | 64,2M | %35,8 | 64 | 14,61 GB | 14.477 | warm |
| 5 | 15 | 70,4M | %32,6 | 32 | 13,36 GB | 12.850 | cold |
| 6 | 16 | 77,0M | %29,8 | 32 | 14,11 GB | 12.664 | warm |
| 7 | 17 | 83,2M | %27,6 | 32 | 14,12 GB | **10.157** | cold |

**İyi haber:** 7 olayın hepsi 16 GB'a **sığıyor**.
**Kötü haber:** hız 50.037 → 10.157 tok/s, yani **~5 kat** düşüyor. Ve
micro_batch 128'den önce 64'e, sonra 32'ye geri çekilmek zorunda kalıyor.

### Sebebi bulundu: `cold` legosu YANLIŞ mamba'yı kullanıyor

Düşüşün deseni tesadüf değil — **hangi presetin eklendiğine göre**:

| eklenen | hız değişimi |
|---|---|
| **cold** (olay 1) | 50.037 → 24.111 · **−%52** |
| warm (olay 2) | 24.111 → 22.983 · −%5 |
| **cold** (olay 3) | 22.983 → 14.835 · **−%36** |
| warm (olay 4) | 14.835 → 14.477 · −%2 |
| warm (olay 6) | 12.850 → 12.664 · −%1,5 |
| **cold** (olay 7) | 12.664 → 10.157 · **−%20** |

**Her `cold` legosu hızı biçiyor, her `warm` legosu neredeyse bedava.**

Sebep koda bakınca görünüyor — `mamba` ve `mamba2` **iki ayrı
implementasyon** (`registry.py:218-219`):

| | attention | position |
|---|---|---|
| base Genesis (`growth.py:238`) | **`mamba2`** (SSD hızlı yol) | `nope` (SSM konumu örtük kodlar) |
| lego `cold` = A_seq (`growth.py:120,127`) | **`mamba`** (eski yol) | `rope` |
| lego `dev` = C_hybrid (`growth.py:167`) | **`mamba`** | `rope` |

Base 2026-07-02'de SSD hızlı yoluna (`mamba2`) taşınmış — kodun kendi
yorumu bunu yazıyor: *"attention 'mamba' → 'mamba2' (SSD fast path)"*.
**Lego presetleri o geçişte güncellenmemiş.** Yani büyürken modele, base'in
kasten terk ettiği yavaş yolu ekliyoruz. Üstelik `rope` ile — base'in SSM
katmanları konumu örtük kodladığı için kasten `nope` kullanırken.

**Bu bir öneri değil, ölçülmüş bir maliyet.** Ürün koşusuna girmeden önce
karara bağlanmalı: `A_seq`/`C_hybrid` presetleri `mamba2` + `nope`'a
taşınırsa hızın büyük kısmının geri gelmesi beklenir — ama bu **ölçülmeden
iddia edilemez**, ve preset değişikliği ürün spec'i olduğu için bilinçli
bir commit + yeniden P2 gerektirir.

### Takvim: 20B bütçe bu hızlarda gerçekçi değil

Ölçülen hızlarla 20 milyar token: **111 – 547 saat** (en hızlı / en yavaş
derinlik), yani **4,6 – 22,8 gün**. Gerçek koşu derinlik ilerledikçe
yavaşlayacağı için üst uca yakın olur.

Sonuç: `target_tokens = 20B` **olduğu gibi devralınamaz**. Ya bütçe
düşürülür, ya presetler düzeltilip yeniden ölçülür, ya da ikisi birden.

### Bu ölçümün sınırları (dürüstlük)

- Harness `perf_fast` fused CE'yi **kullanmıyor**, logitleri
  materyalize ediyor → VRAM sayıları gerçek koşucunun **üst sınırı**.
- `torch.compile` **kapalı** (üretimde `compile_model=True`) → tok/s
  sayıları gerçek koşucunun **alt sınırı**. Yani mutlak hızlar değil,
  **derinlikler arası oran** güvenilir kısımdır — ve asıl bulgu (cold vs
  warm ayrımı) tam olarak o orandır.
- Sentetik token'lar: VRAM ve hız token *değerlerine* bağlı değil.

## 🔴 B6 — Donmuş spec'te sürüklenme: `micro_batch`

`base_run.py`'ın kendi yorumu, gerçek koşucuyla ölçülmüş şunu diyor:

```
mb 96 -> 10.97 GB ; mb 112 -> 12.61 GB ; mb 120 -> 15.48 GB ;
mb 128 -> 15.69 GB.  ... mb120+ marj bırakmıyor -> cok gunluk kosuda OOM riski.
So micro_batch = 112 (12.61 GB, ~3.4 GB headroom)
```

**Ama koda yazılı değer `micro_batch = 128`.**

`git log -L` ile izi sürüldü: **`1cadfcd`** — *"feat(eval): drop redundant
perplexity, add real semantic + knowledge tests"* commit'inde 112 → 128
olmuş. Yani batch boyutu bir **eval** commit'inin içinde değişmiş ve
spec'in kendi gerekçesi güncellenmemiş.

Ürün koşusu şu hâliyle, kendi belgesinin *"güvenli değil"* dediği bir
ayarla 16 GB kartta günlerce koşacaktı. Aynı sınıf hata: **devralınan,
doğrulanmamış sayı** — `min_tokens_before_freeze` ve doyma yükleminde
olduğu gibi.

---

## Ne ölçülmedi (dürüstlük kaydı)

- **VRAM–derinlik ve gerçek tok/s** (P2): henüz yapılmadı. Koşu takvimi
  bu ölçüm olmadan bilinmiyor; plandaki süre ifadeleri **mertebe**
  tahminidir, sayı değil.
- **Doğum testi** (P1) ve **kapı ateşleme denetimi** (P-KONTROL): henüz
  yazılmadı.
- B3, `scale_5` ve `main` koşularının kaydına dayanır. Bunlar **28,7M ve
  57M** modellerdir; ürün koşusu **38M**'den başlayacak. Doyma eğrisinin
  ölçekle değiştiği bilinen bir gerçektir — bu bulgu bir **uyarı ve
  tasarım girdisi**dir, 38M için bir tahmin değil.
