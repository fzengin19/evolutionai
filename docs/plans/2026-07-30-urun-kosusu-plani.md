# Ürün Koşusu Planı — "kur, çalıştır, izle" (2026-07-30)

> **Durum: REVİZYON 5** — ÜÇ tur bağımsız denetimden geçti.
> Koşuyu **kullanıcı** tetikler; ben hiçbir eğitim sürecini başlatmam.
>
> | tur | denetim | sonuç |
> |---|---|---|
> | 1 | konsey `20260730-111119-council-449` (46 tur) | KOŞ, şartlarla |
> | 1 | scout `20260730-111148-2217854-edbdd3` | **FAIL** — 3 sert iddia, üçü de haklı |
> | 2 | konsey `20260730-140849-council-249` | **Sınırlı ön-uçuş olarak koş** — 6 açık, 4'ü sert |
> | 3 | konsey `20260730-152917-council-769` | tasarım denetimi — K2 şartlı sağlam, K1/K3/K4 değişti |
>
> Değişenler: tur 1 → §0.1, tur 2 → §0.2, tur 3 → §8.7.
>
> **Konseyin nihai cümlesi (bağlayıcı):** *"Run only as a bounded
> cold↔warm machine preflight, **not as validation of the growth
> policy**."*

---

## 0.1 Denetimin değiştirdikleri (dürüst kayıt)

**Scout haklıydı, plan yanlıştı — düzeltildi:**

| iddia | gerçek | nerede düzeldi |
|---|---|---|
| "Blok kataloğu attn/mamba2/gdn/ffn HAVUZDA" | **YANLIŞ.** Kodda `LEGO_PRESETS` = `cold` (A_seq, mamba ağırlıklı) · `warm` (B_ctx, softmax ağırlıklı) · `dev` (C_hybrid). Varsayılan döngü `_DEFAULT_CYCLE = ("cold","warm")` = mamba↔attention **iki'li** dönüşüm. 4-tipli döngü 2026-07-20 tasarımında bir **karardır, kod değildir.** | §1, §5-S4 |
| "`GrowthController.commit`/`rollback` ayrı metotlar" | **YANLIŞ.** Kontrolcüde `commit`/`rollback` yok; `_on_rollback` var. Gerçek çift `growth/snapshot.py::StateStoreImpl.capture/restore`. | §1 |
| "`make_exit_gate(kind, dim)` fabrikası" | **YANLIŞ.** Yalnız `ExitGate(dim, max_iters=...)` sınıfı var. Fabrika 2026-07-20 kararı, henüz yazılmamış. | §1, §5-S1 |
| "10L/24L parametre sayıları" | **KAYNAKSIZDI** — kabuk komutuyla ölçmüş, hiçbir şey kaydetmemiştim. Haklı yakalama. | §4 (artık artefakt) |

**Konsey haklıydı, tasarım değişti:**

- **"Her büyümede val CE düşmeli" kapısı KALDIRILDI.** Kuyruk (embed /
  final_norm / lm_head) her zaman eğitilebilir olduğu için val, yeni lego
  hiçbir şey yapmasa da düşer. Bu kapı **yeşil yanan ama boş** bir koşuyu
  onaylardı. Yerine üç katmanlı yapı geldi (§6).
- **İddia dili kısıtlandı.** Bu koşu "büyüme çalışıyor", "döngü doğru",
  "seçiciye gerek yok" **diyemez**. Ne diyebileceği §6.4'te sayılı.
- **Seçiciden bağımsızlık iddiası daraltıldı:** *nedensel* değil,
  **işletmesel** ayrım. Bu koşu seçicinin gereksiz olduğunu göstermez;
  yalnız seçiciyi **beklemeden** koşabildiğini gösterir.
- **Doyma yüklemi önceden ilan edilir** ve denetlenir (§5-S3).
- **Newborn atfı ayrıştırılır:** yeni çift ile bir önceki çift ayrı ayrı
  ölçülür (§6.2).

---

## 0.2 İkinci tur denetimi — kapıların kendisi delikti

Konsey `20260730-140849-council-249`, Revizyon 1'in **kapılarını**
inceledi ve 7 maddeden **4'ünü hâlâ açık** buldu. Hepsi haklıydı ve
hepsi düzeltildi:

| # | açık | ne yapıldı |
|---|---|---|
| **J2** | *"optimizatör durumu var ve sonlu"* geçirgen — **sıfırlarla dolu bir Adam tamponu da bu testi geçer.** Tam olarak eski **B2 placebo-entegrasyon** bug'ının (yeni param eklenmiş görünüp hiç eğitilmemesi) süzüleceği delik. | S6.1'e iki **hareket** kontrolü: ağırlık gerçekten kımıldadı mı (`‖Δθ‖ > 0`, donmuşlarda `== 0`) + optimizatör adımı ilerledi mi (step arttı, etkin LR ≠ 0) |
| **J5+J3** | *"ablasyonu iki kez koş"* **determinist bozulmayı yakalamaz** — her seferinde aynı şekilde kirletiyorsa iki okuma da uyuşur | tekrar yerine **tam durum hash'i** (ağırlık + optimizatör + scheduler + scaler + modül tamponları + RNG + veri imleci) + `capture→ablate→restore→replay` bit-bit doğrulaması |
| **J4** | plan bağımlılığı *"hüküm değil"* ilan edip **otomatik durdurma tetiğinde kullanıyordu** — kendi içinde çelişki | bağımlılık **tetikten çıkarıldı**; otomatik durdurma yalnız mekanik/eşiksiz koşullarda. Bağımlılık ≈ 0 artık `REVIEW_REQUIRED` bayrağı kaldırır, kararı kullanıcı verir |
| **J1+J8** | **kapıların ateşlediği hiç kanıtlanmadı** — hiç ateşlemeyen bir kapı da "yeşil" görünür | **P-KONTROL** eklendi: bilerek bozuk 5 olay enjekte edilir, her kapının kırmızıya döndüğü gösterilir (§5-S1) |
| **J6** | 4-tipli döngü koşulmuyor ama rapor bunu söylemeyebilir | rapora **zorunlu bölüm**: "onaylanan 4-tipli döngü test EDİLMEDİ" (§6.4) |
| **J7** | merdiven aşırı yorumu | **REDDEDİLDİ** — plan zaten "betimleyici, eşdeğerlik değil" diyordu; konsey haklı bulup geri çekti |

**Not:** J2 tek başına bu turun bedelini çıkardı. O delik açık kalsaydı,
placebo bir entegrasyon (yeni lego takılı ama hiç eğitilmiyor) bütün
mekanik kapıları **yeşil** geçerdi — ve biz sonucu "büyüme kazandırmadı"
diye okurduk. Tam olarak `CLAUDE.md`'nin *"iyileşmeme = metot hatası"*
kuralının uyardığı senaryo.

## 0. Bir cümlede

Ölçmeyi bırakıp **kuruyoruz**: sıfırdan ~38M yoğun model eğit → doyunca
2'şer lego ekleyerek ~81M'e çık → koşarken veri topla → sistemin nerede
tuttuğunu, nerede kırıldığını **gerçek bir koşuda** gör.

---

## 1. Neredeyiz — dürüst özet

### Elimizde ÇALIŞAN ne var

| parça | durum | kanıt |
|---|---|---|
| Yoğun base eğitimi (sıfırdan) | ÇALIŞIYOR | `runs/base/main`, `scale_1`, `scale_5` gerçek koşular |
| Donmuş-base + ada backward | ÇALIŞIYOR + ÖLÇÜLDÜ | 5,977 GB → 5,226 GB (%13), dim320/4-blok; kazanç derinlikle büyür |
| Fonksiyon-koruyan doğum | ÇALIŞIYOR — ama **toleransla, bit-bit DEĞİL** | kapı `gate_init=1e-4` ile öğrenilebilir (`masked_block.py:92`); bkz. §8.5 Açık 1 |
| N-pencere (son N blok eğitilir) | KODDA VAR | `BaseRunSpec.trainable_window_blocks=2`, `growth_controller.py` |
| Lego presetleri | KODDA VAR, **ama 2 tane** | `LEGO_PRESETS` = `cold`/`warm`/`dev`; varsayılan döngü `("cold","warm")` — `lego_recipe.py:31` |
| Rollback + snapshot | KODDA VAR | `growth/snapshot.py::StateStoreImpl.capture/restore` + `growth_controller.py::_on_rollback` |
| Büyüme motoru uçtan uca | ÇALIŞIYOR | `scripts/grow.py`, wiring'e bağlı |

### ⚠️ Tasarımda KARAR olan ama KODDA olmayan üç şey

2026-07-20 tasarımı bunları karara bağladı; **hiçbiri yazılmadı**. Plan
ilk sürümde bunları "var" sanıyordu:

1. **4-tipli küratörlü döngü** (attention → mamba2 → gdn → ffn). Kodda
   iki'li `cold ↔ warm` dönüşümü var. *(ffn zaten ayrı bir eksen, blok
   tipi değil; gdn üretici havuzunda var ama ürün Lego preseti değil.)*
2. **`make_exit_gate(kind, dim)` kanonik fabrikası.** Kodda düz
   `ExitGate(dim, max_iters=...)` sınıfı var.
3. **`BlockSpec(kind, variant)` şeması.** `base_blocks` bugün düz
   `dict[str,str]` taşıyor.

**Kararım:** ilk koşu **kodda ne varsa onunla** gider — `cold ↔ warm`
dönüşümü. Üçünü de bu koşu için yazmak, doğrulanmamış yeni kodu tam da
makineyi sınadığımız koşuya sokmak olur. Dördüncü blok tipi ve fabrika
**ayrı bir iş** olarak kaydedilir.

### Elimizde OLMAYAN ne var

- **P0-P4 pilotları hiç yazılmamış** — kendi onayladığın tasarım
  "hepsi geçmeden ürün koşusu başlamaz" diyor. (Karar: P1+P2 yazılacak;
  denetim sonrası **P-KONTROL** eklendi.)
- **G0 paradigma kapısı** (büyüme, aynı bütçeyle sıfırdan-büyüğü geçer mi)
  hiç kapanmadı. `pareto_verdict.json`: `tiny_mode=true`, `verdict=FAIL`,
  gerekçe "yetersiz val olayı" — yani **ölçülemedi**, kaybedilmedi.
- **Tek komutla ürün giriş noktası** — yok (§8.5 Açık 2).

*(Disk maddesi kapandı: kullanıcı 2026-07-30'da yer açtı — %71, 136G boş.
Ayrıntı §5-S0.)*

### Bizi haftalardır tıkayan şey — ve neden bu koşuyu tıkamıyor

Son üç haftadır `docs/plans/2026-07-30-buyume-secici-kapatma-plani.md`
etrafında dönüyoruz: G0→G5 kapıları, REBUILD:93'ün turnuvayı düşürmesi,
kompozit→ham-drop göçünün 15 çağrı yeri, eşli A/B etiketinin kırık olması.

**Bunların hiçbiri bu koşunun yolunda değil.** Sebebi kendi kararında
yazılı — `2026-07-20-lego-base-product-run-design.md`, karar 9:

> *"AR-GE izolasyonu: tahminci + veri fabrikası `experiments/` altında
> kalır; ... **ürün hattı tahminciyi beklemez**."*

ve karar "Lego seçimi (ilk koşu): **küratörlü döngü** attention → mamba2 →
gdn → ffn."

Yani ürün koşusu **hangi legoyu seçeceğine karar vermiyor** — sırayla
takıyor. Seçici, turnuva, tahminci, sıralama kalitesi, REBUILD:93 — hepsi
**ayrı bir iz** (seçici izi). O iz kapanmadan bu koşu başlayabilir.

Bu, bugün söyleyebileceğim en değerli şey: **tıkanıklık gerçek, ama
yanlış kapıdaydık.**

> ⚠️ **Konseyin daralttığı hâl (aynen kabul).** Bu bir **işletmesel**
> ayrımdır, **nedensel** değil. Sabit dönüşüm, çalışma-anındaki turnuva
> mekaniğini ortadan kaldırır — ama yerine geçen şey de **doğrulanmamış
> bir insan politikasıdır** (dönüşüm sırasını ben seçtim, kanıtla değil).
> Yani: "seçiciyi beklemeden koşabiliriz" ✅ · "seçici gereksiz" ❌.
> İkincisi ancak G1 (top-1 vs rastgele) ölçülünce söylenebilir ve o iz
> açık duruyor.

---

## 2. "3.881.856 satır" ne demekti — soru kapanıyor

Bu bir **veri toplama hedefi değil**, bir **güç hesabı**. Anlamı şu:

> "Verim tabanının gerçekten fark yaratıp yaratmadığını, gözlediğimiz
> etki büyüklüğünde ayırt edebilmek için 3,88 milyon eşli örnek gerekir."

Bir etkiyi görmek için 3,9 milyon örnek gerekiyorsa, **o etki zaten
önemsizdir.** Bu sayı "daha çok veri topla" demiyor; "**bu soruyu
kapat**" diyor. Toplamayacağız. Soru kapandı.

(Yan not: verim tabanının *filtre olarak* etkisiz olduğu ayrıca ve
mekanik olarak ölçüldü — τ≤75 seçilen 10 adayı hiç değiştirmiyor. O
bulgu güce bağlı değil, sağlam.)

---

## 3. Kararlar (kullanıcı, 2026-07-30)

1. **Boyut:** 80M = **hedef**, ~40M'den başla. (2026-07-20'deki kendi
   kararınla aynı; o gün "80M'den başla" seçeneğini reddetmiştin.)
2. **Disk:** sadece **eski checkpoint'leri buda**. Koşuları ve `_archive`'ı
   silme.
3. **Pilotlar:** sadece **P1** (doğum kimliği) + **P2** (VRAM derinliği).
   P0/P3/P4 sonraya bırakılır.

---

## 4. Ölçülmüş boyut merdiveni

GPU'da (RTX 5060 Ti, CUDA) gerçekten kuruldu ve sayıldı. **Artefakt:**
`experiments/lego_docking/2026-07-30-product-preflight/results/depth_param_ladder.json`
(üreten: `code/measure_depth_ladder.py`, git HEAD kaydediliyor).

dim=448, rank=320, ffn_mult=3 sabit; **yalnız derinlik değişiyor**:

| katman | parametre | global softmax | hyper cross |
|---|---|---|---|
| 8 | 33.228.799 | 4 | 4 |
| **10** | **38.448.255** ← başlangıç | 4 | 4 |
| 12 | 44.472.319 | 4 | 5 |
| 16 | 57.364.307 (donmuş spec — **birebir tuttu**) | 4 | 7 |
| 20 | 68.607.827 | 4 | 8 |
| **24** | **81.499.815** ← hedef | 4 | 10 |
| 26 | 87.523.879 | 4 | 11 |

### 4.1 ⚠️ Ama BU MERDİVEN YANLIŞ SORUYU CEVAPLIYOR (Revizyon 3)

Yukarıdaki tablo, **D derinliğinde kurulmuş bir Genesis base'in** ağırlığı.
Büyümüş model bu değil: **10 katmanlık Genesis base + N tane dock edilmiş
Lego**, ve bir Lego'nun iç katmanları `LEGO_PRESETS`'ten gelir
(mamba/softmax + swiglu), Genesis deseninden değil. Yani hedefi bu
tablodan okumak, "dock edilmiş Lego bir Genesis bloğu kadar tutar"
varsayımını **sessizce** yapmak olur.

Gerçek merdiven, kontrolcünün kullandığı **aynı kod yolundan** ölçüldü
(`code/measure_grown_ladder.py` → `results/grown_param_ladder.json`):

| olay | preset | eklenen | toplam |
|---|---|---|---|
| 0 | — | — | **38.448.255** |
| 1 | A_seq (cold) | +6.231.681 | 44.679.936 |
| 2 | B_ctx (warm) | +6.624.129 | 51.304.065 |
| 3 | A_seq | +6.231.681 | 57.535.746 |
| 4 | B_ctx | +6.624.129 | 64.159.875 |
| 5 | A_seq | +6.231.681 | 70.391.556 |
| 6 | B_ctx | +6.624.129 | 77.015.685 |
| **7** | A_seq | +6.231.681 | **83.247.366** |

**Sonuç: plandaki hedef ayakta.** 7 olay → **83,2M**, tahmin edilen
81,5M'e %2 uzaklıkta; 10 base katmanı + 7×2 Lego iç katmanı = **24 katman**.
Aritmetik tuttu, ama **gerekçesi yanlıştı** — artık doğru yoldan ölçülü.
Bir Lego (2 iç katman) ~6,2-6,6M tutuyor; Genesis çiftinin ~6,4M'ine çok
yakın, o yüzden fark küçük kaldı. Şans eseri değil ama garanti de değildi.

**Konseyin "10 katmanda Genesis düzeni bozulabilir" itirazına cevap:**
10 katmanda da **4 global softmax + 4 hyper-çaprazlı derin kuyruk** var —
16 katmandaki yapının aynısı, orantılı küçültülmüş hâli. Yapı çökmüyor.
*(Bu betimleyici bir gözlem; eşdeğerlik kanıtı değil — konsey haklı
olarak P1/P2'nin 10L≡16L eşdeğerliğini kurmadığını söylüyor.)*

**Tasarım buradan kendiliğinden çıkıyor:**

```
10 katman (38,4M)  --> +2 lego × 7 olay -->  24 katman (81,5M)
```

- Genişlik (dim 448) **hiç değişmiyor** → yeni lego eski gövdeye aynı
  genişlikte kenetleniyor, ara projeksiyon yok.
- Büyüme adımı **+2 blok**, eğitilebilir pencere **N=2** → her olayda
  eğitilen şey **tam olarak yeni eklenen çift**. Temiz.
- **7 büyüme olayı** → 7 veri noktası (12'den başlasak 6 olurdu; 10 daha
  çok gözlem verir ve kullanıcının "~40M" tarifine daha yakın).

---

## 5. Adımlar

### S0 — Disk ✅ ÇÖZÜLDÜ (kullanıcı, 2026-07-30)

Kullanıcı yer açtı. Doğrulandı: `/home` **%71 dolu, 136G boş**
(önce: %96, 23G). `runs` 75G · `_archive` 35G · `data` 40G ·
`experiments` 38G duruyor.

İhtiyaç tahmini: olay başına ~1,0-1,3 GB sınır-checkpoint × 8 sınır
(7 büyüme + 1 doyma) ≈ **~10 GB**, artı telemetri ~2-3 GB, artı periyodik
eğitim checkpoint'leri. **136G fazlasıyla yeter.** Bu adım kapandı.

⛔ Koşu boyunca **dokunulmayacak**: `runs/base/scale_5/checkpoints`
(19 dosya) — G4'ün olgunluk merdiveni kanıtı; `runs/base/scale_1/`
(kampanya kaynağı).

### S1 — P1 + P2 pilotları

Yer: `experiments/lego_docking/2026-07-30-product-preflight/`
(protocol.md + code/ + results/ + findings.md).

**P1 — doğum kimliği, bit-bit.** **Kodda gerçekten var olan her Lego
preseti** için (`cold`, `warm`, ve kullanılacaksa `dev`): base'e tak →
henüz eğitmeden çıktının **bit-bit** base ile aynı olduğunu doğrula.
- Yapısal garanti: `alpha == 0`, kapı-sonrası katkı bitwise sıfır,
  kapı-öncesi `isfinite`.
- L2 tabanı **yalnız iptal kapısıdır**; doğumda L2 ikamesi yasak (iki
  garanti asla aynı sayıyı paylaşmaz).
- `use_deterministic_algorithms` **kullanılmaz** (tasarım kararı P1).
- ⚠️ Düzeltme: kanonik `make_exit_gate` fabrikası **yok**. Test, her
  presetin `ExitGate`'ini doğrudan denetler; "fabrikayı baypas ediyor mu"
  kontrolü fabrika yazılana kadar **uygulanamaz** ve iddia edilmez.
- Kabul: kullanılan **her preset** bit-bit geçer (bugün 2/2).

**Neden şart:** doğum kimliği kırıksa büyüme sessizce bozulur ve bunu
ancak sonuç kötüleşince fark ederiz. "İyileşmeme = metot hatası" kuralının
aradığı hata sınıfı **tam olarak budur** — ve en ucuz yakalandığı yer burası.

**P2 — VRAM derinliği.** 10 → 24 katman aralığında, N=2 pencere ve
split-forward açıkken gerçek adım koş; her derinlikte tepe VRAM'i ölç.
- Kabul: 24 katmanda tepe VRAM ≤ ~14 GB (dolum zorunlu, küçük batch yasak).
- Çıktı: derinlik→VRAM tablosu + "hangi derinlikte micro_batch düşmeli"
  eşiği. Sığmıyorsa **koşudan önce** biliriz, ortasında değil.

**P-KONTROL — kapıların GERÇEKTEN ateşlediğini kanıtla** *(Revizyon 2'de
eklendi; konsey bunu iki kez, en ucuz kesin doğrulama olarak işaret etti
— J1 + J8)*

Şu ana kadarki her şey kapıların **çalıştığını varsayıyor**. Bir kapı,
hiç ateşlemediği için de "yeşil" görünebilir. O yüzden koşudan önce
**bilerek bozuk büyüme olayları** enjekte edip her kapının **kırmızıya
döndüğünü** gösteririz:

| enjekte edilen arıza | ateşlemesi gereken kapı |
|---|---|
| kimlik-korumayan doğum (`alpha ≠ 0`) | doğum kimliği bit-bit |
| yeni param optimizer'a hiç eklenmez (**B2 placebo**) | ağırlık kımıldadı + step ilerledi |
| donmuş blok yanlışlıkla çözülür | eğitilebilir kimlik kümesi |
| yeni bloğun gradyanı kesilir | ada canlı (grad RMS > 0) |
| ablasyon durumu kirletir | durum hash'i eşitliği |

- Kabul: **her satır kırmızı verir.** Vermeyen kapı kapı değildir; koşuya
  girmeden düzeltilir.
- Bu, "iyileşmeme = metot hatası" ilkesinin denetim tarafıdır: metot
  hatasını yakalayacak aletin **kendisi** önce sınanır.

### S2 — Başlangıç spec'i (bilinçli tek commit)

`evolutionai/config/base_run.py`:
- `n_layers: 16 → 10`
- `expected_param_count: 57_364_307 → 38_448_255` (ölçüldü, sağlamaya
  kilitli)
- `trainable_window_blocks: 2` (değişmiyor)
- `base_blocks`: Genesis hibrit deseni 10 katmana (mevcut türetici)

Varyant/bayrak **eklenmez** — tek temel kuralı geçerli. Değişiklik
bilinçli bir commit'tir; CLI'ye hiçbir şey eklenmez (`--run-dir` tek bayrak).

### S3 — Sıfırdan yoğun ön-eğitim (mutasyon KAPALI)

`scripts/train_base.py --run-dir runs/product/main`

- 10 katmanın **hepsi** eğitilir (pencere ilk büyüme commit'ine kadar pasif).
- Bütçe: mevcut spec'in token bütçesi; kullanıcı durdurabilir.

**Doyma yüklemi ÖNCEDEN İLAN EDİLİR (konsey şartı).** Konseyin itirazı
haklı: "doyunca büyü" uyarlanabilir bir karardır; koşu sırasında
ayarlanırsa sonuçlar yorumlanamaz hâle gelir.

Bu yüzden koşu başlamadan önce `SaturationDetector`'ın **tam yüklemi**
(hangi pencere, hangi eşik, hangi optimizatör faz koşulu) protokole
yazılır, koşu sırasında **değiştirilmez**, ve her tetiklemede yüklemin
girdileri telemetriye kaydedilir → sonradan denetlenebilir.

Ayrıca: doyma zamanlaması bir **işletme kararıdır**, sonuçların
açıklaması değil. "Şu anda büyüttük çünkü doymuştu" ifadesi bu koşudan
**çıkarılamaz** — yalnız "şu yüklem şu anda ateşledi" kaydedilir.

### S4 — Büyüme döngüsü (7 olay)

Her olayda, **işlem sırası** (yarım kalırsa geri alınabilir):

```
append (+2 blok, KODDAKİ dönüşüm: cold → warm → cold → warm ...)
  → doğum kimliği kapısı (bit-bit; geçmezse DUR)
  → commit (StateStore.capture ile sınır snapshot'ı)
  → freeze (önceki tüm bloklar; sf_normuon durumu DÜŞÜRÜLÜR, offload değil)
  → eğitilebilir küme = son 2 blok ∪ {embed, final_norm, lm_head}
  → makine-kontrollü ön koşullar (bkz. S6.1) — geçmezse DUR
  → eğit
  → teşhis ölçümü (bkz. S6.2) — hüküm DEĞİL, telemetri
```

- ⚠️ Döngü düzeltildi: kodda `cold ↔ warm` (mamba ağırlıklı ↔ softmax
  ağırlıklı). 4-tipli döngü yazılmadı; bu koşu onu **beklemez**.
- Rollback hedefi: `StateStoreImpl.restore` ile sınır snapshot'ı
  (ağırlık + optimizer + LR yaşı + scheduler + scaler + RNG + sampler
  imleci).
- **Rollback asla blok çözdürmez** (unfreeze yok).
- Seçim **yok**: turnuva/tahminci bu koşuda devre dışı. Sıradaki lego
  dönüşümden gelir.
- ⚠️ **Atıf uyarısı (konsey):** blok tipleri döngüde tekrar ettiği için
  "cold legolar daha iyi" gibi bir çıkarım bu koşudan **yapılamaz** —
  her tip yalnız 3-4 kez ve hep farklı derinlikte görülür.

### S5 — Koşarken veri toplama

Her büyüme olayında tek satır JSONL (`runs/product/main/growth_events.jsonl`):

- **kimlik:** olay no, eklenen blok tipleri, katalog konumu, `catalog_hash`
- **öncesi/sonrası:** val CE, eğitim CE, adım no, token sayısı
- **entegrasyon:** kapı/harman maskesi serisi (⚠️ geçmişte medyan **0,0195**
  çıkmıştı — blok %2 güçle karışıyor; bu koşuda tekrar mı ediyor?)
- **ada sağlığı:** yeni blokların gradyan RMS'i, ölü-gradyan bayrağı
- **maliyet:** duvar saati, tepe VRAM, FLOP, optimizatör işi
  (⚠️ `cost.flops_per_token` kampanya verisinde null'dı — bu koşuda
  **dolu olmalı**)
- **derin yığın teşhisi:** ardışık katman kosinüsü + katılım oranı
  (⚠️ 256 katman/30k adımda katılım **0,187 sabit**, kosinüs **0,9998**
  çıkmıştı = temsil çökmesi işareti; 24 katmanda nerede duruyoruz?)

Bu veri **tahminci eğitmek için değil** — koşunun kendi teşhisi için.

### S6 — Sağlık: üç katman (⚠️ KONSEY ŞARTIYLA YENİDEN YAZILDI)

**Kaldırılan:** "her büyümeden sonra val CE düşmeli" kapısı.

**Neden kaldırıldı:** eğitilebilir küme her zaman `{embed, final_norm,
lm_head}`'i içeriyor. Bu kuyruk kendi başına öğrenmeye devam ettiği için
**yeni lego hiçbir şey yapmasa bile val düşer**. Yani o kapı, boş bir
koşuyu "sağlıklı" diye yeşile boyardı. Konsey bunu iki ayrı turda işaret
etti; haklılar.

Çekirdek ilke (*"doğru büyütülürse iyileşmek zorunda"*) **aynen geçerli**
— değişen şey, iyileşmeyi neyle ölçtüğümüz.

#### S6.1 — Mekanik ön koşullar (SERT, makine-kontrollü, önceden ilan)

Her commit sonrası, eğitime başlamadan **otomatik** kontrol edilir.
Geçmezse **DUR**:

| kontrol | ölçüt |
|---|---|
| doğum kimliği | çıktı base ile **bit-bit** aynı |
| eğitilebilir kimlik kümesi | `requires_grad=True` parametrelerin **kimlikleri**, beklenen kümeyle (son 2 blok ∪ {embed, final_norm, lm_head}) **birebir** eşleşir — sayı değil, kimlik |
| optimizatör devri | donan blokların param_group'ları **düşürülmüş** |
| **ağırlık GERÇEKTEN kımıldadı** | K adım sonra yeni blokların `‖θ_K − θ_0‖ > 0` **ve sonlu**; donmuş bloklarda `‖Δθ‖ == 0` |
| **optimizatör GERÇEKTEN ilerledi** | yeni param'ların `step` sayacı arttı **ve** etkin LR ≠ 0 |
| ada canlı | yeni blokların gradyan RMS'i > 0 (ölü ada değil) |
| kaynak tavanı | tepe VRAM ≤ P2'nin ölçtüğü tavan; olay başı duvar saati ≤ önceden ilan edilen sınır |
| sayısal | kayıp sıçraması yok, `isfinite` |

> ⚠️ **Revizyon 2 düzeltmesi (konsey J2).** İlk hâl "yeni blokların
> optimizatör durumu **var ve sonlu**" diyordu. Bu **geçirgen bir
> kontroldür**: sıfırlarla dolu bir Adam tamponu da "var ve sonlu"dur.
> Tam olarak **B2 placebo-entegrasyon bug'ının** (yeni param optimizer'a
> eklenmiş görünüp hiç eğitilmemesi, ampirik 0/6) süzüleceği delik
> buydu. Yerine iki **hareket** kontrolü kondu: ağırlık kımıldadı mı,
> optimizatör adımı ilerledi mi.

Bunlar **güvenlik** kontrolleri — "büyüme işe yaradı" demezler, "makine
bozulmadı" derler.

#### S6.2 — Teşhis ölçümü (HÜKÜM DEĞİL, telemetri)

**Yeni-doğan bağımlılık ablasyonu.** Aynı checkpoint üzerinde yeni çiftin
kapısını `alpha=0`'a çek, val'i ölç, geri al:

```
Δ_bağımlılık = val(alpha=0) − val(normal)
```

- Δ büyükse: model yeni bloğa **dayanıyor**.
- Δ ≈ 0 ise: yeni blok **taşınıyor ama iş yapmıyor**.

**Konseyin üç şartı, aynen uygulanır:**

1. **Yan etkisiz olduğu kanıtlanmalı — durum HASH'iyle, tekrarla değil.**

   > ⚠️ **Revizyon 2 düzeltmesi (konsey J5/J3).** İlk hâl "arka arkaya
   > iki kez koş, tutmazsa çöpe" diyordu. Bu **determinist bir
   > bozulmayı yakalamaz**: ablasyon durumu her seferinde *aynı şekilde*
   > kirletiyorsa iki okuma da uyuşur ve temiz sanırız.

   Doğrusu: ablasyondan **önce ve sonra** tam durum hash'i alınır ve
   **birebir eşit olmalıdır**. Hash'e giren her şey:
   ağırlıklar · optimizatör durumu (moment tamponları + step sayaçları) ·
   scheduler · scaler · **modül tamponları** (norm istatistikleri vb.) ·
   RNG durumları · **veri yükleyici imleci**.
   Üstüne determinist tekrar: `capture → ablate → restore → replay`,
   replay orijinalle bit-bit aynı olmalı.
   Hash tutmazsa → **o etiket kullanılmaz.**
2. **Bu "iyileşme" ölçmez, "bağımlılık" ölçer.** Büyümemiş bir modele
   karşı üstünlük göstermez (o G0'ın işi, bu koşuda yok).
3. **Yeni çift ile bir önceki çift AYRI ayrı** ölçülür; gerekirse ikisi
   birlikte de kapatılır (ortak ablasyon). Tek kimlik yetmez.

Ayrıca kaydedilir ama **kapı değildir**: val CE eğrisi, harman maskesi
serisi, ada gradyan RMS'i, katman kosinüsü/katılım oranı, FLOP + duvar
saati.

⚠️ Eşikler, K değerleri, ısınma pencereleri **kalibre edilmemiştir** —
konsey bunları **teşhis** saymamızı, sağlık ya da arıza **kanıtı**
saymamamızı istiyor. Öyle yapılır.

#### S6.3 — İşletme durdurması (önceden ilan; bilimsel hüküm değil)

> ⚠️ **Revizyon 2 düzeltmesi (konsey J4 — kendi içinde çelişkiydi).**
> İlk hâl bağımlılığı "teşhis, hüküm değil" ilan edip **sonra onu
> otomatik durdurma tetiğinde kullanıyordu.** Konseyin dediği gibi:
> ya kesin eşitsizlikleri yaz, ya tetikten çıkar. **Tetikten çıkardım** —
> kalibre edilmemiş bir eşiği otomatik karara bağlamak, kaçındığımız
> hatanın ta kendisi olurdu.

**OTOMATİK DURDURMA yalnız şunlarda (hepsi mekanik, eşiksiz, ikili):**
- S6.1'in herhangi bir kontrolü düştü
- OOM
- `isfinite` bozuldu
- önceden ilan edilen olay bütçesi doldu (**en fazla 7 olay** — konsey
  şartı)

**Bağımlılık ölçümü durdurmaz — İNSANA BAYRAK KALDIRIR.** Art arda
2 olayda bağımlılık ≈ 0 ve val eğrisi düzse: koşu **durmaz**, telemetriye
`REVIEW_REQUIRED` yazılır ve kullanıcıya bildirilir. Durdurma kararı
kullanıcınındır. Böylece kalibre edilmemiş bir sayı asla kendi başına
GPU'yu kesmez, ama gözden de kaçmaz.

Teşhis sırası — hangisi kırık:
1. doğum kimliği bit-bit miydi? (P1 tekrar)
2. kapı/harman maskesi açılıyor mu, yoksa optimizatör kapıyı geri mi
   itiyor? (bilinen arıza: gate-dose pilotu, medyan 0,0195)
3. eğitilebilir küme yeterli mi — çok mu dondurduk?
4. yeni blok gradyan alıyor mu (ölü ada)?
5. blok yerleştirmesi / dönüşüm sırası yanlış mı?

**Teslim edilecek şey her zaman:** "büyüme metodunun HANGİ parçası yanlış
+ düzeltmesi." Asla "büyüme çalışmıyor" değil.

#### S6.4 — Bu koşunun SÖYLEYEBİLECEKLERİ (konsey şartı: promosyon yasak)

**Diyebiliriz:**
- "Makine 7 büyüme olayını uçtan uca tamamladı / şurada durdu."
- "Şu olayda newborn bağımlılığı şu kadardı."
- "24 katmanda tepe VRAM şu kadar, olay başı süre şu kadar."
- "Şu arıza gerçek koşuda tekrar etti / etmedi."

**DİYEMEYİZ:**
- ❌ "Büyüme çalışıyor."
- ❌ "cold↔warm dönüşümü doğru bir politika."
- ❌ "Seçiciye gerek yok." *(Bu koşu seçicinin gereksiz olduğunu
  göstermez — yalnız seçiciyi **beklemeden** koşabildiğimizi gösterir.
  İşletmesel ayrım, nedensel değil.)*
- ❌ "Büyütmek, aynı bütçeyle sıfırdan-büyükten iyi." *(G0 yok.)*

**ZORUNLU RAPOR BÖLÜMÜ (konsey J6).** Koşu raporu, sonuç ne olursa olsun,
şu başlığı **içermek zorundadır**:

> *"Test EDİLMEYEN politika: 2026-07-20'de onaylanan 4-tipli döngü
> (attention → mamba2 → gdn → ffn) bu koşuda çalıştırılmadı. Koşulan şey
> `cold ↔ warm` ikili dönüşümüdür. Onaylanan döngünün sırası ve tipler
> arası etkileşimi hakkında bu koşudan **hiçbir şey** öğrenilmemiştir."*

Bu bölüm isteğe bağlı değil; raporun kabul koşuludur.

---

## 6. Ne öğreneceğiz — ve ne ÖĞRENEMEYECEĞİZ

**Öğreneceğiz (bu koşu bunun için güçlü):**
- Uçtan uca makine çalışıyor mu: 7 büyüme, donma, rollback, resume.
- Her büyümede val gerçekten düşüyor mu, ne kadar.
- 16GB'de kaç lego sığıyor, hangi derinlikte ne kırılıyor.
- Entegrasyon darlığı (%2 harman) gerçek koşuda tekrar ediyor mu.
- Temsil çökmesi 24 katmanda başlıyor mu.
- Maliyet muhasebesi: bir legonun gerçek FLOP + duvar saati bedeli.

**Öğrenemeyeceğiz (dürüstçe):**
- "Turnuva işe yarıyor mu" — bu koşuda seçim yok.
- "Büyütmek, aynı parayla sıfırdan-büyüğü geçer mi" — bu koşuda
  sıfırdan-büyük kolu yok (G0 hâlâ açık; ayrı iz).
- İstatistiksel hüküm: n = 7 olay. Bu bir **mühendislik testi**, seçici
  çalışması değil. 7 olaydan "şu lego tipi daha iyi" **çıkarmayacağız**.

Bu ayrımı koşu bitince de koruyacağız; karıştırmak tam olarak son üç
haftada tekrarladığımız hata.

---

## 7. Durdurma kuralları (sert)

"Başarısızsa durur" yetmez. Durdurma:
1. Yeniden başlatmayı **engeller** (`STOP` dosyası; runner okur).
2. Kuyruktaki GPU işini **iptal eder**.
3. Çıktıları **karantinaya alır** (sonuç olarak alıntılanmaz).

Tetikleyiciler: doğum kimliği bit-bit değil · art arda 2 olayda val
düşmedi · VRAM OOM · ada gradyanı ölü.

---

## 8. Kapsam dışı (bilinçli)

- Seçici / turnuva / tahminci — **ayrı iz**, bu koşu beklemiyor.
- `PLAN_EVOLUTIONAI_REBUILD.md:93` uzlaştırması — seçici izini bağlar,
  ürün koşusunu değil. Kullanıcı kararı beklemeye devam ediyor.
- Kompozit → ham-drop göçü (15 çağrı yeri) — veri fabrikası izi.
- G0 paradigma kapısı — ayrı, pahalı; bu koşuyu bloklamıyor.
- SFT — base + büyüme bitince ayrıca kararlaştırılır (tam modele SFT
  kararı 2026-07-20'de verildi).

---

## 8.5 UYGULANABİLİRLİK — plan bugün koşabilir mi? (Revizyon 3)

Koda bakılarak yapılmış dürüst envanter. **Cevap: omurga hazır, dört
somut açık var; ikisi karar, ikisi iş.**

### ✅ Hazır ve doğrulandı

| şey | kanıt |
|---|---|
| Öğrenme oranı ayarlı (runner aksi halde başlamayı reddediyor) | `base_run.py:97` `lr = 0.01` |
| Uçtan uca akış WARM → GROW → DONE | `orchestration/state_machine.py:47-49`, `EngineSM` |
| Bir büyüme olayı = bir Lego = **2 iç katman** | `LEGO_PRESETS` presetleri 2 katmanlı; `_append_lego` tek Lego ekler |
| Eğitilebilir pencere N=2 | `trainable_window.py`, `growth_controller.py:596,730` |
| Dönüşüm `cold ↔ warm` | `lego_recipe.py:31` |
| Snapshot / restore | `snapshot.py::StateStoreImpl.capture/restore` |
| 7 olay → ~83,2M (hedef tutuyor) | `results/grown_param_ladder.json` |

### 🔴 Açık 1 — DOĞUM BİT-BİT DEĞİL (KARAR gerekiyor)

Kod, dock anında kapıyı **`gate_init = 1e-4`** ile öğrenilebilir bir
LayerScale olarak açıyor (`masked_block.py:92`), ve kendi yorumu şöyle:

> *"the committed gate sits at ~1e-4 (strictly inside (0, 1)), so there
> is **no committed byte-exact** identity"* — `masked_block.py:125-129`

Yani doğum **toleransla** fonksiyon-koruyan, **bit-bit değil**. Bu, iki
belgeyle birden çelişiyor:
- bu planın P1 kabul ölçütü ("bit-bit geçer"),
- 2026-07-20 tasarım kararı 5 ("`alpha == 0`, kapı-sonrası **bitwise
  sıfır** katkı").

Kod, onaylanmış tasarımdan **farklı** bir seçim yapmış (Faz 10 §C.2:
zorlanan maske rampası yerine öğrenilen kapı) — ve bu seçimin bir
gerekçesi var: geçmişte optimizatör **zorlanan kapıyı geri itiyordu**
(gate-dose pilotu). Yani kod muhtemelen haklı.

**Kullanıcı kararı gerekiyor, iki yol:**
- **(a)** P1'in ölçütünü **toleransa** çevir (`|çıktı − base| < ε`, ε
  ilan edilir) ve doğumu "1e-4 kapıyla fonksiyon-koruyan" diye kaydet.
  Kod değişmez. **Önerim bu.**
- **(b)** Kodu `alpha = 0`'a döndür, bit-bit doğumu geri getir — ama o
  zaman kapının nasıl açılacağı yeniden tasarlanmalı ve bilinen "kapı
  geri itiliyor" arızasına dönme riski var.

Karar verilmeden P1 yazılamaz: kabul ölçütü belirsiz kalır.

### 🔴 Açık 2 — ÜRÜN GİRİŞ NOKTASI YOK (İŞ)

- `scripts/train_base.py` = ürün koşucusu (donmuş spec, **tek bayrak**
  `--run-dir`) ama **büyütmüyor**.
- `scripts/grow.py` = büyüme motorunu sürüyor ama **19 CLI bayrağı** var
  ve `dim`/`n_layers`'ı CLI'dan **ezip** kuruyor (`grow.py:384-389`) —
  bu araştırma giriş noktası, ürün koşucusu değil.
  *(Yan bulgu: docstring'i bayat — "ffn_mult=2, rank 192" diyor, gerçek
  ffn_mult=3 / rank 320.)*

Yani "donmuş spec altında sıfırdan eğit, doy, büyü" akışını **tek
komutla** koşacak bir giriş noktası bugün yok. Gereken: `train_base.py`'ın
bayrak disiplinini koruyan küçük bir ürün koşucusu (yeni düğme
eklemeden — `feedback_no_knob_creep`).

### 🟡 Açık 3 — PİLOTLAR YAZILMADI (İŞ)

P1 (doğum) + P2 (VRAM derinliği) + **P-KONTROL** (kapıların ateşlediği).
P-KONTROL koşudan önce zorunlu (konsey J1/J8).

### 🟡 Açık 4 — SÜRE: BU ÇOK GÜNLÜK BİR KOŞU

Donmuş spec'ten okunan bütçe:

| alan | değer |
|---|---|
| `target_tokens` | **20.000.000.000** (20B) |
| `min_tokens_before_freeze` | **8.000.000.000** (8B) |
| `saturation_window_tokens` | 2B |

**İlk büyüme olayı 8B token'dan önce tetiklenemez.** Yani sıfırdan
eğitim fazı tek başına koşunun büyük kısmı. Geçmişte ölçülen ~106k tok/s
mertebesinde bir hız varsayılırsa 8B ≈ **~21 saat**, 20B ≈ **~52 saat** —
ama bu hız **bu tam yapılandırma için doğrulanmadı**, o yüzden sayı
değil, mertebe olarak okunmalı. **P2'ye bir görev daha eklenir: gerçek
tok/s'yi ölç**, böylece koşuya girmeden takvim bilinir.

Bu bir arıza değil, bir beklenti düzeltmesi: bu koşu bir öğleden sonra
değil, **günler** sürer.

---

## 8.6 KARARLAŞTIRILAN TASARIM (Revizyon 4) — dört açığın çözümü

Kullanıcı kararı (2026-07-30): *"bit bit olmasına gerek yok, o abartı
olmuş"* → **Açık 1 (a) yoluyla kapandı: tolerans.** Diğer üçü aşağıda
tasarlandı.

### K1 — Doğum kapısı: bit-biti ATTIK, ama doğru yerden

Bit-biti tamamen bırakmak gereğinden fazla olurdu — çünkü elimizde
**bedava ve kesin** bir bit-bit testi var, sadece yanlış şeye
uyguluyorduk. Doğrulandı:

- `IdentityBlock.forward` → `return x`. Gerçek kimlik, parametresiz.
- Dock edilmiş blok: `blend(x, lego(x))`, kapı `g`.

Yani **kapı `g = 0` iken çıktı base ile byte-exact olmak ZORUNDA.**

**Tasarım: iki katmanlı doğum testi.**

**(a) MEKANİZMA testi — KESİN, bit-bit, ucuz.**
`g` geçici olarak 0'a çekilir → çıktı base ile **byte-exact** olmalı.

Bu şunu kanıtlar: *"kimlikten sapmanın TEK kaynağı, bilinen ve kasıtlı
kapı değeridir."* Yani bit-bit'i **doğum durumundan** attık,
**mekanizmadan** atmadık. Sessiz bozulma (yanlış init, kaçak bias,
şekil hatası) bu testten geçemez — ve zaten yakalamak istediğimiz şey
oydu.

**(b) DAVRANIŞ testi — KALİBRE, tahmin değil.**
Dock'tan hemen önce ve hemen sonra, **aynı batch + aynı RNG** ile CE
ölçülür:

```
|CE_sonra − CE_önce|  ≤  δ
```

δ **uydurulmaz, ÖLÇÜLÜR.** Önce aynı model üzerinde doğal CE gürültü
tabanı ölçülür (aynı ağırlıklar, farklı batch / farklı RNG tohumu,
n tekrar → std). Sonra `δ = k × gürültü_tabanı`, `k` önceden ilan edilir
ve koşu boyunca değişmez.

Böylece "tolerans" bir **düğme** olmaz, ölçülmüş bir eşik olur —
`feedback_no_knob_creep`'in ruhu budur. Ve dock'un sarsıntısı, modelin
kendi doğal gürültüsünden **büyük mü** sorusuna cevap verir; keyfi bir
1e-3'e değil.

> **Yan bulgu (kaydedilir):** öğrenilebilir kapılı dock **her iki dalı da
> her zaman koşar** (`masked_block.py:125-131`) — düz maskeli dock'un
> "dormant dalı atla, ~2× tasarruf" hızlandırması **bu yolda geçerli
> değil**. Yani her lego tam forward maliyeti getirir. Süre tahmini
> (Açık 4) bunu hesaba katmalı; P2 zaten gerçek hızı ölçecek.

### K2 — Giriş noktası: mevcut iki script'e DOKUNULMAZ

- `scripts/train_base.py` — saf base koşucusu. **Değişmez.** (scale_1 /
  scale_5 veri fabrikası base'leri buradan geliyor; çalışan, test-kilitli
  bir yolu ortasında kırmak yok.)
- `scripts/grow.py` — 19 bayraklı araştırma koşucusu. **Değişmez.**
  *(Yalnız bayat docstring'i düzeltilir: "ffn_mult=2, rank 192" → 3 / 320.)*
- **YENİ:** `evolutionai/config/product_run.py` → `PRODUCT_RUN_SPEC`
  (donmuş dataclass: başlangıç derinliği, en fazla olay sayısı, pencere N,
  dönüşüm, doyma yüklemi, bütçeler, kaynak tavanları).
- **YENİ:** `scripts/run_product.py` — **tek bayrak `--run-dir`**,
  `wiring.build_graph` + `EngineSM`. Adım döngüsünü **yeniden yazmaz**,
  `TrainLoop`'u sürer (§3.7 sahiplik kuralı).

Üç script, üç ayrı iş, çakışma yok: *saf base* · *araştırma* · *ürün*.
Düğme sayısı ürün hattında 1'de kalır.

### K3 — ⭐ SIRA: TEK koşu değil, İKİ koşu

Bu, bu revizyonun en önemli kararı ve Açık 4'ü de çözüyor.

Donmuş spec `min_tokens_before_freeze = 8B` diyor — **ilk büyüme olayı
8 milyar token'dan önce tetiklenemez.** Yani tek koşuya gidersek, makine
7 olayı kaldırıyor mu sorusunun cevabını **günler sonra** öğreniriz. Ve
orada bir kırık çıkarsa günler çöpe gider.

**Koşu A — ÖN-UÇUŞ (saatler, `experiments/` altında)**
Amaç: **makine 7 olayı sağ atlatıyor mu.** Küçük bütçe, hızlı doyma,
7 büyüme olayının hepsi. Model kalitesi **umurumuzda değil**.
- Yeri: `experiments/lego_docking/2026-07-30-product-preflight/code/`
- Üretim motorunu **kendi hook'larından, süreç-içinde** sürer
  (`EngineSM` + enjekte edilmiş `SaturationDetector`) — üretim koduna
  **tek bir test düğmesi bile eklenmez** (mimari kuralı).
- Neye bakılır: 7 olay tamamlandı mı · kapılar ateşledi mi · rollback
  çalıştı mı · VRAM tavanı tuttu mu · newborn ablasyonu okunabildi mi.
- Konseyin yetkilendirdiği şey **tam olarak budur**: *"bounded
  cold↔warm machine preflight"*.

**Koşu B — ÜRÜN (günler, `runs/product/` altında)**
Yalnız A yeşilse. Tam bütçe, gerçek model, `run_product.py --run-dir`.

Kazanç açık: **saatler içinde cevap**, ve günlük koşuya girerken
makinenin sağlam olduğunu **biliyor** oluruz.

### K4 — Takvim: tahmin etme, ölç

P2'ye ikinci görev eklendi: derinlik başına **gerçek tok/s**. Böylece
Koşu B'nin takvimi, güne taahhüt etmeden önce bilinir. Eski ~106k tok/s
sayısı bu yapılandırma için **doğrulanmadı** ve plana sayı olarak
girmez.

### Uygulama sırası (bağımlılıklarıyla)

```
1. P1  dogum testi (mekanizma bit-bit + kalibre CE esigi)
2. P2  VRAM-derinlik + GERCEK tok/s
3. PRODUCT_RUN_SPEC + run_product.py + S6.1 kapilari
4. P-KONTROL  (kapilari sinar -> 3'ten SONRA olmak zorunda)
5. KOSU A  on-ucus (saatler)          <- konseyin yetkilendirdigi sinir
6. KOSU B  urun (gunler)              <- yalniz A yesilse
```

**Neden bu sıra:** P-KONTROL kapıların *ateşlediğini* sınar, o yüzden
kapılar var olmadan koşamaz. Ve Koşu A, Koşu B'ye taahhüt etmeden önceki
son süzgeçtir.

---

## 8.7 REVİZYON 5 — üçüncü denetim + 🔴 gölge doyma bulgusu

Konsey `20260730-152917-council-769` dört tasarım kararını inceledi:
**K2 şartlı SAĞLAM, K1/K3/K4 değişiklik istiyor.** Ve K3'ün açığını
kapatmaya çalışırken **koşuyu tek başına boşa çıkarabilecek bir şey**
bulundu.

### 🔴 EN ÖNEMLİ BULGU — doyma kuralı gerçek bir koşuda HİÇ ateşlemiyor

Konsey (Judge-4) *"unforced production-data shadow detector segment"*
istedi: küçük bütçeli zorlanmış olaylar **tesisatı** doğrular, doyma
dedektörünün **doğru anda ya da hiç** ateşleyip ateşlemediğini
doğrulamaz.

O denetim tek bir GPU saniyesi gerektirmedi — `runs/base/scale_5` gerçek,
tamamlanmış, 2,1B token'lık bir koşu ve telemetrisi her val olayında
kuralın kendi koşul izini kaydetmiş. Replay edildi
(`experiments/lego_docking/2026-07-30-product-preflight/code/shadow_saturation_replay.py`
→ `results/shadow_saturation_replay.json`):

| scale_5 · 2,1B token · 65 val olayı | |
|---|---|
| `rule_fired` | **0 / 65** |
| `cond_val_flat` | **0 / 65** ← tıkayan koşul |
| `cond_min_tokens` | 18 / 65 |
| `cond_grad_balanced` | 56 / 65 |
| son `sma_improvement` | 0,005696 (%0,57) |

**Eğri hâlâ yavaşça iyileşiyor, o yüzden "düz" sayılmıyor — ve kural
hiçbir zaman büyüme tetiklemiyor.** Aynı eğride kodun diğer dedektörü
(`SlopeSaturationDetector`, gönderilen varsayılan `slope_threshold=1e-3`)
**adım 48.000 / 1,57B token**'da ateşliyor. Yani kodda davranışı farklı
iki doyma yolu var.

**Plana etkisi (bağlayıcı):**

1. **Doyma yüklemi DEVRALINAMAZ.** Devralınırsa ürün koşusu günlerce
   koşup **sıfır büyüme olayı** üretir — plan sessizce boşa çıkar.
2. **Kanıta dayalı seçim:** `SlopeSaturationDetector(slope_threshold=1e-3)`
   `PRODUCT_RUN_SPEC`'e yazılır. Gerçek eğride ~1,57B'de ateşliyor ve
   **kodun kendi varsayılanı** — uydurulmuş bir sayı değil.
3. **YEDEK TETİK zorunlu:** yüklem, önceden ilan edilen bir token
   bütçesine kadar ateşlemezse olay **planlı** tetiklenir. Telemetri
   hangisinin tetiklediğini (`natural` / `backstop`) kaydeder. Böylece
   koşu olaysız kalmaz **ve** doğal zamanlamanın çalışıp çalışmadığını
   ölçmüş oluruz — konseyin "zorlanmış vs doğal eşdeğerlik boşluğu"
   itirazının doğrudan cevabı.
4. **`min_tokens_before_freeze = 8B` devralınamaz.** scale_5 koşusu
   toplam 2,1B'de bitti; 20B bütçede 8B'lik taban 7 olaya yer bırakmaz.
   `PRODUCT_RUN_SPEC`'te ölçüme göre yeniden konur.

> ⚠️ **Kapsam:** bu bulgu 28,7M ve 57M koşularının kaydına dayanır; ürün
> 38M'den başlayacak. Doyma eğrisi ölçekle değişir. Bu bir **uyarı ve
> tasarım girdisi**dir, 38M için tahmin değil.

### Diğer üç kararın revizyonu

**K1 — doğum testi genişletildi (konsey: `g=0` yalnız *ileri yön*
izolasyonunu kanıtlar).** Judge-7/8 haklı: `g=0`'da doğru olup `g≠0`'da
bozulan hatalar (yanlış gradyan yönlendirme, yayın/şekil hataları,
sıfırda maskelenen terimler) bu testten geçer. Eklendi:
- **Çoklu sıfır-olmayan kapı ölçeği:** `g ∈ {0, 1e-6, 1e-4, 1e-2}` ile
  ölçülür ve sapmanın `g` ile **doğrusal** ölçeklendiği doğrulanır
  (`çıktı = base + g·(lego − base)` birebir tutmalı).
- **Bağımsız referans:** base çıktısı, aynı sarmalayıcıyı yeniden
  kullanarak değil, **ayrıca kurulmuş** bir base'den alınır — böylece
  sarmalayıcıdaki bir hata kendini götüremez.
- **Gradyan yönlendirme:** `g`'nin kendisi gradyan alıyor mu, ve lego
  parametrelerine giden gradyan `g` ile ölçekleniyor mu.

**K2 — şartlı SAĞLAM, ama önce iki şey doğrulanacak.** Konsey iki şart
koydu: (i) WARM kurulumu **paylaşılan bir kurucudan** gelmeli, hiçbir
literal `train_base.py`'dan kopyalanmamalı; (ii) yeni bir giriş noktası
yerine **`train_base.py` etrafında bir kütüphane sarmalayıcısı** daha az
riskli olabilir (Judge-10). **Karar ertelendi:** `run_product.py`
yazılmadan önce `train_base.py`'ın WARM kurulumu incelenip iki seçenek
karşılaştırılacak; hangisi paylaşılan kurucuya izin veriyorsa o seçilir.

**K3 — "ön-uçuş tesisatı doğrular" AÇIKÇA yazıldı.** Koşu A'nın
kanıtlayabileceği şey **tesisattır**: 7 olay tamamlandı mı, kapılar
ateşledi mi, rollback çalıştı mı. **Doğal dedektör zamanlamasını
kanıtlamaz** ve raporda öyle sunulamaz. Gölge denetimi (yukarıda) bu
boşluğun bir kısmını GPU'suz kapatır; kalanı Koşu B'de doğal segmentle
ölçülür.

**K4 — interpolasyon YASAK.** Konsey: öğrenilebilir kapılı dock her iki
dalı da koştuğu için VRAM/hız derinlikler arası **tahmin edilemez**.
P2 **her derinliği tek tek ölçer**; olay sayısı ölçülen VRAM ve hızdan
**türetilir** — **7 bir hedeftir, taahhüt değil.**

---

## 8.8 KARAR: mamba1 ŞİMDİ çıkarılmıyor (2026-07-30, kullanıcı sordu)

P2, `cold` legosunun base'in terk ettiği eski `mamba` yolunu kullandığını
ve her `cold` legosunun hızı %20-52 biçtiğini ölçtü (bkz. ön-uçuş
`findings.md` B5). Soru: preseti şimdi `mamba2`'ye taşıyalım mı?

**Karar: HAYIR — Koşu A ile Koşu B arasına park edilir.**

Gerekçe: **Koşu A'nın hızla işi yok.** Ön-uçuş birkaç saat sürer, model
kalitesi umursanmaz, tek sorusu "makine 7 olayı sağ atlatıyor mu".
mamba1'in maliyeti yalnız **Koşu B**'yi (günler) ilgilendirir. Şimdi
preset tasarımına girmek, koşmaya giden yoldan sapmak olur — ve bu proje
tam olarak o sapmadan üç hafta kaybetti.

Koşu A bittikten sonra, Koşu B'ye girmeden önce karara bağlanacak:
`A_seq`/`C_hybrid` → `mamba2` + `nope`, sonra P2 yeniden. Bilinçli commit
gerektirir (ürün spec'i).

### ⭐ Bu bulgunun asıl dersi (kullanıcı, 2026-07-30)

> Presetler *"nasılsa tahminci/seçici eler"* diye olduğu gibi bırakılmıştı.
> Bu koşuda **seçici YOK** — sabit `cold↔warm` dönüşümü var. Yani kötü bir
> preset **elenmiyor, 3-4 kez üst üste takılıyor.**

Bu, seçiciyi denklemden çıkarmanın **ölçülmüş bedelidir**. Seçici tartışması
bu koşuyu bloklamıyor (§1) — ama "seçici olmadan koşarız" kararının bedava
olmadığı artık kayıtlı: sabit bir dönüşüm, havuzdaki her kusuru **sadakatle
çoğaltır**. Konseyin A0 "üretici tavanı" itirazının somut hâli budur.

---

## 9. Onay süreci — nerede duruyor

Kendi kuralım (`feedback_my_plans_must_be_reviewed`): plan tek başıma
yazılıp teslim edilmez.

| adım | durum |
|---|---|
| 1. Plan yazıldı + commit edildi | ✅ `3d82395` |
| 2. `ai council` bağımsız denetim | ✅ `20260730-111119-council-449` (46 tur) → **KOŞ, şartlarla** |
| 3. `ai agent scout` olgu denetimi | ✅ `20260730-111148-2217854-edbdd3` → **FAIL**, 3 sert iddia |
| 4. Her iddia kendim doğrulandı | ✅ scout'un 3 iddiasının **3'ü de haklıydı** (kod okunarak teyit) |
| 5. Revizyon 1 yazıldı | ✅ bu dosya |
| 6. Eksik artefakt üretildi | ✅ `depth_param_ladder.json` |
| 7. Revizyon 1 yeniden onaya gitti | ✅ `20260730-140849-council-249` → 4 sert açık |
| 8. Revizyon 2 yazıldı (4 açık kapatıldı) | ✅ bu dosya |
| 9. P1 + P2 + **P-KONTROL** pilotları yazılır | ⏳ sırada |
| 10. Koşuyu **kullanıcı** tetikler | ⏳ ben hiçbir eğitim sürecini başlatmam |

**Konseyin nihai cümlesi (bağlayıcı):**

> *"Proceed only as an explicitly non-promotional, up-to-seven-event
> shakeout after the judge's ablation audit and machine-checkable
> execution preconditions pass."*

Yani: en fazla 7 olay · promosyon dili yasak · ablasyon denetimi ve
makine-kontrollü ön koşullar (S6.1) geçmeden koşu yok.

**Ayrı iş olarak kaydedildi (bu koşuyu bloklamaz):**
- 4. blok tipi + `make_exit_gate` fabrikası + `BlockSpec(kind, variant)`
  şeması — 2026-07-20 kararları, henüz kod değil.
- G0 paradigma kapısı · G1 top-1 vs rastgele · REBUILD:93 uzlaştırması
  (kullanıcı kararı bekliyor).
