# Koşu A üretim ön-uçuşu: bulunan boşluklar + düzeltme planı

**Tarih:** 2026-08-02 · **Durum:** koşu BAŞLATILMADI, engelli

Testler yeşil (46/46 + 43/43) ama testler *mekanizmayı* doğruluyor:
turnuva koşuyor mu, kazanan dokluyor mu, resume tutuyor mu. Hiçbiri
"hangi veriyle, hangi optimizatörle, ne kadar eğitilerek?" diye
sormuyor. Bu tarama tam olarak o soruyu soruyor.

Yöntem: base fazının (`scripts/train_base.py`, gerçek üretim yolu) her
ayarını, büyüme fazının (`run_kosu_a.py:_build_growth_session`) karşılık
gelen ayarıyla yan yana koymak.

| ayar | base fazı (üretim) | büyüme fazı | durum |
|---|---|---|---|
| eğitim korpusu | `ShuffledSinglePassCorpus(data/data.bin)` | `_TinyMemCorpus` (rastgele) | 🔴 G1 |
| doğrulama korpusu | `MemmapCorpus(data/dev.bin)` | `_TinyMemCorpus` (rastgele) | 🔴 G1 |
| optimizatör | `SFNorMuonFactory(warmup=200)` | `AdamWFactory()` | 🔴 G2 |
| `perf_fast` | `spec.perf_fast` | `False` (sabit) | 🔴 G3 |
| `compile_model` | `spec.compile_model` | — | 🔴 G3 |
| olaylar arası eğitim | — | **1 adım** | 🔴 G4 |
| `accum_steps` | `spec.accum_steps` (=1) | `1` | ✅ |
| `schedule` | `None` (sf_normuon zaten çizelgesiz) | `None` | ⚠️ G2'ye bağlı |
| `checkpoint_blocks` | `not compile_model` | `False` | ⚠️ G3'e bağlı |

---

## G1 — Büyüme ve turnuva RASTGELE GÜRÜLTÜ üzerinde çalışıyor

**Kanıt:** `run_kosu_a.py:1101-1102`, koşulsuz:

```python
train_corpus = _TinyMemCorpus(vocab_size, seq_len, micro_batch)
val_corpus   = _TinyMemCorpus(vocab_size, seq_len, micro_batch)
```

`MemmapCorpus` satır 1051'de import ediliyor, **hiç kullanılmıyor**.
Üretilen veri sadece sentetik değil, öğrenilebilir hiçbir yapı taşımıyor
(`run_kosu_a.py:1093-1095`): `x` ve `y` **birbirinden bağımsız** rastgele
tamsayılar. Girdi ile hedef arasında bağ yok.

**Yayılma:** turnuvanın ortak-rastgele-sayı kaynağı
`tournament_recipe.py:469-479`'da `train_loop.corpus`'tan türetiliyor
(`SharedCRNSource.from_corpus`). Yani 50 aday da gürültüye ne kadar iyi
uyduklarına göre sıralanıyor. Regresyon kapısının baktığı doğrulama
kaybı da gürültü üzerinde.

**Sonuç:** koşunun ürettiği hiçbir sayı anlam taşımaz.

### Düzeltme — `[KULLANICI KARARI 2026-08-02]`

> *"o token yeter ama asla sabit token limiti özel parça olmicak hazır
> data bin den sırayla alınacak sürekli"*

1. Büyüme fazı korpusu `data/data.bin` (eğitim) ve `data/dev.bin`
   (doğrulama) üzerinden kurulacak; `seq_len` / `batch_size` base
   spec'ten.
2. Eğitim akışı **`ShuffledSinglePassCorpus`** olacak ve base'in
   **bıraktığı yerden** devam edecek — ayrı/özel bir dilim yok, sıralı ve
   kesintisiz. Bu mümkün: `train_base.py:481` `sampler_state`'i
   checkpoint'in `extra`'sına yazıyor, sınıfta `get_sampler_state()` /
   `set_sampler_state()` var (`corpus.py:203`). `_restore_base_into_session`
   şu an yalnız net+optim yüklüyor; `extra["sampler_state"]` de okunup
   uygulanacak.
   *(İlk taslak burada `MemmapCorpus` rastgele çekiliş öneriyordu;
   denetim de onu onaylamıştı. Kullanıcı kararı bunu geçersiz kıldı.
   Denetimin gerekçeleri zaten yanlıştı: (a) "imleç saklanmıyor" —
   saklanıyor, `train_base.py:481`; (b) "700M'de tükenir" — korpus ~20
   milyar token, ayrıca `random_batch` epok sonunda kendiliğinden yeni
   permütasyon kuruyor (`corpus.py:197-198`), tükenme diye bir şey yok.)*
3. ⚠️ **Turnuva ayrı bir korpus tutamağı alacak.** `SharedCRNSource.
   from_corpus` gerçek batch çekiyor (`crn_source.py:110`) ve
   docstring'i "TrainLoop örnekleyicisini ilerletmez" diyor — bu
   `MemmapCorpus` için doğru ama `ShuffledSinglePassCorpus` için
   **YANLIŞ**: onun `random_batch`'i `self._cursor`'ı ilerletiyor
   (`corpus.py:191`). Tek tutamak paylaşılırsa 50 adayı proba sokmak
   eğitim akışından pencere yer. Turnuva aynı dosya üzerinde **kendi
   imleçli ayrı örneği** ile çalışacak; böylece prob da gerçek veri
   görür, eğitim akışı da bozulmaz.
4. `_TinyMemCorpus` silinmeyecek ama yalnız testlerin enjekte ettiği bir
   yol olacak — sürücü onu kendiliğinden **asla** kurmayacak.
5. **Muhafız:** eğitim veya doğrulama korpusu bellek-içi sahte bir
   kaynaksa koşu **başlamayı reddedecek**.

---

## G2 — Optimizatör uyuşmuyor; checkpoint geri yüklemesi kırık

**Kanıt:** base `scripts/train_base.py:341-345` →
`SFNorMuonFactory(warmup=spec.warmup_steps)`.
Büyüme `run_kosu_a.py:1105` → `AdamWFactory()`.

`_restore_base_into_session`, base checkpoint'ini
`AtomicCheckpointStore.load(..., optim=session.optimizer)` ile yüklüyor;
`checkpoint.py:119-120` doğrudan
`optim.load_state_dict(payload["optim_state"])` çağırıyor. SFNorMuon'un
durumu AdamW'ye yükleniyor — parametre grubu yapıları farklı olduğu için
**sert çöker**. Kendim koştum: SFNorMuon 2 parametre grubu, AdamW 1 grup
→ `ValueError: loaded state dict has a different number of parameter
groups`. Yani koşu, base→büyüme devrinde patlar; sessiz bozulma değil.

Ayrıca `schedule=None` seçimi base'de **doğru** (sf_normuon çizelgesiz),
büyümede AdamW ile **yanlış** — AdamW çizelgesiz değildir.

### Düzeltme

Büyüme fazı da `SFNorMuonFactory` kullanacak, base ile aynı `warmup`,
`lr`, `weight_decay` değerleriyle. Böylece `schedule=None` yeniden doğru
olur ve checkpoint geri yüklemesi tutar.

**Muhafız:** base checkpoint'i yüklenmeden önce, oturumun optimizatör
sınıfı ile checkpoint'in yazıldığı optimizatör sınıfı karşılaştırılacak;
farklıysa **sert dur**.

---

## G3 — `perf_fast` ve `compile_model` üretimde de kapalı

**Kanıt:** `run_kosu_a.py:276-278`. Bu iki alan `dataclasses.replace(...)`
çağrısına **koşulsuz** giriyor — `if is_tiny:` dalının DIŞINDA. Kodun
kendi yorumu şunu diyor:

> *"Test path runs on CPU; disable perf-fast and compile so a tiny CPU
> test does not OOM or stall. **Production code does not pass this flag
> -- the default stays True.**"*

Yorum niyeti anlatıyor, kod tersini yapıyor. Ölçülmüş bedel: derleme +
yeniden-hesaplamasız yol **2,34×** hızlandırıyor
([[project_perf_compile_nockpt_2x_2026_07_03]]). 24 saatlik tavanda bu,
koşunun bitip bitmemesi demek.

### Düzeltme

İkisi de `if is_tiny:` dalının içine taşınacak; üretim yolu
`BaseRunSpec`'in dondurulmuş varsayılanlarını kullanacak. Büyüme fazının
`build_train_loop` çağrısı da `perf_fast=bool(base_spec.perf_fast)` ve
`checkpoint_blocks=not bool(base_spec.compile_model)` ile base fazıyla
aynı hizaya gelecek (şu an ikisi de sabit).

**Not:** bu, hız uğruna bir kalite ödünü değil — base fazı zaten bu
ayarlarla koşuyor; büyüme fazının ondan farklı olması için bir sebep yok.

---

## G4 — Olaylar arasında model 1 ADIM eğitiliyor

**Kanıt:** `run_kosu_a.py:138` → `train_steps_per_round: int = 1`.
Motor bunu doğrudan segment uzunluğu olarak kullanıyor
(`growth_controller.py:392`: `run_segment(steps=train_steps_per_round)`).
Büyüme fazı tek bir `growth_controller.run()` çağrısı; her tur = 1 eğitim
adımı + turnuva + dok. Yani 7 olay boyunca toplam **7 eğitim adımı**.

`tokens_between_events: int = 100_000_000` alanı satır 107'de tanımlı ve
**hiçbir yerde kullanılmıyor** — tasarım niyeti orada, tel bağlanmamış.

**Sonuç iki yönlü ve ikisi de kötü:**
- Doklanan lego hiç eğitilmiyor; sistemin "büyüt ve eğit" iddiası boşa
  çıkıyor.
- Regresyon kapısı (§4.55 gereği AÇIK) eğitilmemiş legoyu yargılıyor →
  büyük olasılıkla **7 olayın 7'si de geri alınır** → koşu sıfır büyümeyle
  biter. Bu, aradığımız "metot hatası" bulgusu değil, kurulum hatası
  olurdu.

### Düzeltme — `[KULLANICI KARARI 2026-08-02]` — ilk taslak REDDEDİLDİ

> *"gradyan akışına ve loss düşüşüne bakacak ona göre büyümeyi
> tetikleyecek dedik ya ... asla sabit token limiti olmicak"*

İlk taslak `train_steps_per_round`'u `tokens_between_events`'ten türetip
6.103 adım/olay öneriyordu. **Bu tam olarak reddedilen şey**: sabit bir
token sayacı. Geri çekildi.

Asıl sorun segment uzunluğu değil, **tetikleyici**. Sürücü
`StepBudgetSaturationDetector(every_n_steps=1)` enjekte ediyor
(`run_kosu_a.py:800`) — bu "her turda ateşle" demek, yani hiç bakmadan
büyüt. `train_steps_per_round=1` ile birleşince: her adımda bir büyüme.

Doğru kurulum:
- **Tetikleyici = doyma yüklemi** (kayıp düşüşü + gradyan sinyali).
  `SlopeSaturationDetector` mevcut ve doğrulama-kaybı geçmişi üzerinden
  çalışıyor; sinyal kaynağı `Evaluator` (LR yapaylığından arınmış val
  kaybı). Katman-başı gradyan telemetrisi de var (şema-6) — gradyan akışı
  ölçütü oradan beslenecek.
- `train_steps_per_round` artık "olaylar arası bütçe" değil, **"ne
  sıklıkla bakılacağı"**; küçük ve sabit kalabilir.
- Zaman/token tavanı **yalnız emniyet** olarak kalır (sonsuz koşmayı
  önler), tetikleyici DEĞİL.
- `tokens_between_events` alanı **silinecek** — reddedilen tasarımın
  kalıntısı; bağlanırsa yanlış olur, kalırsa ölü olur.

### 🔴 Bu düzeltmenin kendi engeli var — dürüstçe

Doyma yüklemi bugün **iki uçta da bozuk**, ikisi de ölçülmüş:
- Base tarafı üretim kuralı gerçek koşuda **0/65 ateşledi**
  (`experiments/lego_docking/2026-07-30-product-preflight/findings.md` B3).
- Büyüme tarafı `SlopeSaturationDetector(slope_threshold=1.0)` **her
  zaman** ateşliyor.

Yani "hiç ateşlemeyen" ve "hep ateşleyen" iki uç var; **kalibre edilmiş
bir orta yok.** Eşiği tahminle seçmeyeceğim. Yöntem: base fazının
val-kayıp geçmişi zaten kaydediliyor (`val_history`); o eğriden gerçek
plato davranışı ölçülüp eşik oradan türetilecek. Ölçüm yapılmadan bu
madde kapanmaz.

### ÖLÇÜM YAPILDI (2026-08-02) — `code/calibrate_saturation.py`

Kaynak: `runs/base/scale_5/telemetry.jsonl`, 65 doğrulama noktası,
33M..2.130M token. Üç sonuç:

**(1) 0/65'in sebebi tek bir madde: `cond_val_flat`.** Telemetri kuralın
kendi madde kırılımını kaydediyor. `cond_min_tokens` 18/65,
`windows_covered` 34/65, `cond_grad_balanced` 56/65 — üçü de zaman zaman
sağlandı. **`cond_val_flat` 0/65.** Yani kural bozuk değil; model
**gerçekten düzleşmedi**. En düşük `sma_improvement` 2.130M token sonunda
bile 0,0057, eşik 0,003'ün üstünde.

**(2) Koşu A'nın 150M'lik base bütçesi içinde MUTLAK plato imkânsız.**
Bütçe içine yalnız 3-4 değerlendirme düşüyor ve düşüşler devasa:

| token | val | düşüş |
|---|---|---|
| 33M | 4,5458 | — |
| 66M | 4,1401 | +0,4056 |
| 98M | 3,9631 | +0,1770 |
| 131M | 3,8556 | +0,1075 |

Hangi mutlak eşik seçilirse seçilsin, 150M'de eğri hâlâ dik iniyor.
Mutlak düzlük ölçütü **ateşleyemez**.

**(3) Ama GÖRELİ yavaşlama bütçe içinde ateşler.** Düşüşün, koşunun
**kendi ilk düşüşüne** oranı ölçekten bağımsızdır — tanım gereği 1,0'dan
başlar ve eğri büküldükçe düşer:

| token | düşüş / ilk düşüş |
|---|---|
| 66M | 1,0000 |
| 98M | 0,4364 |
| 131M | 0,2649 |
| 164M | 0,1640 |
| 197M | 0,1175 |

Sabit token yok, mutlak eşik yok — kullanıcının tarifine ("kayıp
düşüşüne bakacak") birebir uyuyor.

#### 🔴 DÜZELTME (2026-08-02, aynı gün, denetim sonrası)

Bu bölümün ilk hâli şunu yazıyordu: *"~0,25-0,30 civarı bir oran eşiği,
150M bütçesi **içinde** ateşler."* **Bu cümle yanlıştı ve iki ayrı hata
içeriyordu.** İkisi de yeniden ölçüldü.

**Hata 1 — tablo, kodun hesapladığı büyüklük DEĞİL.** Yukarıdaki tablo
*tek değerlendirmelik* oran (düşüş ÷ ilk düşüş). Ama
`RelativeSlowdownDetector.should_grow` bunu hesaplamıyor: `smoothing=2`
ile **son 2 düşüşün ortalaması ÷ ilk 2 düşüşün ortalaması**, ve `2 ×
smoothing = 4` düşüş birikmeden hiç cevap vermiyor. Aynı base eğrisinde
kodun gerçekten ürettiği sayılar:

| smoothing | ilk hesaplanabilir nokta | oranın oradaki değeri | 0,30'u geçtiği yer |
|---|---|---|---|
| 1 | 98M | 0,4364 | 131M |
| **2 (üretim)** | **164M** | **0,2986** | **164M** |
| 3 | 229M | 0,2199 | 229M |

İki sonuç: (a) `smoothing=2`'de dördüncü düşüş **164M**'de, yani
150M'lik base bütçesinin **DIŞINDA**; (b) hesaplanabilir olduğu ilk anda
değeri 0,2986 — eşiğe **%0,5** kala geçiyor. Yani "bütçe içinde ateşler"
iddiası, kodun gerçekten hesapladığı büyüklük için **desteklenmiyor**.

**Hata 2 — ama base eğrisi zaten tetikleyicinin girdisi DEĞİL.** Bu
düzeltme birinciyi hafifletir: `GrowthController.__init__` `_history`'yi
**boş** başlatıyor (`growth_controller.py:285`). Base fazının 65
değerlendirmesi tetikleyiciye hiç ulaşmıyor; detektörün gördüğü tek eğri
**büyüme fazının kendi eğrisi**. Dolayısıyla "4 düşüş 150M'ye sığmıyor"
üretimde bir engel değil — büyüme fazında 4 düşüş = 5 tur = **8,2M
token**, rahatça sığar.

**Asıl aktarım sorunu: bakış sıklığı 20× farklı.** Eşik 33M aralıklı bir
eğriden okundu. Üretimde tur başına
`50 adım × 128 micro_batch × 1 accum × 256 seq = 1.638.400 token` —
yani **1,64M**. İyi haber: oran ölçekten bağımsız kalıyor, çünkü Δ
pencere genişliği hem referansta hem güncel değerde aynı ve sadeleşiyor
(düşüş ≈ d(t)·Δ ⇒ oran = d(t)/d(t₀)). Eşiğin **anlamı** ("iyileşme hızı
segment başındakinin %30'una düştü") bu yüzden taşınır.

**Taşınmayan iki şey — açıkça KARARSIZ:**

1. *Ne zaman ateşler?* Base eğrisinin d(t)'si 150M'de ~0,0026/1M token;
   0,30 oranı d ≈ 0,00078/1M demek, bu da base eğrisinde ~290M'ye
   düşüyor (yani büyüme fazına ~140M token). Ama bu, **donmuş base +
   tek ada** rejimine dışarıdan yapılan bir uzatma; o rejimde eğitilebilir
   kapasite çok daha küçük olduğu için muhtemelen çok daha erken doyar.
   Tahmin, ölçüm değil.
2. *Tur-arası dalgalanma eşiği boğar mı?* 1,64M'lik turda ateşleme
   noktası civarında beklenen düşüş ≈ 0,0013; G8'in ölçtüğü sabit
   akış çözünürlüğü ±0,0005. Yani sinyal çözünürlüğün ~2,6 katı —
   **ince**. Ölçüm gürültüsü sıfır (G8), ama SGD'nin tur-arası
   oynaklığı ölçülmedi; tek kötü tur negatif düşüş üretirse
   `smoothing=2` bunu emmeyebilir.

#### 🔴 İKİNCİ BULGU: referans penceresi ISINMANIN İÇİNDE (2026-08-02, koddan doğrulandı)

`smoothing=2`'de referans = **segmentin ilk 2 düşüşünün** ortalaması,
yani segment başladıktan hemen sonraki turlar. O anda ne oluyor:

| segment | optimizatör kurulumu | ısınma | referans penceresi |
|---|---|---|---|
| **1** (base bitince) | tam-ağ build (`new_params` yok) | **0 adım** | temiz |
| **2+** (her dok sonrası) | ada build | **`NEW_BLOCK_WARMUP_STEPS` = 200 adım** | **tamamen ısınmanın İÇİNDE** |

Kaynak: `SFNorMuonFactory` "STANDARD WARMUP POLICY" (`sf_normuon.py:494`)
— `warmup=None` tam-ağda 0, adada 200'e çözülüyor; sürücü bunu bilerek
varsayılanda bırakıyor (`run_kosu_a.py:1373-1382`). 200 adım ÷ 50
adım/tur = **4 tur**, referans ise 1. ve 2. turlardan geliyor.

**Neden önemli:** referans, segmentin gerçek öğrenme hızını değil bir
GEÇİCİ REJİMİ ölçüyor, ve bu yalnız 2+ segmentlerde oluyor. İki sessiz
başarısızlık yönü var:

- açılış düşüşleri yapay olarak **büyük** → referans şişer → oran erken
  çöker → her segmentte **erken büyüme**;
- açılış düşüşleri yapay olarak **küçük/negatif** (ısınmada LR ~0) →
  ya `reference <= 0` muhafızına çarpar ya da minik referans oranı
  patlatır → **doğal tetik hiç ateşlemez**, her olay yedekten gelir.

İkincisi tam olarak ODAK'ın uyardığı başarısızlık, ve teşhiste
*"bu rejimde doğal yol çalışmıyor"* gibi görünür — oysa sebebi
**referans penceresinin ısınmaya denk gelmesi** olur.

Ayrıca segment 1 ile 2+ **aynı ölçüm değil**: segment 1 temiz, sonrakiler
değil. Yani segment 1 sağlam görünüp sonrası kırılabilir.

**G5 bunu ayırt edebilmeli:** tur kaydına **segment-içi tur indeksi**
konacak, böylece açılış 4-6 turu geri kalandan ayrı okunabilir. Gerekirse
düzeltme, referans penceresine ısınma-atlama kaydırması
(`drops[skip : skip+smoothing]`) — **ölçülerek, tahminle değil**.

**Karar: eşiğe ve smoothing'e ŞİMDİ dokunulmuyor.** İkisi de ancak
büyüme fazının gerçek eğrisi görülünce ayarlanabilir; ölçülemeyen bir
soruyu şimdi bir sayıya çevirmek tam olarak bu planın başka yerlerde
uyardığı hata. **G5'in görev listesine üçüncü bir soru eklendi**
(aşağı bak): büyüme fazının tur-arası düşüş ve oynaklık dağılımı.

**Tasarım sonucu — referans her olayda SIFIRLANIR.** Oran tek yönlü
azaldığı için küresel bir referansla eşik bir kez aşılınca **her turda**
ateşler (bugünkü "her adımda büyüt" hatasının aynısı). Doğrusu: her
büyüme olayından sonra referans yeniden alınır — yeni lego taze bir hızlı
düşüş getirir, o düşüş sönünce bir sonraki olay tetiklenir. Bu, "büyüt →
kazancı tüket → tekrar büyüt" döngüsünün kendisi.

Gradyan tarafı da hazır: base kuralının `cond_grad_balanced` maddesi
(`grad_std_over_mean`) 56/65 ile **çalışan** bir sinyal; VE koşulu olarak
korunur.

### 🔴 AMA: bu eşik bugünkü sinyale UYGULANAMAZ — bkz. G8

Yukarıdaki oranlar base'in **sabit** doğrulama akışında ölçüldü
(gürültü σ=0). Büyüme fazının değerlendiricisi her seferinde **4
rastgele pencere** çekiyor; ölçülen σ = **0,2321**. Bütçe içindeki en
büyük gerçek düşüş 0,4056 = **1,7σ**. Yani eşik doğru olsa bile sinyal
gürültünün altında kalır. **G8 çözülmeden G4 kapanmaz** — sıra
değişti: önce G8, sonra G4.

Bu, ODAK'ın "şu anki adımı DURDURAN" listesindeki doyma maddesinin ta
kendisi — planın geri kalanı bitse bile bu açık kalırsa koşu ya sıfır
büyüme ya her adımda büyüme üretir.

---

## G8 — 🔴 DOĞRULAMA SİNYALİ GÜRÜLTÜ; geri-alma kapısı YAZI-TURA (2026-08-02, ÖLÇÜLDÜ)

**Bu, G4'ün kalibrasyonunu yapmaya çalışırken çıktı ve ondan daha
ağır.** G1 korpusu gerçek yaptı; ama *değerlendiricinin* geometrisine
kimse bakmamıştı.

**Kanıt 1 — base bunu zaten çözmüş, büyüme fazı devralmamış.**
`evolutionai/training/fixed_val_stream.py` modülünün kendi açıklaması:

> *"A multi-day saturation decision cannot ride on a noisy, changing
> eval set: the '< 0.3% improvement' rule needs a deterministic
> measurement."*

Base fazı **`FixedValStream`** kullanıyor: dev korpusundan bir kez
çekilmiş **sabit** 40×8 pencere, her değerlendirmede aynısı. Tanım
checkpoint'te (`extra["val_stream"]`) duruyor — tıpkı `sampler_state`
gibi devralınabilir. Büyüme fazı bunu kullanmıyor.

**Kanıt 2 — büyüme fazının değerlendiricisi 4 PENCERE çekiyor.**
`evolutionai/training/evaluator.py:88`, `EvalDriver.evaluate`:

```python
tokens_np, targets_np = active_corpus.random_batch(4, rng)
```

Dört. Sabit kodlanmış — `micro_batch`'ten de `val_steps`'ten de
türemiyor. Üstelik RNG her çağrıda bilerek ilerliyor ("so validation
monitors see different batches across calls"), yani **her
değerlendirme başka pencerelere bakıyor**.

**Ölçüm** (`code/calibrate_saturation.py`, scale_5 ckpt step 64628,
gerçek `data/dev.bin`, üretim yorumlayıcısı, CUDA):

| geometri | σ (tek değerlendirme) | min..max |
|---|---|---|
| 128×256 pencere | 0,0417 | 3,341 .. 3,531 |
| **4×256 pencere (ÜRETİM)** | **0,2321** | **2,921 .. 3,796** |
| base'in sabit akışı | **0** (tanım gereği) | — |

Aynı model, hiç değişmeden, 0,88 nat aralıkta salınıyor.

**Sonuç 1 — tetikleyici kalibre edilemez.** Koşu A bütçesi içindeki en
büyük gerçek düşüş 0,4056; gürültü σ=0,2321. Yani en güçlü sinyal bile
**1,7σ**. Geç dönemde sinyal/gürültü ~1/300. Bu sinyal üzerinde hiçbir
doyma eşiği anlam taşımaz.

**Sonuç 2 — geri-alma kapısı yazı-tura.** `growth_controller.py:555`:

```python
threshold = pre_val * val_regression_eps + regression_margin   # 1.0, 0.0
if post_val > threshold: rollback
```

`pre_val` ve `post_val` **bağımsız** çekilişler → farkın σ'sı
0,2321·√2 = **0,328**. İşlev-koruyan bir büyüme adımında gerçek fark
≈0 olduğu için **geri alma olasılığı ≈ %50**. Yani "hangi lego hayatta
kaldı" verisi — koşunun ana ürünü — **rastgele** olurdu.

Bu, ODAK'ta not düşülen "olay sonucu süreçten sürece değişiyor"
gözleminin ölçülmüş mekanizması olabilir; o gözlem tütsü koşusunda
alındığı için birebir aynı sebep olduğunu **iddia etmiyorum**.

**Kapsam sınırı:** turnuva sıralaması bundan **etkilenmiyor**. Adaylar
`SharedCRNSource` üzerinden prob eğitim kaybıyla sıralanıyor,
`EvalDriver` ile değil. Vurulan iki yer: geri-alma kapısı ve doyma
tetikleyicisi.

### ÇÖZÜLDÜ (2026-08-02) — yol (A) uygulandı

Doğrulama, base'de olduğu gibi **belirlenimci** olmalı: aynı pencereler
her seferinde. O zaman iki değerlendirme arasındaki fark saf model
değişimi olur, örnekleme gürültüsü **birebir sadeleşir**. İki yol var:

- **(A) Motora dördüncü dikiş: `build_graph(evaluator=...)`.**
  `recipe=` / `net=` ile aynı şekil, varsayılan `None` → davranış
  korunur. Base'in `FixedValStream`'i checkpoint'ten devralınıp
  Evaluator olarak enjekte edilir. Doğrulama eğrisi base'den büyümeye
  **kesintisiz** devam eder — eğitim akışının `sampler_state` ile
  devam etmesinin aynısı. En temiz anlam, ama motor değişikliği →
  kullanıcı kararı ([[feedback_single_base_no_backward_compat]] ve
  §4.0'ın "üç izinli değişiklik" sayımı).
- **(B) Motor değişmeden: belirlenimci `val_corpus` enjekte et.**
  `build_graph(val_corpus=...)` zaten var. Alt sınıfın
  `random_batch(4, rng)`'i her çağrıda **aynı** pencereleri döndürür;
  gürültü sıfırlanır. Motor dokunulmaz (SUBCLASS/INJECT kuralına
  birebir uyar). Bedeli: değerlendirme **4 pencerede** (1.024 token)
  kalır — fark ölçümü kesin olur ama tabanın kendisi dar; `random_batch`
  sözleşmesindeki `batch_size` argümanı yok sayılmaz, olduğu gibi
  kullanılır.

**(A) seçildi ve uygulandı.** Sebep: (B) gürültüyü kaldırır ama ölçümü
`EvalDriver`'ın istediği 4 pencereye hapseder; base'le aynı cetvel
olmadığı için base eğrisinden türetilen eşik yeniden kalibre edilmek
zorunda kalırdı. (A) ile tek cetvel baştan sona geçerli.

**Set büyüklüğü de ölçümle seçildi, tahminle değil.** İki ardışık base
checkpoint'i AYNI 4.096 pencerede puanlandı:

| büyüklük | ölçülen değişimin belirsizliği |
|---|---|
| 4 pencere | ±0,0042 |
| 128 pencere | ±0,0007 |
| **320 pencere (base'in kendi seti)** | **±0,0005** |
| 1024 pencere | ±0,0003 |

İki ardışık checkpoint arasındaki gerçek değişim +0,0030 idi. 320 zaten
6σ ayırt ediyor; 1024'e çıkmak hiçbir kararı değiştirmiyor. Bu yüzden
base'in seti **olduğu gibi** devralındı — dondurulmuş spec'e dokunulmadı
([[feedback_no_knob_creep]]).

**Asıl kazanç boyuttan değil eşlemeden geliyor:** ham pencere-başı
kayıp yayılımı 0,5135, aynı pencerelerde iki modelin *farkının*
yayılımı 0,0083 — **62×**. Metnin zorluğu sadeleşiyor.

**Geri-alma eşiği de buradan türetildi.** `regression_margin` 0,0'dan
**0,002**'ye çekildi (≈4× ölçüm belirsizliği). Gerekçe: işlev-koruyan
bir dokta beklenen sonuç post == pre'dir; sıfır tolerans, ölçümün
kaçınılmaz belirsizliğini bir ret sebebine çevirir. Motorun kendi
belgelenmiş varsayılanı 0,05 — yani kapı hâlâ 25× daha sıkı, sadece
gürültüyü elemeyi bıraktı.

**Uygulama:** `wiring.py` `build_graph(evaluator=...)` (üçüncü dikiş,
2 satır kod + belge), `code/fixed_val_evaluator.py` (uyarlayıcı),
sürücüde `extra["val_stream"]` devralma + belirlenimci-olmayan
değerlendiriciyi **reddeden muhafız**. Testler P7 (iki ölçüm aynı),
P8 (set base'den devralındı), P9 (gürültülü değerlendirici reddedilir);
üçü de mutasyonla doğrulandı — dikiş silinince P7+P8, devralma
silinince YALNIZ P8, muhafız silinince YALNIZ P9 düşüyor. Takım 99/99
(GPU dahil).

---

## G6 — İki ölü ayar daha (denetim buldu, doğrulandı)

`tokens_between_events` yalnız değil. Aynı kalıptan iki alan daha var:

- `val_steps_per_eval` (`run_kosu_a.py:139`) — tanımlı, `TINY_SPEC`'te
  atanmış, **hiçbir yerde okunmuyor**.
- `max_rounds_cap` (`run_kosu_a.py:141`) — "guardrail" diye tanımlı;
  kodda tek geçtiği yer bir **yorum satırı** (`:1150`), hiçbir kontrol
  yapmıyor.

Her biri ya **bağlanacak ya silinecek**. Bir alanın tanımlı olup
bağlanmaması, okuyanı "bu ayarlanmış" diye yanıltıyor — G4'ün kökü tam
olarak buydu.

**Muhafız:** `_KosuASpec`'in her alanının ya sürücüde okunduğunu ya da
bilinçli olarak telemetri-amaçlı olduğunu doğrulayan bir test. Böylece
dördüncü bir ölü alan sessizce eklenemez.

### DURUM (2026-08-02): 30 alan tarandı, tam olarak 3'ü ölü

Sayım mekanik olarak yapıldı (her alan için sürücüdeki `spec.<alan>`
okuması sayıldı): **dördüncü bir ölü alan yok.** Üçünün akıbeti ayrı
çıktı — "üçü de küçük mekanik temizlik" varsayımı YANLIŞTI:

| alan | karar | gerekçe |
|---|---|---|
| `tokens_between_events` | ✅ **SİLİNDİ** | Reddedilen sabit-token tasarımının kalıntısı. Testte onu sabitleyen bir iddia da vardı (`R-PROD-CONSTANTS`) — hiçbir kodun okumadığı bir sabiti pinliyordu, yani **gerçek bir sebeple hiç kırmızı olamazdı**. İkisi de silindi. |
| `val_steps_per_eval` | ⏸ **G8'e bağlı** | Motorda `build_graph` `val_steps=1`'i **sabit kodluyor** (`wiring.py:533`); alanı bağlamak dördüncü bir motor dikişi ister. Ayrıca G8'in ölçümünden sonra `EvalDriver`'ın zaten 4 pencere çektiği ortaya çıktı — `val_steps` bu geometriyi düzeltmiyor. Kararı G8 veriyor. |
| `max_rounds_cap` | ⏸ **G4'e ait, G6'ya değil** | Bugün `max_rounds = growth_events = 7`, çünkü yedek tetik her turda ateşliyor → 1 tur = 1 olay. Şimdi 32'ye bağlamak **temizlik değil, davranış değişikliği** olurdu (7 yerine 32 olay). G4'ten sonra tur ≠ olay olacak; o zaman `max_rounds` bir **tur tavanı**, "7 olayda dur" ise ayrı bir sayaç (`stop_flag`) olur ve 32 değeri yeniden türetilir. |

**Muhafız testi G4 ile birlikte gelecek** — şimdi yazılırsa
`max_rounds_cap`'i "beklemede" muafiyet listesine koymak gerekir ki bu
tam olarak kapatmaya çalıştığı boşluğun kendisidir.

---

## G5 — Bütçe artık tutmuyor (G4'ün doğrudan sonucu)

Düzeltmelerden sonra koşunun iş yükü:

| kalem | hesap |
|---|---|
| base | 150M token |
| olaylar arası eğitim | **sabit değil** -- doyma yüklemi karar verir (G4) |
| olay başı turnuva | (50×50 + 10×125 + 3×400) = 4.950 aday-adımı × 7 |
| **toplam tavan** | 24 saat |

Toplam iş yükü artık önceden hesaplanamaz -- olaylar arası eğitim
uzunluğunu doyma yüklemi belirliyor, sabit bir sayı yok. Bu tasarım
gereği ([[KULLANICI KARARI]]): model ne zaman doyduysa o zaman büyür.

24 saatlik tavan bu yüzden bir **bütçe** değil, bir **emniyet**. Ölçüm
yine de gerekli ama sorusu değişti: "sığar mı?" değil, **"tavana
çarpmadan kaç büyüme olayı yetişir?"** Düzeltmeler bittikten sonra kısa
bir ölçüm koşusuyla gerçek adım/saniye ve ilk platonun ne zaman geldiği
alınacak. **Tahminle sayı yazılmayacak.**

---

## Uygulama sırası

1. ✅ **G3+G7** (`f34f605`): `perf_fast` / `compile_model` `is_tiny`
   dalına; büyüme `build_train_loop` hizalandı.
2. ✅ **G2** (`524c9db`): büyüme fazı `SFNorMuonFactory` +
   optimizatör-sınıfı muhafızı.
3. ✅ **G1** (`9b7bbbf`): gerçek korpus + sıralı devam + ayrı prob
   imleci + sahte-korpus reddi muhafızı.
4. ✅ **G6 (kısmi)**: `tokens_between_events` ve onu pinleyen test
   silindi. Diğer iki alan G8/G4'e devredildi (yukarı bak).
5. ✅ **G8** (`bfecd43`): doğrulama belirlenimci — base'in sabit sınav
   akışı checkpoint'ten devralınıyor; motora üçüncü dikiş
   (`build_graph(evaluator=...)`); gürültülü değerlendiriciyi reddeden
   muhafız; `regression_margin` 0,0 → 0,002 (ölçümden türetildi).
6. ✅ **G4** (`925f26e` + `89ee766`): göreli-yavaşlama tetikleyicisi +
   gradyan denge şartı + olay başına referans sıfırlama (**yalnız
   commit'te**) + yedek tetik + `max_rounds_cap` tur tavanı olarak
   bağlandı + `train_steps_per_round` bakış sıklığı oldu + ölü-alan
   muhafız testi (P15).
7. 🔜 **G5**: kısa ölçüm koşusu. **Beş** sorusu var.
   *(4 ve 5, 2026-08-03'te bağımsız denetimden — scout
   `20260803-003530-671351-e4b803` — ve onun bulgusunu doğrularken
   çıkan ikinci tespitten eklendi.)*
   - "24 saatlik tavana çarpmadan kaç büyüme olayı yetişir?"
   - **"Bu rejimde doğal tetik hiç ateşliyor mu?"** Bugün her akış
     testi yedek tetikle koşuyor (2 katmanlı CPU ağı doğal bir doyma
     eğrisi geliştirmiyor), yani doğal yol uçtan uca hiç görülmedi.
   - **"Büyüme fazının tur-arası düşüşü ne kadar, oynaklığı ne kadar?"**
     (G4 düzeltmesinden geldi.) Eşik 33M aralıklı base eğrisinden
     okundu, üretimde bakış sıklığı **1,64M** — 20× ince. Oranın
     *anlamı* aktarılıyor ama ateşleme zamanı ve dalgalanmaya
     dayanıklılık aktarılmıyor. Kaydedilecek: her turun ham düşüşü,
     negatif düşüş sıklığı, ve `smoothing ∈ {1,2,3}` için oranın
     gidişatı. **Eşik ancak bu veriyle ayarlanır.**
   - **"Bir turnuva olayı duvar saatinde ne kadar sürüyor?"** Merdiven
     olay başına **4.950 adım** (50×50 + 10×125 + 3×400); bütçe
     `tournament_budget_seconds = 30 dk` sert tavan. Bütçe aşılırsa kod
     çökmüyor — hem rung başında hem aday başında son-tarih kontrol
     edilip `degraded=True` yazılıyor (`tournament_recipe.py:586,644`),
     yani kırpma **sessiz değil, kayıtlı**. Ama her olayda kırpılırsa
     seçim fiilen ilk basamağa iner. Kırpılmanın olup olmadığı ancak
     üretim donanımında ölçülür: aday probu donmuş base'i `no_grad`
     altında koşurup yalnız adayı eğittiği için hızı base eğitiminin
     hızı DEĞİLDİR — tahmin edilemez, ölçülür.
     *(Yumuşatıcı: üretim base'i 38M, yani `scale_5`'in üstünde; kendi
     verimizde `scale_5`'te N50 sıralaması zaten yeterli — +0,741/+0,839.
     Kırpma olursa da felaket değil, ama BİLİNMESİ şart.)*
   - **"`micro_batch=128` yedi büyüme olayı boyunca ayakta kalıyor mu?"**
     🔴 Bu soruda **geri düşüş yok**: autofit base koşusu için emekli
     (`train_base.py:405-411`), 128 sabit bir ölçülmüş dolum noktası.
     Yetmezse koşu yavaşlamaz, **OOM ile çöker**. 128 **10 katmanlı
     base'te** ölçüldü; 7 lego sonrası 17 bloklu modelde hiç
     ölçülmedi. Kaydedilecek: her büyüme olayından sonra
     `torch.cuda.max_memory_reserved()`.
   Tur kaydının (`round_log.jsonl`) taşıması ZORUNLU olanlar:
   **segment-içi tur indeksi** (referans penceresinin ısınmaya denk
   gelip gelmediğini ayırt etmek için — yukarıdaki ikinci bulgu),
   ham `val_loss` ve düşüş, `ratio`, `grad_cv`, `grad_live_blocks`, ve
   `latest["reason"]` **birebir metin olarak**. Sebep metni olmadan
   "ateşlemedi"nin üç ayrı nedeni ("oran yüksek" / "referans pozitif
   değil" / "grad_cv ölçülemedi") ayırt edilemez ve koşu iki kez
   yapılır.
   ⚠️ `train_steps_per_round=50` ve `max_rounds_cap=20.000` türetimleri
   **~106k tok/s** varsayımına dayanıyor; o rakam başka bir
   yapılandırmadan geliyor, burada ÖLÇÜLMEDİ. G5 onaylayana kadar
   "ölçüldü" değil **"bekleyen"** sayılmalı.

   ⛔ **106k'yı "yanlış" diye yazma — ölçülmemiş demek doğrusu.**
   *(2026-08-03. Bağımsız denetim "106k üretim donanımı için YANLIŞ,
   P2 50.037 ölçtü" dedi. Doğrulandı: bu iki sayı aynı yapılandırmadan
   DEĞİL. P2 `compile` KAPALI koştu; kodun kendi yorumu bunu zaten
   söylüyor — `run_kosu_a.py:446-453`: "`perf_fast`/`compile_model`
   False ölçülmüş **2,34×** verim kaybı" ve "128 dolum noktası
   compile + no-recompute rejiminde ölçüldü, compile'ı kapatmak batch
   sabitini de geçersiz kılar". 50.037 × 2,34 ≈ **117k** — yani P2,
   106k'yı çürütmüyor, onunla tutarlı. Aynı sebeple P2'nin 128'de
   OOM verip 64'e düşmesi de üretimde 128'in düşeceğini KANITLAMAZ.
   Ölçülemeyen soruyu olumsuz hükme çevirmek bu projenin tekrarlayan
   hatası; denetim raporu da bu hataya düştü, aktarılmadı.)*

   ⛔ **"24 saatte ~535 tur" rakamını da kullanma.** Denetim, mb=32'de
   ölçülmüş verimi mb=128'lik tur boyutuna bölmüş. Sonucu (`20.000`
   tavanı bağlayıcı değil, gerçek sınır zaman tavanı) ayakta kalıyor,
   rakam kalmıyor.

   🔴 **`RUN_SPEC.md` §4.2 BAYAT — G5'i değil, KOŞU A'yı başlatmayı
   engelliyor.** *(2026-08-03, denetimin ayakta kalan bulgusu,
   doğrulandı.)* §4.2 (satır 243-249) hâlâ G4 ÖNCESİ tasarımı
   anlatıyor: *"Growth trigger (gating): a token-interval backstop"* ve
   *"yedi olayın da `backstop` etiketli olduğu bir koşu GEÇERLİ bir
   Koşu A sonucudur."* Oysa G4 (`925f26e`) tetiği göreli-yavaşlama
   kuralıyla değiştirdi, ve `ODAK.md:44-48` aynı sonucu **kaçınılmak
   istenen kusur** olarak tanımlıyor: *"ölçülmüş isim taşıyan sabit
   takvim, kullanıcının açıkça yasakladığı şey."* İki metin aynı çıktıya
   zıt hüküm veriyor.
   **Sıra: önce ÖLÇ, sonra uzlaştır.** Şimdi uzlaştırmak spekülasyon
   olur — hangi metnin haklı olduğunu G5'in 2. sorusu (doğal tetik
   ateşliyor mu) söyleyecek. G5 bittikten sonra, Koşu A tetiklenmeden
   ÖNCE §4.2 yeniden yazılacak.

## Her düzeltme için test yükümlülüğü

Her biri, **kusurlu hâli yeniden üretebilen** bir testle gelecek — mevcut
testlerin hiçbiri bu beş boşluğun hiçbirini görmüyor, çünkü hepsi
mekanizmaya bakıyor. Yeni testler *üretim gerçekliğine* bakacak:

| test | iddia | mutasyon |
|---|---|---|
| P1 | büyüme korpusu gerçek dosyalardan gelir | `_TinyMemCorpus`'a dön → düşer |
| P2 | sahte korpusla koşu başlamayı reddeder | muhafızı sil → düşer |
| P3 | büyüme optimizatörü base ile aynı sınıf | `AdamWFactory`'ye dön → düşer |
| P4 | uyuşmayan optimizatörle ckpt yüklemesi sert durur | muhafızı sil → düşer |
| P5 | üretim spec'i `perf_fast=True` taşır | `is_tiny` dışına taşı → düşer |
| P6 | `train_steps_per_round` token bütçesinden türer | sabit 1'e dön → düşer |

Ayrıca **R16 kalıbı**: her testin kendi gücünü denetleyen ön koşulu
olacak — seçilen değerler kusurlu kodun ürettiğiyle aynıysa test sessizce
geçmek yerine patlayacak.

---

## Bu planın kendisi denetlenecek

[[feedback_my_plans_must_be_reviewed]]: bu plan tek başıma yazıldı;
uygulamaya geçmeden önce bağımsız denetime gidecek. Özellikle sorulacak:

- G1'de `MemmapCorpus` mi `ShuffledSinglePassCorpus` mı? Tek-geçiş
  durumunu base'den devralmanın bir yolu var mı, yoksa rastgele çekiliş
  doğru tercih mi?
- G4'ün 6.103 adım/olay türetimi doğru mu; `accum_steps` ve olası
  `seq_len` rampası hesabı bozuyor mu?
- G2'de `warmup` büyüme fazında sıfırlanmalı mı, base'inki mi
  devralınmalı? (Donmuş base + yeni ada için ısınma anlamı değişiyor.)
- Gözden kaçan altıncı bir boşluk var mı?
