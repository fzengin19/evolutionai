# Protokol -- Çift-hedefli ön-eğitim (AR + maskeli-difüzyon) tekrara dayanıklılık kazandırıyor mu?

Tarih: 2026-07-28. **Ön-kayıt** -- koşudan ÖNCE yazıldı.

## Kaynak ve doğrulanan mekanizma

Fikir: arXiv 2512.14549, "Dual-objective Language Models: Training
Efficiency Without Overfitting" (Samuel & Charpentier, ICLR 2026).
Tam metin okundu (ai-team scout raporu, `results/paper_notes.md`).
Kullanıcı önerisindeki bazı sayılar makaleyle uyuşmuyordu; **aşağıdaki
değerler makaleden doğrulanmış olanlardır**:

| Nokta | Makaledeki değer |
|---|---|
| Karışım | Açık ağırlık α = AR payı; **dizi/cihaz bazında** atama (token-içi karışım YOK) |
| Optimal α (AR payı) | 1 tekrar → 63/64 · 32 tekrar → 3/4 · **128 tekrar → 1/8** |
| Maskeleme oranı | `t ~ U(0,1)`, token başına bağımsız (i.i.d.) |
| Difüzyon kayıp ağırlığı | maskelenen token başına `1/t` |
| AR 2× ağırlık | **YOK** -- v1'deki bu çarpanı **v2 Ek B geri çekiyor**; hedef sade `α·L_AR + (1−α)·L_MD` |
| Difüzyon tahmin başı | **MNTP**: pozisyon `i`'nin gizli durumu, `i+1`'deki token'ı tahmin eder (kendi maskesini DEĞİL) |
| Dikkat | Tek model; AR modunda nedensel maske, difüzyon modunda **tam çift-yönlü** maske. Mimari değişiklik yok. |
| Ölçek | 470M param / 32B token / 1..128 tekrar / 50 model |

**Kullanıcı önerisindeki α≈15/16 değeri yanlıştır.** Yüksek-tekrar
rejiminde (asıl test edilen rejim) difüzyon küçük bir yardımcı terim
değil, **çoğunluk hedeftir** (α_AR = 1/8, yani dizilerin 7/8'i difüzyon).
α'yı 15/16'da sabitlemek, etkinin en büyük olduğu rejimde YANLIŞ karışımı
ölçmek olurdu -- yanlış nedenle bir "fark yok" sonucu üretirdi.

## Soru

**Ana soru: model ezberliyor mu, öğreniyor mu?** Küçük ve sabit bir veri
dilimini defalarca gören bir model, eğitim kaybını dibe çekerken tutulan
(held-out) kaybı düzleşiyor/yükseliyorsa ezberlemiştir. Çift-hedefli
eğitim bu ayrışmayı geciktiriyor / azaltıyor mu?

Alt sorular:
1. Yüksek tekrar rejiminde (128 tekrar) çift-hedefli kol, saf AR koldan
   daha iyi tutulan-küme AR kaybı veriyor mu?
2. Etki tekrara mı özgü? Düşük tekrar rejiminde (~1 devir) fark kayboluyor
   mu? (Kaybolmuyorsa "difüzyon her zaman iyi" demektir, farklı bir iddia.)
3. Ezber imzası (eğitim kaybı ile tutulan kayıp arasındaki makas) kollar
   arasında farklı mı seyrediyor?

## Neden bizim için önemli

Elimizde 100B TR + 100B EN var, ama TR tarafı EN'e göre daha kıt. Hedef
ölçek (300M-1B+) büyüdükçe TR tarafında tekrar sayısı artmak zorunda
kalabilir. **Tekrara dayanıklılık**, bugüne kadarki hiçbir büyüme
eksenimizin (derinlik, port, optimizer) doğrudan hedeflemediği bir
eksendir.

## KAPSAM DIŞI (bilinçli daraltma)

Havuzumuzdaki `gdn` / `kda` / `mamba*` eksenleri nedensel-tekrarlayan
mekanizmalardır: gizli durumu token sırasına göre günceller. Difüzyon
hedefi çift-yönlü bağlam ister; tekrarlayan bir durumun "geleceği
görmesi" sadece maske değiştirerek çözülemez. Bu yüzden bu pilot
**sadece softmax dikkat + SwiGLU FFN**'den oluşan sabit bir model
üzerinde çalışır. GDN/KDA ile uzlaştırma ayrı bir mühendislik sorusudur,
bu pilotun kapsamı dışındadır.

Bu pilot ayrıca **büyüme/lego sisteminden bağımsızdır**: sıfırdan eğitilen
sabit bir model kullanılır. Ölçülen şey büyüme değil, hedef fonksiyonudur.

## Tasarım

### Model (her iki kolda BAYT-AYNI mimari)

`evolutionai.model.builder.ModelBuilder` ile kurulur (motor kodu
değiştirilmez; deney çağırandır). Tek tip blok:
`rope + softmax + swiglu + pre_rms + cross=none`.

- `dim=256`, `n_layers=6`, `n_heads=4`, `head_dim=64`, `ffn_mult=4`
- `seq_len=256`, `vocab_size=26113`
- 12,98M toplam parametre (≈6,3M gömme-dışı)

Bütçe (ölçülmüş, RTX 5060 Ti, GPU başka bir işle paylaşımlı):
`micro_batch=8 × accum=8` → adım başına 16.384 token; `steps=3000` →
toplam 49,2M token. Nedensel mikro-adım 47,6 ms, çift-yönlü mikro-adım
50,1 ms (**+%5,2**; `results/mode_cost.json`). Koşu başına ≈20 dk,
15 koşuluk ızgara ≈5 saat.

**vocab 26113 (26112 değil):** tokenizer'ın 26112 kimliğinin tamamı veride
kullanılıyor, boş kimlik yok. `[MASK]` için 26112 numaralı YENİ satır
eklenir. **Kontrol kolu da aynı 26113'lük gömme ile kurulur** (o satırı
hiç kullanmaz), böylece iki kolun parametre sayısı ve gömme şekli
bayt-aynı olur; fark yalnızca hedef fonksiyonundan gelir.

### Veri: sabit, küçük, tek dilim ("ezber mi" testinin kalbi)

- `train`: `data/data.bin`'in **sabit, bitişik** bir diliminin ilk
  `slice_tokens` token'ı. Dilim boyutu hedef tekrar sayısından geriye
  doğru hesaplanır: `slice_tokens = adım × batch_token / hedef_tekrar`.
- `held-out`: `data/dev.bin` (aynı dağılım, tamamen ayrık tokenlar).
- `held-in probe`: eğitim diliminden sabit bir pencere kümesi (eğitimde
  görülen veri) -- ezber makasını ölçmek için.

İki rejim:

| rejim | hedef tekrar | dilim | makaledeki optimal α_AR |
|---|---|---|---|
| `high_rep` | 128 | adım·batch_token/128 | **1/8** |
| `low_rep` | ~1 | adım·batch_token | 63/64 |

**AŞAMA 0 SONRASI DÜZELTME (2026-07-28, ölçümle):** 128 tekrar bizim
kapasite oranımızda (16,4) bir aşırı-öğrenme eğrisi değil, **çöküş zemini**
üretiyor -- tutulan CE `ln(V)`'yi aşıyor, probe CE 0,06'ya iniyor
(`findings.md`, aşama 0). Bu rejimde kol karşılaştırması, kimsenin
eğitmeyeceği bir noktayı ölçer. Bu yüzden `high_rep`'in tekrar seviyesi
**32'ye** indirilecek (makalede tablolu, optimal α = 3/4; dilim 1,536M
token, oran 4,1). Yeni nokta, ızgaradan önce tek bir kalibrasyon
koşusuyla doğrulanır: ezber görünmeli AMA tutulan CE `ln(V)`'ye
yaklaşmamalı.

### AŞAMA 0 -- ön-kapı (kill screen). Izgaradan ÖNCE koşar.

Konseyin dayattığı kapı: **saf AR kolu bu bütçede gerçekten ezberliyor mu?**
Ezberlemiyorsa "ezbere direnç" ölçülemez ve 15 koşuluk ızgara gürültü ölçer.
Tek tohum, saf AR, tam bütçe. Geçme koşulları (`code/kill_screen.py`):

1. Tutulan CE bir minimuma inip **ardışık en az 3 ölçüm aralığı** boyunca
   yükseliyor (tek gürültülü sıçrama saymaz).
2. Minimumdan sonraki yükseliş ≥ 0,02 nat.
3. Eğitim-probe CE düşmeye devam ediyor (doyum/ezber).
4. Son ezber makası ≥ 0,20 nat.

**Kapı geçmezse ızgara KOŞULMAZ.** Bu bir başarısızlık değil, bir ölçümdür:
bu bütçe/model/dilim olguyu ifade edemiyor demektir; önce yeniden
boyutlandırılır (daha çok tekrar / daha küçük dilim / daha çok adım).

### Kollar (aşama 1)

| kol | α_AR | ne yapar | neden var |
|---|---|---|---|
| `ar` | 1 | saf autoregressive | **KONTROL** -- bugünkü varsayılan |
| `dual_paper` | rejime göre (128 tekrar → 1/8) | makalenin optimal karışımı | ana tedavi |
| `ar_thin` | 1/8, difüzyon mikro-batch'leri ATILIR | aynı adım, aynı LR takvimi, aynı veri sırası; AR yalnız token'ların 1/8'ini görür | **optimizasyon kontrolü** -- kazanç difüzyon hedefinden mi, yoksa sadece "her token'ı daha az kez görmek"ten mi geliyor? |
| `ar_noise` | 1, girdi bozma p=0,15 | nedensel AR + rastgele token gürültüsü | **düzenlileştirme kontrolü** -- kazanç çift-hedefe mi özgü, yoksa ucuz bir düzenlileştirici de yapar mı? |
| `dual_light` | 63/64 | kullanıcının ilk sezgisi ("küçük yardımcı kayıp") | sezgiyi doğrudan yanlışlar |
| `dual_mid` | 3/4 (opsiyonel, `--exploratory`) | makalenin 32-tekrar optimumu | α=1/8 bizim 7:1 kapasite rejimimizde yanlış ayarlıysa kapsama |

`ar_thin` ve `ar_noise` konseyin **zorunlu** kıldığı kontrollerdir:
bunlar olmadan bir kazanç "çift-hedefli eğitim işe yarıyor" diye
okunamaz, ancak "dual, AR'ı yeniyor" denebilir.

Aşama 1 (karar kapısı): `high_rep`, 5 kol × 3 tohum = **15 koşu**.
Aşama 2 (yalnızca aşama 1 ayrışırsa): `low_rep`, aynı kollar × 3 tohum.
Aşama 2 olmadan "etki tekrara özgüdür" DENEMEZ; aşama 1 tek başına
sadece "bu rejimde fark var" der.

### Uygulama (motor değiştirilmez)

1. **Çift-yönlü dikkat:** `SoftmaxAttention` ALT-SINIFLANIR
   (`DualModeAttention`); `BaseAttention`'ın kendi belgelediği
   `is_causal` kancası örnek düzeyinde açılıp kapanır. Enjekte edilen
   bir `AxisRegistry` bileşimiyle modele verilir. **Maymun-yaması yok,
   `evolutionai/` altında tek satır değişiklik yok.**
2. **MNTP difüzyon kaybı:** girdi `x = tokens[0:L]`, hedef
   `y = tokens[1:L+1]`. Difüzyon adımında `t ~ U(0,1)` (satır başına,
   batch boyunca TABAKALI örnekleme -- yansız ama düşük varyanslı),
   `1..L-1` pozisyonları `t` olasılıkla `[MASK]` ile değiştirilir; kayıp,
   maskelenen `j` için **`j-1` indeksindeki** logitlerden hesaplanır
   (yani standart bir-kaydırmalı hedefle aynı hizada) ve `1/t` ile
   ağırlıklandırılır. **AR kaybına çarpan uygulanmaz** (v2 Ek B).
   `t` tabanı `t_min=0.01`: `1/t`'nin varyansı `t→0`'da sınırsızdır. Hiç
   maske çekmeyen satır ZORLANMAZ (sıfır katkı, eq.4'ün yansız sonucu);
   zorlamak `1/t`'nin en büyük olduğu yerde sahte terim ekler.
   Bu tahmin ediciyi bir miktar saptırır; birincil koşu bu yüzden
   **"sınırlandırılmış"** olarak etiketlenir ve `t_min` sonuç kaydına
   yazılır (konsey yargısı 4).
3. **Hedef yönlendirmesi mikro-batch bazında:** her optimizer adımında
   `accum` mikro-batch vardır; her biri bağımsız olarak `α` olasılıkla AR,
   `1-α` olasılıkla difüzyon moduna yönlendirilir. **Ek ileri geçiş
   YOKTUR** -- makaledeki cihaz-bazlı ayrımın tek-GPU karşılığıdır. İki
   kol aynı adım sayısını, aynı token sayısını, aynı pencereleri görür.
4. **CRN:** pencere sırası tohumdan üretilir ve TÜM kollarda aynıdır.
   Hedef-yönlendirme akışı ayrı bir RNG'den gelir, böylece veri sırası
   kollar arasında bozulmaz.

### Zorunlu doğruluk denetimi (koşudan önce, `check_modes.py`)

Sessizce "fark yok" üreten iki tuzak vardır; ikisi de mekanik olarak
test edilir:

1. **Sızıntı testi:** difüzyon modunda `t+5` pozisyonundaki token'ı
   değiştirmek `t` pozisyonundaki logitleri DEĞİŞTİRMELİ; AR modunda
   DEĞİŞTİRMEMELİ. (`ModelBuilder`, enjekte edilen registry eksikse
   sessizce varsayılana düşer -- bu test o düşüşü yakalar.)
2. **Parametre eşliği:** iki kolun parametre sayısı ve tensör şekilleri
   bayt-aynı olmalı.
3. **MNTP hizalaması:** maskelenmiş pozisyonun hedefi, o pozisyondaki
   ORİJİNAL token olmalı (kaydırma hatası testi).
4. **Gömme bağı + [MASK] satırı:** `lm_head.weight is embed.weight`
   (bağlı). Dolayısıyla `[MASK]` satırı HER İKİ kolda da softmax sınıfı
   olarak gradyan alır -- kollar bu yönden simetriktir. Denetlenir,
   varsayılmaz (konsey yargısı 7).
5. **`1/t` normalizasyonu:** başlangıçta difüzyon kaybı `ln(V)` civarında
   olmalı; olmuyorsa ölçek hatası vardır ve hedef karışımı sessizce bozulur.

**Durum: 2026-07-28'de RTX 5060 Ti üzerinde 14/14 denetim GEÇTİ.**

## Ölçülecekler

**Birincil (karar bunun üzerinden verilir):**
- **Koşu SONUNDAKİ** tutulan-küme (dev.bin) **nedensel AR CE**. Her iki
  kol da AYNI şekilde ölçülür: maskesiz girdi, nedensel maske. (Aksi
  halde farklı şeyler karşılaştırılmış olur.) Eşit hesap bütçesinde son
  değer doğru ölçüttür; "daha geç aşırı-öğrenme" zaten hipotezin kendisi.
- `best_heldout_ar_ce` (eğri minimumu) da kaydedilir ama **ilan edilmiş
  İKİNCİL okumadır**; birincil sonuç belirsiz çıkarsa sonradan ona
  geçilemez.

**Mekanizma tanığı (ezber imzası):**
- Eğitim dilimindeki sabit probe pencerelerinde AR CE.
- **Ezber makası** = (tutulan CE) − (eğitim-probe CE). Makas açılırken
  tutulan CE düzleşiyor/yükseliyorsa ezber vardır.
- Eğri: her 200 adımda ölçüm, dönüş noktası (tutulan CE'nin minimumu ve
  o andaki adım) kaydedilir.

**İkincil:**
- Difüzyon modunda tutulan CE (çift-hedefli kolun kazandığı ikinci yetenek).
- Maliyet: **ayrı** ölçülür (`mode_cost.py`) -- çift-yönlü SDPA nedensel
  SDPA'dan pahalıdır (nedensel yarıyı atlar). Duvar-saatine güvenilmez;
  mod başına ms/adım ve tokens/sn ayrı raporlanır.
- Tepe VRAM.

## Ön-kayıtlı karar kuralı

Birincil ölçüt: **tutulan-küme AR CE**, tohum-eşli fark
`Δ = CE(dual) − CE(ar)` (negatif = dual iyi).

- **GO-ileri (çift-hedefe ÖZGÜ):** `high_rep`'te `dual_paper` için 3/3
  tohumda `Δ < 0`, ortalama `|Δ| ≥ 0.01 nat`, **VE** aynı üstünlük
  `ar_thin` ile `ar_noise` karşısında da sürüyorsa → etki çift-hedefe
  özgüdür. Aşama 2 (low_rep) koşulur.
- **Zayıf GO:** `ar`'ı yeniyor ama `ar_thin` veya `ar_noise` da aynı
  kazancı veriyorsa → iddia yalnızca "dual, saf AR'ı yener" ile sınırlanır;
  mekanizma atfı YAPILMAZ (ucuz kontrol zaten yetiyor demektir).
- **Tekrara özgülük:** aşama 2'de `low_rep`'te fark yok/çok küçükse
  (`|Δ| < 0.01` veya işaret 3/3 değil) → etki tekrara özgüdür, makalenin
  iddiasıyla tutarlıdır ve bizim TR-kıtlığı senaryomuz için değerlidir.
- **Aleyhte:** `low_rep`'te de aynı büyüklükte kazanç varsa → bu artık
  "tekrara dayanıklılık" değil, genel bir düzenlileştirme etkisidir;
  ayrı ve daha ucuz düzenlileştiricilerle (dropout, WD) karşılaştırılması
  gerekir; bu haliyle promote edilmez.
- **NO-GO:** `high_rep`'te bile 3/3 işaret yoksa veya `Δ ≥ 0` ise → bu
  ölçekte/bu bütçede sinyal yok, ek maliyet haklı değil.
- `dual_light` (α=63/64) yüksek tekrarda `ar`'a yakın çıkarsa, bu
  kullanıcının ilk sezgisinin (küçük yardımcı kayıp yeter) YANLIŞ
  olduğunun doğrudan kanıtıdır ve kayda geçer.

Eşik notu: `0.01 nat` marjı **makaleden gelmez** -- makale nat cinsinden
kalibre edilmiş bir etki büyüklüğü vermiyor. Bu bizim tanımlayıcı
hassasiyet eşiğimizdir ve öyle raporlanır.

İstatistik: 3 tohum bir GA (güven aralığı) için yeterli DEĞİLDİR.
Birincil test **işaret testidir (3/3)**. İkincil olarak, her tohumun
İÇİNDE sabit ~200 tutulan pencere üzerinden eşli bootstrap GA verilir;
bu **pencere varyansını** ölçer, tohum/veri-sırası varyansını değil --
raporda böyle yazılır, ikisi birbirinin yerine geçmez.

## Ön-kayıtlı kısıtlar

1. **Ölçek uyumsuzluğu -- bu bir replikasyon DEĞİL, ölçek-stres testidir.**
   Makale 470M param (360M gömme-dışı) / 32B token; 128 tekrarda benzersiz
   veri 250M token, yani gömme-dışı-param / benzersiz-token ≈ **1,4**.
   Biz: 6,3M gömme-dışı param / 384K benzersiz token ≈ **16,4** -- makalenin
   ~12 katı aşırı-parametreli. Bu ezberlemeyi KOLAYLAŞTIRIR, yani hipotez
   lehine bir sapmadır: pozitif sonuç ölçeğe genellenemez, negatif sonuç
   ise daha güçlüdür. Ayrıca α=1/8 bu kapasite rejimi için yanlış ayarlı
   olabilir; `dual_mid` (α=3/4) opsiyonel kolu tam da bunun içindir, ve
   α=1/8 ile çıkan bir "fark yok" sonucu **çift-hedefli eğitim hakkında
   sonuçsuz** sayılır (konsey yargısı 3).
   Makale küçük model / kısa eğitim koşusu HİÇ yapmıyor; dolayısıyla
   buradaki sonucu doğrulayacak bir kaynak referansı yok.
2. **Kısa bağlam (seq 256).** Standing kuralımız fikirleri hedef bağlamda
   (32-64K) değerlendirmektir. Burada test edilen eksen **tekrar**, bağlam
   uzunluğu değil; bu yüzden kısa dizi savunulabilir. Yine de sonuç uzun
   bağlama doğrudan taşınmaz -- açıkça yazılır.
3. **Tek blok tipi.** Gerçek base karışık desen (softmax/mamba2/sparse)
   kullanır; buradaki sonuç doğrudan ona taşınmaz (bkz. KAPSAM DIŞI).
4. **3 tohum.** Yön testi, eleme değil.
5. **Kısa eğitim.** Makaledeki ayrışma 8192 adım × 4M token'da ölçüldü;
   bizimki çok daha kısa. Ezber rejimine girildiği, eğitim-probe CE'nin
   çökmesiyle MEKANİK olarak doğrulanır; girilmemişse deney
   sonuçsuzdur ve öyle raporlanır (kol karşılaştırması yapılmaz).
6. **Probe penceresi seçimi.** Eğitim pencereleri ÖRTÜŞMEZ ve her devir
   tam bir permütasyondur; dolayısıyla her pencere TAM OLARAK aynı sayıda
   görülür. Konseyin istediği "görülme-sayısına göre tabakalanmış probe"
   koşulu bu tasarımla kendiliğinden sağlanır. Yine de dilim içindeki
   yakın-tekrar metinler (boilerplate) probe'u şişirebilir; bu ölçülmez.
7. **Karışık dil.** `data.bin` TR ve EN belgeleri iç içedir; dilim
   "tek tip" derken tek DAĞILIM (aynı korpus, sabit dilim) kastedilir,
   tek dil değil. Held-out (dev.bin) aynı karışımdan gelir, bu yüzden
   karşılaştırma adildir.

## Nasıl koşulur

```
# 1. Doğruluk kapısı (GPU, ~1 dk) -- her değişiklikten sonra ZORUNLU
python .../code/check_modes.py

# 2. Mod maliyeti (GPU, ~2 dk)
python .../code/mode_cost.py

# 3. Ön-kapı: ezber rejimine giriliyor mu? (tek koşu)
python .../code/kill_screen.py --repetitions 32

# 4. Aşama 1 ızgarası (ön-kapı geçerse)
python .../code/run_stage_repetition.py --regime high_rep --seeds 1 2 3

# 5. Aşama 2 (yalnızca aşama 1 ayrışırsa)
python .../code/run_stage_repetition.py --regime low_rep --seeds 1 2 3
```

VRAM sıkışıksa `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ön eki
kullanılır.

## Teslimat

`code/`, `results/`, `findings.md`. `evolutionai/` altında sıfır
değişiklik; kollar enjekte edilen registry + alt-sınıf ile kurulur.
