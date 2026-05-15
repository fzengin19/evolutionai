# MindAI: Evolutionary Horizons (Gelecek Vizyonu)

> **Statü:** Bu doküman, Variant D projesinin temel iskeleti (Tournament Engine, Tier 1-4 genler) oturduktan sonra uygulanacak **gelecek vizyonu fikirlerini** içerir. Bunlar henüz plana dahil değildir — ilerleyen aşamalarda referans dokümanı olarak kullanılacaktır.
>
> **Felsefe:** Sistemi klasik bir yapay zeka mimarisinden çıkarıp **"Evrenin ve Biyolojinin yasalarını kodlayan bir Yapay Yaşam formuna"** dönüştürecek konseptler.
>
> **Temel Tez:** Doğada zeka "optimize edilen şey" değildi — hayatta kalmanın yan ürünüydü. Bu projede ise **doğrudan zeka ve algılama odaklı maksimum seçilim baskısı** kuruyoruz. Ortam şartlarının değişimini veri çeşitliliği ile simüle ediyoruz. Aynı kapasitedeki biyolojik bir yapıya göre çok daha verimli ve zeki bir sonuç elde etmemiz gerekir — çünkü parametre bütçesinin %100'ü bilişsel göreve ayrılmış durumda (sindirim, bağışıklık, üreme gibi "hayatta kalma yükü" yok).

---

## BÖLÜM A: PRATİK EVRİM MEKANİZMALARI (Plana Yakın)

Bu bölümdeki fikirler, mevcut altyapıyla uyumlu ve nispeten düşük riskli. Selection Engine çalışır hale geldiğinde ilk entegre edilecek mekanizmalar.

---

### A1. Atom Parçalama — Katmanları Alt Bileşenlere Ayır (Compositional Layer Evolution)

**Problem:** Havuzda sadece 3 katman tipi var (Kerple, p-RoPE, MLA). Evrim bu 3 tip arasında seçim yaparken olasılık uzayı çok dar kalıyor.

**İlham:** Evrende 3 kuark var (up, down, strange) — ama bu 3 kuarktan yüzlerce hadron çıkıyor. Çünkü kuarklar **daha küçük bileşenler** ve kombinasyonları patlıyor.

**Çözüm:** 3 katman tipini monolitik bloklar olarak değil, **4 bağımsız eksende** evrimleşebilir bileşenler olarak tanımla:

| Eksen | Seçenekler | Sayı |
|---|---|---|
| **Pozisyon Kodlama** | Kerple, RoPE, Latent/MLA, NoPE (hiç yok) | 4 |
| **Dikkat Mekanizması** | Softmax, ReLU², Differential, MLA-compress | 4 |
| **FFN Türü** | SwiGLU, GeGLU, Vanilla MLP, Wider-SwiGLU | 4 |
| **Normalizasyon** | Pre-RMSNorm, Post-RMSNorm, Sandwich, DeepNorm | 4 |

**Kombinasyon: 4 × 4 × 4 × 4 = 256 farklı katman konfigürasyonu.**

**VRAM maliyeti: SIFIR ek maliyet.** Yeni katman eklenmiyor — mevcut katmanın iç yapısı değiştiriliyor. Parametre sayısı neredeyse aynı kalıyor.

**Emergence (Ortaya Çıkış):** 3 katman tipi yapıtaşı/atomu gibi çalışır, ama ortaya çıkan sistem bu bileşenlerin tek başına sahip olması **imkansız olan** özellikler çıkartabilir. Tıpkı hidrojen ve oksijenin birleşip yangın söndüren su olması gibi.

---

### A2. Mikro-Mutasyonlar — Mevcut Katmanları Yerinde Dönüştür

**Problem:** Şu anki mutasyonlar hep "yeni katman ekle" (makro-mutasyon). Bu VRAM'i artırır.

**İlham:** Doğadaki evrimin çoğu yeni organ eklemek değil, **mevcut organın iç yapısını değiştirmektir.** Göz aynı göz ama lens proteini değişir → daha iyi odaklama.

**Çözüm:** Mutasyon havuzuna "iç dönüşüm" aksiyonları ekle:

```python
# Makro-mutasyon (mevcut): Yeni katman ekle → VRAM artar
"grow_depth_prope_mid"

# Mikro-mutasyon (yeni): Mevcut katmanı dönüştür → VRAM AYNI
"mutate_layer_5_attn_softmax_to_relu2"
"mutate_layer_3_ffn_swiglu_to_geglu"
"mutate_layer_7_norm_pre_to_sandwich"
```

**Uygulama:** Model klonu gerekmez. Checkpoint diske kaydedilir (0 VRAM), değişiklik in-place yapılır, sonuç kötüyse checkpoint'tan geri yüklenir.

**Avantaj:** VRAM'e dokunmadan evrim havuzu onlarca yeni aksiyonla genişler.

---

### A3. Kısıtlama Altında Zorunlu Evrim (Ada Evrimi / Overtraining Baskısı)

**Problem:** Model büyümeye izin verildiğinde, "daha büyük = daha iyi" tembel yolunu seçer. Bu gerçek mimari inovasyon üretmez.

**İlham:** Doğada en yaratıcı adaptasyonlar **kısıtlı ortamlarda** çıkar. Galapagos ispinozları, Madagaskar lemurleri — hepsi küçük adalarda, sınırlı kaynaklarla evrimleşti. Büyüyemedikleri için **verimlilik** icat ettiler.

**Mekanizma:**

```
AŞAMA 1: 17.65M modeli eğit → val_loss düşüyor

AŞAMA 2: Eğitmeye devam et → val_loss plato → kapasite doldu

AŞAMA 3: Hâlâ eğit → train_loss düşüyor ama val_loss düşmüyor
          → OVERTRAIN sinyali → model "sıkıştı"

AŞAMA 4: Büyüme izni YOK → mikro-mutasyon turnuvası tetikle
          → Katman iç yapılarını dönüştür (A1+A2 mekanizmaları)
          → Val_loss tekrar düştü mü? Düştüyse kabul.

AŞAMA 5: Yeni konfigürasyon yine doldu → tekrar overtrain → tekrar mutasyon

BÜYÜME İZNİ: Ancak N ardışık mikro-mutasyon turnuvası başarısız olursa
             → "İç yapıyı optimize etmekle artık iyileşemiyorum"
             → O ZAMAN tek adım büyüme izni ver
```

**Tetik noktası:** `train_val_gap` belirli eşiği geçtiğinde — "kapasite doldu ama henüz ezberlemedi" anı.

**Büyüme ceza, mikro-evrim ödül.** Model büyümeden önce iç yapısını **sonuna kadar** optimize etmek zorunda.

---

### A4. Veri Çeşitliliği = Mevsim Değişimi (Çevresel Baskı Simülasyonu)

**Problem:** Sabit veri ile eğitim, modeli tek bir "iklime" adapte eder. Gerçek zeka çok ortamlıdır.

**İlham:** Doğadaki türler mevsim değişimleri, buzul çağları, kuraklıklar ile sürekli değişen çevre şartlarına adapte olarak genelleşti.

**Mekanizma:**

```
Dönem 1: Türkçe genel metin → model Türkçe'ye adapte oldu
Dönem 2: İngilizce kod    → önceki adaptasyon yetmiyor → yeni mutasyon
Dönem 3: Uzun bağlam      → gene yetmiyor → yeni mutasyon
Dönem 4: Tekrar Türkçe    → 3 mutasyon geçirmiş model:
          → Önceki Türkçe performansını KORUYOR MU?
          → KORUYORSA → gerçek zeka büyümesi (genelleşme)
          → KORUMUYORSA → catastrophic forgetting → veto
```

Her veri seti değişimi bir **mevsim değişimi.** Model her mevsime adapte olurken önceki mevsimleri unutmamak zorunda. Bu, **genel zekayı** zorla inşa eder — tek bir göreve overfit etmeyi imkansız kılar.

**Selection Engine'deki bucket eval (tr_general, en_general, code, recall, tr_long) bu mekanizmanın doğal altyapısıdır.**

---

### A5. Eleme Turnuvası (Triage) — Daha Fazla Aday, Aynı VRAM

**Problem:** Havuzda 256+ olasılık var ama VRAM sadece tek aday test etmeye yetiyor. K=5 aday × 300 step = 1500 step harcıyoruz.

**Çözüm:** İki aşamalı turnuva:

```
AŞAMA 1 — Hızlı eleme (aynı VRAM, 30 step):
  20 aday → her biri 30 step → bariz çöpü öldür → en iyi 5 hayatta kaldı

AŞAMA 2 — Gerçek probe (aynı VRAM, 300 step):
  5 aday → 300 step tam test → kazanan

TOPLAM: 20×30 + 5×300 = 2100 step (şimdikine yakın)
SONUÇ: 5 yerine 20 aday tarandı. VRAM aynı kaldı.
```

30 step iyiyi bulmak için yetersiz — ama **kötüyü öldürmek** için yeterli. NaN, gradient patlaması, açık regresyon 30 step'te belli olur.

---

### A6. Sürekli Hiperparametre Evrimi (Continuous Evolution)

**Problem:** Mutasyonlar kesikli (discrete): ya Kerple ya RoPE. Arada bir şey yok.

**İlham:** Fizikte parametreler süreklidir. Evrimde de varyasyon kesikli değil, sürekli bir spektrumdur.

**Çözüm:** Her katmana evrimleşebilir sürekli hiperparametre ekle:

```python
# p-RoPE katmanında:
rope_dim_ratio = 0.25    # 0.0 → 1.0 arası evrimleşebilir (şu an 16/64)
rope_base_freq = 10000   # 1000-100000 arası evrimleşebilir

# Kerple katmanında:
barrier_scale = 1.0      # 0.1 - 5.0 arası evrimleşebilir
decay_rate = 0.5         # evrimle ayarlanabilir

# MLA katmanında:
compression_ratio = 4    # kv_lora_rank = dim/N, N evrimleşebilir
```

Bu, 3 katman tipini **sonsuz boyutlu sürekli bir uzaya** açıyor. VRAM maliyeti sıfır.

---

### A7. Gen Duplikasyonu (Crossover) — Başarılı Paternleri Kopyala

**İlham:** Doğadaki en güçlü evrim mekanizmalarından biri: **işe yarayan geni kopyala ve varyasyonla tekrarla.** İnsan genomundaki genlerin ~%5'i gen duplikasyonu ürünüdür.

**Mekanizma:** Eğer evrim belirli bir katman diziliminin (örn. R-M-R paterni) iyi çalıştığını keşfettiyse, o pattern'ı klonlayıp başka bir bölgeye yerleştir:

```
Önce:  [K,K, R,M,R, M,R,M, R,M, K,K]
Sonra: [K,K, R,M,R, R,M,R, R,M, K,K]
              ^^^^^  klonlandı
```

VRAM maliyeti = 1 ekstra katman (minimal). Ama keşfedilen **başarılı pattern** çoğaltılıyor. Hiçbir insan mühendis bu "garip" dizilimi tasarlamazdı — ama seçilim baskısı bulabilir.

---

## BÖLÜM B: UZAK UFUK FİKİRLERİ (Spekülatif)

Bu bölümdeki fikirler, temel sistem olgunlaştıktan çok sonra değerlendirilecek spekülatif konseptler. Evrenin ve biyolojinin mekanizmalarından esinlenir.

---

### B1. Kuantum Süperpozisyonu ve Dekoherans (DARTS Adaptasyonu)

**Ana Fikir:** Mutasyonları ayrı modellerde test etmek yerine, aynı model içine `SuperpositionBlock` olarak ekleyip softmax(α) ağırlıklarıyla eşzamanlı yarıştırmak.

```
Çıktı = softmax(α_1) * O_1(x) + softmax(α_2) * O_2(x) + softmax(α_3) * O_3(x)
```

*   `α` (Alfa) değerleri **Mimari Ağırlıklardır.** Gradient descent ile en iyi bloğun α'sı 1.0'a yaklaşır, diğerleri 0'a düşer.
*   **Dalga Çökmesi (Decoherence):** 300 adımın sonunda `argmax(α)` alınır. Kazanan kalıcı olarak lehimlenir, kaybedenler silinir.
*   **Avantajı:** %80'e varan hız kazanımı. Tüm adaylar aynı forward-backward pass içinde yarışır.

**VRAM uyarısı:** Eşzamanlı N blok VRAM'de yer kaplar. Seed (17.65M) ve Mid (60M) aşamalarında sorun yok. Late (150M+) aşamalarında aday sayısı 2-3 ile sınırlanmalı veya sadece Tier 1 (benzer yapılı) mutasyonlarda kullanılmalı.

**Bilinen risk:** DARTS'ta "α collapse" sorunu — softmax(α) tüm adaylara eşit dağılıp ayrışmayabilir. Çözüm: Gumbel-Softmax trick veya sıcaklık parametresi.

---

### B2. Apoptosis (Hücre Ölümü) ve Enerji Korunumu

**Ana Fikir:** Sistem şu an sadece büyümeyi biliyor. İnsan beyni bebeklikten yetişkinliğe geçerken milyarlarca verimsiz sinapsı yok eder (Synaptic Pruning). Modelimiz de küçülebilmeli.

**Uygulama:**
*   **Ölüm Geni (Kill Gene):** Mutasyon havuzuna `prune_layer` (katman sil) ve `shrink_width` (genişlik daralt) eklenmeli.
*   Bir katmanın `L2 gradient normu` uzun süre eşiğin altında kalırsa, o katman "düşünmüyor" → Ölüm geni hedef alır.
*   **Adaptif eşik:** Sabit eşik model büyüdükçe anlamsızlaşır. L2 norm threshold model ölçeğine göre normalize edilmeli.
*   **Enerji Fitness'ı:** Composite score'a 7. metrik olarak **"Aktif FLOPs / Enerji"** eklenmeli. Model daha az enerji harcayarak aynı başarıyı göstermeye zorlanmalı.

**Junk DNA ile sinerji:** Katman önce dormancy'e alınır (B3). Uzun süre uyandırılamazsa → Apoptosis ile tamamen silinir. Kademeli ölüm.

---

### B3. "Junk DNA" (Atıl Genler / Evrimsel Kış Uykusu)

**Ana Fikir:** Başarısız mutasyonu tamamen silmek (Rollback) yerine, `gate_scalar = 0.0` ile susturup modelde bırakmak. İnsan genomundaki ~%98'lik "junk DNA"nın aslında işlevsel regülasyon bölgeleri içerdiği ENCODE projesiyle (2012) kanıtlandı.

**Uygulama:**
*   **Dormancy:** Turnuvayı kaybeden katmanın çıkışına `gate_scalar = 0.0` çarpanı → FLOPs sıfır, topolojide kalır.
*   **Hedefli uyanış (Radyasyon yerine Epigenetik):** Rastgele "gate_scalar=0.1'e çek" yerine, dormant katmanın hangi veri bucket'ında başarısız olduğunu kaydet. O bucket'ın performansı düşerse dormant katmanı **hedefli** uyandır.
*   **SkyLadder sinerjisi:** seq=512'de işe yaramayan bir MLA inject'i, seq=2048'de harika çalışabilir. Dormancy bu ikinci şansı organik kılar.

**Sınırlamalar:**
*   **Dormant katman sayısı üst sınırı:** Maks 3-4. Daha fazlası VRAM'de ölü ağırlık şişkinliği yaratır.
*   **FIFO politikası:** En eski dormant katman, yeni bir dormancy geldiğinde silinir (Apoptosis).
*   **torch.compile dikkat:** Uyuyan katmanlar topolojide kalır → compiler bunları görür → yeniden derleme tetiklenebilir.

---

### B4. Sıçramalı Evrim (Punctuated Equilibrium) — Kontrollü Versiyon

**Ana Fikir:** Evrim düz bir çizgi değildir. Durgunlukları devasa patlamalar takip eder (Stephen Jay Gould, 1972). Sistem local minimum'a düştüğünde standart problar çıkaramaz.

**Tetikleme:** 5 ardışık `no_op` (hiçbir mutasyonu beğenmeme) = Plato algısı.

**Kontrollü Kambriyen Protokolü (Orijinal fikirdeki LR %300 spike yerine):**

```
Plato algılandığında:
1. LR'yi %50 artır (ılımlı sarsıntı, %300 değil — catastrophic forgetting riski)
2. probe_steps'i 300 → 500'e çıkar (daha uzun gözlem süresi)
3. Tournament sampling'de explore slot'u 1 → 3 yap (çeşitlilik artır)
4. Eğer hâlâ 3 no_op daha gelirse, O ZAMAN tek bir exotic organ dene
5. Tüm bunlar §5 veto sistemi AKTİFKEN yapılsın
```

**Neden kontrollü:** Orijinal "LR %300 + 3 rastgele exotic organ" yaklaşımı, projenin en güçlü yanı olan **disiplinli filtrelemeyi** geçici olarak devre dışı bırakma riski taşır. Küçük modellerde (17.65M) ani LR spike'ı catastrophic forgetting tetikleyebilir — sinir ağlarında ağırlık güncellemesi **geri dönüşümsüz** olabilir (simulated annealing'den farkı: atomlar sadece pozisyon değiştirir, bilgi kaybı yoktur; ağırlıklar ise bilgiyi kodlar).

---

## BÖLÜM C: TASARIM FELSEFESİ

### C1. Neden 3 Katman Tipi Yeterli?

3 kuark → yüzlerce hadron → 118 element → sonsuz molekül → yaşam.

3 katman tipi (Kerple, p-RoPE, MLA) modelin **atomları.** Ama atomların:
*   **Dizilimi** (hangi sırada), 
*   **Kombinasyonu** (hangi iç bileşenlerle — A1),
*   **Bağlantıları** (cross-layer connections — Tier 3),
*   **Oranları** (FFN genişlikleri, hiperparametreler — A6),
*   **Tekrarları** (gen duplikasyonu — A7)

...ile ortaya çıkan sistem, bu bileşenlerin tek başına sahip olması **imkansız olan** özellikler üretebilir. Bu, **emergence** (ortaya çıkış) fenomenidir. Evrim bu kombinatorik uzayı, seçilim baskısı ile tarar.

### C2. Doğadan Farkımız — Neden Daha Verimli Olmalıyız?

| | Doğal Evrim | MindAI Evrimi |
|---|---|---|
| Seçilim baskısı | Hayatta kalma (dolaylı zeka) | **Doğrudan zeka/algılama** |
| Parametre kullanımı | %80+ hayatta kalma organları | **%100 bilişsel görev** |
| Evrim hızı | ~25 yıl/nesil | ~30 dakika/turnuva |
| Ortam değişimi | Rastgele, tahmin edilemez | **Kontrollü, tasarlanmış** (veri müfredatı) |
| Ölçüm | Yok (hayatta kaldı mı?) | **Çok boyutlu** (5 bucket, composite score) |

Doğada insan beyni *"yeterince zeki"* seviyesinde durdu çünkü daha fazla zeka metabolik olarak pahalıydı ve hayatta kalma avantajı azalıyordu. Bizim sistemimizde böyle bir tavan yok — seçilim baskısı **her zaman** daha iyi algılama/tahmin yönünde.

---

## ÖNCELİK SIRASI

Temel sistem (Selection Engine + Tournament) çalışır hale geldiğinde:

| Sıra | Mekanizma | Risk | VRAM Etkisi |
|---|---|---|---|
| 1 | A3: Overtraining baskısı + büyüme kısıtlaması | Düşük | Yok |
| 2 | A1+A2: Atom parçalama + mikro-mutasyonlar | Düşük | Yok |
| 3 | A4: Veri çeşitliliği mevsim değişimi | Düşük | Yok |
| 4 | A5: Eleme turnuvası (triage) | Düşük | Yok |
| 5 | A6: Sürekli hiperparametre evrimi | Düşük | Yok |
| 6 | A7: Gen duplikasyonu | Orta | Minimal |
| 7 | B2: Apoptosis (hücre ölümü) | Orta | Azaltır |
| 8 | B3: Junk DNA (dormancy) | Orta | Minimal |
| 9 | B4: Kontrollü Kambriyen | Yüksek | Yok |
| 10 | B1: DARTS süperpozisyon | Yüksek | Artırır |

---

**Son söz:** Bu doküman "yapılacaklar listesi" değil, **ilham haritasıdır.** Mevcut plan (MASTER_ARCHITECTURE_DECISION.md) bu fikirlerin çok daha basit, disiplinli, ayakları yere basan versiyonunu içerir. Buradaki fikirler ancak temel motor stabil çalıştığında, aşamalı olarak değerlendirilecektir.
