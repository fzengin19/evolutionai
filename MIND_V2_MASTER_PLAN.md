# MindAI v2 — Master Plan (Kuark-Tabanlı Evrimsel Mimari, Sıfırdan)

**Tarih:** 2026-05-11
**Statü:** Tek canonical karar. Bu dokümanı yeni bir klasöre kopyalayan herkesin sıfırdan başlayabilmesi için yazıldı.
**Donanım:** Local AMD RX 6650 XT 8GB (gfx1032, RDNA2)
**Yazılım:** ROCm 7.2 + PyTorch ROCm + FP16 AMP
**Felsefe Kaynağı:** Eski Variant D projesinden çıkarılmış öğrenilmiş dersler + EVOLUTIONARY_HORIZONS A-bölümü Day-1 primitive olarak entegre.

> **Bu doküman nedir, ne değildir?**
>
> - **Nedir:** Yeni projenin niye var olduğunu, hangi problemi çözdüğünü, hangi felsefeyle inşa edileceğini, hangi yapı taşlarına sahip olacağını, klasör/dosya iskeletinin ne işe yarayacağını ve hangi sırayla yapılacağını anlatan tek tutarlı kaynak.
> - **Değildir:** Kod tabanı, hazır implementasyon, kopyala-yapıştır şablonu. Burada hiç kod yoktur. Kararlar prose ile anlatılmıştır; implementasyon detayları ilgili faz başladığında yazılır.
>
> **Kullanım talimatı:** Bu dosya `evolutionai/` klasörünün kökündedir. Klasör başka bir yere taşınabilir; içeriği değişmez. Bu dosyayı baştan sona oku. §3'ten başlayarak fazları sırayla yürüt. Bu plan dışında bir karar verilmez; tartışma çıkarsa bu dosya güncellenir.

---

## 0. Doküman Hiyerarşisi ve Bu Dosyanın Yetkisi

Bu doküman, eski `mindai` projesinin (Variant D) öğrenilmiş tüm derslerini damıttıktan sonra **temiz başlangıç** için yazıldı. Eski proje 12K satır kod, 986 geçen test ve onlarca tartışmalı dokümana sahipti — kod tabanı zaman içinde "çorbaya" döndü, vast.ai bulut maliyeti dayanılmaz oldu. Bu plan, eski projeyi **çöpe atmaz**; ondan **damıtılmış fikirleri** alır ve sıfırdan yeniden yazılacak temiz bir kod tabanı için yol haritası sunar.

İlerideki destek dokümanları (`docs/` altında) iki rol oynar: (1) **`docs/research/`** her faza başlamadan önce literatür taraması, alternatifler, kararsızlık notları ve "şu makaleler/dataset'ler okundu" kayıtları için kullanılır — implementasyon kararları burada damıtılır; (2) **`docs/specs/`** ilgili faz tamamlandığında veya kararlar netleştiğinde, master plandaki kararın algoritmik/matematiksel detay açılımı (formüller, edge case'ler, kalibrasyon parametreleri) yazılır. Bu plan ile destek dokümanı arasında çelişki çıkarsa **bu plan bağlayıcıdır**; destek doküman güncellenir, ters yön değil.

---

## 1. Felsefi Tez: Üç Kuarktan Bilince

### 1.1 Temel Analoji — Az Yapıtaşı, Çok Kombinasyon

Doğada gözlemlenebilir maddenin neredeyse tamamı sadece üç çeşit kuarktan (up, down, strange) oluşur. Bu üç parçacığın birleşimlerinden yüzlerce farklı hadron, 118 element, milyarlarca molekül ve sonuçta hayatın kendisi çıkar. Karmaşıklık artışı **yeni parçacıklar icat etmekten** değil, **mevcut parçacıkların bağımsız eksenlerde kombinasyonundan** doğar.

Bu proje aynı tezi yapay zekâya uygular. Klasik transformer bloğu **monolitik** bir tasarımdır: bir blok = sabit bir reçete. Bu plan, transformer bloğunu **bağımsız eksenlere** ayırır ve her ekseni ayrı evrimleştirir. Sonuç: az sayıda yapı taşı + bağımsız eksenlerde kombinasyon = devasa keşif uzayı, **sıfır ekstra parametre maliyeti** ile.

### 1.2 Beş Bağımsız Eksen ve 1024 Katman Tipi

Her transformer bloğu beş bağımsız "kuark" eksenini birleştirir:

1. **Pozisyon kodlama** ekseni (örnek seçenekler: Kerple, RoPE, MLA-lite latent, NoPE).
2. **Dikkat mekanizması** ekseni (örnek seçenekler: Softmax, ReLU², Differential, Sigmoid).
3. **FFN tipi** ekseni (örnek seçenekler: SwiGLU, GeGLU, vanilla MLP+ReLU, ReLU²-FFN).
4. **Normalizasyon yerleşimi** ekseni (örnek seçenekler: Pre-RMSNorm, Post-RMSNorm, Sandwich, DeepNorm).
5. **Katmanlar-arası bağlantı** ekseni (hiç yok, tek atlama, çoklu atlama, hiper-bağlantı).

Her eksende 4 seçenek olduğunda 4×4×4×4×4 = **1024 farklı katman konfigürasyonu** elde edilir. Hepsi parametre nötrdür ya da hafif farklıdır — mutasyonlar atom-takası şeklindedir. Evrim, bu 1024 boyutlu uzayda **seçilim baskısı** altında bilinçli kombinasyonları keşfeder.

### 1.3 Doğadan Daha Verimli — %100 Bilişsel Bütçe

Doğal evrim, bir bireyin parametrelerinin tahminen %80'ini hayatta kalma organlarına (sindirim, üreme, bağışıklık, motor kontrol) harcar. MindAI'da bu yük yoktur: **parametrelerin tamamı bilişsel göreve** gider. Selection baskısı doğrudan dil modelleme kalitesine bağlıdır, dolaylı hayatta kalma istatistiklerine değil. Ortam değişimi rastgele değil, **veri çeşitliliği ile kontrollü olarak** simüle edilir (A4: mevsim rotasyonu). Bu üç nedenle, yeterli zaman ve disiplinli seçilimle, biyolojiden teorik olarak çok daha verimli bir bilişsel sisteme ulaşmak mümkün olmalıdır.

### 1.4 Beş Felsefi İlke (Day-1'den İtibaren Bağlayıcı)

1. **Aşırı küçük seed.** Generation 0 minimaldir (yaklaşık 4.20 milyon parametre — embedding payı yüksek çünkü mevcut tokenizer vocab=26112). Tüm karmaşıklık evrimle gelir. Önceki projenin 17.65 milyon parametreli "hibrit" başlangıcı bilinçli olarak reddedildi: o seed çok karmaşık, çok yüksek bir baz çizgisinden başlıyordu ve mutasyonların ne kadar fark yarattığını ölçmek zordu.
2. **Mutasyon havuzu sınırsız açıktır.** Bir mutasyon türü implement edildiği anda havuza girer; "şu kadar bekle, şu kadar kazan, sonra açılır" gibi yapay kapılar **yoktur**. Seçilim baskısının kendisi (composite `ppg` + Pareto + bootstrap CI + hard veto) tek filtredir. Atom-takası VRAM nötr olduğu için doğal olarak baskın çıkar; büyütme aksiyonları pahalı oldukları için `ppg` metriği tarafından doğal olarak cezalandırılır. Disiplin **dışarıdan dayatılmaz, içeriden — seçilim engine'inden — gelir**.
3. **Selection engine tek otoritedir.** "En çok kalite getiren" değil, **"parametre başına tüm metriklerde istikrarlı gelişim getiren"** kazanır. Tek metrikte üstünlük asla yetmez (Pareto: 6 metrikten en az 4'ünde no_op'u dövmek şart). Gürültü kararını bootstrap CI engeller. Aşırı bir mutasyon tipinin spam'lenmesini anti-stagnation penalty önler. Engine'in kararının üstüne meta-kontrolör eklemek **güvensizlik itirafıdır**; eklemiyoruz.
4. **Veri mevsimleri (A4) ve SkyLadder curriculum'dur, gate değil.** Bucket bazlı eval (TR genel/uzun, EN, kod, recall) catastrophic forgetting'e karşı genel zekayı zorlar. SkyLadder sekans ramp'ı buffer yeniden tahsisi gerektiren fiziksel bir geçiş — plato + commit sayısı ile tetiklenir. İkisi de mutasyon havuzunu kısıtlamaz; eğitim ortamını çeşitlendirir.
5. **MSG zırhı zorunlu.** Her mutasyon `mask=0` ile başlatılır; ana modelin çıktısı milimetre bile kaymaz. Bu kural istisnasızdır. Yeni gen ancak ramp süresince adım adım uyanır. Bu fiziksel güvenliktir (gradient şoku önler), evrimsel kısıt değildir.

### 1.5 Variant D'den Damıtılmış Dersler (Niçin Sıfırdan Başlıyoruz)

Eski proje şunları **doğru** yaptı ve buradan taşınır: MSG zırhı, 6-state engine state-machine, selection engine pipeline (hard veto + composite z-score + Pareto + bootstrap CI), slow-onset rollback watchdog, adaptive K kontrolörü, throughput budget kontrolörü, anti-stagnation çeşitlilik mekanizması, tournament freeze (kontrol deneyi), per-layer signal collection, SkyLadder seq ramp.

Eski proje şunlarda **takıldı**, bunlardan kaçınılacak: tek dosyada 2900 satırlık monolit web-server, geçici/yedek/eski dosya birikimleri (`_backup_*.py`, `_v2.py` izleri), seed mimarisinin Day-0'da gereksiz karmaşık olması, üç farklı doküman setinin (Master + Vision + Tech) birbirini onaylamak yerine birbiriyle çelişmesi, bulut altyapısına bağımlılık (Vast.ai komut dosyaları), BF16 varsayımı (RDNA2'de yok), büyüme aksiyonlarının her zaman açık olması.

---

## 2. Donanım ve Yazılım Profili

### 2.1 GPU: AMD RX 6650 XT

Bu GPU RDNA2 mimarisinde (Navi 23, ISA `gfx1032`), 8 GB GDDR6 belleğe ve 280 GB/s bant genişliğine sahip. FP32'de yaklaşık 10.8 TFLOPS, FP16'da yaklaşık 21.6 TFLOPS sunar. **BF16 desteği yoktur** (BF16 RDNA3+ için var). Tensor/matrix core'lar yoktur (WMMA RDNA3+ için var). FlashAttention'ın ROCm portu çoğunlukla CDNA odaklı; RDNA2'de PyTorch SDPA'nın `efficient_attention` backend'i güvenli kabul edilir, `flash` backend kullanılmaz.

ROCm uyumluluk dipnotu: bazı ROCm sürümleri RX 6650 XT'yi "resmi desteklenenler" listesine almaz; `HSA_OVERRIDE_GFX_VERSION=10.3.0` çevre değişkeni (GPU'yu `gfx1030` olarak göstermek) çoğu workload'u koşturur. ROCm 7.2 `gfx1032`'yi native tanırsa bu override gereksiz olur; tanımazsa zorunludur.

### 2.2 Yazılım Yığını

İşletim sistemi CachyOS (Arch-tabanlı), kernel 7.0.5 veya üzeri. ROCm 7.2 `/opt/rocm` altına kurulur. Python 3.11 veya 3.12 (venv ile). PyTorch nightly ROCm 7.2 wheel; bulunmazsa ROCm 6.3 fallback genelde forward-compat çalışır. Mixed precision **FP16 + GradScaler** zorunludur; BF16 hiçbir koşulda kullanılmaz.

### 2.3 Bilinen Kısıtlamalar ve Davranış Kuralları

- **8 GB sert tavan.** Model parametreleri + gradyan + optimizer state + activation toplamı 7.5 GB'ın altında tutulur; 0.5 GB sistem/Xorg/buffer için ayrılır.
- **FP16 loss scaling zorunlu.** Dinamik GradScaler kullanılır. NaN/Inf veto'ları FP16 underflow için ekstra hassas olmalı — eski projenin BF16 default'una göre bu noktada eşikler yeniden ayarlanır.
- **SDPA backend.** `efficient_attention` default. `flash` backend RDNA2'de güvensiz; math fallback'i kabul edilir.
- **Bellek fragmentasyonu.** `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` denenir; tournament resümünde `empty_cache()` çağrılır.
- **TunableOp.** `PYTORCH_TUNABLEOP_ENABLED=1` ile ROCm autotune açılır — ilk run yavaş, sonraki run'lar hızlı. CI'da kapalı, prod'da açık.

---

## 3. Sıfırdan Ortam Kurulumu

PC formatlanmıştır; Python ve ROCm sıfırdan kurulacak. Aşağıdaki adımlar sıraya bağlıdır.

**Adım 1 — Sistem güncel.** Önce `pacman -Syu` ile sistem güncellenir.

**Adım 2 — Geliştirme temelleri.** `base-devel`, `git`, `python`, `python-pip`, `python-virtualenv`, `cmake`, `ninja`, `gcc`, `clang`, `lld`, `curl`, `wget`, `unzip` kurulur.

**Adım 3 — ROCm 7.2.** Arch resmi reposunda varsa: `rocm-hip-runtime`, `rocm-hip-sdk`, `rocminfo`, `rocm-smi-lib`, `rocm-cmake`, `hip-runtime-amd`, `hipblaslt`, `rccl`, `miopen-hip`, `rocblas`, `rocsolver` paketleri kurulur. Yoksa AUR üzerinden `rocm-meta-7.2` veya benzeri meta paket aranır.

**Adım 4 — ROCm doğrulama.** `rocminfo` çıktısı incelenir; `gfx1032` agent satırının görünür olması beklenir. Görünmüyorsa `HSA_OVERRIDE_GFX_VERSION=10.3.0` çevre değişkeni gerekir. `rocm-smi` ile GPU listelenir. Kullanıcı `render` ve `video` gruplarına eklenir, yeniden login yapılır.

**Adım 5 — Proje klasörü ve venv.** `evolutionai/` klasörü (bu plan ve iskelet onun içinde) hedef konuma taşınmışsa içinde, taşınmamışsa olduğu yerde kalsın. İçinde `.venv` adlı venv kurulur. `pip`, `setuptools`, `wheel` güncellenir.

**Adım 6 — PyTorch ROCm.** Tercih edilen: nightly ROCm 7.2 wheel (`download.pytorch.org/whl/nightly/rocm7.2`). Bu wheel yoksa stable ROCm 6.3 (`download.pytorch.org/whl/rocm6.3`) forward-compat olarak kullanılır.

**Adım 7 — Bağımlılıklar.** `numpy<2`, `tqdm`, `pyyaml`, `pytest`, `pytest-asyncio`, `fastapi`, `uvicorn[standard]`, `websockets`, `tokenizers` (HuggingFace, mevcut Unigram tokenizer'ı yükler), `transformers` (PreTrainedTokenizerFast wrapper için), `datasets`, `huggingface-hub`, `safetensors`, `psutil`, `rich`, `python-dotenv`. Bir `requirements.txt` dosyasında listelenir ve venv'e yüklenir.

**Adım 8 — `.env` dosyası.** Şablonu `evolutionai/.env.example`'da. ROCm tarafı: `HSA_OVERRIDE_GFX_VERSION=10.3.0` (gerekiyorsa), `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `HIP_VISIBLE_DEVICES=0`, `PYTORCH_TUNABLEOP_ENABLED=1`. Proje tarafı (`EVOL_*` prefix'i): `EVOL_DEVICE=cuda`, `EVOL_AMP_DTYPE=fp16`, `EVOL_DATA_DIR`, `EVOL_CHECKPOINT_DIR`, `EVOL_LOG_DIR`, `EVOL_LOG_LEVEL`, `EVOL_RUN_NAME`.

**Adım 9 — Smoke test.** `scripts/verify_rocm.py` (Faz 0'da yazılır) şunları doğrular: `torch.cuda.is_available()` True, GPU adı ve VRAM görünüyor, FP16 matmul NaN üretmiyor, GradScaler oluşturulabiliyor, SDPA causal çağrısı geçiyor. Bu beş kontrol geçmeden Faz 1'e geçilmez.

**Adım 10 — Repo iskelet.** §11'deki klasör/dosya ağacı oluşturulur (henüz içleri boş olabilir). `pyproject.toml` ve `.gitignore` yazılır. `git init`, ilk commit yapılır.

**Faz 0 çıkış kriterleri:** `rocminfo gfx1032` görüyor (ya da override aktif), `torch.cuda.is_available()` True, smoke test geçiyor, klasör ağacı kuruldu, `pytest --version` çalışıyor, ilk git commit atıldı.

---

## 4. V0 Seed Mimarisi (Genesis Cell)

### 4.1 Tasarım İlkesi — "Aşırı Sade, Aşırı Hızlı, Tek Tip"

Variant D seed'i 17.65 milyon parametre, 12 katman, hibrit pozisyon dizilimi (4 Kerple + 4 RoPE + 4 MLA) ile **çok karmaşık** başladı. Buradaki sorun: yüksek baz çizgisi, mutasyonların etkisini gizler. Yeni seed felsefesi tam terstir.

V0 seed yaklaşık **4.20 milyon parametreden** oluşur, 4 katman, embedding boyutu 128, vocab 26112 (mevcut Unigram tokenizer'dan, bkz. §8.3), head sayısı 4 (head_dim = 32). Tüm 4 katman aynı kuark konfigürasyonunu paylaşır: Kerple pozisyon + Softmax dikkat + SwiGLU FFN + Pre-RMSNorm. MTP yoktur, GQA yoktur, cross-layer bağlantı yoktur. Maksimum sekans uzunluğu 256'dır (SkyLadder ile 2048'e ramp olacak). Embedding-lm_head paylaşımlıdır (tied) — bu seçim kritik; tied olmasa embedding maliyeti iki katına çıkardı (+3.34 M).

**Niye bu kadar küçük:** RX 6650 XT'nin 8 GB FP16'sında batch=64, seq=256 ile çalıştırılırsa VRAM kullanımı toplam param + grad + optimizer state + activation tahminen 250 MB civarındadır — yani 8 GB'ın yaklaşık %3'ü. Bu, evrim için **devasa bir büyüme alanı** bırakır: model ileride 80-100M parametreye kadar büyüyebilir, batch düşürülmek zorunda kalınmaz.

**Niye tek tip:** 1024 kuark konfigürasyonunun çeşitliliği **Day-0'da paketlenmez**, **Day-N'de evrimle keşfedilir**. Tek tip seed, mutasyonların ne ürettiğini ölçmeyi kolaylaştırır — baz çizgisi temizdir.

### 4.2 V0 Parametre Bütçesi

| Bileşen | Hesap | Parametre |
|---|---|---|
| Token embedding (tied) | 26112 × 128 | **3.34 M** |
| 4 × blok, attention Q/K/V/O | 4 × 4 × (128 × 128) | 0.26 M |
| 4 × blok, SwiGLU FFN | 4 × 3 × (128 × 384) | 0.59 M |
| 4 × blok, normalizasyon + Kerple bias | 4 × ~264 | ~0.001 M |
| Final RMSNorm | 128 | ~0 |
| lm_head | tied — ekstra yok | 0 |
| **Toplam** | | **~4.20 M** |

Embedding payı: **%79.5** — küçük modelin doğal embedding-heavy regime'i. Blok payı: %20.5. Faz 1 çıkış kriteri: gerçek param sayısı bu hesabın ±%5'i içinde olmalı. Mevcut tokenizer'ın efektif vocab boyutu 25591 + 761 special = 26352; pratikte 128-aligned 26112 değeri Variant D'den miras olarak kullanılır (config'de `pad_to_multiple_of=128`).

### 4.3 V0 Eğitim Hedefi

İlk 5000 adımda val_loss monoton düşmeli; throughput FP16, batch=64, seq=256 için saniye başına en az 5000 token olmalı; NaN/Inf hiç görülmemeli; greedy generation "anlamsız ama formatlı" olmalı (kelime salatası kabul, sembol-spam değil). Bu seviyeye ulaşılırsa V0 hazır demektir, ilk tournament tetiklenebilir.

---

## 5. Kuark Sistemi: Yapı Taşları ve Eksenler

Her transformer bloğu, beş bağımsız eksenden seçim yapan bir konfigürasyondur. Mutasyonlar bir eksende seçeneği değiştirir; ana model boyutu (param sayısı) sabit kalır veya çok hafif değişir. Bu, doğanın "atom-swap" yaklaşımıdır.

### 5.1 Pozisyon Ekseni

Dört seçenek: **Kerple** (öğrenilebilir uzaklık biası, length extrapolation iyi, head başına 2 parametre), **RoPE** (klasik rotary, parametre eklemez), **MLA-lite latent** (DeepSeek V3 ilhamlı düşük-rank latent KV; küçük ek parametre maliyetiyle KV cache compression sağlar; uzun bağlamda kazançlı), **NoPE** (pozisyon yok, salt anlamsal; bazı küçük modellerde sürpriz iyi).

### 5.2 Dikkat Ekseni

Dört seçenek: **Softmax** (kanonik), **ReLU²** (squared ReLU, doğal seyrek attention, hız avantajı), **Differential** (iki softmax başının farkı, halüsinasyon azaltır — Ye et al. 2024 ICLR 2025), **Sigmoid** (linear-comp niş, küçük modelde sonuç değişken).

### 5.3 FFN Ekseni

Dört seçenek: **SwiGLU** (Llama default), **GeGLU** (GELU varyantı), **vanilla MLP+ReLU** (klasik baseline), **ReLU²-FFN** (squared ReLU activation).

### 5.4 Normalizasyon Ekseni

Dört seçenek: **Pre-RMSNorm** (Llama default; gradient stabilitesi), **Post-RMSNorm** (eski transformer tarzı), **Sandwich** (hem pre hem post), **DeepNorm** (çok derin ağlar için ölçekli).

### 5.5 Katmanlar-Arası Bağlantı Ekseni

V0 seed başlangıç değeri `xconn.none` (saf sequential). Bu eksenin **mutasyon havuzu kapısı yoktur**: ilgili modül (`mind/model/cross_layer.py`, Faz 11) implement edildiği andan itibaren Day-1 mantığıyla havuzda yer alır. Ek bekleme/sayaç koşulu yok; seçilim engine'i kazançlı bulursa kullanır, bulmazsa kullanmaz.

Dört seçenek: **none** (saf sequential, V0 default), **single skip** (tek learned projeksiyon + sigmoid kapı), **multi skip** (çoklu kaynak, entropy heuristic ile seçim), **hyper-connection** (manifold-constrained, DeepSeek V4 mHC-lite). Bu eksen, projenin Variant D'nin Tier 3'üne karşılık gelir ve **DeepSeek V4 mHC'sini sıfırdan evrimle keşfetmesini** mümkün kılar.

### 5.6 Atom-Takası Mutasyon Şeması (A1 — Day-1 Birincil)

Bir mutasyon eylemi, sadece bir katmanda bir eksende bir seçeneği değiştirir. Eylemler şu mantıkla adlandırılır: `<katman_indeksi>.<eksen>.<eski_seçenek>_to_<yeni_seçenek>`. Her atom-takasının özellikleri:
- VRAM artmaz (ya parametre aynı kalır, ya çok hafif değişir; MSG mask=0 ile başlatıldığı için aktif etkisi sıfırdır).
- Probe süresi kısadır (30–50 step yeterli, radikal değil).
- Tournament'ta diğer atom-takalarla doğrudan yarışır.

### 5.7 Lansman Günü Mutasyon Havuzu Hesabı

Faz 6 (lansman) tamamlandığında havuzda hangi mutasyonlar olacak: V0'da 4 katman var. Atom-takası (Faz 4'te implement edildi) hesabı: Pozisyon ekseninde her katman için 3 alternatif × 4 katman = 12 swap. Dikkat ekseninde 12. FFN ekseninde 12. Norm ekseninde 12. Cross-layer ekseninde (Faz 11'de implement edilecek) lansmanda **henüz yok**. Toplam **lansman günü 48 atom-swap aksiyonu**, hepsi VRAM nötr. Sonraki fazlarda (10 — micro/dup/derinlik, 11 — topoloji, 12 — genişlik, 15 — B-bölümü) yeni mutasyon türleri implement edildikçe havuz büyür; her ekleme **kapısız** olur — implement = havuzda, ek bekleme/sayaç/eşik yok.

---

## 6. Mutasyon Hiyerarşisi

**İnvariant (en kritik kural):** Bir mutasyonun mutasyon havuzuna girme şartı **tek**tir: **kodu yazılmış olmak**. Başka koşul yok — ek bekleme, kazanım sayacı, plato algısı, "iç optimizasyon tamamlansın" gibi yapay kapılar **yoktur**. Implement = havuzda. Seçilim engine (Pareto + bootstrap CI + `ppg` + hard veto + anti-stagnation) tek filtredir; ek meta-kontrolör eklemiyoruz çünkü bu engine'e güvensizliğin itirafı olur.

Mutasyonlar fonksiyonel niteliklerine göre yedi seviyede sınıflandırılır — bu sınıflandırma yalnızca **VRAM etkisi ve tipik probe süresini öngörmek** için kullanılır, havuza giriş kapısı değildir:

| Seviye | Tip | VRAM Etkisi | Tipik Probe Süresi | İmplementasyon Fazı |
|---|---|---|---|---|
| L0 | Atom-takası (A1) | 0 | 30–50 step | Faz 4 |
| L1 | Sürekli hiperparam (A6, `micro.py`) | 0 | 30–50 | Faz 10 |
| L2 | Gen duplikasyonu (A7) | +1 katman | 100–150 | Faz 10 |
| L3 | Makro derinlik büyütme | +1 katman | 300 | Faz 10 |
| L4 | Topoloji (cross-layer) | minimal | 200 | Faz 11 |
| L5 | Genişlik (Net2WiderNet) | büyük | 300 | Faz 12 |
| L6 | Apoptosis (B2: prune) | -1 katman | 200 | Faz 15 |
| L7 | Punctuated equilibrium (B4) | değişken | 500 | Faz 15 |

Her satırın "implementasyon fazı" kolonundaki faz **tamamlandığı an** ilgili mutasyon havuza girer. Lansmanda (Faz 6 sonu) yalnız L0 aktif (48 atom-swap aksiyonu — bkz. §5.7). Faz 10 sonrası L1/L2/L3 aktif (sürekli hiperparam + gen dup + derinlik). Faz 11 sonrası L4 (cross-layer topoloji). Faz 12 sonrası L5 (genişlik). Faz 15 sonrası L6 ve L7. Hiçbir aşamada "model yeterince olgunlaşmadı, henüz değil" gibi ekstra koşul yok.

### 6.1 Mutasyon Dispatcher Akışı (Yüksek Seviyeli)

Engine STEADY durumundayken cooldown bittiğinde EVALUATING'e geçer. Sinyal toplayıcı per-layer entropy / saturation / gradient norm verilerini hazırlar. Mutasyon havuzu **olduğu gibi** sampler'a sunulur — havuza filtre uygulanmaz, sadece anti-stagnation çeşitlilik düzeltmesi (aynı tipte ardışık 3 kazanım sonrası -0.5 penalty) ve blacklist (watchdog tarafından eklenmiş geçici aksiyonlar) uygulanır. Sampler 1 no_op + 2 exploit + 1 explore + 1 stochastic karışımıyla aday üretir (toplam 5 aday — adaptive K ile 4-6 arası). Tournament freeze devreye girer (LR, batch, seq, RNG seed sabitlenir). Her aday için probe çalıştırılır, bucket eval yapılır, sinyaller toplanır. Selection engine pipeline çalışır: ucuzdan pahalıya hard veto'lar, 6-metrik composite z-score (özellikle `ppg` parametre başına performans), Pareto bucket koruması (6 metriğin en az 4'ünde no_op'u dövmek şart), bootstrap CI no_op overlap kontrolü. Kazanan varsa COMMIT: mask=0'dan 1'e ramp, MTP rewarmup (varsa), engine SETTLING'e geçer. Freeze serbest bırakılır.

---

## 7. Selection Engine (Battle-Tested Pattern, Variant D'den Damıtılır)

Variant D'nin 986 testle pişmiş selection engine pipeline'ı, yeni projenin temel evrim motorudur. Yeniden yazılır (kod kopyalanmaz); sadece şu iki noktada uyarlanır:
- Kuark mutasyon namespace'iyle uyumlu olur (eylem adlandırma şeması §5.6).
- A5 triage (2-stage) tournament'ın opsiyonel bir varyantı olarak yazılır (havuz kapısı değil; Faz 14, runtime'da aç/kapa).

**Selection engine evrimin tek otoritesidir** (§1.4 ilke #3): havuz filtresi yok, growth lock yok, meta-kontrolör yok. Hard veto + composite z-score (özellikle `ppg`) + Pareto + bootstrap CI + anti-stagnation = bütün filtreleme bu.

### 7.1 Hard Veto Listesi (Ucuzdan Pahalıya Sıralanır)

Probe sırasında anlık (probe yarıda kesilir):
1. NaN veya Inf — gradient ya da loss değerinde.
2. **OOM** (FP16 8 GB'da daha sık olabilir, eşiği konservatif tut).
3. `grad_norm_p99 > 5× no_op_grad_norm_p99` — gradient patlaması.

Probe bitince, composite skor hesaplanmadan önce:
4. Ortalama bucket val_loss, pre-event val_loss'tan kötü.
5. En kötü bucket'ın delta'sı +0.05 nat'tan fazla — Pareto bucket koruması.
6. Train/val açıklık, no_op aralığının iki katından fazla — overfit veto.

### 7.2 Altı Metrik Composite Z-Score

Her aday için bu altı metrik z-score'a normalize edilir ve aşağıdaki ağırlıklarla bir composite skor oluşturulur:
- `loss_mean` (0.30): toplam kalite.
- `loss_worst` (0.20): en zayıf bucket — Pareto koruması.
- `loss_var` (0.15): probe içi stabilite.
- `grad_stable` (0.15): gradient gürültüsü.
- `ppg` (0.15): parametre başına performans (loss/param).
- `ppt` (0.05): zaman başına performans (loss/wall_clock).

### 7.3 Margin, Pareto, Bootstrap CI

Kazanan adayın composite skoru, ikinci en iyi adaydan **anlamlı margin** ile öne çıkmalı: `sig_margin = max(0.5, 0.5 × std(composite_per_candidate))`. Buna ek olarak Pareto stability: 6 metrik içinde en az 4'ünde no_op'a karşı üstün olmalı. Bootstrap %95 güven aralığı no_op ile **örtüşmemeli** (deterministic seed, 1000 resample). Tek bir metriğin üstünlüğü asla yeterli değildir.

### 7.4 Anti-Stagnation Çeşitlilik

Aynı tipte mutasyon (örn. aynı eksende aynı seçeneğe geçiş) ardışık 3 kez kazanırsa, sonraki turnuvada bu tipe **-0.5 penalty** uygulanır. Az denenmiş tip için, 10 turnuvada bir **+0.3 explore bonus** verilir. Bu, selection engine içinde yer alan **tek çeşitlilik mekanizmasıdır** — havuz filtresi değildir, sadece skor düzeltmesidir. Aday yine de kazanırsa kabul edilir; sadece skoru biraz aşağı çekilir, geriye kalan adaylar arasından düşürülmüş skoruyla yarışır.

### 7.5 A5 Triage — 2-Stage Tournament (V1'de Opsiyonel)

V0'da tek aşamalı tournament: 5 aday × 300 step. Sistem stabilleştikten sonra (yaklaşık 50. turnuvadan itibaren) opsiyonel olarak iki aşamalı geçilebilir: **Stage 1** — 20 aday × 30 step, sadece veto eleyici (NaN, OOM, açık regresyon). **Stage 2** — kalan 5 aday × 300 step, gerçek tournament. Toplam probe overhead yaklaşık %21 olur, throughput budget kontrolörüyle uyumlu kalır. VRAM sequential olduğundan değişmez. Avantaj: aynı VRAM bütçesinde 4 kat geniş tarama, kötü adaylar ucuza ölür.

### 7.6 Tournament Çıktısı

Her tournament sonunda her aday için bir kayıt JSONL formatında `arena_log.jsonl`'a yazılır. Kayıt şu alanları içerir: tournament id, aksiyon adı, veto sebebi (varsa), bucket bazlı val_loss sözlüğü, probe boyunca loss eval noktaları, gradient norm geçmişi, parametre delta'sı (milyon cinsinden — atom-swap için 0), wall clock süre, composite skor, metrik z-score sözlüğü, Pareto dominansı, çeşitlilik penalty/bonus, bootstrap CI, CI overlap durumu. Offline analiz ve ileride composite ağırlık tuning için bu log korunur.

---

## 8. A4 Veri Mevsimleri ve Bucket Eval

### 8.1 Eval Bucket'ları

V0'da 2 bucket başlar, evrimle 5'e büyür:
- **Türkçe genel** (V0'dan itibaren, en az 1000 örnek): genel metin, gazete/wiki/blog karışımı.
- **İngilizce genel** (V0'dan itibaren, en az 1000): wikipedia/blog İngilizce.
- **Türkçe uzun bağlam** (SkyLadder L1 sonrası, en az 500): >1024 token uzunluğunda makaleler, kitap parçaları.
- **Kod** (Faz 11 sonrası, en az 500): TheStack-1.0'dan küçük subset.
- **Recall** (Faz 11 sonrası, en az 500): kısa factual sorular ve sentetik Needle-in-a-Haystack benchmark.

Her turnuva aynı held-out slice'ı kullanır. Bucket loss'ları `tournament_result`'a sözlük olarak yazılır.

### 8.2 Veri Müfredatı (Curriculum)

- Faz 1 (warmup, 0 → 5K step): %100 Türkçe genel — stabil ramp.
- Faz 2 (bilingual, 5K → 30K): %70 Türkçe + %30 İngilizce — bilingual baz.
- Faz 3 (mevsim, 30K → ∞): bucket bazlı, A4 mevsim rotasyonu.

A4 mevsim rotasyonu: her 10K step'te dominant bucket değişir; sıra `tr_general → en_general → tr_long → code → recall → tekrar`. Tournament bucket-eval ile model genel zekayı korumak zorundadır. Catastrophic forgetting şu kural ile veto edilir: en kötü bucket delta'sı +0.05 nat'tan fazla.

### 8.3 Tokenizer Kararı

**Tokenizer SIFIRDAN EĞİTİLMEZ. Mevcut Unigram tokenizer korunur ve kullanılır.**

**Kaynak:** Hugging Face üzerinde `fzengin18/multrenizer` (Variant D'nin de kullandığı tokenizer). Yerel kopyası `evolutionai/tokenizer/v2/` klasöründe iskeletle birlikte gelir (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`).

**Özellikleri:**
- **Tip:** Unigram (BPE değil) — `tokenizers` kütüphanesinin `Tokenizer.from_file` API'siyle yüklenebilir, HuggingFace `PreTrainedTokenizerFast` ile wrap edilir.
- **Vocab:** 25,591 model token + 761 added special = 26,352 efektif. Model config'inde 128-aligned olarak `vocab_size=26112` kullanılır (Variant D mirası; `pad_to_multiple_of=128`).
- **Special tokens (zengin):** `<s>`, `</s>`, `<unk>`, `<pad>`, chat (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, `<|sep|>`), reasoning (`<think>`, `</think>`, `<|step|>`, `<|reflection|>`), tool calling (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`), code/FIM (`<|code|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`), dil etiketi (`<|tr|>`, `<|en|>`), bağlam (`<|context|>`).
- **Chat template:** `chat_template.jinja` ile sistem/kullanıcı/asistan rolleri hazır; inference fazında doğrudan kullanılır.

**Gerekçe:** Tokenizer eğitimi pahalı bir adım (corpus indirme + temizleme + Unigram training); zaten kanıtlanmış ve genişletilmiş bir tokenizer varken sıfırdan başlamak değer üretmez. Vocab=26112 V0'da embedding'i 3.34 M yapar; toplam 4.20 M parametre içinde **%79.5** embedding payı — yüksek ama yönetilebilir (FP16 8 GB'da hiçbir endişe yok). V2'de width-grow ile dim=192/256'ya çıkıldığında embedding payı doğal olarak %50'lere iner.

**V0 implementasyonu:** `mind/data/tokenizer.py` HuggingFace `PreTrainedTokenizerFast`'i `tokenizer/v2/` yolundan yükler; encode/decode round-trip testi Faz 2'de yapılır. Sıfır eğitim, sadece load + smoke.

### 8.4 Corpus Kaynakları (V0 İlk Run İçin)

Türkçe genel: mC4-TR filtered subset, yaklaşık 500 M token, kalite filtresi sonrası. İngilizce genel: OSCAR-EN filtered, yaklaşık 200 M token. Toplam V0 corpus yaklaşık **700 M token** — V0'ın ilk 5K-50K adımı için fazlasıyla yeterli. Türkçe uzun bağlam (Faz 11+): Wikipedia-TR uzun makaleler, kitap chunks. Kod (Faz 11+): TheStack-1.0 küçük subset. Recall (Faz 11+): sentetik NIAH + factual QA.

Tokenizer training adımı **yoktur** (§8.3): corpus doğrudan mevcut tokenizer ile encode edilip memmap binary'lere yazılır.

---

## 9. Slow-Onset Rollback Watchdog

Variant D'den taşınan davranış: bir commit'in pozitif probe sonucuna rağmen sonradan modeli bozması ihtimaline karşı süpriz savunma katmanı. Mantık şu şekilde işler:

Bir commit gerçekleştikten sonra 8000 adımlık bir izleme penceresi açılır. Bu pencere içinde rolling val_loss izlenir. Eğer rolling val_loss commit öncesi seviyeden 1.05× yüksek bir noktada 3 ardışık eval round boyunca kalırsa, watchdog tetiklenir. Tetiklendiğinde: engine commit öncesi checkpoint'e rollback yapar, ilgili mutasyon aksiyonu 20000 adımlık bir blacklist TTL'ine eklenir (havuzdan geçici çıkarılır), 10000 adımlık post-rollback cooldown başlatılır (yeni tournament açılmaz). Bu üç parametre — pencere, eşik, blacklist süresi — projenin ilk run'ında kalibre edilebilir; ama davranışın kendisi değişmez.

---

## 10. SkyLadder Sekans Uzunluğu Ramp'ı

V0 max_seq_len=256 ile başlar. Dört seviyede artar: L0=256 (V0 başlangıç), L1=512 (L0 plato + 5 commit sonrası), L2=1024 (L1 plato + 5 commit sonrası), L3=2048 (L2 plato + uzun-bağlam darboğaz sinyali sonrası). Sekans ramp'ı **tournament aktifken kesinlikle tetiklenmez**; freeze ile çakışma önlenir. Ramp tetiklendiğinde Kerple bias, attention buffer, pozisyon buffer'ları ilgili modüllerde yeniden tahsis edilir. Bu, eski projenin `reallocate_buffers` pattern'idir.

---

## 11. Proje Klasör/Dosya Yapısı

Aşağıdaki ağaç, kod yazılmadan önce oluşturulması gereken iskelettir. Her dosya/klasörün satır altı açıklaması yazıyladır; içine kod konmaz, sadece sorumluluğu belirtilir.

```
evolutionai/
├── README.md
├── MIND_V2_MASTER_PLAN.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
│
├── docs/
│   ├── research/
│   │   ├── README.md
│   │   ├── faz01_v0_seed_research.md
│   │   ├── faz02_tokenizer_research.md
│   │   ├── faz03_training_engine_research.md
│   │   ├── faz04_msg_atom_swap_research.md
│   │   ├── faz05_selection_engine_research.md
│   │   ├── faz06_engine_state_machine_research.md
│   │   └── (sonraki fazlar için faz başlangıcında türetilir)
│   ├── specs/
│   │   ├── README.md
│   │   ├── ENVIRONMENT_SETUP.md
│   │   ├── DATA_CURRICULUM.md
│   │   ├── SELECTION_ENGINE_SPEC.md
│   │   ├── KUARK_AXES_REFERENCE.md
│   │   └── MUTATION_HIERARCHY.md
│   └── archive/
│       ├── README.md
│       ├── EVOLUTIONARY_HORIZONS.md
│       ├── EVOLUTIONARY_TREE_AND_SEED_ARCHITECTURE.md
│       ├── 2026_ARCHITECTURAL_INNOVATIONS_SURVEY.md
│       ├── LITERATURE_SURVEY.md
│       └── MASTER_ARCHITECTURE_DECISION.md
│
├── mind/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── model/
│   │   ├── __init__.py
│   │   ├── primitives.py
│   │   ├── attention/
│   │   │   ├── __init__.py
│   │   │   ├── softmax.py
│   │   │   ├── relu2.py
│   │   │   ├── differential.py
│   │   │   └── sigmoid.py
│   │   ├── position/
│   │   │   ├── __init__.py
│   │   │   ├── kerple.py
│   │   │   ├── rope.py
│   │   │   ├── latent.py
│   │   │   └── nope.py
│   │   ├── ffn/
│   │   │   ├── __init__.py
│   │   │   ├── swiglu.py
│   │   │   ├── geglu.py
│   │   │   ├── vanilla.py
│   │   │   └── relu2_ffn.py
│   │   ├── norm/
│   │   │   ├── __init__.py
│   │   │   ├── pre_rms.py
│   │   │   ├── post_rms.py
│   │   │   ├── sandwich.py
│   │   │   └── deep.py
│   │   ├── block.py
│   │   ├── cross_layer.py
│   │   ├── masked_block.py
│   │   └── mind_model.py
│   │
│   ├── mutations/
│   │   ├── __init__.py
│   │   ├── atom_swap.py
│   │   ├── micro.py
│   │   ├── macro_depth.py
│   │   ├── macro_width.py
│   │   ├── topology.py
│   │   ├── duplication.py
│   │   ├── apoptosis.py
│   │   └── dispatcher.py
│   │
│   ├── evolution/
│   │   ├── __init__.py
│   │   ├── tournament.py
│   │   ├── triage.py
│   │   ├── snapshot.py
│   │   ├── sampling.py
│   │   ├── adaptive_k.py
│   │   ├── watchdog.py
│   │   ├── throughput.py
│   │   ├── season.py
│   │   └── arena_log.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── engine.py
│   │   ├── optimizer.py
│   │   ├── scheduler.py
│   │   ├── precision.py
│   │   ├── checkpoint.py
│   │   └── skyladder.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tokenizer.py
│   │   ├── corpus.py
│   │   ├── buckets.py
│   │   └── curriculum.py
│   │
│   ├── signals/
│   │   ├── __init__.py
│   │   ├── collector.py
│   │   ├── monitors.py
│   │   └── candidates.py
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── generate.py
│   │   └── chat.py
│   │
│   └── server/
│       ├── __init__.py
│       ├── app.py
│       ├── routes/
│       │   ├── __init__.py
│       │   ├── engine.py
│       │   ├── tournament.py
│       │   ├── chat.py
│       │   └── metrics.py
│       ├── ws.py
│       ├── orchestrator.py
│       └── static/
│           ├── index.html
│           ├── app.js
│           └── style.css
│
├── scripts/
│   ├── verify_rocm.py
│   ├── verify_tokenizer.py
│   ├── prepare_data.py
│   ├── run_train.py
│   ├── inspect_checkpoint.py
│   ├── benchmark_block.py
│   └── analyze_arena.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_kuark_axes.py
│   │   ├── test_atom_swap.py
│   │   ├── test_micro_mutations.py
│   │   ├── test_msg_function_preserving.py
│   │   ├── test_selection_engine.py
│   │   ├── test_tournament_freeze.py
│   │   ├── test_watchdog.py
│   │   ├── test_signals.py
│   │   ├── test_adaptive_k.py
│   │   └── test_throughput.py
│   ├── integration/
│   │   ├── test_engine_state_machine.py
│   │   ├── test_checkpoint_round_trip.py
│   │   ├── test_skyladder_ramp.py
│   │   ├── test_tournament_full_cycle.py
│   │   └── test_orchestrator.py
│   └── smoke/
│       ├── test_v0_seed_train.py
│       ├── test_v0_inference.py
│       └── test_v0_first_tournament.py
│
├── data/
│   ├── raw_text/
│   ├── tokenized/
│   └── eval_buckets/
│
├── tokenizer/
│   └── v2/
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       ├── special_tokens_map.json
│       └── chat_template.jinja
│
├── checkpoints/
│   └── runs/
│       └── <run_name>/
│           ├── ckpt_step_NNNN.pt
│           ├── arena_log.jsonl
│           └── topology.json
│
└── logs/
```

### 11.1 Her Klasörün Sorumluluğu (Açıklama)

- **Kök dosyalar.** `README.md` projenin kısa tanıtımı (3-5 paragraf, kullanıcıya yönelik). `MIND_V2_MASTER_PLAN.md` bu dosyanın taşınmış kopyası — projenin canonical kararıdır. `pyproject.toml` modern Python paket tanımı, bağımlılıklar ve build konfigürasyonu burada. `requirements.txt` venv'e yüklenecek üçüncü-parti paketlerin liste hâli. `.env.example` çevre değişkeni şablonu — kullanıcı kendi `.env` dosyasını bundan türetir. `.gitignore` veri, checkpoint, log ve venv'in commit edilmesini engeller.

- **`docs/` klasörü.** Üç alt-klasörde üç ayrı role hizmet eder.

  - **`docs/research/`** — **faz öncesi araştırma ve planlama alanı**. Bir faza başlamadan önce o fazla ilgili literatür taraması, alternatif yaklaşımlar, dataset/corpus seçenekleri, hâlâ kararsız kalan noktalar, "şu makaleler okundu, şu sayısal sonuçlar alındı" notları buraya yazılır. Master plan bu klasörden besin alır: bir araştırma notu master planda eksik veya yanlış bir karar olduğunu gösterirse, master plan güncellenir. İmplementasyona geçmeden önce kafa orada toplanır, master plan kirlenmez. `README.md` araştırma kılavuzu — her faz için hangi sorulara cevap aranması gerektiğinin şablonu. `faz0X_*_research.md` dosyaları faz başlangıcında türetilir; her biri o fazın "ne okudum, neye karar verdim, hâlâ neyi bilmiyorum" özetini tutar. Faz tamamlandıktan sonra bu dosyalar **silinmez**, dondurulur — ileride o kararın gerekçesini hatırlamak için tarihsel kayıt olur.

  - **`docs/specs/`** — **faz sırasında veya sonrasında yazılan damıtılmış teknik spec**. `ENVIRONMENT_SETUP.md` §3'ün adım adım komutlu detayı. `DATA_CURRICULUM.md` §8'in detayı — bucket tanımları, corpus indirme komutları, kalite filtre kriterleri. `SELECTION_ENGINE_SPEC.md` §7'nin algoritmik detayı — formüller, edge case'ler, kalibrasyon parametreleri. `KUARK_AXES_REFERENCE.md` §5'in detayı — her eksen seçeneğinin matematiksel tanımı, parametre maliyeti, referans makalesi. `MUTATION_HIERARCHY.md` §6'nın detayı — L0-L7 seviyelerinin invariant'ları. Spec'ler master plan yerine geçmez; ona referans verir. Master plan "ne" karar verildiğini söyler, spec "tam olarak nasıl" implement edileceğini söyler.

  - **`docs/archive/`** — eski Variant D projesinden taşınan ilham/referans dokümanları (read-only). Canonical kararlar burada **alınmaz**, sadece okunabilir referans olarak korunur. Bu kategoride: `EVOLUTIONARY_HORIZONS.md` (A1-A7 + B1-B4 vizyon fikirleri), `EVOLUTIONARY_TREE_AND_SEED_ARCHITECTURE.md` (Variant D'nin orijinal seed vizyonu), `2026_ARCHITECTURAL_INNOVATIONS_SURVEY.md` (DeepSeek V3/V4 + MiniMax mimari ilhamı), `LITERATURE_SURVEY.md` (akademik referanslar), `MASTER_ARCHITECTURE_DECISION.md` (Variant D'nin DEPRECATED canonical kararı — sadece tarihsel referans).

  **Akış kuralı:** `research/` (faza başlarken) → karar netleşir → master plan güncellenir (gerekirse) → faz implement edilir → `specs/` yazılır (damıtılmış sonuç). Ters yön yok.

- **`mind/` paketi.** Tüm runtime kod buraya gider. `config.py` `ModelConfig`, `TrainConfig`, `EvolutionConfig` dataclass'larını tanımlar — projedeki tüm "sihirli sayılar" tek yerde toplanır.

- **`mind/model/` alt-paketi.** Mimari yapı taşları. `primitives.py` paylaşılan temel modüller (RMSNorm, basit linear yardımcılar, MLP başlığı). Beş eksen için ayrı alt-klasörler vardır:
  - **`attention/`** klasörü dört dosya içerir; her dosya bir attention varyantını tanımlar (softmax kanonik MHA; relu2 ReLU²-sparse; differential iki-softmax fark; sigmoid linear-comp denemesi).
  - **`position/`** klasörü dört pozisyon kodlama varyantını içerir (Kerple öğrenilebilir bias; klasik RoPE; MLA-lite low-rank latent; NoPE pozisyonsuz).
  - **`ffn/`** klasörü dört FFN varyantını içerir (SwiGLU, GeGLU, vanilla MLP, ReLU²-FFN).
  - **`norm/`** klasörü dört normalizasyon yerleşimini içerir (pre-RMSNorm, post-RMSNorm, sandwich, DeepNorm).
  - `block.py` `Block` sınıfını tanımlar — bir bloğun beş eksenden seçim yapan compose mantığını içerir. Yeni eksen seçeneği eklemek bu dosyanın signature'ını değiştirmez; sadece ilgili alt-klasöre yeni dosya eklenir, dispatcher onu bulur.
  - `cross_layer.py` katmanlar-arası bağlantıları (skip, multi-skip, hyper-conn) tanımlar. V0 seed'de tüm katmanlarda başlangıç değeri `xconn.none`; modül Faz 11'de yazılır, yazıldığı anda mutasyon havuzunda yer alır (ek bekleme yok).
  - `masked_block.py` MSG zırhının (`MaskedBlock`) implementasyonunu tutar — mask=0'dan 1'e ramp logic'i, function-preserving init.
  - `mind_model.py` üst seviyeli `MindModel` sınıfını tanımlar — embedding, blok yığını, final norm, lm_head. Topoloji bu sınıfta serileştirilebilir.

- **`mind/mutations/` alt-paketi.** Mutasyon implementasyonları. Her mutasyon türü ayrı dosyada:
  - `atom_swap.py` — A1: bir katmanda bir eksende seçenek değişimi (Day-1 birincil).
  - `micro.py` — A2/A6: in-place hiperparametre evrimi (sürekli skalalar üzerinde).
  - `macro_depth.py` — L3: katman ekleme/silme. `ppg` metriği büyüme maliyetini doğal olarak cezalandırır; ek bekleme/kilit yok.
  - `macro_width.py` — L5: Net2WiderNet — dim büyütme (atomic rollback + optimizer state surgery).
  - `topology.py` — L4: cross-layer bağlantı ekleme.
  - `duplication.py` — A7: başarılı pattern'ı klonlama.
  - `apoptosis.py` — B2: katman/genişlik küçültme; Faz 15'te implement edilir, yazıldığı anda mutasyon havuzunda yer alır.
  - `dispatcher.py` — generic eylem → implementasyon dispatcher; havuz filtresi yok (selection engine tek otorite), sadece watchdog blacklist'i ve anti-stagnation çeşitlilik düzeltmesi (max 3 same-type sonrası penalty) burada uygulanır.

- **`mind/evolution/` alt-paketi.** Evrim motoru — bu projenin kalbi.
  - `tournament.py` — selection engine pipeline (hard veto + composite + Pareto + bootstrap CI).
  - `triage.py` — A5: 2-stage tournament; Faz 14'te implement edilir. **Opsiyoneldir** (havuz kapısı değil) — tournament algoritmasının kendisinin bir varyantı, runtime'da aç/kapa edilebilir.
  - `snapshot.py` — `TournamentSnapshot` freeze/resume: LR, batch, seq, RNG seed sabitlenir.
  - `sampling.py` — 1+2+1+1 aday üretici, anti-stagnation diversity logic.
  - `adaptive_k.py` — winner-rate tabanlı K ∈ [4, 6] kontrolörü.
  - `watchdog.py` — slow-onset rollback (§9).
  - `throughput.py` — probe overhead bütçesi kontrolörü (%15 hedef).
  - `season.py` — A4 veri mevsim rotasyonu.
  - `arena_log.py` — JSONL event log writer/reader.

- **`mind/training/` alt-paketi.** Eğitim motoru.
  - `engine.py` — 6-state engine state machine: STEADY → EVALUATING → BRANCHING → SELECTING → COMMITTING → SETTLING.
  - `optimizer.py` — optimizer yapımı, parametre group atama, state surgery yardımcıları (genişlik mutasyonlarında zero-pad).
  - `scheduler.py` — WSD (warmup-stable-decay) öğrenme oranı planı + post-grow new-param rewarmup.
  - `precision.py` — FP16 AMP context, GradScaler wrapper, NaN/Inf detection.
  - `checkpoint.py` — atomic save/load, sm_lock save-race koruması, topology aware checkpoint serileştirme.
  - `skyladder.py` — sekans uzunluğu ramp; ramp tetiklendiğinde buffer reallocation orchestrate eder.

- **`mind/data/` alt-paketi.** Veri pipeline.
  - `tokenizer.py` — HuggingFace `PreTrainedTokenizerFast` wrapper'ı; mevcut Unigram tokenizer'ı `tokenizer/v2/` yolundan yükler, encode/decode arayüzü, chat template helper'ı, round-trip kontrol.
  - `corpus.py` — memmap binary loader, batch sampler, deterministic seek.
  - `buckets.py` — eval bucket factory'leri (TR-general, EN-general, TR-long, code, recall).
  - `curriculum.py` — A4 mevsim rotasyonu için corpus mixer.

- **`mind/signals/` alt-paketi.** Sinyal toplama — engine'in karar verirken danıştığı duyu organları.
  - `collector.py` — per-layer entropy, gradient norm, saturation hesaplayıcı.
  - `monitors.py` — composite gate, plato algılayıcı, train_val_gap monitör.
  - `candidates.py` — cross-layer bağlantı için kaynak/hedef seçim heuristic'i (top-k entropy delta).

- **`mind/inference/` alt-paketi.** Çıkarım yardımcıları.
  - `generate.py` — sampling loop (greedy + temperature, top-k, top-p).
  - `chat.py` — sohbet şablonu wrapper'ı (sistem/kullanıcı/asistan rol mesajları).

- **`mind/server/` alt-paketi.** Web UI / API.
  - `app.py` — FastAPI factory (slim, sadece route'ları kayıt eder).
  - `routes/` klasörü — her endpoint ailesi ayrı dosyada (engine kontrol, tournament izleme, chat, metrics). **Tek dosya 200 satırı geçmemeli**; bu kural Variant D'nin 2900 satırlık web_server.py'sına karşı disiplindir.
  - `ws.py` — WebSocket handler; canlı tournament/engine event stream.
  - `orchestrator.py` — `TrainingManager` mediator; engine ile UI arasındaki tek bağlantı noktası, state senkronu burada.
  - `static/` — frontend (vanilla HTML/JS/CSS); React veya build pipeline yok, sadelik öncelikli.

- **`scripts/` klasörü.** CLI one-shot araçlar.
  - `verify_rocm.py` — §3 Adım 9 smoke test (CUDA available, FP16 matmul, GradScaler, SDPA causal).
  - `verify_tokenizer.py` — mevcut tokenizer'ın (`tokenizer/v2/`) round-trip encode/decode kontrolü ve özet istatistikleri (vocab boyutu, özel token sayısı, örnek TR/EN encode örnekleri). Tokenizer **eğitilmez**, yalnız doğrulanır (§8.3).
  - `prepare_data.py` — corpus indirme + tokenize + memmap binary çıktısı.
  - `run_train.py` — CLI eğitim girişi.
  - `inspect_checkpoint.py` — debug yardımcı, topology görüntüleme.
  - `benchmark_block.py` — per-block FP16 throughput ölçer.
  - `analyze_arena.py` — `arena_log.jsonl` offline analiz, composite ağırlık tuning.

- **`tests/` klasörü.** Üç katmanlı test piramidi.
  - `unit/` — pure logic, mock'lu, GPU gerekmez, her test <1s.
  - `integration/` — çok-modül, gerçek tensor, GPU opsiyonel, her test <10s.
  - `smoke/` — gerçek mini eğitim 100 step, GPU şart, her test <60s.
  - `conftest.py` — fixture, `TEST_DEVICE` auto-detect (`EVOL_TEST_DEVICE` env ile override).

- **`data/` klasörü.** İndirilmiş ham metin (`raw_text/`), tokenize edilmiş memmap binary'ler (`tokenized/`), eval bucket held-out slice'ları (`eval_buckets/`). Tümü `.gitignore` ile commit dışı.

- **`tokenizer/` klasörü.** Mevcut Unigram tokenizer artefakları (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`) `v2/` altında — `fzengin18/multrenizer` HF reposundan, vocab=26112, bkz. §8.3. Bu klasör commit edilebilir — her run aynı tokenizer'la başlamalı; sıfırdan eğitilmez.

- **`checkpoints/` klasörü.** Eğitim çıktıları, `runs/<run_name>/` altında. Her run kendi adı altında: checkpoint dosyaları, `arena_log.jsonl`, `topology.json`. Tümü `.gitignore`.

- **`logs/` klasörü.** Eğitim log dosyaları, runtime stdout/stderr. `.gitignore`.

### 11.2 Modüler Tasarım İlkeleri

1. **Tek dosya, tek sorumluluk.** Variant D'nin 2900 satırlık web_server.py monoliti tekrar etmesin. Eğer bir dosya 800 satırı aşacaksa, alt-modüllere bölünür (engine.py tek istisna olabilir; web server route'ları bölünmek zorundadır).
2. **Eksen başına ayrı dosya.** Yeni bir kuark seçeneği = yeni dosya, mevcut hiçbir şey bozulmaz. Bu, evrim sırasında "havuza yeni gen ekleme" işlemini basit tutar.
3. **Mutasyon-eksen-test 1:1:1.** Her atom-takası eksen seçeneği için bir test dosyası, byte-exact function preservation kontrolü.
4. **Yedek/eski/v2 dosya yasak.** `_backup_*.py`, `_old.py`, `_v2.py` türü dosyalar git tarihinde kalır, dosya sisteminde yer almaz. Git tek tarihtir.
5. **Doküman ↔ kod ayrılığı.** Master plan ve `docs/` kararlar; kod kararları implement eder, ters yön yoktur. Kod ile doküman çatışırsa **doküman kazanır**, kod düzeltilir.
6. **Hard cap LoC.** Tek dosya 800 satırı geçmemeli (engine.py istisna olabilir). Web server route'ları her biri 200 satır altı.

---

## 12. Implementation Faz Sırası (Blocker Tabanlı)

Faz 0-6 **lansman blokeridir** — bu altısı tamamlanmadan ilk tournament çalışmaz. Faz 7-11 eğitim aktifken aşamalı eklenir (sinyaller, watchdog, bucket eval, SkyLadder, makro mutasyonlar, topoloji). Faz 12-15 ileri vadeye bırakılır (genişlik, web UI, triage, B-bölümü).

**Faz 0: Ortam Kurulumu.** §3'ün yürütülmesi. ROCm 7.2 kurulumu, PyTorch ROCm + FP16 smoke test, venv + bağımlılıklar, repo iskeletinin oluşturulması, pre-commit hook (opsiyonel).

**Faz 1: V0 Seed Mimarisi.** `mind/model/primitives.py`, Kerple pozisyon dosyası, softmax dikkat, SwiGLU FFN, pre-RMSNorm, `block.py` compose interface, `mind_model.py` top-level. V0 forward/backward smoke. Parametre sayısı yaklaşık **4.20M**'da doğrulanır (±%5 tolerans, §4.2).

**Faz 2: Tokenizer Doğrulama ve Veri.** Tokenizer eğitilmez — `evolutionai/tokenizer/v2/` klasöründe hazır (Unigram, vocab=26112, bkz. §8.3). `scripts/verify_tokenizer.py` round-trip encode/decode kontrolü yapar. `mind/data/tokenizer.py` `PreTrainedTokenizerFast` wrapper'ı. `mind/data/corpus.py` memmap loader. İlk corpus indirilir (yaklaşık 700 M token). `scripts/prepare_data.py` ile corpus tokenize + memmap binary yazılır.

**Faz 3: Eğitim Motoru — Vanilla.** Evrim yok, sadece düz eğitim. `mind/training/precision.py` (FP16 + GradScaler), `optimizer.py`, `scheduler.py` (WSD), `engine.py` (basit tek-state), `checkpoint.py`, `scripts/run_train.py`. V0 100-step smoke. V0 5000-step run; val_loss monoton düşer.

**Faz 4: MSG Zırhı + Atom-Takası.** `mind/model/masked_block.py`. Tüm 16 kuark seçeneği (4 eksen × 4 seçenek) implement edilir. `mind/mutations/atom_swap.py`. Test: byte-exact function preservation her eksen için (16 test). Test: mask=0→1 ramp gradient flow.

**Faz 5: Selection Engine.** `mind/evolution/snapshot.py` (TournamentSnapshot), `sampling.py` (1+2+1+1), `tournament.py` (hard veto + composite + Pareto + bootstrap CI), `adaptive_k.py`, `throughput.py`, `arena_log.py`. Bu fazda yaklaşık 50-60 unit test yazılır.

**Faz 6: Engine State Machine.** `mind/training/engine.py`'ye 6-state SM eklenir (STEADY → EVALUATING → BRANCHING → SELECTING → COMMITTING → SETTLING). `mind/server/orchestrator.py` (`TrainingManager`). EngineCheckpoint disk persistence. `sm_lock` save race koruması.

**Faz 0-6 tamamlanınca: V0 + ilk tournament çalışır → LANSMAN.**

**Faz 7: Sinyal Toplama ve Watchdog.** `mind/signals/collector.py` (per-layer entropy/grad/saturation), `monitors.py` (composite gate, plato algılayıcı, train_val_gap monitör), `mind/evolution/watchdog.py` — slow-onset rollback (§9). Bu fazda büyüme kilidi gibi meta-kontrolör YOK; sinyaller sadece mutasyon **hedef seçiminde** (hangi katmanı mutasyona uğratacağız?) ve **watchdog rollback** kararında kullanılır.

**Faz 8: Bucket Eval ve A4 Mevsim.** `mind/data/buckets.py`. Held-out slice oluşturma. V0'da 2 bucket pipeline. `mind/evolution/season.py` mevsim rotasyonu. Bu eğitim ortamı çeşitlendirmesidir, mutasyon havuzunu kısıtlamaz.

**Faz 9: SkyLadder Sekans Ramp.** `mind/training/skyladder.py`. `reallocate_buffers` her modülde. SkyLadder fiziksel buffer geçişidir, mutasyon kapısı değildir; tournament aktifken tetiklenmez.

**Faz 10: Mikro + Makro Mutasyonlar.** `mind/mutations/micro.py` (A6 sürekli hiperparametre evrimi — RoPE base_freq, Kerple slope vb. sürekli skalalar), `macro_depth.py` (derinlik ekleme/silme), `duplication.py` (A7 gen klonu). Yazıldığı anda L1/L2/L3 mutasyon havuzunda; ek bekleme koşulu yok.

**Faz 11: Topoloji.** `mind/model/cross_layer.py` (CrossConnection), `mind/mutations/topology.py`, `mind/signals/candidates.py` (cross-layer kaynak/hedef heuristic). Yazıldığı anda L4 havuzda. Üç yeni bucket: tr_long, code, recall.

**Faz 12: Genişlik.** `mind/mutations/macro_width.py` (Net2WiderNet). Atomic rollback + optimizer state surgery. Yazıldığı anda L5 havuzda. `ppg` (parametre başına performans) metriği büyük genişlik adımlarını doğal olarak cezalandırır; ek kapı yok.

**Faz 13: Web UI / API.** `mind/server/app.py`, route'lar (engine/tournament/chat/metrics), WebSocket handler, vanilla frontend (`static/`).

**Faz 14: A5 Triage.** `mind/evolution/triage.py` 2-stage tournament. Runtime opsiyonu — tournament algoritmasının varyantı, mutasyon kapısı değildir.

**Faz 15: B-Bölümü.** B2 Apoptosis, B3 Junk DNA dormancy, B4 Punctuated equilibrium. Yazıldığı anda L6/L7 havuzda; "olgunluk eşiği" gibi koşul yok, sadece implementasyon sırası.

---

## 13. Test Stratejisi

### 13.1 Hedef Test Sayıları

- Kuark eksenleri (5 eksen × 4 seçenek = 20 dosya): en az 20 unit test, %95 coverage.
- Atom-takası (her eksende swap): en az 16 unit, %95.
- MSG function preservation: 16 byte-exact, %100.
- Selection engine: en az 60 unit + 10 integration, %90.
- Engine SM: en az 30 unit + 10 integration, %85.
- Watchdog / SkyLadder / Growth lock: en az 25 unit + 5 integration, %90.
- Adaptive K / Throughput / Sampling: en az 20 unit, %90.

**Toplam minimum yaklaşık 210 test.** Variant D 986 testle pişti — yeni proje hedef olarak en az 1000 teste ulaşacak şekilde tasarlandı, başlangıç 210 ile.

### 13.2 Test Tipleri

- **`unit/`** — saf logic, mock'lu, GPU yok, her test 1 saniye altında.
- **`integration/`** — çoklu modül, gerçek tensor, GPU opsiyonel, her test 10 saniye altında.
- **`smoke/`** — gerçek eğitim 100 step, GPU şart, her test 60 saniye altında.

### 13.3 Test Yazma Kuralları

- Her yeni modül için en az 1 unit + 1 integration test.
- Bug fix'leri için regression test **zorunlu**.
- Test fixture'ları `conftest.py`'da, duplicate yasak.
- `EVOL_TEST_DEVICE` env ile cuda/cpu override.

---

## 14. Variant D'den Damıtılacak Pattern'ler (Yeniden Yazılır, Kopyalanmaz)

Aşağıdakiler eski projeden öğrenilmiş "çalıştığı kanıtlanmış" pattern'lerdir. Yeni projede **temiz olarak yeniden yazılır** — eski kod baz alınmaz, sadece fikir taşınır.

1. **MSG zırhı:** Her yeni gen mask=0 ile başlar, ramp süresince uyanır; ana modelin çıktısı milimetre bile kaymaz. Variant D'de `inject.py` + `model.py`'de yaşıyordu, yeni projede `mind/model/masked_block.py`'da.
2. **6-state engine state machine:** STEADY → EVALUATING → BRANCHING → SELECTING → COMMITTING → SETTLING. Geçişlerin invariant'ları kesin tanımlı.
3. **Selection engine pipeline:** Hard veto → composite z-score → Pareto stability → bootstrap CI overlap → anti-stagnation diversity.
4. **Tournament snapshot freeze:** LR, batch, seq, RNG seed sabitlenir; "controlled experiment" disiplinini garantiler.
5. **SkyLadder sekans ramp:** Plato + commit count tetikli, tournament aktifken kapalı, buffer reallocation orchestrate eder.
6. **Slow-onset rollback watchdog:** 8K pencere, 1.05× eşik, 3 ardışık eval, 20K blacklist TTL.
7. **Bucket eval factory'leri:** Aynı held-out slice tüm turnuvalarda; bucket loss sözlüğü tournament_result'a yazılır.
8. **Adaptive K controller:** Winner-rate tabanlı, K ∈ [4, 6] arasında dinamik ayar.
9. **Throughput budget controller:** Probe overhead %15 hedef, aşılırsa probe_steps düşer.
10. **CrossConnection pattern:** Zero-init projection + connection mask (cross-layer ekleme function-preserving).
11. **mHC-lite (Manifold Hyper-Connection):** DeepSeek V4 ilhamlı, primitives'te paylaşılır.
12. **Width atomic rollback + optimizer state surgery:** Genişlik büyütme sırasında atomic, başarısızlıkta rollback.
13. **EngineCheckpoint disk persistence:** 15+ alanlı, deterministic round-trip.
14. **Per-layer signal collection:** Entropy, gradient norm, saturation; mutasyon hedef seçiminde kullanılır.
15. **Probe enrichment:** 4 alan zorunlu (grad_history, bucket_loss, train_val_gap, wall_clock).
16. **MSG ramp formülü:** Mask ramp süresi `0.6 × probe_steps` — function preservation invariant'ı.
17. **MTP rewarmup:** Yapısal commit sonrası (V0'da MTP yok, evrimle eklenince geçerli).
18. **Bootstrap CI overlap guard:** Deterministic seed, 1000 resample.
19. **`sm_lock` save race fix:** Concurrent checkpoint yazımı sırasında race koruması.
20. **Hard veto sırası:** Ucuzdan pahalıya — NaN/Inf, OOM, grad explosion önce; bucket-loss ve train_val_gap sonra.
21. **Per-layer entropy ve grad_norm hesaplama:** Forward hook tabanlı, low-overhead.
22. **TournamentRunner ve `sample_actions` wiring:** Sampler'ın havuz filtresine bağlanması.
23. **Topology aware checkpoint:** Mimari değişiklikleri sonrası restore tutarlılığı.
24. **InjectDiversityError:** Aynı tipte 3 ardışık aday kuralı — sampler'da hata fırlatır.
25. **Anti-stagnation diversity:** -0.5 penalty / +0.3 explore bonus mekanizması.

---

## 15. Bilinçli Olarak Atılanlar (Yeni Projeye Geçmiyor)

1. **Hibrit Kerple-RoPE-MLA 17.65M, 12-katman seed.** "Aşırı sade seed" felsefesiyle çelişir; yeni V0 yaklaşık 4.20M (embedding-heavy, mevcut tokenizer'la).
2. **MLA bloğu Day-0'dan.** 8 GB FP16'da seq=256 V0'da KV-compression avantajı görünmez; MLA bir mutasyon hedefidir, başlangıç değil.
3. **Vast.ai bulut altyapısı.** Local geçildi; bulut komut dosyaları yok, maliyet sıfır.
4. **Üç doküman planı (Master + Vision + Tech).** Tek master + numaralı destek doküman; tutarsızlık riski elimine.
5. **2900 satırlık monolit web server.** Modüler `server/routes/` parçaları; her route 200 satır altı.
6. **BF16 AMP varsayılanı.** RDNA2'de BF16 yok, FP16 zorunlu.
7. **`target_vram_gb=22.0`, `total_steps=200K` CUDA-bağlı sabitler.** 8 GB için yeniden bütçelenir.
8. **Yeni BPE tokenizer eğitimi.** Önceki taslak planda vocab=16384 yeni BPE tokenizer eğitilmesi yer alıyordu — terk edildi. Mevcut Unigram tokenizer (vocab=26112, `fzengin18/multrenizer`, `evolutionai/tokenizer/v2/`) korunur (§8.3). Eğitim adımı yoktur.
9. **A3 büyüme kilidi (`growth_lock.py`).** Erken plan taslağında "atom-swap kazanım sayacı + plato + son büyütme adım sayacı" üçlü meta-kontrolör vardı; "ada-evrimi disiplini" diye sunulmuştu. **Terk edildi.** Gerekçe: selection engine'in `ppg` + Pareto + bootstrap CI + anti-stagnation paketi zaten "parametre başına istikrarlı gelişim getiren mutasyonu seç" mantığını uygular. Üstüne ikinci bir savunma katmanı eklemek paternalistic ve tutarsız; "seçilim baskısı tek otoritedir" felsefesini çiğner. Mutasyon havuzu **her zaman açık** — bir mutasyonun havuza girme şartı tek: kodu yazılmış olmak.
10. **"Geç açılan tier'lar" / "X commit sonrası unlock".** Erken plan taslağında L4 (cross-layer) "30 commit sonrası", L5 (genişlik) "80 commit sonrası" gibi keyfi bekleme koşulları vardı — bunlar implementasyon sırası ile felsefi gate'i karıştırıyordu. **Terk edildi.** Tek "ordering" kuralı: kod yazıldı mı, havuzda. Yazılmadıysa, havuzda değil. Bu kadar.
11. **`mtp_depth=2` Day-0.** V0'da MTP yok; evrim sonrası eklenir.
12. **SDPA `flash` backend default.** RDNA2'de güvensiz; `efficient` default.
13. **`head_dim=64` sabit invariant.** V0'da head_dim=32 (dim=128/4); width-grow'da 64'e ramp olur.
14. **`cooldown_steps=10000` Variant D default.** V0 step bütçesi belirsiz; ilk run'dan kalibre edilir.
15. **Tier hiyerarşisinin "havuz filtresi" olarak kullanılması.** L0-L7 sınıflandırması yalnız VRAM/probe öngörüsü içindir, dispatcher havuz filtresi değildir.
16. **4-4-4 hibrit topoloji.** Tek tip kuark V0 → tüm çeşitlilik evrimle.
17. **B1 DARTS süperpozisyon.** α-collapse riski yüksek; implement edilmemiş, ileride yazılırsa havuzda yer alır.

---

## 16. Açık Sorular ve Sonraki Adımlar

### 16.1 İlk Run Sonrası Kalibre Edilecek Sayılar

1. `cooldown_steps` (turnuva sıklığı) — V0 throughput ölçüldükten sonra.
2. Probe step süreleri — atom-swap için 30 mu 50 mi? Makro için 300 mü 500 mü?
3. **Composite ağırlıkları.** Başlangıç: `loss_mean=0.30, loss_worst=0.20, loss_var=0.15, grad_stable=0.15, ppg=0.15, ppt=0.05`. İlk run sonrası gözlem: eğer büyütme aksiyonları (L3/L5) aşırı seçiliyorsa `ppg`'yi 0.15 → 0.20-0.25'e arttır, `loss_mean`'i bir miktar düşür. Şu an spekülatif ayarlama yapılmaz; **kalibrasyon ampirik olarak ilk gerçek tournament verisinden çıkar**, başlangıç tahminiyle değil.
4. Bucket veri büyüklükleri ve A4 mevsim periyodu — 10K mi, 5K mi?
5. Adaptive K eşikleri — winner-rate üst/alt eşik (0.2 / 0.5 mi?).
6. Watchdog parametreleri — 8K pencere, 1.05× eşik, 20K blacklist TTL'i koru mu? Düşür mü?

### 16.2 Henüz İmplement Edilmemiş Mutasyon/Mekanizmalar

Aşağıdaki mekanizmalar **şu an kod tabanında yoktur**. "İleride açılır" anlamında **bir gate değildir**; ilgili faz sırası geldiğinde yazılır, yazıldığı anda mutasyon havuzunda Day-1 mantığıyla yer alır. Bekleme/eşik/sayaç koşulu yok.

- **B1 DARTS süperpozisyon** — α-collapse riski yüksek, küçük model üzerinde stabilite belirsiz. Yazılırsa havuzda. Şu an Faz sırasında planlanmamış.
- **B2 Apoptosis** (katman/genişlik küçültme) — Faz 15'te yazılır.
- **B3 Junk DNA dormancy** (`gate_scalar=0` ile susturma) — Faz 15'te yazılır.
- **B4 Punctuated Equilibrium** (plato sonrası kontrollü LR/explore sıçraması) — Faz 15'te yazılır.
- **Sparse MoE** (`grow_into_moe_msg`) — endüstri trendi (DeepSeek V3). Faz sırasında planlanmamış; kullanıcı isterse Faz 12 sonrası eklenebilir.
- **FlashAttention RDNA2 portu** — ROCm gelecek sürümlerde getirebilir; donanım/yazılım meselesi, mutasyon değil.
- **Multi-GPU desteği** — şu anki donanım profili tek GPU; multi-GPU V3+ konusu.

### 16.3 Lansmandan Önce Karar Verilmesi Gerekenler

- **Proje adı:** `evolutionai` (karar verildi).
- **Konum:** `evolutionai/` klasörü iskeletle birlikte hazır; kullanıcı klasörü istediği yere taşıyabilir.
- **Tokenizer:** karar verildi — `fzengin18/multrenizer`, vocab=26112, eğitilmez (§8.3).
- İlk corpus kaynağı (mC4-TR, OSCAR-TR, CulturaX-TR, kendi crawl?).
- İlk run total_steps hedefi (50K? 100K?).
- Web UI lansmanla mı (Faz 6) sonra mı (Faz 13)?
- Git host (GitHub yeni repo, GitLab, local-only?).
- Lisans (MIT, Apache-2.0, kapalı?).

---

## 17. Lansman Kontrol Listesi (Faz 0-6 Tamamlanma Kriterleri)

**Faz 0:**
- [ ] `rocminfo` çıktısı `gfx1032`'yi gösteriyor (veya `HSA_OVERRIDE_GFX_VERSION=10.3.0` aktif).
- [ ] `torch.cuda.is_available()` True döndürüyor.
- [ ] FP16 matmul smoke testi geçiyor.
- [ ] GradScaler instantiate edilebiliyor.
- [ ] SDPA causal call smoke testi geçiyor.
- [ ] Klasör ağacı oluşturuldu, `pyproject.toml` geçerli.
- [ ] `requirements.txt` yüklü, `.env` hazır.

**Faz 1:**
- [ ] V0 model 5 step forward/backward yapıyor.
- [ ] Parametre sayısı yaklaşık 4.20M (±%5) — embedding 3.34M + bloklar 0.85M (§4.2).
- [ ] Tek tip kuark konfigürasyonu (Kerple/Softmax/SwiGLU/Pre-RMS) doğrulandı.
- [ ] FP16 forward'da NaN/Inf yok.
- [ ] 16 kuark seçeneği (4 eksen × 4) hepsi forward yapabiliyor.

**Faz 2:**
- [ ] Tokenizer `evolutionai/tokenizer/v2/` altında, `PreTrainedTokenizerFast` ile yüklenebiliyor (vocab=26112 — `fzengin18/multrenizer`).
- [ ] Round-trip encode/decode testi geçiyor (TR + EN + chat template + FIM örnekleri).
- [ ] Memmap binary oluştu (en az 700 M token).
- [ ] `data/raw_text/` commit edilmedi (gitignore doğru).

**Faz 3:**
- [ ] V0 5000 step eğitildi, val_loss monoton düşüyor.
- [ ] Checkpoint yazılıyor, restore çalışıyor.
- [ ] Throughput batch=64, seq=256, FP16'da ≥ 5000 token/saniye.
- [ ] WSD scheduler doğru: warmup → stable → decay.
- [ ] AMP loss scaling underflow eventleri logla yazılıyor.

**Faz 4:**
- [ ] MSG mask=0 byte-exact preservation 16 test geçti.
- [ ] mask=0 → 1 ramp formülü doğru (`0.6 × probe_steps`).
- [ ] 16 atom-swap aksiyonu dispatcher'dan çalışıyor.

**Faz 5:**
- [ ] Selection engine 60+ unit test geçti.
- [ ] Bootstrap CI deterministic seed ile reproducible.
- [ ] Hard veto 6 koşulu da test ediliyor.
- [ ] TournamentSnapshot freeze/resume cyclic test geçiyor.

**Faz 6:**
- [ ] 6-state SM transition'lar test edildi.
- [ ] EngineCheckpoint round-trip (15+ alan) geçti.
- [ ] `sm_lock` concurrent stress test geçti.
- [ ] İlk gerçek tournament: V0 + 5 atom-swap probe → kazanan commit.
- [ ] `arena_log.jsonl` yazıldı, §7.6 şemasıyla uyumlu.

---

## 18. Son Söz — Felsefi Özet

**Tek satırda tez:** Üç kuarktan 1024 hadron çıkar. Aşırı küçük bir seed, beş bağımsız eksende mikro-evrimle, %100 bilişsel bütçeye sahip bir seçilim baskısı altında, biyolojiden teorik olarak daha verimli bir bilişsel sisteme dönüşür.

V0 seed bilinçli olarak sade ve tek tiptir. Tüm zenginlik mutasyonla, tournament'la, **seçilim baskısının `ppg` + Pareto + bootstrap CI üçlü disiplini ile organik olarak** ortaya çıkar. Bu projenin amacı "büyük model eğitmek" değil; **evrim mekanizmasının kendisini test etmektir**: az sayıda yapı taşı + akıllı seçilim + zaman → emergent zekâ.

Mutasyon havuzunda **hiçbir yapay kapı yok** — bir mutasyonun havuza girme şartı tek: kodu yazılmış olmak. Disiplin dışarıdan dayatılmaz, içeriden — selection engine'in metriklerinden — gelir. "En çok kalite getiren" değil, **"parametre başına tüm metriklerde istikrarlı gelişim getiren"** kazanır.

8 GB VRAM bir kısıtlama değil, **`ppg` metriğine doğal ağırlık veren basınçtır.** Pahalı mutasyon, küçük bütçede daha kolay cezalandırılır — selection engine'in eli kuvvetlenir. Doğanın Galapagos ispinozları küçük adalarda büyük yaratıcılık gösterdiyse, bu sistemin de bütçesi küçük olduğu için **verimliliğe yönelmesi doğaldır** — ama bu hala selection baskısının sonucudur, dışarıdan eklenmiş bir meta-kontrolörün değil.

Bu doküman canonical'dır. Çatışan başka bir karar görülürse bu dosya güncellenir, başka yerde kayıt tutulmaz.

---

*Plan hazır. Sıradaki adım: §3 Faz 0 — ROCm 7.2 kurulumu ve repo iskelet oluşturma. Bu dosya yeni klasöre kopyalandığında, içinde başka hiçbir şey olmasa bile, sıfırdan başlamak için yeterli tüm bilgiyi içerir.*
