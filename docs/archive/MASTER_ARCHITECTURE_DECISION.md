# MindAI Variant D — Master Architecture Decision (Canonical)

**Tarih:** 2026-05-04
**Durum:** TEK CANONICAL KAYNAK. Çatışan her noktada bu dosya bağlayıcıdır.

---

## 0. Doküman Hiyerarşisi

| Dosya | Rol | Durum |
|---|---|---|
| `MASTER_ARCHITECTURE_DECISION.md` (bu) | **Canonical karar mercii** | Aktif |
| `EVOLUTIONARY_TREE_AND_SEED_ARCHITECTURE.md` | Vizyon / felsefe | Aktif (destek) |
| `TECHNICAL_IMPLEMENTATION_PLAN.md` | Kod-haritası | Aktif (destek) |
| `VARIANT_D_RTX3090_OVERHAUL_PLAN.md` | Eski plan (16-layer/8-head/mtp=1) | **DEPRECATED** |

Çatışan iki ifade görülürse bu dosya (`MASTER_ARCHITECTURE_DECISION.md`) kazanır.

---

## 1. Sabit Kararlar (Settled Decisions)

### D1. Donanım
- **Vast.ai RTX 3090** — 24 GB VRAM, single-GPU, sm_86.
- `TrainConfig.target_vram_gb = 22.0`
- `use_grad_checkpoint = False` (24 GB'da tohum için gereksiz, +%30 hız)
- `num_workers = 8`

### D2. Tohum (Generation 0) — DONMUŞ Geometri
| Parametre | Değer | Neden |
|---|---|---|
| `vocab_size` | 26112 | 128-hizalı (26000 + 112 padding satır, sıfır-init) |
| `dim` | 256 | Net2WiderNet ile büyütülebilir |
| `n_layers` | 12 | 4K + (4R + 4M alternating) + 4K — mükemmel 4-4-4 simetri, TIER 3 layer-gate Day 0'dan karşılanır |
| `n_heads` | 4 | head_dim = 64 |
| `n_kv_heads` | 2 | GQA 2:1 (standart attn bloklarında) |
| `ffn_dim` | 768 | dim × 3 |
| `mtp_depth` | 2 | Meta 2024 orta yol |
| `max_seq_len` | 512 | SkyLadder ile rampler |
| `mtp_loss_weight` | 0.15 | Kapasite çalmadan dense supervision |
| MLA `kv_lora_rank` | 64 | dim/4 |
| MLA `q_lora_rank` | 128 | dim/2 |
| MLA `qk_nope_head_dim` | 32 | head_dim/2 (decoupled) |
| MLA `qk_rope_head_dim` | 32 | head_dim/2 |
| MLA `v_head_dim` | 64 | head_dim |

**Topoloji (DNA):**
```
[K, K, R, M, R, M, R, M, R, M, K, K]
 1  2  3  4  5  6  7  8  9 10 11 12
```
K=Kerple bariyer (uzaklık algısı / length-extrapolation), R=p-RoPE işlemci (açık pozisyon), M=MLA işlemci (latent pozisyon, KV-cache compress).

**Tasarım gerekçeleri:**
- İlk işlemci katman R: Kerple-bariyer'den latent-pozisyon işleyişine geçişi açık-pozisyon p-RoPE ile köprüler.
- Son işlemci katman M (sıra 10): exit Kerple bariyerine **latent-stable** hidden state beslenir → Kerple'nin uzunluk-ekstrapolasyonuna teorik destek.
- Alternating R-M tasarımı Day 0'dan dikkat-dinamiği çeşitliliği sağlar; "DeepSeek-clone" değil, hibrit evrimsel mimari.

**Hedef parametre:** ~17.65M (4×787K K + 4×787K R + 4×770K M + 6.685M embed + 1.575M MTP + ~0.012M norm).

### D3. Tokenizer FROZEN
- `vocab_size = 26112` Day 0'dan değişmez.
- 26000 → 26112 yalnızca 128-hizalama padding'idir (yeni 112 embed satırı sıfır-init).
- **Tokenizer YENİDEN EĞİTİLMEZ. Token ID'leri korunur.**
- Bu kural `D2`'den daha kalıcıdır; ihlali tüm öğrenilmiş ağırlıkları çöpe atar.

### D4. MLA: EKLENİYOR (TIER 2)
DeepSeek-V2/V3'ün Multi-head Latent Attention'ı `inject_mla_attention_mid` adıyla TIER 2 yabancı organ olarak ladder'a girer. Mevcut `Block.forward(x, mask)` imzasıyla bire bir uyumlu; `MaskedBlock(MLABlock, mask=0)` ile zırhlanır.

**Beklenen kazanım:** çıkarımda KV cache 5-13× sıkışır; eğitimde GQA'ya yakın hız; farklı bir attention dinamiği öğretir.

### D5. Mamba: BU SÜRÜMDE DIŞLANDI (TIER 5 park yeri)
**Sebep:** Mamba'nın değeri uzun bağlamda (>2048) parlar; tohum max_seq_len=512'de probe-train onu adil değerlendiremez → hiçbir tournament'ta kazanmaz → ladder'da ölü gen olur.

**Yeniden değerlendirme şartı (TIER 5 unlock):**
1. `max_seq_len ≥ 2048` ramp tamamlanmış,
2. Uzun-bağlam darboğaz sinyali (val_loss vs context_length saturation),
3. mamba-ssm dependency + torch.compile + recurrent inference state altyapısı V2 spec'inde planlandıktan sonra.

Şu an scope dışı; sadece doc'ta park kaydı tutulur.

---

## 2. Mutation Pool — Final Definition

### TIER 1: Standart Dikey Büyüme
Mevcut `Block` sınıfını kullanır. Her zaman ladder'da.

| Gen | Hedef | pos_type |
|---|---|---|
| `no_op` | Kontrol baseline (zorunlu) | — |
| `grow_depth_prope_mid` | Orta (n//2) | p_rope |
| `grow_depth_prope_back` | Son Kerple öncesi | p_rope |
| `grow_depth_kerple_front` | Ön Kerple bariyeri sonu | kerple |
| `grow_depth_kerple_back` | Arka Kerple bariyeri başı | kerple |
| `grow_ffn_msg` | En yüksek entropy katmanı | — |

### TIER 2: Yabancı Organ Enjeksiyonu
Yeni `Block` varyantları gerektirir; tümü `MaskedBlock` zırhıyla mask=0 inject.

| Gen | Yeni Sınıf | Açıklama |
|---|---|---|
| `inject_diff_attention_mid` | `DiffAttentionBlock` | Differential Attention (Ye et al. 2024) |
| `inject_nope_layer_mid` | `NoPEBlock` | Pozisyonsuz salt anlamsal |
| `inject_relu2_attention_mid` | `ReLU2AttentionBlock` | ReLU² seyrek dikkat |
| **`inject_mla_attention_mid`** | **`MLABlock`** | **DeepSeek MLA — D4 kararı** |

### TIER 3: Topolojik Bükülme
| Gen | Açıklama |
|---|---|
| `add_cross_layer_connection` | Sinyal-temelli src/dst seçimli skip-connection (bkz. §10) |

### TIER 4: Genişlik Büyümesi (Net2WiderNet)
| Gen | Açıklama |
|---|---|
| `grow_width_msg` | Ayrık dim dizisinde tek-adım büyüme (bkz. §7) |

### TIER 5: PARK
- Mamba/SSM hibrit (bkz. D5).

---

## 3. Always-Open Mutation Pool (TIER unlock kaldırıldı)

**Felsefe:** Doğal evrimde tüm mutasyonlar her zaman mümkündür; hayatta kalanı **seçim baskısı** belirler. Aşamalı unlock yapay engellemedir. Bu sistemde:

- **TIER 1-4 mutasyonları Day 1'den itibaren havuzda.** Aktivasyon kilidi yok.
- **TIER 5 (Mamba)** yalnız V1 scope dışı (mimaride kod yok); unlock değil.
- TIER isimleri sadece **taksonomi** (mutasyon tipi sınıflandırması).
- Filtreleme tamamen **§5 Selection Engine** tarafından yapılır.

**Aktif havuz (Day 1'den):**

| Tip (taksonomi) | Aksiyonlar |
|---|---|
| **Vertical depth/ffn** | `no_op`, `grow_depth_prope_mid`, `grow_depth_prope_back`, `grow_depth_mla_mid`, `grow_depth_kerple_front`, `grow_depth_kerple_back`, `grow_ffn_msg` |
| **Exotic injection** | `inject_diff_attention_mid`, `inject_nope_layer_mid`, `inject_relu2_attention_mid`, `inject_mla_attention_mid` |
| **Topology** | `add_cross_layer_connection` |
| **Width** | `grow_width_msg` |
| **Park (V1 dışı)** | _(Mamba/SSM — V2)_ |

Toplam **12 aktif mutasyon + no_op = 13** aksiyon. Her turnuva §5.7'deki sampling ile **5** alır.

**Risk yönetimi:** Tehlikeli mutasyonlar (örn. `grow_width_msg` Day 1'de) selection engine'in hard veto'larıyla (NaN/Inf, grad explosion, bucket regression, train/val gap) zaten reddedilir. Erken width-grow function-preserving mask=0 init nedeniyle "kötü olamaz" — sadece kazanamaz.

> **Yapısal çeşitlilik baskısı** "TIER kilidi" olarak değil, **selection-level diversity penalty** olarak §5.6'da yeniden formüle edildi. Aynı tip 3+ inject limiti (§4 kural 3) hâlâ geçerli.

---

## 4. Çapraz-Mutasyon Uyumluluk Matrisi

Mutasyonlar izole değildir; sıralama ve birleşim önemli.

| Önce →  Sonra ↓ | grow_depth | grow_ffn | inject_* | cross_conn | grow_width |
|---|---|---|---|---|---|
| **grow_depth** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **grow_ffn** | ✅ | ✅ (farklı katman) | ✅ | ✅ | ✅ |
| **inject_*** | ✅ | ✅ | ⚠ farklı tip | ✅ | ✅ |
| **cross_conn** | ✅ | ✅ | ✅ | ⚠ src/dst çakışması engellenmeli | ⚠ proj de büyütülmeli |
| **grow_width** | ✅ | ✅ | ⚠ exotic blokların da widen edilmesi gerekir | ⚠ tüm cross_conn proj'leri widen | ⚠ ardışık olmamalı, en az 10 K step ara |

**Politika kuralları:**
1. `grow_width_msg` çalıştığında **tüm** mevcut yapı (Block, MaskedBlock, exotic varyantlar **dahil MLA `kv_lora_rank` / `q_lora_rank` projeksiyonları**, cross_conn proj'leri, MTP head'leri) aynı atomic transaction içinde widen edilir. **Atomic'in tanımı (B2 fix):** transaction öncesi tüm parametrelerin **CPU-side snapshot**'ı alınır. Op başarısızsa snapshot'tan restore edilir. CPU snapshot tercihi: GPU snapshot peak VRAM'i ~2× yapardı (W3/W4'te 22 GB hedefini aşar); CPU snapshot yavaştır (~30-60 sn) ama VRAM güvenlidir.
2. `add_cross_layer_connection` aynı (src, dst) çiftine ikinci kez kurulamaz.
3. `inject_*` çeşitlilik baskısı: aynı tip katmanı **evrimle** ekleyerek 3'ten fazla yapan inject reddedilir. **Seed DNA'sı sayılmaz** — örn. seed'de 4 MLA varsa, evrimle eklenen MLA sayısı 0+3=3'e kadar açık (toplam 7 MLA mümkün). Bu, seed-DNA'sını "kalıcı temel" / inject'leri "varyasyon" olarak ayırır.
4. İki ardışık `grow_width` arasında **min. 10 000 step** ve **min. 2 başarılı TIER 1-3 commit** zorunlu (kapasite-kullanım disiplini).
5. `inject_mla × grow_width` etkileşimi: width op MLA bloklarındaki `kv_lora_rank` ve `q_lora_rank` projeksiyonlarını da yeni dim oranına göre genişletir (`new_kv_lora = new_dim // 4`). MLA-specific widen helper `mutations/width.py` içinde implemente edilir; eksikse atomic fail.

---

## 5. Selection Engine — Multi-Metrik Vahşi Filtre (sistemin kalbi)

Tüm mutasyon havuzu Day 1'den açık olduğundan, sistemin tek savunması burada. Sistem hayatta kalır ya da burada ölür.

### 5.1 Probe Protokolü
- **`probe_steps = 300`** (başlangıç; ampirik tune edilecek). 150 noise/sinyal ayrımı için yetersiz; 500 throughput ağır.
- **`probe_eval_every = 60 step`** → 5 eval noktası.
- **Held-out validation slice** her turnuvada aynı (kontrol grubu deterministik).
- **Bucket'lı eval:** validation 5 bucket'a ayrılır:
  - `tr_general` — Türkçe genel
  - `tr_long` — Türkçe uzun bağlam (≥1024 token)
  - `en_general` — İngilizce genel
  - `code` — kod parçacıkları
  - `recall` — kısa factual / NIAH-stil
- Her bucket için ayrı `val_loss` izlenir; tek ortalama yerine bucket vektörü işlenir.

### 5.2 Hard Vetoes (Otomatik Eleme)
Aday şu hâllerde **kompozit skora dahil bile edilmeden** turnuvadan düşer.

**Kontrol sırası: ucuz veto'lar önce, probe compute'u boşa gitmesin.**

**Probe-içi (anında, probe yarıda kesilir):**

| # | Veto Koşulu | Açıklama |
|---|---|---|
| 1 | NaN/Inf gradient veya loss | herhangi bir step'te |
| 2 | **OOM** (CUDA out of memory) | mutasyon frozen ortamda sığmıyor → veto |
| 3 | `grad_norm_p99 > 5× no_op_grad_norm_p99` | gradient patlaması |

**Probe-sonrası (composite hesaplanmadan önce):**

| # | Veto Koşulu | Açıklama |
|---|---|---|
| 4 | `mean(bucket_val_loss) > pre_event_val_loss` | toplam regresyon |
| 5 | `bucket_worst_delta > +0.05 nat` | **Pareto bucket koruması** — en kötü bucket'ta ciddi gerileme |
| 6 | `train_val_gap > 2× no_op_gap` | probe içinde overfit |

Veto = sıfır şans. "Genel iyi ama bir bucket'ta felaket" mutasyonu kazanamaz.

### 5.3 Multi-Metric Composite Score
Vetoları geçen adaylar için skor (z-score normalize, baseline = no_op):

```python
import numpy as np

def z(values_per_candidate):
    arr = np.asarray(values_per_candidate, dtype=float)
    return (arr - arr.mean()) / (arr.std() + 1e-9)

# Her aday için 6 metrik → adaylar arası z-score
metrics_raw = {
    "loss_mean":   [-np.mean(c.bucket_val_loss) for c in cands],     # toplam kalite
    "loss_worst":  [-np.max(c.bucket_val_loss) for c in cands],      # en zayıf bucket
    "loss_var":    [-np.var(c.eval_pts[-3:]) for c in cands],        # probe içi stabilite
    "grad_stable": [-np.std(c.grad_norm_history) for c in cands],    # gradient gürültüsü
    "ppg":         [-c.val_loss_delta / max(c.param_delta_M, PARAM_FLOOR_M) for c in cands],
    "ppt":         [-c.val_loss_delta / c.probe_wall_clock_sec for c in cands],
}

WEIGHTS = {
    "loss_mean":   0.30,
    "loss_worst":  0.20,   # Pareto bucket koruması skor seviyesinde de
    "loss_var":    0.15,
    "grad_stable": 0.15,
    "ppg":         0.15,
    "ppt":         0.05,
}

composite_per_cand = sum(WEIGHTS[k] * z(v) for k, v in metrics_raw.items())
```

**Önemli:** Tüm metrikler **adaylar arası z-score**'a dönüştürülür → birim/ölçek sorunu çözülür. Mutlak değer önemsiz; göreceli üstünlük.

### 5.4 İstatistiksel Anlamlılık (Margin)
```python
sig_margin = max(0.5, 0.5 * np.std(composite_per_cand))
winner_threshold = composite_no_op + sig_margin
```
`composite_winner > winner_threshold` değilse → **STEADY** (kabul yok). Margin gürültü ölçeğinden büyük olmak zorunda.

### 5.5 Pareto-Stability Doğrulama
Composite winner seçildikten sonra:
- 6 metrikte no_op'a karşı **en az 4'ünde üstün** olmalı.
- Değilse 2. yedek aday (ikinci en yüksek composite) test edilir.
- Hiçbiri geçemezse → STEADY.

Bu kontrol "tek metrikte şanslı, gerisinde zayıf" adayları eler.

### 5.6 Anti-Stagnation & Diversity Pressure
- **Tekrar penalty:** Aynı mutasyon tipi son **3 ardışık** turnuvada üst üste kazandıysa, bir sonraki turnuvada o tipin composite skoruna `-0.5` penalty uygulanır.
- **Exploration bonus:** Hiç/nadiren denenmiş tip için her **10 turnuvada** `+0.3` UCB-benzeri bonus.
- **Aynı-tip inject limiti:** Evrimle aynı tip 3+ inject yasak (§4 kural 3).

> **ÖNEMLİ — rejection ≠ permanent blacklist:** Turnuvada vetolanan veya kaybeden mutasyon **havuzdan silinmez**. Sonraki turnuvalarda yeniden örneklenir. Sadece §11 slow-onset rollback policy'si commit-edilip-iraksayan mutasyonu geçici blacklist'e (TTL=20K step) alır. Bu ayrım kritik: SkyLadder pencere büyüdükçe (örn. seq 512→1024) bir önceki turnuvada uzun-bağlam avantajını gösteremeyen mutasyon (örn. MLA-tabanlı) sonraki window'da **ikinci şans** alır. Frozen-context turnuva "şu andaki window'da en iyi mutasyon" sorusunu cevaplar; kayıp = kalıcı kayıp değil.

Bu mekanizmalar sistem'in tek bir mutasyon yoluna sıkışmasını engeller; arada inhibit/promote dalgalanmaları öğrenme alanını genişletir.

### 5.7 Tournament Sampling (Throughput Bütçesine Uygun)
Pool'da 13 aksiyon var, her turnuva **K=5** alır:

| Slot | Politika |
|---|---|
| 1 | Zorunlu `no_op` baseline |
| 2 | **Exploit:** son 5 turnuvanın shortlist'inden (en yüksek composite) |
| 1 | **Explore (smart):** öncelikli — son 3 turnuvada **near-miss** olmuş (kazanmamış ama composite no_op'tan büyük) mutasyonların **aynı family'sinden** bir aday. Yoksa hiç/az denenmiş tipten UCB tabanlı seçim. |
| 1 | **Stochastic uniform** (rastgele) |

Smart explore mantığı: Frozen-context koşullarında "değerli ama henüz parlamamış" mutasyon ailesi (örn. seq=512'de yeterince fark yaratmamış MLA inject'leri) SkyLadder pencere genişledikçe ikinci şans alır. Near-miss tracking `arena_log` üzerinden hesaplanır.

Hesap: `probe_overhead = (5 × 300) / branch_K_steps`. `branch_K_steps=10000` → **%15** (§12 bütçe ✓).

### 5.8 Probe Variance Reduction (Bootstrap CI)
Tek probe-run loss-noise dominantsa:
- Her aday probe boyunca 5 eval point ölçer.
- Composite metrikler **son 3 eval point'in mean'i** (transient ilk 2 atılır).
- Bucket loss'ları üzerinden **bootstrap %95 CI** hesaplanır.
- Composite winner ↔ no_op CI'ları örtüşüyorsa anlamlı fark yok → STEADY (5.4'ten ek güvence).

### 5.10 Tournament Environment Freeze (kontrollü deney)

**Felsefe:** Tournament bilimsel kontrollü deneydir. Mimari mutasyon dışındaki tüm değişkenler sabit.

**Snapshot (turnuva başında alınır):**
```python
@dataclass
class TournamentSnapshot:
    batch_size: int
    grad_accum_steps: int   # advisor: effective batch = batch × grad_accum
    current_window: int     # SkyLadder anlık pencere
    lr: float
    sched_state: dict       # LR scheduler state
    rng_seed: int           # her aday için aynı tohum (deterministik probe başlangıcı)
```

**Pause edilenler (turnuva süresince):**
- `AdaptiveBatchController.pause()` — batch dinamik adapte etmez.
- `gradient_accumulation_steps` sabit — OOM olsa bile artırılmaz; aday vetolanır (§5.2 #2).
- `SkyLadder.pause()` — pencere genişlemez/daralmaz.
- LR scheduler step etmez (snapshot'taki `sched_state` ile her aday başlatılır).

**Resume (turnuva bittiğinde):**
- Eğer commit varsa: `batch_controller.records.clear()` (eski ölçümler artık geçersiz, model değişti).
- `AdaptiveBatchController.resume()`, `SkyLadder.resume()`.
- Post-grow OOM safety valve (mevcut FAZ 8.3) çalışır.
- Eğer commit yoksa (STEADY): aynı snapshot devam, hiçbir reset gerekmez.

**Sınırlama: Frozen-context blind spot dürüst kabul:**
Tournament window=512'deyken MLA'nın uzun-bağlam avantajı tam görünmez. Bu kayıp **gerçek** — ama §5.6'daki "rejection ≠ blacklist" kuralı + §5.7'deki smart explore slot ile yönetilir. Pencere büyüdükçe aynı mutasyon tekrar ladder'a girer.

**Yasak:** Turnuva aktifken SkyLadder window-step **kesinlikle** tetiklenemez. (FAZ 8.7'deki "window değişiminden sonra 2000 step gate kilidi" bunun ters yönü; ekstra olarak "turnuva aktifken window kilidi" kuralı eklenir.)

### 5.9 Tournament Çıktı Şeması
`run_branch_train_probe` her aday için döner:
```python
{
    "action": str,
    "veto_reason": str | None,        # 5.2
    "bucket_val_loss": dict,          # tr_general, tr_long, ...
    "loss_eval_pts": list[float],     # 5 eval noktası
    "grad_norm_history": list[float],
    "param_delta_M": float,
    "probe_wall_clock_sec": float,
    "composite_score": float,         # 5.3 sonucu
    "metric_z_scores": dict,          # her metrik için z-score
    "is_pareto_dominant": bool,       # 5.5
    "diversity_penalty": float,       # 5.6
    "diversity_bonus": float,         # 5.6
}
```

Tüm bu veri `arena_log` JSONL'e yazılır → sonradan offline analiz / weight tune.

---

## 6. VRAM Bütçesi (Geç-Evre Simülasyonu)

**RTX 3090 24 GB tavanı altında ne sığar?**

Formül (BF16, AdamW, no-grad-checkpoint):
- Params (P): 2 bytes/p
- Grads: 2 bytes/p
- Adam exp_avg + exp_avg_sq: 2 × 4 bytes/p (FP32 state)
- Activations: ~ `batch × seq × dim × n_layers × c_act` (c_act ≈ 14 BF16 transformer)
- KV cache (training, prefill yok): yaklaşık 0; inference için ayrı

| Aşama | Params | dim | n_layers | seq | bs | Param+Grad+State | Activations | Toplam |
|---|---|---|---|---|---|---|---|---|
| Seed | 17.65 M | 256 | 12 | 512 | 256 | 0.21 GB | ~5.4 GB | ~5.6 GB |
| Mid | 60 M | 384 | 18 | 1024 | 96 | 0.72 GB | ~9.5 GB | ~10.2 GB |
| Late | 150 M | 512 | 24 | 2048 | 32 | 1.80 GB | ~14.0 GB | ~15.8 GB |
| Cap | 280 M | 768 | 28 | 2048 | 16 | 3.36 GB | ~17.5 GB | ~20.9 GB |

**Hard cap:** ~280 M parametre, dim=768, max_seq=2048, batch=16. Bunun ötesinde grad checkpoint açılması zorunlu olur (D1'i ezer).

**Adaptive batch controller** her TIER 1+ commit sonrası `records.clear()` ile sıfırlanır (eski batch tahminleri geçersiz).

---

## 7. Genişlik Büyüme Disiplini (TIER 4)

**Sorun:** Eski plan `growth_factor=1.5` diyordu. 256→384→576 yolu n_heads tek sayılara taşır (Tensor Core dostu değil, head_dim kayar).

**Yeni disiplin — ayrık dim dizisi:**

| Adım | dim | n_heads | n_kv_heads | head_dim | n_kv_heads kuralı |
|---|---|---|---|---|---|
| Seed | 256 | 4 | 2 | 64 | — |
| W1 | 384 | 6 | 2 | 64 | korunuyor |
| W2 | 512 | 8 | 4 | 64 | n_heads ≥ 8 → n_kv_heads = n_heads/2 |
| W3 | 768 | 12 | 4 | 64 | step-up'ta ratio 3:1 |
| W4 | 1024 | 16 | 8 | 64 | n_heads ≥ 16 → n_kv_heads = n_heads/2 |

**Invariantlar:**
- `head_dim = 64` her zaman.
- `n_heads % 2 == 0` her zaman.
- `n_kv_heads | n_heads` her zaman.

**`grow_width_msg` artık `growth_factor` parametresi almaz**; yalnızca `next_dim` (sıradaki dizi adımı) alır. Mevcut dim diziye bağlı değilse en yakın **üst** adıma yuvarla. **Çift atlama yasak** (N3 fix): doğrudan 256→512 gibi iki adım atlamak function-preserving zero-pad kararsızlığını artırır; her büyüme yalnızca dizide bir adım ileri olur.

**Önceki tüm yapılar widen edilir:** Embed, her Block (Q/K/V/O + FFN), exotic varyantlar (DiffAttn/NoPE/ReLU²/MLA), cross_conn projeksiyonları, MTP head'leri, RMSNorm'lar. Optimizer state (`exp_avg`, `exp_avg_sq`) zero-pad ile genişletilir (atomic transaction).

---

## 8. `max_seq_len` Büyüme Protokolü

Tohum `max_seq_len = 512`. SkyLadder pencere büyütür ama buffer'lar `max_seq_len` ile sınırlı.

**Ramp planı (sinyal-tetikli):**
| Eşik | Yeni max_seq_len | Tetikleyici |
|---|---|---|
| Seed | 512 | — |
| L1 | 1024 | SkyLadder current_window 512'ye doyduğunda |
| L2 | 2048 | L1'de val_loss plato + en az 2 TIER 1 commit |
| L3 | 4096 | L2'de uzun-bağlam darboğaz sinyali (TIER 5 unlock öncesi) |

**Buffer yeniden tahsisi:**
- RoPE/Kerple cos/sin tabloları yeniden hesaplanır.
- MLA decoupled RoPE (qk_rope_head_dim=32) tabloları da yeniden hesaplanır.
- KV cache'leri (varsa) atılır.
- Activation memory bütçesi yeniden ölçülür → batch_controller.records.clear().
- Bu işlem **bir mutation event olarak** sayılır (cooldown başlatır, evrim gate'i 2000 step kilitlenir — FAZ 8.7).
- **Aktif turnuva varsa beklenir** (§5.10 freeze ile çakışma önlenir).

---

## 9. MTP Head Rewarmup Politikası

Mid-stack `inject_*` veya `grow_width_msg` sonrası MTP head'lerin gördüğü hidden state dağılımı kayar. Çözüm:

1. Yapı-değiştirici (TIER 2/3/4) commit sonrası MTP **adapter modülleri** (`mtp_blocks` / `mtp_proj` vb.) **2000 step boyunca** ayrı parameter group'ta tutulur (`name="mtp_rewarm"`).
2. Bu grubun LR'i base'in 2× kadarı ramp-up ile uygulanır (yeniden yakalama).
3. 2000 step sonra base grubuna geri dahil edilir.

> **Önemli (N2 netleştirme):** "MTP head" demek burada **sadece MTP adapter parametreleri**dir. **Tied embedding / lm_head BASE grupta kalır** — paylaşımlı tensör iki gruba aynı anda atanamaz; aksi halde optimizer state çoğalır ve gradient çift sayım olur.

TIER 1 (sadece son katmana grow_depth) için bu rewarm gerekli değil (MTP zaten son hidden state'i görür, dağılım az kayar).

---

## 10. Cross-Layer Connection (TIER 3) Seçim Heuristic'i

**Sorun:** O(N²) (src, dst) çiftinden rastgele seçim → tournament gürültüsü.

**Çözüm — sinyal-temelli triplet shortlist:**

Her turnuva öncesi `signals.py`'den toplanır:
- `layer_entropy[i]` — i. katmanın hidden state entropy'si
- `layer_grad_norm[i]` — i. katmanın gradient akışı
- `layer_saturation[i]` — entropy değişiminin son N step'teki türevi

**Aday üretimi (B1 fix — §12 K_max ile uyumlu):**
- `dst` adayları: `layer_saturation` en yüksek 2 katman.
- Her dst için `src` adayları: `layer_entropy` en yüksek 2 katman (uzaklık ≥ 3 zorunlu).
- **Maks 4 (dst, src) çifti** tournament'a girer; `no_op` ile birlikte ladder boyutu = 5 ≤ K_max (§12).

Bu, TIER 3'ü "kör atış"tan "data-driven keşif"e taşır.

---

## 11. Yavaş-Başlayan Iraksama (Slow-Onset Divergence) Rollback

Mutation commit edildi → ama 1000+ step sonra `val_loss` yükseliyor / `grad_norm` patladı.

**Otomatik rollback policy:**

```python
# Her val eval round'unda kontrol:
if engine.step - last_commit_step <= 8000:
    rolling_val = mean(val_losses[last_commit_step : current_step])
    pre_event_val = engine.pre_event_mtp_loss  # NTP+MTP toplam
    if rolling_val > pre_event_val * 1.05 and consecutive_eval_rounds_above >= 3:
        engine.rollback_to(engine.pre_event_base_dir)
        engine.mutation_blacklist.add((last_commit_action, ttl=20_000_steps))
        engine.cooldown_until = engine.step + 5_000
```

**Blacklist TTL:** 20 K step sonra mutation tekrar denenebilir.

Bu kural `web_server.py:_handle_committing` sonrası `_post_commit_watchdog` olarak implemente edilir.

---

## 12. Tournament Throughput Bütçesi

**Sorun:** K aday × probe_steps her `branch_K_steps`'te → main training throughput'u keser.

**Bütçe:** Toplam compute'un ≤ %15'i probe'a gitmeli.

```
probe_overhead_ratio = (K * probe_steps) / branch_K_steps
hedef: probe_overhead_ratio ≤ 0.15
```

**Öneri başlangıç değerleri:**
- `branch_K_steps = 10000`
- `probe_steps = 300`
- `K = 5` (sabit, §5.7 sampling)
- Hesap: `(5 × 300) / 10000 = 0.15` ✓

**Adaptive bütçe:** Sabit K=5 başlangıçta önerilir (sampling §5.7 zaten exploit/explore karmasıyla çeşitlilik sağlıyor). Sonradan ampirik olarak `K ∈ [4, 6]` aralığında winner-rate'e göre ayarlanabilir.

> **§10 ↔ §12 uyumluluk:** §10 TIER 3 max 4 (dst, src) çifti üretir; sampling slotu içinde değerlendirilir (turnuvada her zaman max 4 cross_conn aday değil; §5.7 kuralları uygulanır).

---

## 13. NAS Pozisyonlandırma

Bu sistem **NAS / DARTS / ENAS değildir**. Kasıtlı tasarım farkları:

| Özellik | DARTS/ENAS | MindAI Variant D |
|---|---|---|
| Search space | Önceden tanımlı, sabit | Dinamik (mutation pool genişler) |
| Search algo | Gradient (DARTS) / RL (ENAS) | Tournament + MSG mask=0 |
| Arch eval | Surrogate proxy | Gerçek probe-train (kısa) |
| Final yapı | Search + retrain | Aynı model evrimleşir, retrain yok |

**Kasıtlı seçim:** "model kendi kendini büyütür, retrain etmez" → MSG zırhı bunu mümkün kılar. NAS bizim için referans değil; çünkü search/retrain ayrımı yok.

---

## 14. `inject.py` Concrete Param Source (G9 cevabı)

Eski plan: `block = DiffAttentionBlock(dim=..., ...)` — placeholder.

**Doğru kaynak — anlık model state'i:**
```python
def inject_exotic_layer(model, mutation_action, *, mask_init=0.0):
    cur_dim = model.embed.weight.shape[1]
    cur_n_heads = model.blocks[0].attn.n_heads  # Live introspection
    cur_n_kv_heads = model.blocks[0].attn.n_kv_heads
    cur_max_seq = model.blocks[0].attn.max_seq
    head_dim = cur_dim // cur_n_heads
    
    if "diff_attention" in mutation_action:
        block = DiffAttentionBlock(
            dim=cur_dim, n_heads=cur_n_heads, n_kv_heads=cur_n_kv_heads,
            max_seq=cur_max_seq, head_dim=head_dim,
        )
    elif "nope" in mutation_action:
        block = NoPEBlock(dim=cur_dim, n_heads=cur_n_heads, ...)
    elif "relu2" in mutation_action:
        block = ReLU2AttentionBlock(...)
    elif "mla" in mutation_action:
        block = MLABlock(
            dim=cur_dim, n_heads=cur_n_heads,
            kv_lora_rank=cur_dim // 4,    # MLA latent boyutu
            q_lora_rank=cur_dim // 2,
            qk_rope_head_dim=32, qk_nope_head_dim=32,  # decoupled RoPE
            v_head_dim=head_dim,
            max_seq=cur_max_seq,
        )
    
    masked = MaskedBlock(block, mask_init=mask_init)
    position = len(model.blocks) // 2
    model.blocks.insert(position, masked)
```

Config'den değil, **canlı model'den** okumak evrim sonrası kayan değerlere otomatik adapte olmayı sağlar.

---

## 15. TIER 3 Forward Bug Fix (G6 cevabı)

`TECHNICAL_IMPLEMENTATION_PLAN.md §6.2`'deki `hidden_cache[idx] = x.detach()` **YANLIŞ**. Skip-connection'ı eğitimle keşfetme amacı `.detach()` ile çelişir.

**Doğru forward:**
```python
hidden_cache = {}
for idx, block in enumerate(self.blocks):
    if idx in self.cross_connections:
        for src_idx, proj, conn_mask in self.cross_connections[idx]:
            x = x + conn_mask * proj(hidden_cache[src_idx])  # gradient akar
    x = block(x, mask)
    hidden_cache[idx] = x  # detach YOK
```

**Memory-overhead riski:** `hidden_cache` tüm forward pass boyunca canlı kalır → activation memory artar. Çözüm: yalnızca `src_idx`'leri saklanır (cross_connections.values'dan derive); diğer katman çıktıları sakanmaz.

---

## 16. Phase Order Final

| Sıra | Faz | Bağımlılık |
|---|---|---|
| 1 | Tohum config (D2) + RTX 3090 sabitleri (D1) + MLA hyperparam'ları | — |
| 2 | `model.py`: MLA Block (seed'de zorunlu) + Block dispatch (`pos_type ∈ {kerple, p_rope, mla}`) | 1 |
| 3 | `engine.py` model_plan_builder: hibrit alternating layout | 1, 2 |
| 4 | Adaptive batch + DEFAULT_BATCH_TABLE recalibration | 1 |
| 5 | OOM/JIT/optimizer bug fix'leri | 1, 4 |
| 6 | Mutation pool genişletme (TIER 1 vertical depth + grow_depth_mla_mid + grow_ffn) + dispatcher + vram_probe | 5 |
| 7 | TIER 2 sınıfları (DiffAttn/NoPE/ReLU²) + inject.py (§14) — MLA zaten var | 2 |
| 8 | TIER 3 cross-conn + sinyal heuristic (§10) + forward fix (§15) | 6 |
| 9 | TIER 4 width discipline (§7) + n_kv_heads policy + MLA-widen helper (§4 kural 5) + MTP rewarm (§9) | 7, 8 |
| 10 | **Selection Engine (§5)** — bucket eval, hard vetoes, composite score, Pareto check, anti-stagnation, sampling, bootstrap CI | 6, 7, 8, 9 |
| 11 | Slow-onset rollback watchdog (§11) | 10 |
| 12 | Throughput bütçe controller (§12) | 10 |
| 13 | max_seq_len ramp protokolü (§8) | 9 |
| 14 | Checkpoint topology metadata + test suite migrasyonu | tüm üst |

**Lansman blokeri:** Faz 1-10. (Selection Engine olmadan sistem **çalışamaz** — vahşi havuzu filtreleyecek tek mekanizma.)
**Faz 11-14** eğitim devam ederken aşamalı entegre edilir.

---

## 17. Açık Maddeler / Gelecek İş

1. **Eğitim müfredatı (data plan):** Hangi corpus'lar, ne oranda, hangi sırayla? Bu doc kapsamı dışında; ayrı `DATA_CURRICULUM.md` yazılmalı.
2. **Generation 0 eğitim süresi:** İlk evrim ne kadar sonra tetiklenecek? Şu anki kural "step ≥ 5K + plateau" — ama plateau eşiği ampirik ölçülecek.
3. **Eval bucket'ları:** Türkçe/İngilizce/code-switch/long-context/recall. Tournament val_loss bunlardan hangisinde ölçülecek? (Ağırlıklı ortalama mı, en kötü bucket mı?)
4. **MLA kernel optimizasyonu:** Naive PyTorch implementasyonu mu, FlashAttention-MLA fork'u mu? Performans testi şart.
5. **TIER 5 spec:** Mamba/SSM hibrit yeniden değerlendirildiğinde tam spec yazılır.
6. **`probe_steps = 150` kalibresi (N1):** NAS pratiğinde 300-500 step yaygın. 150 ile val_loss noise/sinyal ayrımı zor olabilir. İlk 5 turnuva ampirik gözlemiyle 150-300 aralığında tune edilecek.
7. **`PARAM_FLOOR_M = 0.5` revisability (N5):** Floor seed mutation ölçeğine kalibre (block ≈0.79M). Mutation kütleleri büyüdükçe (TIER 4 sonrası) floor 1.0M-2.0M'a güncellenebilir. Ampirik gözleme bağlı.
8. **§5 Selection Engine kalibrasyonları:**
   - Composite metric ağırlıkları (`WEIGHTS` dict) ampirik tune.
   - Hard veto eşikleri (5×, 0.05 nat, 2× gap) ilk 10 turnuva sonrası gözden geçirilir.
   - Anti-stagnation tekrar penalty (-0.5) ve exploration bonus (+0.3) etkinliği `arena_log`'dan ölçülür.
   - Bucket ağırlıkları ileride task-priority'ye göre ayarlanabilir (örn. recall önemli olursa loss_worst weight artırılır).
9. **Bucket validation set'inin hazırlanması:** `tr_general`, `tr_long`, `en_general`, `code`, `recall` için ayrı held-out slice'lar. Her bucket en az 1000 örnek içermeli. `data.py`'de explicit bucket annotation gerekir.

---

**Son söz:** Bu doküman "tartışmasız sabit" değil; ölçüm sonuçları (özellikle fitness α kalibrasyonu, throughput bütçesi, VRAM tahmini) ampirik veriyle güncellenir. Ama **kararlar burada toplandı**; çatışan bir başka yerde bir şey görülürse bu doküman güncellenir, diğer dokümana göre hareket edilmez.
