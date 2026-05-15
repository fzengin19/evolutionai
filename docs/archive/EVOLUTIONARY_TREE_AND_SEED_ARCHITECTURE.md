# MindAI Variant D — Evrim Ağacı ve Tohum Mimarisi (Nihai Versiyon)

> **Canonical karar mercii:** [`MASTER_ARCHITECTURE_DECISION.md`](MASTER_ARCHITECTURE_DECISION.md).
> Bu doküman vizyon/felsefe katmanını anlatır. Çatışan herhangi bir noktada master karar mercii bağlayıcıdır.

**Tarih:** 2026-05-04
**Felsefe:** Aşırı minik ama evrim yeteneği çok çeşitli ve güçlü bir canavar.

---

## 1. TOHUM MİMARİSİ (Generation 0 — The Tiny Seed)

~17.65M parametrelik, kasıtlı olarak küçük tutulan bir hücre. Amacı mükemmel olmak değil, en hızlı şekilde eğitilip darboğaza çarparak evrim motorunu ateşlemektir. Day 0'dan **dikkat-dinamiği çeşitliliği** (p-RoPE açık pozisyon + MLA latent pozisyon) içerir.

### 1.1 Fiziksel DNA

| Parametre | Değer | Gerekçe |
|---|---|---|
| `dim` | 256 | Evrimle büyütülebilir (Net2WiderNet). Başlangıçta hafif. |
| `n_layers` | **12** | **4K + (4R + 4M alternating) + 4K — mükemmel 4-4-4 simetri** |
| `n_heads` | 4 | head_dim=64 sağlar (sağlıklı dikkat kalitesi) |
| `n_kv_heads` | 2 | GQA: 2 head başına 1 KV paylaşımı → hız (standart attn'de) |
| `ffn_dim` | 768 | dim × 3 (evrimle büyütülebilir) |
| `vocab_size` | 26112 | 128 hizalı, Tensör Çekirdekleri tam verim |
| `mtp_depth` | 2 | Orta yol (Meta 2024), kapasite çalmadan önsezi |
| `max_seq_len` | 512 | SkyLadder ile kademeli artacak |
| MLA `kv_lora_rank` | 64 | dim/4 |
| MLA `q_lora_rank` | 128 | dim/2 |
| MLA `qk_nope_head_dim` | 32 | head_dim/2 (decoupled) |
| MLA `qk_rope_head_dim` | 32 | head_dim/2 |
| MLA `v_head_dim` | 64 | head_dim |

### 1.2 Topolojik Dizilim (Hibrit Çift Sandviç)

```
Katman  0:  [Kerple]     ─┐
Katman  1:  [Kerple]      │ Giriş Bariyeri (uzaklık algısı)
Katman  2:  [p-RoPE]      │
Katman  3:  [MLA]         │
Katman  4:  [p-RoPE]      │
Katman  5:  [MLA]         │ İşlem Merkezi (alternating R/M)
Katman  6:  [p-RoPE]      │ — açık-pozisyon p-RoPE ile latent-pozisyon MLA
Katman  7:  [MLA]         │   her diğer katmanda dönüşümlü
Katman  8:  [p-RoPE]      │
Katman  9:  [MLA]         │
Katman 10:  [Kerple]      │ Çıkış Bariyeri (length extrapolation)
Katman 11:  [Kerple]     ─┘
```

**Tasarım kararları:**
- İşlemci merkezi `R` ile başlar: Kerple-bariyer'den latent-pozisyona geçişi açık-pozisyon p-RoPE ile köprüler.
- İşlemci merkezi `M` ile biter (Katman 9): exit Kerple bariyerine **latent-stable** hidden state beslenir → Kerple'nin uzunluk-ekstrapolasyonuna teorik destek.
- Bariyer kalınlığı 2-2 simetrik; bariyeri kalınlaştırmak `grow_depth_kerple_*` evrim genine bırakılır.

### 1.3 Tahmini Parametre Dağılımı (~17.65M)

| Bileşen | Parametre |
|---|---|
| Embedding (26112 × 256, paylaşımlı) | ~6.685M |
| 4 Kerple Block (standart attn + SwiGLU 768) | ~3.148M |
| 4 p-RoPE Block | ~3.148M |
| 4 MLA Block (kv_lora=64, q_lora=128, decoupled RoPE 32+32) | ~3.080M |
| MTP Head (2 adet, standart adapter) | ~1.575M |
| Final RMSNorm + mHC | ~0.012M |
| **Toplam** | **~17.65M** |

---

## 2. KALICI DNA vs EVRİMLEŞEBİLİR GENLER

### 2.1 Gerçekten Kalıcı (Asla Değiştirilemez)

| Parametre | Neden |
|---|---|
| `vocab_size` | Tokenizer'a bağlı. Tüm token-anlam eşleşmelerini bozar. |
| Mevcut blokların iç yapısı | Eğitilmiş ağırlıklar korunmalı. Yeni blok farklı olabilir ama eskiye dokunulmaz. |

### 2.2 Evrimle Büyütülebilir

| Parametre | Mutasyon | Zorluk |
|---|---|---|
| `n_layers` (derinlik) | `grow_depth_*` | Kolay — MSG zırhı ile |
| `ffn_dim` (katman başına) | `grow_ffn_msg` | Kolay — sıfır-init |
| `dim` (residual genişlik) | `grow_width_msg` | ÇOK ZOR — tüm modeli yeniden boyutlandırır |
| `max_seq_len` | Buffer yeniden tahsisi | Orta |
| `mtp_depth` | Yeni MTP head ekleme | Kolay |
| Katman türleri | Yabancı organ enjeksiyonu | Zor — yeni sınıflar gerekir |
| Topoloji | Cross-layer bağlantılar | Zor — forward döngüsü değişir |

---

## 3. EVRİM GEN HAVUZU (The Mutation Pool)

Tüm büyümeler MSG (Masked Sub-Network Growth) protokolüyle yapılır. Yeni eklenen her parça `mask=0.0` ile başlatılır → ana modelin çıktısı milimetre bile kaymaz → eğitimle yavaşça uyanır.

### TIER 1: Standart Dikey Büyüme (Lansman Günü Hazır)
Mevcut `Block` sınıfını kullanır. İmplementasyonu en kolay olanlar.

| Gen Adı | Ne Yapar | Nereye Ekler | pos_type |
|---|---|---|---|
| `no_op` | Kontrol grubu, hiçbir şey yapmaz | — | — |
| `grow_depth_prope_mid` | p-RoPE işlemci katmanı ekler | Ortaya (index = len/2) | p_rope |
| `grow_depth_prope_back` | p-RoPE kapasitesi artırır | Son Kerple'dan hemen önce | p_rope |
| `grow_depth_kerple_front` | Giriş bariyerini kalınlaştırır | Öndeki Kerple'ların sonuna | kerple |
| `grow_depth_kerple_back` | Çıkış bariyerini kalınlaştırır | Sondaki Kerple'ların başına | kerple |
| `grow_ffn_msg` | Bir katmanın hafızasını (FFN) genişletir | Mevcut blok içinde | — |

### TIER 2: Yabancı Organ Enjeksiyonu (Yeni Sınıflar Gerektirir)
Tohum modelinde OLMAYAN, tamamen 3. tür katmanlar. Her biri için `model.py`'de yeni bir `Block` varyantı yazılmalıdır.

| Gen Adı | Ne Yapar | Gerekli Yeni Sınıf |
|---|---|---|
| `inject_diff_attention_mid` | Gürültü/halüsinasyon silen Differential Attention ekler | `DiffAttentionBlock` |
| `inject_nope_layer_mid` | Pozisyonsuz saf anlamsal katman ekler | `NoPEBlock` |
| `inject_relu2_attention_mid` | Seyrek ve hızlı ReLU² dikkat ekler | `ReLU2AttentionBlock` |
| `inject_mla_attention_mid` | DeepSeek MLA — KV cache'i 5-13× sıkıştıran low-rank latent attention | `MLABlock` |

**Çalışma prensibi:** Yeni sınıf, mevcut `Block` ile aynı `forward(x, mask)` arayüzünü paylaşır. `MaskedBlock` içine sarılarak `mask=0.0` ile araya eklenir. Ana model farkı bile anlamaz.

### TIER 3: Topolojik Bükülme (Alien Mimari Keşfi)
Katman eklemek yerine, mevcut katmanlar arasındaki bilgi akışını yeniden kablolamak. Evrimin en heyecan verici ve projeyi standart "model büyütme" işlerinden ayıran asıl vizyon budur. Model henüz küçük ve çevikken (dim=256) karmaşık cross-layer bağlantıların keşfedilmesi gerekir.

| Gen Adı | Ne Yapar | Karmaşıklık |
|---|---|---|
| `add_cross_layer_connection` | Uzak 2 katman arasına MSG korumalı skip-connection köprüsü kurar | Yüksek |

**Çalışma prensibi:** `MindAIModel.forward` döngüsü, ara katman çıktılarını bir `dict`'te tutar. Cross-connection, kaynak katmanın çıktısını hedef katmanın girişine `mask * proj(source) + (1-mask) * x` formülüyle enjekte eder. Eğitim sırasında yeni bir skip-connection keşfetmek, manuel olarak ResNet icat etmeye benzer. `torch.compile` yeniden derleme maliyeti bu bilimsel keşif için ödenmeye değer bir bedeldir.

### TIER 4: Genişlik Büyümesi — Net2WiderNet (Kaba Kuvvet)
Modelin omurgası olan `dim` boyutunu büyütür. Bu "yeni bir zeka türü" değil, sadece mevcut yapıyı "daha şişman" yapmaktır. Bu yüzden en son aşamada, model topolojik olarak olgunlaştıktan sonra uygulanmalıdır.

| Gen Adı | Ne Yapar | Karmaşıklık |
|---|---|---|
| `grow_width_msg` | dim'i ayrık dizide büyütür (256→384→512→768→1024) | ~110+ tensör (her parametre) |

**Çalışma prensibi (Net2WiderNet — `head_dim=64` sabit invariant):**
1. dim ayrık dizide büyür: {256, 384, 512, 768, 1024}. Çift `n_heads` ve head_dim=64 garanti.
2. `n_heads` orantılı büyür: 4 → 6 → 8 → 12 → 16. Yeni head'lerin Q/K/V/O ağırlıkları SIFIR (function-preserving).
3. `n_kv_heads` step-up: n_heads ≥ 8 → n_kv_heads = n_heads/2 (GQA dengesi).
4. FFN, MTP, exotic varyantlar (DiffAttn/NoPE/ReLU²/MLA), cross-conn projeksiyonları sıfır-pad ile genişletilir (atomic).
5. Optimizer state (`exp_avg`, `exp_avg_sq`) zero-pad ile yeniden yapılandırılır.

> **NOT (canonical disiplin):** `growth_factor=1.5` veya benzeri sürekli oranlar **kullanılmaz** — head_dim invariant'ı kırar. Detaylı dim dizisi: `MASTER_ARCHITECTURE_DECISION.md §7`.

### TIER 5: PARK — Mamba/SSM Hibrit (Şu an scope dışı)
Mamba ve diğer state-space hibrit blokları, kısa max_seq_len'de tournament onları adil değerlendiremediği için bu sürümde **dışlandı**. `max_seq_len ≥ 2048` ramp tamamlanıp uzun-bağlam darboğaz sinyali görüldüğünde TIER 5 unlock kararı yeniden ele alınır. Detay: `MASTER_ARCHITECTURE_DECISION.md §1 (D5)`.

---

## 4. EVRİM SENARYOSU ÖRNEĞİ (illüstratif — sayısal hedef değil)

```
Gün 1:   17.65M params | dim=256 | 12 katman | [KK-RMRMRMRM-KK]
         ↓ grow_depth_prope_mid kazanır
Gün 3:   18.4M params | dim=256 | 13 katman | [KK-RMR·R·MRMRM-KK]
         ↓ grow_ffn_msg kazanır (katman 5 FFN: 768→1536)
Gün 5:   19.2M params | dim=256 | 13 katman | [KK-RMR·R̃·MRMRM-KK]
         ↓ inject_mla_attention_mid kazanır (tüm TIER'lar Day 1'den açık — MASTER §3)
Gün 9:   20.6M params | dim=256 | 14 katman | [KK-RMR·M·R̃·MRMRM-KK]
         ↓ add_cross_layer_connection (sinyal-temelli hedef seçimi — MASTER §10)
Gün 14:  19.4M params | dim=256 | 12 katman | Topolojisi bükülmüş model
         ↓ TIER 2: inject_diff_attention_mid kazanır
Gün 22:  20.5M params | dim=256 | 13 katman | [KK-RRR·D·M·R̃·RRR-KK]
         ↓ ... evrim devam eder, n_layers büyür ...
Gün 40:  60M params   | dim=384 | 16 katman | TIER 4 ilk açıldı (W1)
Gün 60:  150M params  | dim=512 | 22 katman | TIER 4 W2 (n_heads=8, n_kv_heads=4)
```

`K`=Kerple, `R`=p-RoPE, `M`=MLA, `D`=DiffAttention, `R̃`=Genişletilmiş FFN'li RoPE, `·`=MSG ile eklenen.

> **Uyarı:** Yukarıdaki sayılar **senaryo tasvir** amaçlı; tournament sonuçları + RTX 3090 24GB VRAM bütçesi (`MASTER_ARCHITECTURE_DECISION.md §6`) gerçek yörüngeyi belirler. "150M / Gün 60" hedef değildir.
