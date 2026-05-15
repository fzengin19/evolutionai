# Plan — 1B Token Coverage + LR Çözünürlük + Context Window Uyumlandırma

## 0. Hedef cümlesi

EvolutionAI V0 corpus'u **1B token** (500M TR + 500M EN) hazır. Mevcut
`TRAIN_FULL` 30,000 step ile **sadece 492M token** (~0.49 epoch) görüyor.
Aynı zamanda LR şeması warmup/decay civarında "katı" ve **tournament
commit'leri sırasında AdamW momentum'unun sıfırlanmasıyla effective LR
sıçrıyor** (gerçek peak_lr yumuşak ama optimizer state sertliği yüksek).

Bu plan üç sorunu **tek bir tutarlı standartta** çözmeyi hedefliyor:

| Eksen | Mevcut | Sorun | Çözüm yönü |
|---|---|---|---|
| **Step bütçesi** | 30k × b=64 × s=256 = 492M tok | Corpus'un yarısı görülmüyor; tekrar yok ama "yarım epoch" | 50k step → 819M tok (~0.82 epoch, ≤1.0 garantili) |
| **LR çözünürlüğü** | warmup=500, decay=3000 (10%), min_lr=0 | Warmup kısa, decay sıfıra ineriyor, micro-tuning kaybolur | warmup=1500, decay=7500 (15%), min_lr=1e-5 |
| **Commit-anı LR sertliği** | optim rebuild → momentum kaybı → effective sıçrama | Net peak_lr sürekli ama AdamW (m,v) sıfırı = açık gradient | Post-commit LR damping: N step boyunca lr × 0.7 → yumuşak ısı |
| **Context window** | SkyLadder L0-L3 observable-only; train batches 256'da kalıyor | Ramp telemetrisi var ama gerçek seq_len değişmiyor | (advisor karar) observable-only kalsın mı yoksa actually-active mi? |

---

## 1. Token bütçesi ve epoch hesabı (fiziksel doğrulama yapıldı)

### Mevcut durum

- **Corpus** (fiziksel `ls -lah data/tokenized/*.bin`):
  - `tr_train.bin` = 945 MB, `en_train.bin` = 945 MB
  - `corpus.py:19` `DTYPE = np.uint16` (2 byte/token)
  - Token sayısı = 945 × 1024² / 2 ≈ **472.4M tok/dil × 2 = 944.6M token toplam**
  - Yani "1B token" gerçekte ~944.6M (5.4% rounding).
- **Step başına tüketim**: `batch_size=64 × seq_len=256 = 16,384 tok/step`.
- **Mevcut TRAIN_FULL**: 30,000 step → **491.5M token** ≈ **0.52 epoch** (944.6M baz).

### Hedef coverage (944.6M baseline)

| total_steps | Token (s=256) | Epoch | Risk |
|---|---|---|---|
| 30,000 (şimdiki) | 492M | 0.52 | Coverage yarım |
| 50,000 (öneri) | 819M | **0.87** | **Güvenli, ~%13 buffer** |
| 55,000 | 901M | 0.95 | Sınırda |
| 57,690 | 944.7M | ~1.0 | **Kesin replay başlar** |
| 60,000 | 983M | 1.04 | Replay |

**Karar (advisor onaylı): `total_steps = 50,000`**
- Replay-güvenli (0.87 epoch, %13 buffer).
- 50,000 × 0.185 s/step ≈ **2 saat 34 dakika** ana eğitim (tournament süreleri hariç).
- Tournament'lar wall-clock'ı ~%15-20 artırır → toplam **~3 saat**.

> "Replay yok" sampler seviyesinde değil, beklenen değer seviyesinde:
> `random_batch` rastgele başlangıç indexleri ile çalışıyor (replacement). 0.87
> epoch coverage = her token'ın görülme beklentisi 0.87. LLM eğitiminde standart.

### Replay garantisi

`mind/data/corpus.py`'deki memmap sampler **`np.random.choice` with replacement** olarak yapılıyor (rastgele başlangıç indexleri). Yani teknik olarak 1 epoch dolmadan da bazı token'lar 2 kez görülebilir. **"Replay yok"** garantisi tek-tek token seviyesinde değil, **beklenen değer seviyesinde**: 0.82 epoch ortalama, her token'ın görülme beklentisi 0.82. Bu zaten LLM eğitiminde standart yaklaşım.

> Not: Tam tek-geçişli (`without replacement`) eğitim için corpus.py'de
> permütasyon sampler'ı gerekir; bu V1 hedefi, V0'a fazlalık.

---

## 2. LR şeması — çözünürlük analizi

### Mevcut WSD sertliği

```
warmup phase  (0..500):     ΔLR/step = 3e-4 / 500 = 6e-7
stable phase  (500..27000): ΔLR/step = 0
decay phase   (27000..30000): max ΔLR/step ≈ π × 3e-4 / (2 × 3000) ≈ 1.6e-7
```

Pure-LR sertlik **çok düşük**. Per-step delta'lar küçük.

### Asıl sertlik kaynağı: AdamW (m,v) state'inin kalibresizliği

`mind/training/engine.py:632-633` — bir tournament COMMIT ederse:

```python
if outcome.new_optim is not None:
    optim = outcome.new_optim   # build_optimizer ile fresh AdamW
```

Yeni AdamW = `m=0, v=0` her parametre için. **Magnitude analizi (advisor düzeltmesi)**:

PyTorch `torch.optim.AdamW` bias correction'ı **default açık**. t=1 (fresh):
```
bias_correction1 = 1 - 0.9¹ = 0.1
bias_correction2 = 1 - 0.95¹ = 0.05
m_1 = 0.1·g
v_1 = 0.05·g²
step_size = lr / bias_correction1 = 10·lr
denom = √(v_1 / bias_correction2) + ε = √(g²) + ε = |g| + ε
update = step_size × m_1 / denom = 10·lr × 0.1·g / (|g| + ε) ≈ lr · sign(g)
```

**İlk-step magnitude ≈ steady-state AdamW ile aynı: ~lr · sign(g)**. Yani
"3-5× LR sıçraması" hipotezi **yanlıştı** (önceki versiyonda bias correction
unutuldu). Magnitude değil, asıl sorun:

- **Direction noise**: steady-state AdamW'de `m` momentum yumuşatma yapar
  (~0.9 EWMA history). Reset sonrası ilk ~10-20 step boyunca `m ≈ g` —
  per-step gradient gürültüsü direkt yansır.
- **Per-param adaptive scaling kaybı**: `v` ≈ EWMA(g²) per-param varyans
  haritasıdır. Reset sonrası `v_t = g_t²` her step için — büyük-gradient
  parametreler için adaptive küçültme yok. Step direction her parametre
  için anlık gradient yönünde.

**Sonuç**: Effective LR sıçraması değil, **adaptive scaling'in yeniden
kalibre olmasına ~10-20 step gerekir**. Bu pencerede direction-noise
yüksek, optimizer'ın güvensiz adımları gradient-tracking modunda kalır.

### Çözüm: post-commit damping (revize edilmiş parametrelerle)

```python
def post_commit_damping(steps_since_commit: int, damp_window: int = 100, factor: float = 0.85) -> float:
    """Linear interpolation: damp_window step boyunca factor → 1.0."""
    if steps_since_commit >= damp_window:
        return 1.0
    if damp_window <= 0:
        return 1.0
    progress = steps_since_commit / damp_window
    return factor + (1.0 - factor) * progress
```

**Revize parametreleri (advisor önerisiyle):**
- `damp_window = 100` (was 200) — 200 step overkill; (m,v) kalibrasyonu ~10-20 step
  içinde toparlanır, 100 step damping zarif ısınma için yeterli.
- `damp_factor = 0.85` (was 0.7) — daha hafif damping; rationale "magnitude
  sıçraması" değil "direction noise" olunca 0.7 gibi sert kısıtlama gereksiz.

**Davranış:**
- step 0 (commit): lr × 0.85
- step 50: lr × 0.925
- step 100: lr × 1.0 (normal)

Toplam damping süresi: 100 × 0.185 s ≈ **18.5 saniye** (eski plan 37s).

> **Alternatif olarak ele alındı + reddedildi**: AdamW state'ini tamamen yeniden inşa etmek yerine, eski state'ten compatible kısımları kopyala. Carry-over fragil (width/depth değişikliklerinde shape-mismatch) → reject.

### Önerilen yeni WSD parametreleri

```python
total_steps = 50_000
warmup_steps = 1_500          # 500 → 1500 (3×): erken instabiliteye karşı geniş ısı
decay_steps  = 7_500          # 3k → 7.5k (10% → 15%): final yumuşak iniş
peak_lr = 3e-4                # değişmedi (4.2M param için tested)
min_lr = 1e-5                 # 0 → 1e-5: cosine sıfıra inerken micro-tuning kalsın
```

Yeni sertlik:
```
warmup (0..1500):       ΔLR/step = 3e-4 / 1500 = 2e-7   (3× daha yumuşak)
stable (1500..42500):   ΔLR/step = 0
decay  (42500..50000):  max ΔLR/step ≈ π × (3e-4 - 1e-5) / (2 × 7500) ≈ 6e-8  (2.6× yumuşak)
```

### Post-commit damping

```python
post_commit_damp_window: int = 200       # step
post_commit_damp_factor: float = 0.7     # ilk-step çarpanı
```

200 step × 0.185 s ≈ **37 saniye damping** her commit sonrası. Bu süre içinde:
- step 0: lr × 0.7
- step 100: lr × 0.85
- step 200: lr × 1.0 (normal)

---

## 3. Tournament süresince LR ne yapar?

Şu an: tournament `orchestrator.run_tournament` ana training loop'undan **bağımsız** koşar (probe.py kendi `probe_optim = AdamW` yapıyor). Ana step counter ilerlemediği için `WSDSchedule.lr_at(step)` aynı değeri döner. Tournament 60s sürse de wall-clock'ta LR donar.

**Bu zaten doğru davranış.** Değişmeyecek.

Sonra commit olur → optim rebuild → **damping başlar** (yeni mekanizma).

---

## 4. Context window (SkyLadder) — açık karar noktası

### Mevcut durum (memory'den)

```
[SkyLadder ramp observable-only] — Faz 13 wires the ramp to fire but train 
batches still use startup seq_len; corpus extension is deferred.
```

Yani şu an:
- L0=256, L1=512, L2=1024, L3=2048 ramp logic'i çalışıyor
- `RampDecision.ramp=True` olursa `apply_ramp` çağrılıyor
- Position module buffers reallocate ediliyor
- Ama **train_corpus.random_batch(...) hâlâ `cfg.seq_len=256` veriyor**
- Sonuç: ramp tetiklenir, log'lanır, ama gerçek eğitim seq_len'i değişmez

### İki seçenek

**Seçenek A: Observable-only kalsın** (Faz 13 kararı)
- Pro: Faz 13 master plan'da deferred, kullanıcı onayladı
- Pro: Corpus extension fazlalık iş, V0 tamamlanmadan dokunmamak doğru
- Con: 50k step'in tamamı seq_len=256'da geçer → context window eğitimi yok

**Seçenek B: Train batch seq_len ramp'a bağlansın** (active)
- `_draw_train_batch` `skyladder_state.max_seq_len` okur, dinamik seq_len verir
- Pro: Gerçek long-context eğitimi olur
- Con: Batch tensor shape değişir → memmap sampler refactor, padding/truncation, attention masking
- Con: Compute artar (s=2048 → 8× s=256), wall-clock büyür
- Con: 1B corpus seq=256 token bütünlüğünde tokenize edildi — long seq için corpus chunking değişmeli

**Tavsiyem**: Seçenek A (observable-only kalsın). 1B coverage + LR çözünürlük + commit damping zaten büyük bir uyumlandırma; CW activation ayrı faz olarak ele alınmalı (V0.5).

### Eğer Seçenek A — token bütçesi hesabı tek seq_len üzerinden

50k × 16,384 = 819M token sabit. SkyLadder ramp tetiklense bile bu sayı değişmez (train_corpus seq_len=256 sabit).

### Eğer Seçenek B — token bütçesi değişken

```
L0 (0..N0 step):        16,384 tok/step
L1 (N0..N1 step):       32,768 tok/step
L2 (N1..N2 step):       65,536 tok/step
L3 (N2..total_steps):  131,072 tok/step
```

Ortalama ~50K tok/step varsayımıyla 50k step = 2.5B token → corpus 2.5× replay. Tehlikeli. Seçenek B alınırsa `total_steps` 20-25k'ya çekilmeli ve SkyLadder commits_to_unlock_next 5 → 2 düşürülmeli.

> **Bu plan Seçenek A varsayımıyla yazıldı**. Seçenek B isteniyorsa ayrı plan.

---

## 5. Sekonder ayarlamalar

### val_every: 100 SABİT KALIYOR (advisor onaylı)

Plato detector (`mind/signals/monitors.py:detect_plato`) **step-tabanlı
pencere** kullanıyor: `plato_window_steps = 1000` (SignalsConfig:451).

- val_every=100 → 1000 step penceresinde **10 val entry**
- val_every=150 → 1000 step penceresinde **6-7 val entry** (1.5× seyrek)
- `min_points = 3` (hardcoded) → 6-7 yeterli ama EMA slope hassasiyeti azalır

False-negative tournament miss riski **var**. Onun yerine val_every=100'de
kal. Wall-clock overhead'i kabul edilir (50k step'te ~500 val × 2s = 1000s
≈ 16 dakika).

### ckpt_every: 2000 → 3000

- Mevcut: 30k/2k = 15 ckpt. 50k/2k = 25 ckpt → disk kullanımı 1.7×.
- Yeni: 50k/3k ≈ 17 ckpt → ~aynı sayı. Disk I/O yumuşak.

### log_every: 10 (değişmiyor)

- Per-10-step `.item()` sync'i tutarlı, freeze instrumentation buna dayalı.

### grad_clip + weight_decay + betas: değişmiyor

- 1.0 grad_clip, 0.01 weight_decay, AdamW (0.9, 0.95) tested ve stable.

---

## 6. Değişecek dosyalar

### 6.1. `mind/config.py`

```python
TRAIN_FULL = TrainPreset(
    total_steps=50_000,               # was 30_000 — 0.87 epoch over 944.6M tokens
    batch_size=64,
    seq_len=256,
    peak_lr=3e-4,
    warmup_steps=1_500,               # was 500 — 3× yumuşak başlangıç
    val_every=100,                    # SABİT — plato detector entry yoğunluğu
    val_batches=4,
    ckpt_every=3_000,                 # was 2_000 — disk I/O dengesi
    log_every=10,
    weight_decay=0.01,
    grad_clip=1.0,
    seed=42,
    run_name="v0_genesis",
)
```

Yorum bloğunu güncelle: "30k step → 50k step çünkü 1B corpus'u 0.82 epoch
ile kapsasın; epoch tekrarı yok; replay buffer'ı %18."

### 6.2. `mind/training/scheduler.py` — `WSDSchedule` ek alanlar + post-commit damping

```python
@dataclass
class WSDSchedule:
    peak_lr: float
    total_steps: int
    warmup_steps: int = 1_500
    decay_steps: int = 0
    min_lr: float = 1e-5              # was 0.0
    # Post-commit damping — tournament COMMIT'leri sonrası ilk N step için
    # LR'ı linear olarak factor → 1.0 yumuşatır. AdamW momentum reset'inin
    # effective LR sıçramasını dengeler.
    post_commit_damp_window: int = 100      # was 200 — (m,v) kalibrasyonu ~10-20 step
    post_commit_damp_factor: float = 0.85   # was 0.7 — magnitude sıçraması yok, direction noise için yumuşak damping

    def __post_init__(self) -> None:
        if self.decay_steps == 0:
            self.decay_steps = max(1, int(self.total_steps * 0.15))   # was //10
        ...

    def damping_factor(self, steps_since_commit: int) -> float:
        """Linear interp: factor (at 0) → 1.0 (at damp_window)."""
        if steps_since_commit >= self.post_commit_damp_window:
            return 1.0
        if self.post_commit_damp_window <= 0:
            return 1.0
        progress = steps_since_commit / self.post_commit_damp_window
        return self.post_commit_damp_factor + (1.0 - self.post_commit_damp_factor) * progress

    def lr_at_with_damping(self, step: int, last_commit_step: int | None) -> float:
        """LR with post-commit damping applied."""
        base = self.lr_at(step)
        if last_commit_step is None:
            return base
        damp = self.damping_factor(step - last_commit_step)
        return base * damp
```

> **Not**: `lr_at(step)` mevcut imzası **kırılmadan** kalır. Damping
> opsiyonel: `lr_at_with_damping` ayrı method. Engine onu kullanır.

### 6.3. `mind/training/engine.py`

```python
# State machine'e commit step takibi ekle (veya engine-local var):
last_commit_step: int | None = None   # tournament commit'in olduğu step

# Loop içinde her step:
lr = sched.lr_at_with_damping(step, last_commit_step)
apply_lr(optim, lr)

# Tournament COMMIT olduğunda:
if outcome.verdict.winner_idx is not None:
    ...
    optim = outcome.new_optim
    last_commit_step = progress.step     # damping başlasın
```

Engine-local state yeterli; SM state'e koymaya gerek yok (checkpoint resume
sırasında damping kaybı ihmal edilebilir — kalan ~200 step önemli değil).

### 6.4. Tests

- `tests/unit/test_scheduler.py` (var ise) — yeni damping davranışını test et.
- `tests/integration/test_train_full_smoke.py` — `TrainPreset` yeni total_steps doğrula.
- `tests/integration/test_engine_*` — engine'in last_commit_step takip ettiğini test et (mock commit ile).

---

## 7. UI etkisi

Hiç. Kullanıcı kararı (`[No UI knobs]`): web UI sadece preset adı seçer
(`smoke`/`full`). Step/LR/CW config'te.

`pollSignals` zaten `progress.lr` okuyor — yeni damping değeri otomatik
yansır, ekstra alan yok.

---

## 8. Sanity checklist (uygulama sonrası verify)

1. `python -c "from mind.config import TRAIN_FULL; print(TRAIN_FULL.total_steps)"` → 50000
2. `python -c "from mind.training.scheduler import WSDSchedule; s=WSDSchedule(3e-4, 50000, 1500); print(s.lr_at(0), s.lr_at(750), s.lr_at(25000), s.lr_at(49999))"` → ~2e-7, ~1.5e-4, ~3e-4, ~1e-5
3. `python -c "from mind.training.scheduler import WSDSchedule; s=WSDSchedule(3e-4, 50000, 1500); print(s.damping_factor(0), s.damping_factor(50), s.damping_factor(100))"` → 0.85, 0.925, 1.0
4. pytest tests/ — re-roll testlerine zarar verme (zaten ayrı modüller)
5. Smoke run: `total_steps=100` ile 1 turnuva fire et, LR donmasını gözle

---

## 9. Kararlar (advisor sonrası — açık soru kalmadı)

1. **`total_steps=50,000`** — sabit. 0.87 epoch coverage (944.6M corpus baseline), %13 buffer. 60k bu seq=256 için aşırı.
2. **Post-commit damping** — `factor=0.85, window=100`. Math düzeltildi: magnitude sıçraması değil, direction noise + (m,v) kalibrasyonu sorunu. Bu yumuşak parametreler defensible.
3. **`min_lr=1e-5`** — onaylı. Cosine sıfıra inerken micro-tuning kalsın.
4. **`warmup_steps=1500`** — onaylı. %3 fraction, Chinchilla altında ama β2=0.95 ile küçük model için makul.
5. **Context window** — Seçenek A (observable-only) onaylı. Active CW corpus chunking + attention mask reform gerektirir; V0.5 faz.
6. **`val_every=100`** — sabit. Plato detector entry yoğunluğu için 150'ye düşürmek false-negative riskini artırır.
