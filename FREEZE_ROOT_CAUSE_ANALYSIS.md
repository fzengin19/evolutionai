# Ekran Donması — Kök Neden Analizi

**Kullanıcı raporu** (kritik teşhis girdisi):
- Donma **normal training** sırasında oluyor (turnuva sırasında değil)
- Düzensiz/rastgele aralıklar, tek bir pattern yok
- → **Snapshot/probe hipotezi elenir**

---

## 1. Normal training loop'unda neler oluyor (engine.py:274-410)

Her step için (yaklaşık ~185 ms wall-time, 5.4 batch/sn @89K tok/s):

| Adım | GPU iş yükü | Sync point? |
|---|---|---|
| `_draw_train_batch` (memmap slice + numpy random.choice) | 0 (CPU) | — |
| `_batch_to_device` (numpy → GPU) | PCIe DMA ~1ms | sync (pageable mem) |
| `optim.zero_grad(set_to_none=True)` | hafıza | — |
| `model(inp)` forward (autocast fp16) | büyük compute kernel | — |
| `F.cross_entropy` | reduce kernel | — |
| `scaler.scale_loss(loss).backward()` | büyük gradient kernel | — |
| `scaler.unscale_(optim)` | gradient × 1/scale kernel | — |
| `clip_grad_norm_` | L2 norm reduce, intermediate alloc | partial sync |
| `scaler.step(optim)` | Adam update kernels (4.2M param) | — |
| **`scaler.update()`** | scale güncelleme | **GPU→CPU sync (found_inf read)** |
| `precision.underflow.observe(...)` | sayaç güncelleme | minimal |
| Her 10 step `.item()` x 2 | — | sync |

**Per-step sync points**: `scaler.update()` her step → her ~185ms'de bir GPU/CPU senkronizasyonu.

**Periodic** (her 100 step ≈ 18.5 sn):
- `_eval_loss`: 4× forward + 4× `.item()` sync → toplam ~200-300 ms duraklama
- signal_collector snapshot, watchdog tick

**Periodic** (her 2000 step ≈ 370 sn):
- Checkpoint save: `torch.save()` ~50 MB disk I/O → ~1-2 sn disk pause

---

## 2. Donma için olası kod-seviyesi nedenler (sıralama: olası→olası değil)

### A. **🟡 `scaler.update()` her step GPU sync (orta olasılık)**

PyTorch AMP GradScaler her step `scaler.update()` çağırıyor → bu, GPU'da hesaplanan `found_inf` bayrağını CPU'ya çekmek için **küçük bir sync** yapar. Normalde 100 μs'den az ama AMD ROCm üzerinde driver-level sync kalitesi şüpheli. **Birikme**: 5 batch/sn × her saniye 5 sync = 5 saniyede 25 sync. Tek başına freeze yapmaz ama compositor frame budget'ını törpüleyebilir.

### B. **🔴 ROCm + Wayland tek-GPU paylaşımı (en olası)**

gfx1032 (RX 6600/6650 XT) compute + display aynı queue. ROCm compute kernel'leri **preemptible değil**. Bir kernel >16 ms aldığında Wayland compositor yeni frame çizemez. 4.2M model + b=64, s=256, 4 katman: forward + backward kernel'leri ~30-50 ms olabiliyor. **Bu süre boyunca display blok.**

Düzensiz görünmesi:
- TR/EN bucket farklı token dağılımları
- Validation her 100 step uzun kompozit kernel
- GPU clock throttling (sıcaklık) kernel sürelerini dalgalandırır
- Compositor kendi schedule döngüsünde — frame deadline'ı kaçırınca düşürür

**Bu kod sorunu değil environment/scheduler sorunu**. Kod tarafında düşürebilirsin (batch küçült) ama tam çözüm sistem seviyesinde.

### C. **🟡 PyTorch/HIP caching allocator fragmantasyonu (olası)**

PyTorch'un caching memory allocator, ROCm üzerinde periyodik olarak driver-level `hipFree`/`hipMalloc` çağrıları yapar. Bu çağrılar VRAM heap'i kompakt eder veya driver mutex altında çalışır. **Random olarak** tetiklenir — allocation/free pattern'ine bağlı. Görünüm: kısa freezeler, kullanım grafiği dipler.

`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` env var ile düzelir (ROCm yeni versiyonlarında).

### D. **🟢 memmap cold-page faults (zayıf — sadece erken stepler)**

990 MB tr_train.bin yeni dosya. İlk run'da random batch okuma → kernel page cache'e yükleyene kadar page fault. ~100 μs/page × 8 page/batch ≈ 800 μs ek latency. **Step 10000+ sonrası ısınmış** olmalı → user'ın gözlediği aralıklı freezeyi açıklamaz.

### E. **🟢 `clip_grad_norm_` intermediate allocations (zayıf)**

L2 norm hesaplaması intermediate tensor allocate eder. AMD allocator bunları cache'liyor olmalı. Sürekli aynı boyut → cache hit. **Ancak commit sonrası** model boyutu değişirse fragmantasyon olabilir.

### F. **🟢 Python GIL / GC pauses (zayıf)**

Python 3.x GC her ~5-10 saniyede gen-2 sweep. EngineProgress.history büyüyor (val_every × 300 entry = ~300 dict, ufak). Engine'in tek thread olduğu için GIL pause düşük. **Olasılık düşük.**

### G. **🔵 `precision.scaler.unscale_` allocation (orta-düşük)**

ROCm'de GradScaler.unscale_ tüm gradientleri tarayıp fp32 buffer'a çarpıyor. Geçici tensor allocate eder. 4.2M param × 4 byte = 16.8 MB temp. Her step alloc/free. **Cache'lenmiş olmalı ama allocator state'ine bağlı.**

---

## 3. AMD/ROCm spesifik ekstra hipotezler

- **SDMA engine kararsızlığı**: `HSA_ENABLE_SDMA=0` ile devre dışı bırak. Bazı RDNA2 driver sürümlerinde fix
- **PCIe link state**: `aspm=off` kernel param bazen yardımcı
- **Wayland compositor**: KDE Wayland vs GNOME Mutter vs Sway farklı GPU yönetimi — X11 daha olgun ROCm ile
- **GPU power state**: kart sürekli max boost'ta çalışmıyorsa, clock değişimleri kernel sürelerini dalgalandırır → görünür glitch

---

## 4. Önerdiğim teşhis adımları (KOD DEĞİŞİKLİĞİ ÖNCE DEĞİL)

### Adım 1: Donma zamanını yakala
Donma olduğunda:
- s-step UI değerini not et
- Phase ne? (training / validating / EVALUATING / COMMITTING)
- Donma süresi (1 sn? 5 sn? 30 sn?)
- 5 donma sonrası örüntü var mı?

### Adım 2: ROCm-side environment toggle (no code change)
Test sırası:
```bash
# A) Disable SDMA — ROCm'de yaygın workaround
HSA_ENABLE_SDMA=0 ... python scripts/serve.py

# B) Expandable segments — caching allocator fragmantasyonunu azaltır
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True ... python scripts/serve.py

# C) Force synchronous launches — kernel'ler arası bekletme, GPU compositor breathing
HIP_LAUNCH_BLOCKING=1 ... python scripts/serve.py
# (training yavaşlatır ama donma kaynağını teyit eder — donma giderse compute backlog kanıtlanır)
```

### Adım 3: GPU kullanımı + frame timing
```bash
# Donma anında:
radeontop -d -    # GPU saturation pattern
journalctl -k -f  # kernel logs (gpu reset, lockup mesajları?)
```

### Adım 4: Compositor tarafında
- X11 oturum dene (Wayland yerine)
- Donma sürerse compute kaynak — gitmezse compositor kaynak

---

## 5. Kod-level mitigasyon (teşhis sonrası)

ENV değişkenleri çalışmadıysa kod tarafında:

| Değişiklik | Etki | Maliyet |
|---|---|---|
| `cfg.batch_size` 64 → 32 | Per-step kernel süresi yarıya, compositor breathing | Throughput %20-30 düşer |
| `log_every` 10 → 50 | .item() sync'ler %80 azalır | Marjinal |
| `val_every` 100 → 200 | Eval pause yarıya | val_loss curve daha kaba |
| **`scaler` skip every step** | mixed precision sync kalkar | Karmaşık, fp32 fallback |
| **Compute streams (multi-stream)** | Display'e priority verme | Büyük refactor, ROCm desteği şüpheli |

**ÖNERİ**: Önce environment testleri, sonra batch_size düşürme. `pin_memory()` veya snapshot CPU'ya taşıma **bu sorunu çözmez**.

---

## 6. Diğer AI'nin önerileriyle bağlantı

Diğer AI'nin **iki fix'i de bu sorunu çözmez**:

1. **Snapshot CPU'ya** (`v.detach().cpu().clone()`): Sadece turnuva anında VRAM tasarrufu yapar. User raporu: donma turnuva-spesifik DEĞİL → bu fix donmayı engellemez. Yapmaya değer ama başka sebepten (gelecek model büyümesi).

2. **`pin_memory()`**: Yukarıda detaylı tartışıldı; **prefetcher olmadan hız KAZANDIRMAZ, ekstra CPU kopya** → freeze pattern'iyle alakası yok.

**Donmanın gerçek kaynağı kod-seviyesi değil**, çok büyük olasılıkla AMD ROCm scheduler + Wayland compositor etkileşimi (B) veya allocator fragmantasyonu (C). **Önce environment toggle deneyelim**.

---

## 7. Diğer AI'ya açık sorular

1. Sen normal training loop'unda hangi spesifik satırın freeze sebep olabileceğini düşünüyorsun? Argümanını rakamla destekle (kernel boyutu × yürütme süresi).
2. `pin_memory()` fix önerini normal training freeze ile nasıl ilişkilendiriyorsun? (Önceki analizimde gösterdim: prefetch olmadan yardımcı olmaz.)
3. ROCm + Wayland compositor scheduling hipotezini nasıl değerlendiriyorsun — kod fix mi env fix mi?
4. Donma anlık (frame skip) mi yoksa gerçek hang (saniyeler) mi? Bu ayrıma göre fix farklı olur.

---

**Sonuç**: Senin (kullanıcı) donmayı turnuva-spesifik DEĞİL diye gözlemen → kök neden büyük olasılıkla **AMD ROCm scheduler veya allocator davranışı, kod değil**. Önce **environment toggle** test edip donmanın gidip gitmediğine bak, kod değişikliği bundan sonra.
