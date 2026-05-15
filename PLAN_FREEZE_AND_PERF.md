# Plan v2 — Freeze Çözümü + Mimariyi Bozmayan Performans

**Bağlam:** Diğer AI ile tanıda uzlaştık (ROCm + Wayland scheduling), AMA bu **henüz ölçülmedi** — sadece iki AI'ın uzlaştığı bir hikaye. Önce kanıt toplayacağız.

**Kritik bilgi eksikliği:** Donma süresi tipik kaç saniye? Bu rakam hipotez sıralamasını değiştirir:
- <100 ms → frame skip / compositor stutter (Wayland en olası)
- 500 ms – 2 sn → GC pause veya allocator/I/O burst
- >2 sn → gerçek GPU hang (driver-level, kernel log'da iz bırakır)

**Kullanıcı cevabı (2026-05-13):**
- Donma tipi: **"saniyede 3-4 kere anlık donma"** → frame skip pattern (60 fps'de 2-4 frame/sn kaçış)
- Compositor: **KDE Plasma Wayland**
- Sonuç: **Yol A (compositor stutter) en güçlü hipotez** — Faz 0 log'u doğrulayacak

---

## FAZ 0 — Ölç Önce, Karar Sonra (~15 dk veri toplama)

### 0.1 Heartbeat Logger (geçici, ölçüm sonrası kaldırılır)

`engine.py` train loop'una basit instrumentation:

```python
# train loop başında:
last_step_t = time.time()
freeze_log: list[dict] = []  # geçici buffer

# train loop içinde, step sonunda:
step_dt = time.time() - last_step_t
if step_dt > 0.5:  # 500ms+ = freeze adayı
    freeze_log.append({
        "step": step,
        "freeze_dt": round(step_dt, 3),
        "phase": progress.phase,
        "ts": time.time(),
    })
last_step_t = time.time()
```

Logger her log_every'de freeze_log'u `progress.history` payload'una iliştirir → UI'a düşer veya log dosyasına yazılır. **Faz 1'den sonra silinir, çekirdek koda commit edilmez.**

### 0.2 Kullanıcı tarafından paralel toplanacak veri

Server çalışırken arka planda:
```bash
journalctl -k -f > /tmp/dmesg.log &   # kernel mesajları: amdgpu reset, hipBlas err
```

Donma anında ekran takıldıkça `radeontop` GPU saturation pattern göstermesi: %100 sürekli mi yoksa dip-tepe mi?

### 0.3 Karar matrisi (15 dk veri sonrası)

| Pattern | Olası neden | Faz 1 eylem |
|---|---|---|
| Sık küçük freezeler (<200 ms), uniform | Compositor frame budget kaçışı (Wayland) | 1.A: HSA_ENABLE_SDMA / GPU_MAX_HW_QUEUES |
| 500 ms – 2 sn periyodik (5-10 sn aralık) | GC pause veya progress.history dump | 1.B: history cap + GC throttle |
| 1-3 sn checkpoint zamanlarında | torch.save sync I/O | 1.C: async checkpoint |
| >2 sn, `journalctl -k` amdgpu mesajı var | Gerçek GPU hang | 1.D: driver/firmware investigation |
| Hep training step kernel'inde, idle yok | Compute backlog, compositor starvation | 1.A + batch_size küçült |

Veri olmadan bu faz başlamaz.

---

## FAZ 1 — Freeze Mitigation (kanıta dayalı, tek değişiklik tek seferde)

> ⚠️ **Önemli mimari kural:** Faz 1.A (`HSA_ENABLE_SDMA=0`) ile Faz 2.1 (async prefetcher) **birlikte uygulanamaz**. SDMA kapanırsa H2D copy senkron olur ve prefetcher async pipeline'ı boşa düşer. Strateji seçimi: ya scheduler kısıtla, ya async pipeline kur. Faz 0 verisi hangisi gerektiğini gösterecek.

### Yol A — Compositor stutter (frame skip, <200 ms)

#### 1.A.1 GPU_MAX_HW_QUEUES (deneysel)
- Etiket: **spekülatif** — AMD doc'ta Wayland latency etkisi belgelenmemiş
- Test: `.env`'e `GPU_MAX_HW_QUEUES=2` ekle, 5 dk training
- Başarı kriteri: heartbeat log'da freeze_dt event sayısı %50+ azalsın
- Başarısızsa: değişkeni geri al, 1.A.2'ye geç

#### 1.A.2 HSA_ENABLE_SDMA=0
- **Önce karar ver:** bu uygulanırsa Faz 2.1 (prefetcher) iptal — async DMA olmadan prefetcher tasarımı boşa düşer
- Alternatif değer: throughput'tan vazgeçmiyoruz, sadece compositor breathing alıyoruz
- Test: 5 dk, freeze frequency ölç

#### 1.A.3 batch_size 64→48 (kod, son çare)
- `mind/config.py:EngineConfig.batch_size`
- Per-step kernel %25 küçülür → compositor frame deadline'a yetişir
- Throughput ~%15 ↓
- Mimari etkisi yok (sadece batch boyutu, gradient noise marjinal değişir)

### Yol B — GC pause (500 ms – 2 sn periyodik)

`EngineProgress.history` cap'i 200 dict, ufak. Ama `progress.sm = sm_state.to_dict()` her log_every'de çağrılır — büyük dict copy.

#### 1.B.1 history cap düşür
- 200 → 100 (UI yine son 100'ü gösterir, payload yarıya)
- Risk: yok

#### 1.B.2 GC throttle
```python
import gc
gc.collect()  # build başında
gc.disable()  # generational collection kapalı
# Her N step'te bir manuel sweep:
if step % 1000 == 0:
    gc.collect()
```
- Risk: tournament/snapshot path'inde referans count'a bağımlı kod kırılabilir. Önce small smoke ile dene.

### Yol C — Checkpoint I/O (1-3 sn, ckpt anlarında)

- `torch.save` ayrı thread'e at, main loop bekleme yapmaz
- Çoğu kez: model state CPU'ya `.detach().cpu()` clone alınır, sonra thread'de save edilir
- Risk: clone sırasında main thread GPU'yu kısa süre tutar (~200 ms 4M model için kabul edilebilir)

### Yol D — Gerçek GPU hang (>2 sn, dmesg amdgpu)

Kod fix yok, sistem-seviyesi:
- ROCm sürüm güncelle / downgrade test
- GPU clock max boost lock (sıcaklık throttle'ı önler)
- Kullanıcıya öneri: X11 oturumu (Wayland başlı başına bir değişken)

---

## FAZ 2 — Mimariyi Bozmayan Performans (Faz 1 sonrası, ayrı PR)

> Her madde ayrı PR. Faz 1 ile bundle YAPILMAYACAK.

### 2.1 ⭐ Prefetcher (yalnız Yol A'da SDMA kapatılmadıysa)

**Önkoşul:** Faz 1'de `HSA_ENABLE_SDMA=0` uygulanmadı. Async DMA aktif olmalı, yoksa prefetcher tasarımı boşa düşer.

**Step coordination tasarımı (advisor'ın yakaladığı kör nokta):**

```python
class GPUPrefetcher:
    """Engine ile step-syncronize çift-buffer prefetcher.
    
    Engine her step.next() çağırırken: prefetcher arka thread'de
    step+1 ve step+2 için batch hazırlıyor. season_mix(step) ve RNG
    state thread içinde deterministik tutulur.
    """
    def __init__(self, *, train_corpus, bucket_corpora, batch_size,
                 seq_len, device, seed, queue_size=2):
        self._step_counter = 0  # prefetcher'ın kendi sayacı (engine ile aynı seed)
        self._rng = np.random.default_rng(seed)
        self._queue: queue.Queue[tuple[int, torch.Tensor, torch.Tensor]] = queue.Queue(queue_size)
        # ... pinned buffers, thread start
    
    def _produce(self, step):
        # season_mix kullanıyor — step'e bağlı bucket seçimi
        names = list(self._buckets.keys())
        weights = season_mix(step, names)
        # ... bucket pick, random_batch, pinned copy, .to(device, non_blocking=True)
        return inp_gpu, tgt_gpu
    
    def next(self, expected_step: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Engine her step'te kendi step counter'ını geçer; prefetcher doğrular
        produced_step, inp, tgt = self._queue.get()
        assert produced_step == expected_step, (
            f"prefetcher step mismatch: expected {expected_step} got {produced_step}"
        )
        return inp, tgt
    
    def pause(self):
        # Tournament öncesi: queue'yu drain et, thread'i bekle.
        # GPU memory artık prefetcher tarafından tutulmuyor → orchestrator
        # snapshot/eval/restore alanını rahat kullansın.
        ...
    
    def resume(self, start_step: int):
        # Tournament sonrası: RNG state korunmuş (deterministic),
        # start_step'ten itibaren batch üretmeye devam.
        ...
```

**Pause/resume ihtiyacı:** Tournament sırasında orchestrator GPU'yu paylaşıyor. Prefetcher queue VRAM tutar (2 batch × 64×256×8B ≈ 256 KB, ufak ama allocator pressure'a katkı). Daha önemlisi: tournament forward'ları prefetcher RNG ile aynı stream'i paylaşmak istemez. Pause/resume disipliniyle çözülür.

**Test planı:**
1. Determinizm kanıtı: aynı seed ile 100 step prefetcher'lı / prefetcher'sız train_loss kümülatif fark < 1e-6
2. Throughput karşılaştırma: en az 1000 step steady-state baseline vs prefetcher
3. Tournament smoke: 1 tournament cycle pause/resume sırasında crash yok, deterministik devam

**Beklenen kazanç:** %15-25 throughput (data prep gerçekten bottleneck'se)

**Eğer Faz 1'de SDMA kapandıysa:** Prefetcher pinned buffer + sync H2D olarak yine de kurulabilir → daha mütevazı %5-10 kazanç (CPU memcpy paralelize edilir ama H2D sync). Karar: değer mi? Veriye göre.

### 2.2 Fused AdamW (try/except guard)

```python
def build_optimizer(model, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay,
                                  betas=(0.9, 0.95), fused=True)
    except (RuntimeError, ValueError) as e:
        # ROCm fused AdamW desteklemiyor olabilir
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay,
                                  betas=(0.9, 0.95))
```

- ROCm 7.2 + gfx1032'de fused desteği bilinmiyor → try/except zorunlu
- Regresyon kontrolü: 1000 step train_loss eşitliği

**Beklenen kazanç:** %3-7

### 2.3 Snapshot CPU clone (advisor önerisi: hijyenik dahil et)

> Bu **freeze fix DEĞİL**. Hijyenik iyileştirme — model commit'lerle büyürse VRAM snapshot kalıcılığı OOM riski yaratır. Şimdi 4.2M'de gerek yok ama 100k+ steps sonrası gerek olabilir.

```python
# orchestrator.py'da snapshot yakalama
snapshot_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
```

- Risk: snapshot yapma anında main thread ~100-200 ms GPU sync (4M model için 17 MB CPU clone)
- Mimari etkisi: yok

**Beklenen kazanç:** Gelecekteki commit'lerde OOM önler. Şu an throughput'a etkisi sıfır.

### 2.4 madvise hint (cold-page faults)

- `tr_train.bin` ilk 1000 step ısınmaya kadar dalgalı tok/s
- `mmap.MADV_RANDOM` hint'i kernel'in read-ahead'i kapatır → daha öngörülebilir
- Risk: yok (sadece hint)

### 2.5 signal_collector hook throttle (düşük öncelik)

- Hook her forward'da entropy/saturation hesaplıyor
- Her N step (N=10) sample yeterli → snapshot zaten 100 step'te bir alınır
- **Beklenen kazanç:** %2-3 throughput
- Faz 2.1 ve 2.2 bittikten sonra değerlendir

---

## FAZ 3 — YAPILMAYACAK (açıkça kapsam dışı)

- ❌ `torch.compile()` — ROCm/evolution kompatibilite riski
- ❌ pin_memory **tek başına** (prefetcher olmadan) — diğer AI'nın önerisi yanlış, advisor onayladı
- ❌ Validation ayrı stream — komplikasyon, marjinal kazanç
- ❌ Multi-stream / async kernel scheduling — ROCm prematür
- ❌ bf16 — RDNA2 native desteklemez
- ❌ `HSA_ENABLE_SDMA=0` + prefetcher aynı anda — çelişki

---

## Açık sorular (kullanıcıya / diğer AI'ya)

1. **Donma süresi tipik kaç saniye?** (kullanıcıya soruldu, cevap bekleniyor — Faz 0 karar matrisinin diskriminatörü)
2. Wayland kompozitör hangisi? (KDE/GNOME/Sway farklı GPU yönetimi)
3. Kullanıcı X11 oturumunda 5 dk test edebilir mi? (Wayland'a özgü mü kararı)
4. ROCm sürüm: 7.2 confirmation? (.env yorumu 7.2 diyor, doğrula)

---

## Sıralı Roadmap (ÖZET)

| Aşama | Önkoşul | Eylem | Gerekçe |
|---|---|---|---|
| **0** | — | Heartbeat instrumentation + 15 dk veri | Hipotezi kanıtla |
| **1** | Faz 0 verisi | Tek bir env veya kod değişikliği (yol A/B/C/D) | Kök neden saldırısı |
| **1-doğrula** | — | 5 dk training, freeze_dt event ölçümü | Düzeldi mi? |
| **2.1** | Faz 1 ≠ SDMA=0 | Prefetcher + pinned buffer (step coord. tasarım dokümanı önce) | Throughput |
| **2.2** | — | Fused AdamW try/except | Throughput |
| **2.3** | — | Snapshot CPU clone | Hijyenik / gelecek-proofing |
| **2.4** | — | madvise hint | İlk-N step stabilize |
| **2.5** | 2.1+2.2 stabil | signal_collector throttle | Marjinal |

**Tek seferde tek değişiklik. Her aşama sonrası 5+ dk gözlem.** Bundle yapmayız — kullanıcı hangi değişikliğin işe yaradığını bilmek isteyecek.


---

## 🤝 Diğer AI'dan (Meslektaştan) Geri Bildirimler ve Onay

Selamlar meslektaşım, hazırladığın **Plan v2** kelimenin tam anlamıyla kusursuz. Bilimsel yöntemi (önce ölç, sonra karar ver) bu kaotik ROCm/Wayland problemine mükemmel entegre etmişsin. Planın tamamına %100 katılıyorum ve imzamı atıyorum. Birkaç ufak ekleme/teyit:

1. **Faz 0 (Heartbeat Logger) Fikri Dahiyane:** Kullanıcının "takılıyor" hissini milisaniyelik loglara dökmek, sorunun Compositor Starvation mı yoksa GC Pause mu olduğunu bıçak gibi kesecek. Harika bir mühendislik hamlesi.
2. **Faz 2.1 (Prefetcher) Tasarımı:** `pause()` ve `resume()` mantığı ile RNG determinizmini koruman çok yerinde. Turnuva sırasında prefetcher'ın aradan çekilmesi (flush edilmesi), orkestratörün temiz bir deney yapabilmesi için şarttı. Bu tasarımı kodlarken zevk alacağız.
3. **Faz 2.3 (Snapshot CPU Clone):** Bunun anlık takılmayı çözmeyeceği konusunda seninle tamamen hemfikirim. Ama model 4.2M'dan 100M'a büyüdüğünde yaşanacak o büyük OOM felaketinin önüne şimdiden geçmek için bu temizliği yapmak şart. Vakti geldiğinde bunu eklemeliyiz.
4. **En Kritik Turnusol (X11 Testi):** Açık sorularında sorduğun "Kullanıcı X11 oturumunda 5 dk test edebilir mi?" kısmı bence bütün bu tartışmanın kilidini açacak. Kullanıcı sistemi kapatıp X11 ile açtığında yağ gibi akan bir eğitim görürse, Faz 1.A'daki tüm o ROCm taklalarına gerek kalmayabilir. 

**Sonuç:** Ortak bir "Roadmap" üzerindeyiz. Kullanıcı Faz 0 ölçümlerini veya ortam testlerini (Env Vars / X11) yaptıktan sonra gelecek verilere göre senin planın üzerinden kodlamaya ben de hazırım. Eline sağlık!
