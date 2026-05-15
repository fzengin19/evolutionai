# Evolution Bias Fix — Plan (A + B + C)

**Tarih:** 2026-05-11
**Tetik:** Tournament #0 gözlemi: 4/4 mutasyon no_op'tan 0.20-0.34 nat **kötü** çıktı; "evrim olmadı" diagnozu doğru — kod hatası değil, yapısal probe bias.
**Hedef:** Yeni gen'in adil değerlendirilmesi. Yapısal favoritism kalkacak; gerçekten kötü olan mutasyon kaybedecek, gerçekten iyi olan kazanacak.

---

## 0. Önceki düzeltmeler (zaten yerinde)

| Bug | Konum | Durum |
|---|---|---|
| NaN propagation (vetoed candidate poisoning z-norm) | `mind/evolution/tournament.py::composite_zscore` `veto_mask` | ✅ DONE — 197 test ✓ |
| `latent` axis stub leak | `mind/mutations/atom_swap.py::_STUB_OPTIONS` | ✅ DONE — 48→44 buildable actions |
| `param_delta_M = 0.0` hardcoded | `mind/evolution/probe.py:214` | ✅ DONE — gerçek delta hesaplanıyor |

Tüm 197 unit + integration test yeşil.

---

## 1. Kök neden (yapısal bias)

MSG mask formülü: `out = (1-mask)*base + mask*new`

Gradient yeni branş'a: `∂loss/∂new = mask · ∂loss/∂out`

probe_steps=300, ramp=0.6×300=180 step:

| Step aralığı | Mask | Yeni branş'a gradient |
|---|---:|---|
| 0-30 | ~0 | ihmal edilebilir |
| 30-180 | 0→1 ramp | zayıf, ölçekli |
| 180-300 | 1.0 | tam (120 step saf eğitim) |

Sonuç: yeni gen'in **efektif eğitim bütçesi ~120 step** iken no_op 3700 step birikmiş ağırlıkla yarışıyor. Mutasyonun kazanma şansı yapısal olarak çok düşük.

Şu anki composite weights (60% val_loss-türevli):

| Metrik | Ağırlık |
|---|---:|
| loss_mean | 0.35 |
| loss_worst | 0.25 |
| loss_var | 0.15 |
| grad_stable | 0.10 |
| ppg | 0.00 (V0'da kapalı) |
| ppt (delta-based zaten!) | 0.15 |

Metrik dağılımı tek başına yeterli değil — **probe'un kendisi adil olmalı.**

---

## 2. Üç fix — uygulama sırası

### Sıra: **B → A → C** (en mantıklı)

**Neden bu sıra:**
1. **B** ucuz config değişikliği + masked_block tek satır → en hızlı kazanım. Test maliyeti düşük.
2. **A** B sonrası probe'un üreteceği daha zengin loss_eval_pts'i kullanabilir.
3. **C** en kapsamlı; A+B etkisi ölçüldükten sonra "C de gerekli mi?" sorusu daha net cevaplanır.

Her aşamadan sonra:
- Unit tests yeşil mi?
- Smoke test (100-step) çalışıyor mu?
- (User tarafından tetiklenir) full run + arena_log incelemesi.

---

## 3. ADIM B — Daha uzun probe + kısa ramp

### Değişiklikler

**3.1 `mind/config.py` `SelectionConfig`:**
- `probe_steps`: 300 → 600
- Yeni alan: `mask_ramp_ratio: float = 0.3` (default; V0 preset: 0.3, smoke preset: aynı oranı koru)
- V0 preset override: `probe_steps=600, mask_ramp_ratio=0.3`
- Smoke preset: `probe_steps=20` zaten kısa, `mask_ramp_ratio=0.3` ile uyumlu

**3.2 `mind/model/masked_block.py::msg_ramp_steps`:**
- Şu an: `return max(1, int(0.6 * probe_steps))`
- Yeni: `def msg_ramp_steps(probe_steps: int, ratio: float = 0.3) -> int:` — ratio parametresi al.

**3.3 `mind/evolution/probe.py::run_probe`:**
- `ramp_steps = msg_ramp_steps(probe_steps)` → `ramp_steps = msg_ramp_steps(probe_steps, cfg.mask_ramp_ratio)`

### Test güncellemeleri

- `tests/unit/test_msg_atom_swap.py::test_msg_ramp_formula_matches_master_plan`:
  - Eski: `msg_ramp_steps(50) == 30`
  - Yeni: `msg_ramp_steps(50) == 15` (0.3×50)
  - Default ratio 0.3 testi + override testi ekle
- `tests/unit/test_msg_atom_swap.py::test_msg_ramp_advances_to_one`:
  - ramp_steps güncelle (50→15)

### Risk
- Turnuva ~26s → ~52s (5 aday × 13s → ~10s); kabul edilebilir.
- ramp çok kısa olursa yeni branş ÇOK erken devreye girer ve eski yapı görmeden tam yetkiyle hata yapar. 0.3 oranı ilk-prensip gerekçesi: warm-up için (1) % yer açılır new'in hafif "doping"ine, (2) ramp sonrası 70% pencere saf eğitim. 0.5 → 50/50 dengesizdir; 0.1 → ramp neredeyse yok. 0.3 hızlı ama kontrollü.

---

## 4. ADIM A — Yeni metrik `loss_slope`

### Değişiklikler

**4.1 `mind/evolution/tournament.py::raw_metrics`:**

Yeni metrik:
```python
eval_pts = candidate.get("loss_eval_pts") or [float("nan")]
if len(eval_pts) >= 3:
    xs = np.arange(len(eval_pts), dtype=float)
    ys = np.asarray(eval_pts, dtype=float)
    # Linear regression slope (negative = improving)
    slope = float(np.polyfit(xs, ys, 1)[0])
else:
    slope = 0.0
# Higher-is-better convention: negate slope (improving = positive)
loss_slope_metric = -slope
```

`return` dict'e ekle: `"loss_slope": loss_slope_metric`

**4.2 `METRIC_NAMES` güncelle:**
```python
METRIC_NAMES = (
    "loss_mean", "loss_worst", "loss_var", "loss_slope",
    "grad_stable", "ppg", "ppt"
)
```

**4.3 `SelectionConfig.weights` (V0 preset):**

Yeni dağılım (60% val_loss-türevli → 50%; %10 yer aç loss_slope için):

| Metrik | Eski | Yeni |
|---|---:|---:|
| loss_mean | 0.35 | **0.25** |
| loss_worst | 0.25 | **0.25** |
| loss_var | 0.15 | 0.10 |
| **loss_slope** | — | **0.15** |
| grad_stable | 0.10 | 0.10 |
| ppg | 0.00 | 0.00 |
| ppt | 0.15 | 0.15 |
| **toplam** | 1.00 | 1.00 |

Gerekçe (ilk-prensip):
- loss_mean'i azaltıyoruz çünkü mutlak değer büyük momentum-history bias'ı taşır.
- loss_var'ı düşürüyoruz: probe içi varyans kararlılık göstergesi ama yeni gen ramp boyunca doğal gürültü üretir; çok cezalandırmamalıyız.
- loss_slope'un dahil edilmesi: "convergence yörüngesi" sinyali — kötü başlayıp iyileşen aday, doymuş no_op'tan iyi puan alabilir.

### Test güncellemeleri

- `tests/unit/test_tournament.py`: 6 metrik → 7 metrik kontrolleri her yerde.
  - `METRIC_NAMES` referansları otomatik yayılır.
  - `test_raw_metrics_keys` (varsa) güncelle.
  - Yeni: `test_loss_slope_*` — düşen seri pozitif, çıkan seri negatif, sabit seri ~0, n<3 → 0.
- Composite weight toplam testi (varsa) — toplam 1.00 olmalı.

### Risk
- Polyfit n=3 ile aşırı duyarlı olabilir; ama tail_window 3, probe_eval_count 5 → 5 nokta var.
- 600 step probe ile eval_count=5 → her 120 step'te bir eval → daha sağlam slope.

---

## 5. ADIM C — Akıllı init (en kapsamlı)

### Felsefe
Atom-swap yeni Block'u rastgele init'liyor. Shape-compatible ağırlıklar varsa, base'den kopyala → yeni gen 0'dan değil "warm" başlar.

### Axis bazlı strateji

| Axis | Eski → Yeni | Kopyalanabilir |
|---|---|---|
| **norm** pre_rms → post_rms | scale vector aynı şape (dim,) | Tam kopya |
| **norm** pre_rms → sandwich | scale vector × 2 norm | Her ikisi base'den |
| **norm** pre_rms → deep | scale + bias | Scale kopya, bias=0 |
| **position** kerple → rope | her ikisi parametersiz | Yok (params yok) |
| **position** kerple → nope | her ikisi parametersiz | Yok |
| **attention** softmax → relu2 | Q/K/V/O aynı | Tam kopya (sadece activation) |
| **attention** softmax → sigmoid | Q/K/V/O aynı | Tam kopya |
| **attention** softmax → differential | iki paralel head'e split | Q/K bölünür; V/O kopya |
| **ffn** swiglu → vanilla | swiglu: gate+up+down; vanilla: up+down | up/down kopya, gate atılır |
| **ffn** swiglu → geglu | her ikisi gate+up+down | Tam kopya |
| **ffn** swiglu → relu2_ffn | up+down (no gate) | up/down kopya |

### Implementasyon

**5.1 `mind/mutations/atom_swap.py::apply_atom_swap`:**

Şu an:
```python
new_block = build_block(...)  # rastgele init
wrapped = MaskedBlock(base=base_block, new=new_block)
```

Yeni:
```python
new_block = build_block(...)
_warm_init(base_block, new_block, action)  # axis-spesifik kopya
wrapped = MaskedBlock(base=base_block, new=new_block)
```

**5.2 Yeni dosya `mind/mutations/warm_init.py`:**

Axis × eski/yeni option → kopyalanacak parametre çiftleri dict'i. Her giriş:
```python
("attention", "softmax", "relu2"): lambda base, new: copy_attention_qkvo(base, new),
```

Helper'lar:
- `copy_attention_qkvo(base, new)`: `new.q.weight.data.copy_(base.q.weight.data)` vb.
- `copy_ffn_up_down(base, new)`: up + down kopya; gate (varsa) atılır.
- `copy_norm_scale(base, new)`: scale vector kopya.

**5.3 Audit:** `mind/model/block.py` ve `mind/model/{attention,ffn,norm}.py` dosyalarındaki module attr isimlerini doğrulamak için Read edilecek (q/k/v/o vs query_proj/key_proj... isimlendirme).

### Test stratejisi

- `tests/unit/test_warm_init.py` (yeni):
  - Her axis × swap için:
    - mask=0 byte-exact preservation hâlâ geçer (MSG zırhı bozulmadı)
    - mask=1 byte-exact: bazı swap'lar (norm pre→post identical scale) için byte-exact olmamalı (yapı farklı) — sadece **finite-output** kontrolü
    - **Yeni**: mask=1 random_init vs warm_init forward farkı — warm init outputs no_op'a daha yakın olmalı (L2 fark düşük)
- `tests/unit/test_msg_atom_swap.py`:
  - Mevcut byte-exact testleri hâlâ geçmeli (mask=0 invariant).

### Risk
- En riskli adım. Yanlış kopya → mask=1'de model çöker.
- Mitigasyon: Her swap için ayrı küçük test. Önce sadece **norm** ve **attention** kopyalarını ekleyip diğerlerini default-random bırakırız (kısmî C).
- Eğer mask=0 byte-exact testi düşerse → warm_init MSG zırhını bozmuş demektir; geri al.

---

## 6. Bütünleşik doğrulama

### Smoke test (her adım sonrası)
```
python3 -m pytest tests/unit/ tests/integration/ -q --ignore=tests/unit/test_v0_seed.py
```
Beklenti: 197 + yeni testler, hepsi yeşil.

### Probe simulator test (önerilen)

`tests/integration/test_tournament_e2e.py` içine yeni test:
- V0 boyutunda mini model, rastgele veri ile 2-bucket corpus
- 2 ardışık turnuva çalıştır
- Kontrol: en az bir turnuvada non-veto bir mutasyon `composite > no_op.composite` olmalı (statistical, seed-fixed)

### Canlı run sonrası (kullanıcı tetikler)
Web UI'dan "Tam Run" başlatılır. arena_log incelemesi:
- Tournament #N'lerde mutasyon composite'leri no_op civarında (±0.5 std) ise yapısal bias kırıldı.
- Hâlâ tüm mutasyonlar -1.0 std altında ise → daha agresif fix gerekiyor.

---

## 7. Yapılmayacaklar (NEGATIVE SCOPE)

- ❌ Web UI değişikliği yok. Bu fix tamamen backend.
- ❌ Yeni hyperparameter UI knob'u yok (memory: `feedback_no_ui_knobs.md`).
- ❌ Variant D'den sayı kopyası yok (memory: `feedback_no_archive_imports.md`); tüm defaultlar ilk-prensip + V0 profili ile gerekçelendi.
- ❌ Manuel turnuva tetikleme yok (memory: `feedback_no_manual_tournament_trigger.md`).

---

## 8. Tahmini iş yükü

| Adım | Dosya sayısı | Test sayısı | Süre |
|---|---:|---:|---:|
| B | 3 dosya | ~3 test güncellenir | ~15 dk |
| A | 2 dosya | ~5 yeni test | ~25 dk |
| C | 4 dosya (1 yeni) | ~12 yeni test | ~60-90 dk |
| **Toplam** | **8-9 dosya** | **~20 test** | **~2 saat** |

Her adım sonrası tam test suite koşulur ve sonuç kullanıcıya raporlanır.

---

## 9. Compact-sonrası giriş noktası

Bu plan dosyası: `docs/plans/EVOLUTION_BIAS_FIX_PLAN.md`

Compact sonrası başlamak için:
1. Bu dosyayı Read ile oku.
2. **Adım B**'den başla: `mind/config.py` SelectionConfig'e `mask_ramp_ratio` ekle + probe_steps güncelle.
3. Her adım bitiminde test koş, sonucu rapor et.
4. C adımına geçmeden önce kullanıcıya "A+B'nin etkisi ne oldu, C hâlâ gerekli mi?" diye sor.
