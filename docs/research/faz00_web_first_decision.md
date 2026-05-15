# Faz 0 — Web-First Workflow Kararı + Sistem Paket Stratejisi

**Tarih:** 2026-05-11
**Statü:** Faz 0 sırasında karar verildi; master plan §3 ve §12 etkilendi.

## 1. Fazın Amacı

Master plan §3'e göre Faz 0: ortam kurulumu (ROCm + venv + PyTorch + smoke test + repo iskeleti). Plan PC formatlanmış halde başlatıyor; sıfırdan kurulum yapılacak.

## 2. Kararsızlık Noktaları (Plana Karşı Gerçek Sistem)

İmplementasyon başladığında üç şey master plandan **farklı çıktı** ve karar düzeltmesi gerekti:

### 2.1 Web UI ne zaman? (§12'ye karşı kullanıcı tercihi)

**Master plan §12:** Web UI Faz 13'te yazılır. Faz 0-12 arası "headless" çalışır.

**Kullanıcı tercihi (2026-05-11):** "tüm testleri webden yapcam adım adım ilerlerken kod py tesdtlerini sen yaz ama asıl gerçek çalışltırmayı webden yapıcam benden istersen termşnal uğraşamam ona göre". Yani: tüm test çalıştırma webden, terminal Claude'un işi.

**Karar:** Web UI Faz 0'dan itibaren **lockstep** geliştirilir.
- Her faz, kendi backend kodu + onu tetikleyen bir web paneli ile gelir.
- İlk panel: Faz 0 — "ROCm Doğrula" butonu (`POST /api/verify/rocm` → 5 kontrol).
- Sonraki fazlar mevcut sayfaya kart ekler (Faz 1: V0 model, Faz 2: tokenizer, ...).
- Frontend vanilla HTML/JS/CSS (master plan §11.1 modülerlik kuralı korunur).

**Trade-off:** Her fazda %15-20 ek iş (route + UI parça). Karşılık: kullanıcı her fazı browserdan göz testi yapabilir, "kod çalışıyor mu?" sorusu görsel.

**Master plan güncellemesi:** §12 ve §17'de "Web UI: Faz 13" → "Web UI: Faz 0'dan itibaren lockstep". Resmi diff §12 başlığına eklenecek.

### 2.2 PyTorch nightly pip wheel → sistem paketi (§3 Adım 6)

**Master plan §3 Adım 6:** PyTorch nightly ROCm 7.2 wheel pip ile kurulur (`download.pytorch.org/whl/nightly/rocm7.2`).

**Gerçek sistem:** Arch repolarında **`python-pytorch-opt-rocm 2.11.0-4`** sistem paketi olarak hazır. ROCm 7.2.2 runtime bağımlılıkları (rocm-hip-sdk, hipblas, hipblaslt, miopen-hip, hsa-rocr, rccl, roctracer, triton, aotriton) otomatik geliyor. AVX2 optimize edilmiş varyant. Python 3.14.4 ile uyumlu (sistem Python'u).

**Karar:** Sistem paketi kullanılıyor; pip nightly wheel **YOK**. venv yine `.venv` altında oluşturulacak ama `--system-site-packages` ile sistem PyTorch'una erişerek (eğer faz ilerleyince proje-özel ekstra deps gerekirse pip ile bunlar venv içine eklenecek).

**Trade-off kazancı:** Daha basit kurulum, daha stabil baseline, no pip-nightly-riski, triton/aotriton hazır.
**Trade-off kaybı:** Belirli PyTorch sürümüne kilitliyiz (2.11.0); nightly'den daha eski olabilir ama 2.11'in özellikleri V0-V2 için fazlasıyla yeterli.

**Test edildi (2026-05-11):**
- `python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"`
- Çıktı: `2.11.0 | hip: 7.2.53211 | cuda.available: True` ✓

### 2.3 `HSA_OVERRIDE_GFX_VERSION` gerekli mi? (§2.1 ve §3 Adım 4)

**Master plan §2.1 / §3 Adım 4:** Bazı ROCm sürümleri RX 6650 XT'yi (gfx1032) resmi desteklenenler listesinde tutmaz; `HSA_OVERRIDE_GFX_VERSION=10.3.0` ile gfx1030 olarak göstermek gerekebilir.

**İlk hipotez (yanlış çıktı):** ROCm 7.2.2 `gfx1032`'yi native tanıyor — `rocminfo` çıktısı `Name: gfx1032 / Marketing Name: AMD Radeon RX 6650 XT` gösteriyor. Override'a gerek yok sanılmıştı.

**Empirik test (2026-05-11, override OLMADAN):**
```
python3 -c "import torch; x = torch.randn(4,4).cuda(); y = x + 1.0; torch.cuda.synchronize()"
→ Assertion `err == hipSuccess' failed at hip_code_object.cpp:400 getStatFunc
```

**Empirik test (override İLE):**
```
HSA_OVERRIDE_GFX_VERSION=10.3.0 python3 -c "...aynı kod..."
→ FP32 add ok: 1.04...  ✓
```

**Asıl kök neden:** ROCm 7.2.2 runtime gfx1032'yi tanıyor, ama Arch'ın `python-pytorch-opt-rocm 2.11.0-4` paketi gfx1032 için kernel binary **derlememiş** (sadece gfx1030 ve birkaç başkası). Runtime gfx1032 için kernel ararken bulamıyor, HIP assertion patlıyor. `HSA_OVERRIDE_GFX_VERSION=10.3.0` runtime'a "bu GPU gfx1030 muamelesi gör" diyor, böylece var olan gfx1030 derlemesi kullanılıyor.

**Karar:** Override **gerekli**. `.env` dosyasında `HSA_OVERRIDE_GFX_VERSION=10.3.0` aktif tutuldu. Master plan §2.1 öngörüsü doğruydu, sebebi farklı çıktı (ROCm değil, PyTorch paketi nedeniyle).

**Alternatif (terk edildi):** PyTorch'u gfx1032 hedefiyle kaynaktan derlemek. Faydası belirsiz (gfx1030 derlemesi RDNA2'de zaten doğru ISA kullanıyor), maliyeti yüksek (saatler).

## 3. Karar Tablosu

| Konu | Master plan | Karar | Gerekçe |
|---|---|---|---|
| Web UI zamanı | Faz 13 | Faz 0 lockstep | Kullanıcı tercihi; her fazın anlık görsel testi |
| PyTorch kaynağı | pip nightly wheel | Arch sistem paketi (2.11.0) | Daha basit, daha stabil, deps otomatik |
| gfx1032 override | Gerekebilir | Gerekli değil | ROCm 7.2.2 native destekliyor |
| venv | Plan: ZORUNLU | `.venv --system-site-packages` (ilerde) | Sistem paketleri yeterli; venv ileride özel deps için |

## 4. Hâlâ Kararsız Noktalar

- **`PYTORCH_TUNABLEOP_ENABLED=1` ilk çağrıda ne kadar yavaş?** TunableOp autotune'un FP16 256x256 matmul + SDPA için warm-up süresi ölçülecek. Eğer çok uzunsa Faz 0 smoke'ta opsiyonel olabilir.
- **`--system-site-packages` venv lazım mı yoksa sistem python yeterli mi?** Faz 0'da ekstra pip deps yok; venv kararı Faz 2 corpus prep'inde gerekirse alınır.

## 5. Master Plan Güncellemesi Gerekti mi?

**Evet.** Üç bölüm güncellenmeli:
1. §3 Adım 6 — "pip nightly" yerine "Arch sistem paketi" akışı yazılmalı; pip akışı fallback olarak kalsın.
2. §3 Adım 4 — "gfx1032 native destekli (ROCm 7.2.2 sonrası)" notu eklenmeli; override yorum.
3. §12 — Web UI faz sırası 13'ten kaldırılıp "her fazda lockstep geliştirme" maddesi eklenmeli; Faz 13 ileri seviye UI özelliklerine ayrılabilir.

Bu güncellemeler Faz 0 tamamlandıktan sonra ayrı bir commit'te master plan'a işlenecek.

## 6. Test Stratejisi (Faz 0)

- `scripts/verify_rocm.py` — 5 kontrol, hem CLI hem web'den çağrılabilir.
- `POST /api/verify/rocm` — JSON döndürür; UI checks listesi + env özetini gösterir.
- Tek "test" şu: tarayıcıdan butona basıldığında 5/5 ✓ görünmeli.

İlk gerçek run sonuçları (TunableOp warm-up dahil tahmini wall-clock, FP16 matmul sample değerleri) bu nota güncelleme olarak eklenecek.

---

**Durum:** Faz 0 implementation devam ediyor. Bu not Faz 0 tamamlanınca dondurulacak; sonraki revizyonlar ayrı `faz00_*_revision_YYYYMMDD.md` dosyalarına yazılacak.
