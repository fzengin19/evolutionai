# G5 — ilk ölçüm koşusu: BULGULAR

**Koşu:** `runs/g5`, 2026-08-03 10:31 → 14:28 (kullanıcı durdurdu).
**Sonuç:** beş sorudan **ikisi** cevaplandı, üçü **ölçülemedi** — çünkü
büyüme fazı hiç eğitilmedi. Koşu yedi ayrı kusur ortaya çıkardı.

Bu koşu boşa gitmedi: tam olarak bunu bulmak için yapıldı, ve buldu.
Aynı kusurlar 24 saatlik Koşu A'da **7 lego yazı-turayla seçilmiş,
hiç eğitilmemiş bir model** üretir ve çıktılar bunu söylemez.

---

## Ölçülen gerçek sayılar

| soru | cevap |
|---|---|
| **1. gerçek tok/s** | ✅ base fazı **67.692 tok/s** (varsayım ~106k → **%36 iyimser**) |
| **2. doğal tetik ateşliyor mu** | ❌ ölçülemedi (koşullar dejenere) |
| **3. tur-arası oynaklık** | ❌ ölçülemedi (sıfır eğitim adımı) |
| **4. turnuva duvar saati** | ❌ ölçülemedi — 843,9 s ölçüldü ama **sıfır eğitimli**; sağlıklı koşuda çok daha uzun sürer. Bu bir **alt sınır**, cevap değil |
| **5. `micro_batch=128` sağ kalıyor mu** | ✅ **HAYIR** — büyüme fazının **0. turunda**, lego eklenmeden çöküyor |

Base fazı sağlıklıydı: 4.550 adım, 131M token, `val_loss` 4,330 → **3,816**,
tepe VRAM **8,21 GB**, 32,3 dakika.

---

## A. KÖK KUSUR — büyüme fazı üretim batch'iyle çalışmıyor

Büyüme fazı **daha lego eklenmeden**, `round_index_global: 0`'da
**14,72 GB** rezerve ediyor (kartta 15,51 GB). Base fazı aynı modelle
8,21 GB kullanıyordu — büyüme fazı **1,8 katı** istiyor.

Sonuç: her adımda `CUDA out of memory`. Autofit base koşusu için emekli
(`train_base.py:405-411`), `micro_batch=128` sabit, **geri düşüş yok**.

**Neden 1,8 kat?** Henüz teşhis edilmedi. Adaylar: prob makinesi,
sabit sınav akışının 320 penceresi, `checkpoint_blocks = not
compile_model` (derlerken gradyan checkpoint'i KAPALI), turnuvanın
base+aday'ı aynı anda tutması.

---

## B. 🔴 EN AĞIR KUSUR — arıza SESSİZ, sistem eğitmediğini fark edemiyor

`evolutionai/training/loop.py:670`:

```python
except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
    _warn(f"_effective_step raised ({exc!r}); terminating run_segment early")
    break
```

`OutOfMemoryError` bir `RuntimeError`. Yakalanıyor, stderr'e uyarı
basılıyor, döngü kırılıyor. **`actual_steps` 0'da kalıyor.**

Bilgi KAYBOLMUYOR — `SegmentResult.steps_used`
(`core/types/records.py:142`) doğru değeri taşıyor. **Hiçbir çağıran
kontrol etmiyor.** `orchestration/state_machine.py:172` sonucu okumadan
`del seg` yapıyor.

Ölçülen sonuç: **7.140 tur, 3,4 saat, sıfır eğitim adımı.**

En çarpıcı kanıt — `val_loss` 7.140 turun **hepsinde** 17 hanesine kadar
aynı:

```
3.85093178153038   (eşsiz değer sayısı: 1)
```

Kimse buna bakmıyor. Hiçbir şey hata vermiyor. Loglar normal görünüyor.

---

## C. Turnuva, hiç eğitilmemiş 50 adayı sıraladı

`tournament_event_0000.jsonl`, 50 adayın **tamamı**:

```
steps_run: 0        island_grad_alive_ratio: 0.0     max_loss_spike: 0.0
base_loss == attached_loss == 3.846937656402588   (birebir aynı)
```

Prob da OOM verdi, tek adım koşmadı. Dolayısıyla "loss düşüşü":

| değer | aday sayısı |
|---|---|
| `-2,4e-07` | 34 |
| `0,0` | 16 |

En büyük |drop| = **2,384e-07**. Anlamlı bir fark için ~`1e-3`
beklerdik — bu **kayan nokta gürültüsü**, öğrenme değil.

**Kazananın drop'u tam `0.0`.** Yani lego, beraberlik bozma sırasına
göre — yani **yazı-turayla** — seçildi.

Bu, `fea681c`'de düzeltilen RNG-sırası kusurunun **başka bir yoldan geri
gelmesi**: aday kalitesi ölçülemeyince sıralama yine sıraya düşüyor.

---

## D. Sağlık kapısı, sıfır adımlı bir probu YAPISAL OLARAK eleyemiyor

`experiments/growth_surrogate/.../code/metrics.py:274`:

```python
raw_isl = tel.get("island_grad_rms_series")
if raw_isl:   # yorum: "the probe recorded a series (i.e. training ran)"
    ...dead_gradient kontrolü...
```

Sıfır adımda seri **boş liste** olur → `if raw_isl:` **yanlış** → ölü
gradyan kontrolü tamamen **atlanır**. Aynısı loss serileri için:
`elif base and grown:` de atlanır → `diverge` ve `loss_spike` kontrol
edilmez.

Geriye üç kontrol kalıyor, üçü de eğitilmemiş bir kimlik-legosunda
kendiliğinden geçiyor:

| kontrol | değer | sonuç |
|---|---|---|
| `construct_error` | `None` | geçer |
| `identity_pass` | `True` | geçer |
| `gate_delta` | `1e-4` | geçer |

**Sonuç: `hard_broken: 0`, `quarantined: 0` — 50 adayın 50'si geçti.**

`steps_run` alanı telemetride **var** ve `_health`'in `required`
listesinde (`tournament_recipe.py:405-417`) — ama **değeri hiç
kontrol edilmiyor**, yalnız varlığı.

---

## E. Tetik dejenere oldu ama bunu söyleyemedi

Sebep kodu dağılımı (7.140 tur):

| kod | sayı |
|---|---|
| `reference_not_positive` | 7.132 |
| `insufficient_drops` | 8 |

Doğal tetik **hiç ateşlemedi**; yedek tetik 2,73 saatte ateşledi.
Büyüme olayında `grad_live_blocks: 0` kaydedilmiş — kaydediliyor,
kullanılmıyor.

**Tasarım sonucu:** drop hep 0 ise referans hiç pozitif olamaz, yani
doğal tetik **matematiksel olarak asla ateşleyemez**. Ölü bir koşu
her zaman zamanlayıcıya düşer — yani "ölçülmüş isim taşıyan sabit
takvim", `ODAK.md:44-48`'in kaçınmak istediği kusurun ta kendisi.

Bir dejenerasyon dedektörü olmadan, tetiğin "ateşlemedim" demesi ile
"ateşleyemem" demesi ayırt edilemiyor.

---

## F. Gözlem yordamı bunu FARK ETTİ — ve dinlenmedi

`event_log.jsonl`, olay 0:

```json
"observed_predicate": {"fired": true, "sma_improvement": -1.15e-16, ...}
```

Doyma yordamı, iyileşmenin sıfır olduğunu **doğru tespit etti ve
ateşledi**. Ama tanımı gereği **gating değil** — hiçbir yetkisi yok.
Durumu fark eden tek bileşen, karar veremeyen bileşendi.

---

## G. AÇIK SORU — base ile büyüme fazı arasında `val_loss` sıçraması

- Base fazının son telemetri değeri: **3,81556** (adım 4.550)
- Büyüme fazının ilk ölçümü: **3,85093**

Fark **0,035**. G8 düzeltmesi büyüme fazının base'in **aynı sabit
sınav akışını** devralmasını sağlıyordu; öyleyse iki sayının eşleşmesi
beklenirdi. Olası açıklamalar: iki fazın farklı pencere kümesi
kullanması, ya da büyüme fazının **daha erken bir checkpoint** yüklemesi
(`checkpoints/` içinde `ckpt_step_0000004293.pt` ve
`ckpt_step_0000004578.pt` var).

**Teşhis edilmedi. Açık.**

---

## H. İyi haber — turnuva bütçesi sorun DEĞİL (ama sayı geçersiz)

```
wall_clock_seconds: 843.9   (bütçe 1800)
rungs_planned: [50,10,3]    rungs_actually_run: [50,50,10]   ← merdiven doğru daraldı
degraded: false             budget_expired: false            candidate_shortfall: 0
```

Merdiven üç basamağı da koştu, kırpılmadı. **Ama bu 14 dakika sıfır
eğitim adımıyla geçti** — sadece inşa, kimlik testi ve değerlendirme.
Gerçek probla çok daha uzun sürer. Bu bir **alt sınır**, cevap değil.

---

## Düzeltme sırası (öneri, karar kullanıcının)

Sıra önemli: B ve D olmadan hiçbir ölçüme güvenilemez, çünkü **kusurlu
bir koşu kusursuz görünüyor.**

1. **B — sessiz arızayı sonlandır.** `steps_used == 0` bir HATA olarak
   ele alınmalı: turda sıfır adım atıldıysa koşu durmalı ve sebebini
   yazmalı. Bilgi zaten `SegmentResult.steps_used`'da; tek eksik
   kontrol.
2. **D — sağlık kapısına sıfır-adım kontrolü.** `steps_run < beklenen`
   → `construct_fail` (sert eleme). Kapı, ölçemediği bir adayı
   "temiz" saymamalı.
3. **A — VRAM.** Büyüme fazının neden base'in 1,8 katını istediği
   ölçülmeli; sonra ya bütçe düşürülür ya büyüme fazına geri-düşüş
   verilir. **Bu ölçülmeden Koşu A başlatılamaz.**
4. **E — dejenerasyon dedektörü.** "N tur boyunca `val_loss` hiç
   değişmedi" bir durdurma koşulu olmalı. Bu tek kural, bugünkü 3,4
   saati 2 dakikaya indirirdi.
5. **F — gözlem yordamının sesi.** Ateşlediğinde en azından koşuyu
   işaretlemeli.
6. **G — `val_loss` sıçramasını teşhis et.**
7. **C ve H** kendiliğinden düzelir (ikisi de A/B/D'nin sonucu).
