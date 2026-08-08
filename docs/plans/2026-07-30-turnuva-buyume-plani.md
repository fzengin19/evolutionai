# Turnuva Büyüme Planı (2026-07-30)

> Bu plan `2026-07-30-urun-kosusu-plani.md`'nin **yerine geçer**. O plan
> seçiciyi dışarıda bıraktığı için hedefi ıskalıyordu; beş revizyonluk
> yaması taşınmadı. Ondan **yalnız ölçümler** girdi olarak alındı.
> Çıpa: `ODAK.md`.

## Hedef

Turnuva seçicili otonom büyüme sistemini kur; sıfırdan bir modeli lego
lego büyüterek koş; koşarken veri topla ve nerede kırıldığını gör.

## Ne değişiyor

Büyüme anında sıradaki lego **sabit dönüşümden** değil, **turnuvadan**
gelir. Motor değişmiyor: `GrowthControllerImpl(recipe=...)` zaten
enjekte edilebilir ve tek çağrı yeri `spec = self._recipe.next()`
(`growth_controller.py:187,245,445`).

## Turnuva — `.next()` çağrıldığında

```
1. N aday üret                      (mevcut üreteç, GENERATOR_VERSION=3)
2. her aday için:
     durum yakala  ->  canlı ağa dock et  ->  K adım prob
     ham drop ölç  ->  durumu geri yükle          (bellek-içi)
3. sağlık kapısı  (kimlik / ölü gradyan / kayıp sıçraması)   [mevcut]
4. HAM DROP ile sırala                                        [yazılacak]
5. merdiven: 50 aday x 50 adım -> en iyi 10 x 125 -> en iyi 3 x 400
6. kazananın spec'ini döndür  ->  motor onu dock eder
```

Tüm adaylar **aynı base, aynı veri, aynı tohum** (CRN) ile koşar. Adaylar
birbirine karşı sıralandığı için kırık eşli etiket ve kendiliğinden
kötüleşen kontrol kolu denklemin dışında kalır.

**Kontrol kolu:** sabit `cold↔warm` dönüşümü silinmez. Bazı büyüme
olaylarında turnuva yerine dönüşüm kullanılır (önceden ilan edilen,
sabit bir desende), böylece "seçmek gerçekten katıyor mu" sorusunun
cevabı da aynı koşudan çıkar.

## Ne hazır, ne yazılacak

| hazır (olduğu gibi kullanılır) | yer |
|---|---|
| Aday üreteci (saf fonksiyon) | `random_legos.py:175-210` |
| Sağlık kapısı (saf fonksiyon) | `metrics.py:242-291, 310-361` |
| Bellek-içi durum yakala/geri yükle | `snapshot.py::StateStoreImpl` |
| Lego dock etme | `growth_controller.py::_append_lego` |

| yazılacak | neden |
|---|---|
| **Canlı prob koşucusu** | `probe.py:186-195` her aday için **kendi** corpus + optimizatör + TrainLoop'unu kuruyor; canlı koşuda bunlar **paylaşılmalı** |
| **Ham-drop sıralayıcı** | bugün yalnız `composite_scores()` var; proje kuralı ham drop |
| Adaylar arası bellek-içi geri yükleme | `probe.py` base'i her aday için diskten yüklüyor; `StateStore`'u hiç çağırmıyor |
| Paylaşılan CRN kaynağı | adayların aynı veriyi görmesi için |
| Merdiven fonksiyonu | bugün kampanya orkestrasyonu, yeniden kullanılabilir değil |
| Zaman bütçesi + ısınma atlama | turnuva bir büyüme olayını kilitlemesin |

## Maliyet (ölçüme dayalı)

Merdiven bir büyüme olayında: `50x50 + 10x125 + 3x400 = 4.950` adım.
P2'de ölçülen adım süreleriyle (0,33-0,81 s/adım) **olay başına ~30-60
dakika**, 7 olay için **~4-7 saat**. Ana koşunun yanında ucuz.

## Doyma — devralınmıyor (ENGEL, çözüldü)

Üretim doyma kuralı gerçek bir koşuda **0/65 ateşledi**
(`experiments/lego_docking/2026-07-30-product-preflight/findings.md` B3):
`cond_val_flat` hiç doğru olmadı, çünkü eğri 2,1B token sonunda hâlâ
yavaşça iyileşiyordu. Devralınırsa koşu **sıfır büyüme olayı** üretir.

- **Yüklem:** `SlopeSaturationDetector(slope_threshold=1e-3)` — aynı
  gerçek eğride ~1,57B token'da ateşliyor ve kodun kendi varsayılanı.
  Koşu başlamadan protokole yazılır, koşu boyunca değişmez.
- **Yedek tetik:** yüklem ilan edilen bütçeye kadar ateşlemezse olay
  planlı tetiklenir. Telemetri hangisinin tetiklediğini (`natural` /
  `backstop`) kaydeder → doğal zamanlamanın çalışıp çalışmadığını da
  ölçmüş oluruz.

## Koşu

1. Sıfırdan yoğun eğitim (10 katman, 38,4M; pencere pasif).
2. Doyma → turnuva → kazanan lego dock → pencere N=2 → eğit.
3. 7 büyüme olayı → 24 katman, **83,2M** (ölçüldü).
4. Her olayda kaydedilir: tüm adayların ham dropu ve sağlık verdict'leri
   (yani **kaybedenler de veri**), kazanan, tetik tipi, kapı/harman
   maskesi, ada gradyan RMS'i, VRAM, süre, FLOP.

## Sağlık ve durdurma

- **Sert (otomatik durdurur):** doğum kimliği kapısı düştü · ağırlık
  kımıldamadı veya optimizatör adımı ilerlemedi (placebo dock) · ada
  gradyanı ölü · OOM · `isfinite` bozuldu · olay bütçesi doldu.
- **Bayrak (durdurmaz, kullanıcıya bildirir):** yeni-doğan bağımlılık
  ablasyonu ≈ 0 ve val düz.
- Val CE **tek başına kapı değildir**: kuyruk (embed/final_norm/lm_head)
  hep eğitilebilir olduğu için yeni lego iş yapmasa da val düşer.

## Bu koşunun söyleyebilecekleri

**Diyebiliriz:** kaç olay tamamlandı / nerede durdu · adayların ham drop
dağılımı · turnuvanın seçtiği ile dönüşümün seçtiği arasındaki fark ·
VRAM/süre/FLOP · bilinen arızalar tekrar etti mi.

**Diyemeyiz:** "büyüme sıfırdan-büyüğü geçer" (G0 kolu yok) · "turnuva
kanıtlandı" (bu bir kullanım, hakemlik değil) · n=7 olaydan lego tipi
hükmü.

## Uygulama

SPEC yazılır → `ai build` hattına verilir → dosya okunur → merge kararı
kullanıcıya sorulur. Kod Claude tarafından yazılmaz.

## İSTENEN TEK KARAR

Bu koşu senin için hangisi?

- **(A) Sistemi görmek için gerçek boyutta koşu** — bütçe daha kısa
  tutulur, amaç 7 büyüme olayını görmek ve veriyi toplamak. Model
  kalitesi ikincil. *(İlk mesajındaki "sistemin potansiyelini ve
  zayıflıklarını net görelim" ifadesine daha yakın; önerim bu.)*
- **(B) Gerçek ürün modeli** — tam bütçe, kalite birincil; o zaman veri
  karışımı, bütçe ve SFT kararları da bu plana girer ve koşu günler
  sürer.
