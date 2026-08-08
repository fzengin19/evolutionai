# Bulgular — Mamba-3 yarı-durum pilotu (2026-07-21)

Koşu: 4 kol × 2 tohum, 1500 adım, seq 256, ~7M param minik LM, gerçek
korpus, CRN. Ham veri: `results/pilot_results.json`.

## Sonuç tablosu (final val CE; düşük iyi; tohum-yayılımı ~0.01-0.06)

| Kol | Ortalama | Tohumlar | Param |
|---|---|---|---|
| mamba2@64 | 7.3573 | 7.3642 / 7.3503 | 7,094,500 |
| mamba2@32 | 7.3795 | 7.3514 / 7.4077 | 6,943,204 |
| mamba3@64 | 7.5418 | 7.5679 / 7.5157 | 7,088,752 |
| mamba3@32 | 7.5540 | 7.5694 / 7.5387 | 6,939,568 |

## Ön-kayıtlı yorum kurallarına göre hüküm

1. **mamba3@32 ≈ mamba3@64** (Δ=+0.012, gürültü tabanının altında): yarı
   durum mamba3'te kalite kaybetmiyor. ✔
2. **ANCAK mamba2@32 ≈ mamba2@64 de** (Δ=+0.022, gürültü içinde): bu
   ölçek/ufuk rejimi durum boyutuna zaten duyarsız. Ön-kayıt gereği:
   **pilot, "yarı-durum avantajı mamba3'e özgü" iddiası hakkında KANIT
   ÜRETMEZ.** Durum boyutunun ısırdığı yer uzun bağlam/büyük model; bu
   soru seq-uzatma fazında yeniden sorulmalı.

## Beklenmedik yan-bulgu (izlemeye değer)

mamba3 kolları mamba2'den tutarlı şekilde ~0.18 CE geride (iki durum
boyutunda ve iki tohumda da; gürültünün ~4-5 katı). Olası açıklamalar:
(a) 1500 adım çok kısa — mamba3'ün ek serbestlikleri (lambda, theta,
BC-bias) henüz amorti olmuyor; (b) mamba3 makale gereği KISA KONV'suz —
küçük ölçek/kısa dizide konvun yerel karıştırma katkısı güçlü (LFM2
dersiyle tutarlı, bkz. backlog 2026-07-21b). Makalenin kazanımları
1.5B/uzun eğitim rejiminden.

**Karar önerisi:** mamba3 havuzda kalır (fabrika gerçek büyüme
bağlamında, dock+kapı+uzun ufukla ölçecek — bu pilotun minik-LM bağlamı
o değil); yarı-durum varyantı için karar seq-uzatma fazına ertelenir;
"mamba3'e kısa-konv opsiyonu" fikri backlog'a yan-bulgu olarak not
edilir.
