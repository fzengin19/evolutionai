# Bulgular -- Geri uzanmanın tavanı neyle büyüyor? (2026-07-28)

Ham veri: `results/depth_curve.json` (ön-kayıtlı koşu),
`results/budget_control.json` (post-hoc kontrol, ön-kayıtlı DEĞİL).

## Ön-kayıtlı koşu: eğri tekdüze çıkmadı

En iyi portun kazancı (farkı alınmış kaynaklar, held-out):

| blok | dim | adım | kazanç | temel CE'nin yüzdesi |
|---|---|---|---|---|
| 7 | 192 | 7.914 | 0.0194 | 0,47% |
| 13 | 320 | 64.628 | **0.0648** | **1,72%** |
| 16 | 448 | 3.934 | 0.0162 | 0,39% |

7 → 13 yükseliyor, 13 → 16 düşüyor. Ön-kayıtlı karar kuralına göre bu
**"karışık / sonuçsuz"** dalı ve kural, ilk şüpheliler olarak kısıt 1 ve
2'yi işaret ediyordu.

## Post-hoc kontrol: düşüşün sebebi derinlik değil, eğitim bütçesi

Kısıt 2 doğrudan test edilebilirdi. 16 bloklu model yalnız **3.934 adım**
eğitilmiş; 13 bloklu ise **64.628** -- ~16 kat fark. `scale_5`'in
**3.378 adımlık** checkpoint'i, 16 bloklunun bütçesine %15 içinde uyuyor.
Aynı sonda orada koşuldu:

| blok | adım | kazanç | temel CE'nin yüzdesi |
|---|---|---|---|
| 7 | 7.914 | 0.0194 | 0,47% |
| **13** | **3.378** | **0.0256** | **0,60%** |
| 13 | 64.628 | 0.0648 | 1,72% |
| 16 | 3.934 | 0.0162 | 0,39% |

Aynı model, aynı derinlik, tek fark eğitim süresi: **0.026 → 0.065**, yani
**2,5 kat**. Buna karşılık eşit bütçede derinlik 7 → 13 → 16 boyunca
0.019 → 0.026 → 0.016; **belirgin bir derinlik eğilimi yok.**

## Okunuşu

1. **Tekdüze olmayan eğri açıklandı.** 16 bloktaki düşüş bir derinlik
   bulgusu değil, olgunlaşmamış eğitimin izi. Ön-kayıtta bunu şüpheli
   göstermiştik; kontrol doğruladı.
2. **Bu ölçüm aralığında baskın etken derinlik değil, eğitim olgunluğu.**
   Katmanlar uzmanlaştıkça, erken katmanlar üst duruma göre daha fazla
   ayrı bilgi taşımaya başlıyor. Model daha "pişmeden" o bilgi henüz
   ayrışmamış oluyor.
3. **Derinlik sorusu kapanmadı -- ama artık doğru sebeple açık.** Elimizde
   olgunluğa eğitilmiş TEK model 13 bloklu olan. Derin bir modeli olgunluğa
   eğitmiş değiliz, dolayısıyla "derinlik tavanı açıyor mu" sorusunu bu
   veriyle cevaplayamayız. Cevaplanmamış olmasının sebebi ölçüm değil,
   elimizde o modelin olmaması.
4. **En yüksek gözlenen tavan yine de küçük:** olgun 13 bloklu modelde
   %1,72. Yani en iyi durumda bile, geri uzanmaktan doğrusal olarak
   çıkarılabilecek kazanç temel CE'nin %2'sinden az.

## Bunun AttnRes kararına etkisi

Kimi'nin AttnRes'i pilotta hiçbir şey kazandırmamış ve %25 duvar saatine mal
olmuştu. O pilot **6 bloklu ve 3000 adımlık** bir modelde koşmuştu -- yani
bu tabloda kazancın en düşük olduğu köşede. Sonuç şaşırtıcı değilmiş.

Bu, AttnRes'i aklamıyor da mahkûm da etmiyor. Söylediği şu: **mekanizmayı
olgun bir modelde denemeden hüküm vermek yanlış olur.** Ölçtüğümüz tavan,
modelin eğitilmişliğiyle 2,5 kat büyüyor.

## Kısıtlar

1. **Temiz derinlik ekseni değil** (ön-kayıtlı kısıt 1). Ölçekler arasında
   dim de büyüyor (192/320/448). "Eşit bütçede derinlik eğilimi yok" ifadesi
   bu karışıklıkla birlikte okunmalı.
2. **Post-hoc kontrol ön-kayıtlı değildir.** Ön-kayıtlı sonuç "sonuçsuz"dur;
   bütçe açıklaması sonradan test edilmiş bir hipotezdir. Tek bir eşleştirme
   noktası var, tekrar yok.
3. **Doğrusal okuyucu** -- tavan, doğrusal-okunabilir tavandır.
4. Eğitim bütçesi ekseninde de tek bir çift var (3.378 vs 64.628). Ara
   noktalarla eğri çıkarılmadı; "2,5 kat" iki noktanın oranıdır, bir eğilim
   değil. `scale_5`'te 19 checkpoint var, isteniyorsa bu eğri ucuza çıkar.

## Sırada ne var (öneri)

Bu koşunun ortaya çıkardığı asıl açık soru **derinlik değil, olgunluk**.
Ve o soru ucuza kapanır: `scale_5`'in 19 checkpoint'inin hepsinde aynı sondayı
koşup "tavan eğitimle nasıl büyüyor" eğrisini çıkarmak, eğitim gerektirmez ve
tek bir modelde derinlik/genişlik karışıklığı olmadan ölçer. Eğri hâlâ
yükseliyorsa, tavan bugünkü olgunlukta bile daha büyümemiş demektir.
