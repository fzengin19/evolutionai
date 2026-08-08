# Bulgular -- Arama doğru portlara mı bağlanıyor? (2026-07-28)

Ham veri: `results/search_ranking.json`, `results/oracle_ranking.json`,
`results/comparison.json`. Düzeltilmemiş ilk koşu silinmedi:
`results/uncorrected_first_run/` (aşağıda neden geçersiz olduğu yazıyor).

## Cevap: arama, base'in söylediğini zaten dinliyor

| port | β (arama) | oracle kazanç (ayrık) | arama sırası | oracle sırası |
|---|---|---|---|---|
| 6 | **+0.198** (p=0.0025) | **+0.0194** | 1 | 1 |
| 4 | +0.072 | +0.0064 | 2 | 3 |
| 5 | +0.057 | +0.0151 | 3 | 2 |
| 2 | −0.010 | +0.0042 | 4 | 6 |
| 1 | −0.035 | +0.0044 | 5 | 5 |
| 0 | −0.055 | +0.0061 | 6 | 4 |
| 3 | −0.107 | +0.0040 | 7 | 7 |

**Spearman ρ = +0.821, permütasyon p = 0.034** (ayrık kaynaklar).
Kümülatif kaynaklarla da aynı: **ρ = +0.786, p = 0.048**.

Ön-kayıtlı karar dallarından **birincisi** gerçekleşti: ρ anlamlı biçimde
pozitif → **arama hedefi asıl hata değil.** Portları rastgele örneklese bile,
merdiveni tırmandırdığı adaylar base'in gerçekten bilgi taşıyan portlarını
kullananlar oluyor. Aramanın en sevdiği port (6) oracle'ın da birincisi; en
sevmediği (3) oracle'ın da sonuncusu.

Bu, "yanlış yere bağlanıyoruz, o yüzden nasıl okuduğumuzu iyileştirmek boşuna"
hipotezini **düşürüyor**. Sonraki işin "nasıl okuduğu" tarafında olması için
engel kalmadı.

## Daha önemli olabilecek ikinci bulgu: tavan alçak

Oracle kazançları **mutlak olarak küçük**: en iyi port, lego'nun zaten aldığı
duruma **doğrusal bir okuyucuyla** yalnız **0.019 CE** ekliyor. Diğer altı
portun hepsi 0.004–0.015 aralığında.

Yani bu ölçekte, geriye uzanmanın doğrusal-okunabilir toplam başlığı dar.
AttnRes pilotunun (−0.0029, GA sıfırı kapsıyor) neden sinyal veremediğiyle
tutarlı: ölçmeye çalıştığımız şey, üst sınırı zaten küçük olan bir kazanç.

Derinlik eğilimi var ama zannettiğimden zayıf: portlar 0–4 düz (0.004–0.006),
sadece 5 ve 6 ayrışıyor (0.015 ve 0.019). En derin / en sığ oranı ~4,6×.

## Düzeltme kaydı -- ilk koşu neden geçersizdi

Protokolü ben yazdım ve içinde iki hata vardı; ikisi de düzeltilip yeniden
koşuldu.

**1. Temel çizgi bir blok sığdı.** `prior[i]`, i. bloğa **giren** durumdur;
7 bloklu base'de `prior[-1] = prior[6]` = 5. bloğun çıktısı. Oysa dock eden
lego'nun aldığı şey 6. bloğun **çıktısı**. Sonuçları:

- Kümülatif varyantta port 6, temel çizginin kendisi oluyordu → kazancı
  −0.000001 çıkıyordu. Tek başına Spearman'ı **ρ=0.0**'a çekiyordu; "arama
  base'i dinlemiyor" gibi görünen sonuç tamamen bu tanım hatasıydı.
- Bütün kazançlar fazla zayıf bir temele karşı ölçülmüştü, yani şişkindi:
  port 6 için 0.263 yerine gerçek değer **0.019**. On dört kat.
- Buna dayanarak "bilgi dağılımı 23× dengesiz, örnekleme dağılımı yanlış"
  demiştim. Düzeltilmiş sayıyla oran **~4,6×**. İddiayı bu ölçüde geri
  çekiyorum; eğilim var ama dramatik değil.

Düzeltme: son base bloğunun çıktısına forward hook, temel çizgi o.

**2. Anlamsız kontrol değişkeni.** Regresyona `log(built_param_count)`
konmuştu ama bu alan veri setinde **sabit** (7819 satırın hepsinde
8.896.146). Hiçbir şeyi kontrol etmiyor, üstelik se=0.0 üretip intercept'in
standart hatasını da bozuyordu. Düşürüldü; port katsayıları değişmedi,
intercept artık sağlıklı (se=0.102).

İşçi (ai-team implementer, `20260728-140818-2651272-6071cc`) port-6
dejenerasyonunu kendi raporunda işaretlemişti; yorumu bize bırakması
protokole uygundu.

## Ön-kayıtlı kısıtlar, koşu sonrası hâliyle

1. **Bu sonda eleme aracıdır, kanıt değil.** Donmuş base üzerinde "bu port
   bilgilendirici" sonucu, lego o portu tüketmek üzere eğitildikten SONRAKİ
   faydayı ölçmez. Konseyin en sert itirazı buydu ve geçerliliğini koruyor.
2. **Arama sıralaması gözlemsel.** Terfi oranı randomize değil; regresyon
   derinlik ve jenerasyonu kontrol ediyor ama nedensellik iddia edilmiyor.
   (Yan bulgu: derin lego'lar daha çok tırmanıyor β=+0.057 p=0.008; geç
   jenerasyonlar daha az tırmanıyor β=−0.019 p=0.007.)
3. **Tek base, 7 blok, scale_1.** Hedef rejim çok daha derin. Buradaki
   sıralama derin base'e genellenmez; 24/48 blokta ileriye dönük
   doğrulanmadan ekstrapole edilmeyecek.
4. **Doğrusal okuyucu.** Bir portun bilgisi doğrusal-olmayan biçimde
   kodlanmışsa ridge göremez. "Tavan alçak" bulgusu **doğrusal-okunabilir**
   tavan için geçerlidir.
5. **n=7 port.** p=0.034 ile p=0.048 arasındaki fark gürültüdür; işaret
   güvenilir, kesin değer değil.
6. Oracle'ın derinlikle artması kısmen "çıktıya yakınlık"ı ölçüyor olabilir.
   Düzeltilmiş temel çizgi bunu büyük ölçüde kontrol ediyor (kazançlar
   0.26'dan 0.019'a düştü) ama tamamen elemiyor.

## Ne değişti, sırada ne var

Bu sonda **bir yolu kapattı**: "asıl hata arama hedefinde" hipotezi
desteklenmedi, o yüzden port seçimini yeniden tasarlamak öncelik değil.

Aynı zamanda **beklentiyi düşürdü**: geriye uzanmanın bu ölçekteki
doğrusal-okunabilir tavanı ~0.02 CE. Kimi'nin AttnRes'i +%25 duvar saatine
mal oluyordu; bu tavanla o maliyet bu ölçekte savunulamaz.

İkisi birlikte, konseyin sırasını değiştirmiyor ama gerekçesini netleştiriyor:
sıradaki iş hâlâ **sulanma teşhisi** (`docs/experiments/2026-07-28-kimi-k3-attnres-kda-inceleme.md`)
ve o teşhis **derinliğe göre** koşulmalı -- çünkü buradaki "tavan alçak"
sonucu 7 bloklu bir base'in sonucudur ve tavanın derinlikle yükselip
yükselmediği tam olarak bilinmeyen şeydir.
