# Bulgular -- Toplanan veri tahminciyi eğitmeye yeter mi? (2026-07-29)

## ⚠️ DÜZELTME (aynı gün, ilk sürümden sonra)

**İlk sürüm yanlış alt kümeye baktı.** Aşağıdaki bölümlerin tamamı yalnızca
**471 eşli-nedensel A/B etiketi** için geçerlidir. Diskte bunun dışında
**14.193 prob satırı** var ve bunların büyük kısmı ikinci bir etiket taşıyor:
**merdivenin kendisi** -- aynı adayın daha uzun ufuktaki ölçümü. Bu etiketi
hiç test etmemiştim.

Test edildi (`code/ladder_label.py`, `results/ladder_label.json`).
Aday-bazlı bölme (aynı mimari iki tarafa düşmüyor):

| görev | çift | xgb R² | xgb Spearman | sadece param | sadece N50 düşüşü | boyut-kontrollü | p |
|---|---|---|---|---|---|---|---|
| scale_1 N50→N125 | 2046 | **+0,828** | **+0,912** | +0,171 | +0,741 | **+0,964** | 0,000 |
| scale_5 N50→N125 | 409 | **+0,937** | **+0,952** | +0,371 | +0,900 | **+0,960** | 0,000 |
| scale_1 N50→N400 | 470 | −0,440 | +0,276 | +0,134 | +0,552 | +0,465 | 0,000 |

**Yani tahminci ölü değil.** Merdiven etiketinde güçlü ve boyut-kontrollü
haliyle bile permütasyon nulünü açık ara geçiyor (p=0,000). Parametre sayısı
bu görevde neredeyse hiç iş görmüyor (+0,171) -- yani "boyut her şeyi eziyor"
sonucu **etiketin kendisine ait**, veriye değil.

İki dürüst uyarı:

1. **N=125 satırı, N=50 koşusunun DEVAMI.** Yani başarının bir kısmı tahmin
   değil **süreklilik**: 50'de çok düşen 125'te de çok düşmüş oluyor. Tek
   başına "N50 düşüşü" özelliği +0,741 / +0,900 veriyor. xgboost bunu belirgin
   şekilde geçiyor (+0,912 / +0,952), ama fark tek özelliğin üstüne eklenen
   kısımdır, tamamı değil.
2. **Ufuk uzayınca çöküyor.** N50→N400'de xgboost (+0,276) tek özellikli
   temeli (+0,552) **kaybediyor** -- aşırı uyum. Boyut-kontrollü sürüm hâlâ
   anlamlı (+0,465, p=0,000) ama açık ara zayıflıyor. Asıl istediğimiz uzun
   ufuk tahmini ve orada durum çok daha kötü.

**Net sonuç, düzeltilmiş hâliyle:** "Tahminci ölü" DEĞİL, **"eşli-A/B etiketi
ölü"**. Merdiven etiketi çalışıyor; onun da zayıf noktası uzun ufka
genelleme. Aşağıdaki 471-satır analizi geçerli kalır ama kapsamı budur.

---

Ham sonuç: `results/feasibility.json`. Kod: `code/analyze.py` (sadece okuma;
eğitim yok, motora dokunulmadı). Holdout (75 satır) **açılmadı**; bütün
uydurmalar train → calibration.

## Kapsam (önce bu)

Etiketli veri **yalnızca scale_1'de var**. `scale_5` klasöründe tek bir
eşli sonuç yok -- orada 1850 prob satırı toplanmış ama hiçbiri gerçek
A/B etiketine bağlanmamış. Aşağıdaki her şey scale_1 için geçerlidir.

## Cevap: veri MİKTARI yetiyor, veri TÜRÜ yetmiyor

471 etiketli aday, 326'sı train. Derinliği 3 olan bir ağaç modeli için bu
fazlasıyla yeterli. Sorun satır sayısı değil, **hedefin ne olduğu**.

### 1. Tahminci, tek satırlık bir kuralı geçemiyor

Calibration üzerinde sıralama başarısı (Spearman):

| yöntem | Spearman |
|---|---|
| **parametre sayısını say** (tek satır) | **+0,829** |
| derinliği say (tek satır) | +0,728 |
| xgboost, 56 özellik | +0,676 |
| xgboost, sadece prob özellikleri | +0,672 |
| xgboost, sadece genom | +0,619 |

56 özellikli, 300 ağaçlı model **parametre saymanın gerisinde**. R² her üç
modelde de negatif (−0,16 / −0,20 / −0,17), yani ortalamayı söylemekten
daha kötü tahmin ediyor.

### 2. Boyut çıkarılınca geriye hiçbir şey kalmıyor

Kesin test: hedefi her derinlik katmanının **içinde** z-skorla, böylece
model boyutu bilse bile kullanamaz.

| | değer |
|---|---|
| prob özellikleriyle Spearman | +0,114 |
| permütasyon nulü (200 tekrar) | ortalama −0,031, sd 0,131 |
| **p-değeri** | **0,44** |

Yani gözlenen sıralama, etiketleri rastgele karıştırdığımızda çıkanla
ayırt edilemiyor. Boyuttan bağımsız sinyal **yok**.

Katman katman aynı test:

| derinlik | n(train/calib) | sd(hedef) | ölçüm gürültüsü | prob | parametre sayısı |
|---|---|---|---|---|---|
| 1 | 147/25 | 0,00093 | 0,00095 | +0,724 | +0,608 |
| 2 | 40/9 | 0,00442 | 0,00095 | +0,383 | +0,800 |
| 3 | 46/13 | 0,01588 | 0,00096 | +0,055 | +0,516 |
| 4 | 93/23 | 0,01890 | 0,00097 | −0,075 | +0,184 |

Derinlik-1'de prob özellikleri parametre saymayı geçiyor gibi görünüyor,
**ama o katmanda hedefin toplam yayılımı (0,00093) ölçüm gürültüsünün
(0,00095) altında.** Orada ölçülebilir gerçek fark yok; +0,724 gürültü
sıralamasıdır, bulgu değildir. Derinlik arttıkça, yani gerçek fark ölçüm
gürültüsünün üstüne çıktıkça, prob özelliklerinin başarısı sıfıra
(+0,055) ve altına (−0,075) düşüyor.

### 3. Neden böyle: hedefin kendisi bir boyut ölçer

Etiket şu: aynı base, 1000 adım, **tedavi** = base+lego (sadece ada
eğitiliyor) vs **kontrol** = `continued_base` (base kendi başına devam
ediyor). Hedef = kontrol_CE − tedavi_CE.

İki kol ne parametre ne de hesap bakımından eşleştirilmiş. Lego büyüdükçe
aynı 1000 adımda daha fazla uyum kapasitesi geliyor. Yani "büyük lego
kazanır" sonucu **ölçüm tasarımının mekanik sonucu**, mimariyle ilgili
bir keşif değil.

Derinliğe göre:

| derinlik | n | ortalama kazanç | **Mparam başına kazanç** |
|---|---|---|---|
| 1 | 199 | 0,01084 | **0,02235** |
| 2 | 61 | 0,01224 | 0,01284 |
| 3 | 67 | 0,01794 | 0,01289 |
| 4 | 144 | 0,02127 | 0,01145 |

Ham kazanç derinlikle artıyor; **parametre başına verim tersine düşüyor.**
Kampanya "en büyüğü seç" diyor, "en verimlisi" değil.

### 4. Hiç kaybeden lego görülmedi

471 adayın **471'i** pozitif, **471'inin** güven aralığı sıfırı dışlıyor.
Kampanya bugüne kadar tek bir kötü lego gözlemlemedi. Yani seçim problemi
"kötüyü ele" değil, "iyiler arasında sırala" -- ve o sıralama bir boyut
sıralaması.

### 5. Yan tespit: artefakt bayat

`paired_outcomes/predictor_dataset.json` içinde **36 örnek** var; diskteki
etiket sayısı **471**. Tahminci veri kümesi 19 Temmuz'dan beri yeniden
kurulmamış. Yani "tahminci öğrenemedi" diye bakılan çıktı zaten verinin
%8'iyle üretilmişti. Yukarıdaki analiz 471'in tamamıyla yapıldı ve sonuç
değişmedi -- veri 13 kat artınca da sinyal çıkmıyor.

## Sonuç

- **"Daha çok veri topla" bir çözüm değil.** Bağlayıcı kısıt satır sayısı
  değil, hedefin boyutla eşdeğer olması.
- **Bugünkü haliyle tahminci gereksiz.** Onun yerine tek satırlık
  "bütçenin izin verdiği en büyük legoyu seç" kuralı daha iyi sıralıyor
  (+0,829 vs +0,676) ve hiçbir prob koşusu gerektirmiyor.
- **Tahminci ancak hedef değişirse anlam kazanır:** parametre-eşleştirilmiş
  veya hesap-eşleştirilmiş bir kontrol (ör. kazanç / Mparam, ya da eşit
  bütçeli geniş-FFN kontrolü). O hedefle bu 471 etiket **yeniden
  kullanılabilir**, çünkü ham CE'ler ve parametre sayıları kayıtlı --
  yeni etiket, var olan satırlardan hesaplanır, yeniden koşu gerekmez.

## Kısıtlar

1. Tek ölçek (scale_1), tek ufuk (1000 adım), tek base ailesi.
2. Calibration bölümü 70 satır; katman içi testlerde alt gruplar 9-25
   satıra iniyor. Katman-içi sayılar yön göstergesidir, kesin değil.
   Havuzlanmış permütasyon testi (p=0,44) bu zayıflığı taşımaz.
3. Holdout açılmadı; buradaki hiçbir sayı nihai genelleme tahmini değildir.
4. Tek bir xgboost yapılandırması denendi (derinlik 3, 300 tur). Hiper
   parametre araması yapılmadı -- ama R²'nin negatif ve permütasyon
   p'sinin 0,44 olması, ayarla kapanacak bir açık olmadığını gösteriyor.
