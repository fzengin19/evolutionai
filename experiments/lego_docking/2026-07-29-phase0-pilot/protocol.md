# Protokol -- Faz-0 fizibilite/güç pilotu: sıfır-port vs mevcut kapı vs eşit-parametreli genişletme

Tarih: 2026-07-29. **Ön-kayıt -- koşudan ÖNCE yazıldı.**
Konsey: `20260729-080708-council-308` (ve önceki `20260729-002103-council-723`).

## Bu pilot bir HÜKÜM vermeyecek

Konseyin açık talimatı: *"Run a blinded feasibility/power pilot; freeze
confirmatory thresholds and strata before unblinding, and do not claim a
verdict if power is inadequate."* ve *"Start with the cheapest paired
20-30-genome island->joint pilot before committing to the full redesign
grid."*

Bu pilotun **teslimatı bir güç tahminidir**: kaç genom, kaç tohum, hangi
ufukla koşarsak Faz-0'ın asıl kararını (mevcut kapıyı sil / tut / ucuz
varyantlara aç) verebiliriz? Etki büyüklüğü ve varyans buradan ölçülür;
karar buradan **verilmez**.

## Neden bu deney var

Üç ölçülmüş gerçek:

1. **Mevcut kapı pahalı ve neredeyse atıl.** `DockingGate =
   Linear(n_ports*dim -> dim)`, maliyeti `n_ports*dim^2` -- **mutlak** bir
   maliyet, yani lego küçüldükçe payı büyüyor: 1-katman/2-port legoda
   bütçenin %22,1'i, 4-katman/1-port legoda %3,1'i (medyan %7,2, en kötü
   %34). 471 eğitilmiş checkpoint'te kapıyı sıfırlayınca kayıp medyan
   **+0,000117 CE (CE'nin %0,0030'u)**, adayların %80,5'i kötüleşiyor.
   Donmuş-base doğrusal oracle tavanı ise CE'nin %0,4-1,7'si.
2. **Sıfır-portlu aday HİÇ üretilmedi.** 7.819 adayın hepsi 1 veya 2 port
   taşıyor. "Port genel olarak işe yarıyor mu" sorusu bugüne kadar
   sorulmadı; bu pilotun asıl sebebi bu.
3. **Kampanya hedefi boyutun vekili.** Ham kazanç en büyüğü, kazanç/param
   en küçüğü seçiyor (bkz. `../../growth_surrogate/2026-07-29-predictor-feasibility/`).
   Konsey: boyut-kontrollü hedef **471 satırdan hesaplanamaz**, çünkü
   eşit-parametreli genişletme kontrolü hiç eğitilmedi. Bu pilot o
   kontrolü ilk kez üretir.

## Kollar

Her genom için, **eşleştirilmiş** koşulur (konsey madde 9: init, optimizatör
durumu, residual topolojisi, eğitilebilir maske, ekleme yeri ve başlangıç
fonksiyonu eşlenir):

| kol | ne | neden |
|---|---|---|
| `zero_port` | aynı genom, `hyper_ports=()` | **hiç test edilmedi** -- mekanizmanın sıfır noktası |
| `incumbent` | aynı genom, mevcut `DockingGate` | bugünkü varsayılan |
| `widen_match` | lego yok; eşit **eğitilebilir parametreli** genişletilmiş blok | boyut-kontrollü hedefin paydası |
| `continued_base` | base kendi başına devam | eski tahminle sürekliliği korumak için |

`widen_match` parametre bütçesi **`incumbent` kolunun toplam eğitilebilir
parametre sayısına (kapı dahil)** eşitlenir (%1 tolerans) -- kampanyanın
gerçekten harcadığı bütçe budur; eşitlenemezse satır **sansürlenir**, uydurulmaz.

## Port sayısı genomdan SONRA rastgelelenir

Konsey madde 8. Bugünkü üretici port sayısını genomla birlikte çekiyor, bu
yüzden "mekanizma etkisi" ile "kampanya politikası etkisi" ayrışmıyor.
Burada genom önce üretilir, port sayısı (**1 veya 2**) sonra bağımsız
çekilir. Sıfır-port bir çekiliş sonucu değil, ayrı bir KOL -- böylece her
genom gerçek bir sıfır-port karşılaştırması alır ve hiçbir `incumbent` kolu
`zero_port` ile çakışmaz.

## İki rejim

Konsey madde 1 ve 4: donmuş-ada skorları dağıtım değerini tahmin etmeyebilir.

1. **island** -- bugünkü rejim: base donmuş, sadece yeni blok eğitilir.
2. **joint** -- base çözülür, hepsi birlikte eğitilir.

Aynı genomlar iki rejimde de koşar. `island` önce (ucuz), `joint` sonra.

## Ölçek, ufuk, tohum

- Ölçek: `scale_1` (33M base, mevcut donmuş protokol checkpoint'i).
- Ufuk: 1000 adım (mevcut post-integration penceresiyle aynı).
- Genom: **24**, üretici tohumu sabit; port sayısı ayrı tohumla.
- Tohum: 2 (CRN eşli -- aynı veri sırası, aynı init tohumu).
- 24 genom × 4 kol × 2 tohum × 2 rejim = 384 koşu üst sınırı.
  `continued_base` ve `widen_match` kolları genomdan bağımsız olduğu için
  önbelleklenir; gerçek koşu sayısı bunun altında kalır.

## Ölçülecekler (skaler değil VEKTÖR)

Konsey: *"use matched-widening gain as the forward vector objective over
train/inference cost"* -- yani kazanç ve maliyet **ayrı** raporlanır,
bölünmez.

Her (genom, kol, tohum, rejim) için:

1. Sabit doğrulama akışında ortalama CE (40 batch, mevcut evaluator).
2. **Göreli düşüş** = kazanç / o koldaki başlangıç CE'si. (Bugünkü
   kampanyada kontrol CE'sinin sd'si 3e-6 olduğu için bu sabit bir
   yeniden ölçeklemedir; jenerasyonlar/ölçekler arasında gerekli olacak.)
3. Eğitilebilir parametre sayısı.
4. **Gerçekleşen eğitim ve çıkarım FLOP'u** (konsey madde 7) + duvar saati
   + tepe VRAM.
5. Kapı RMS'i (varsa), ada gradyan RMS serisi, harman maskesi serisi.

Türetilen büyüklükler:

- `gain_vs_zero_port` = CE(zero_port) - CE(incumbent)
- `gain_vs_widen` = CE(widen_match) - CE(kol) **<- ileriye taşınan hedef**
- `gain_vs_continued_base` = eski tahmin, sadece süreklilik için

## Karar kuralı (kör açılmadan ÖNCE donduruldu)

Bu pilot **yalnızca güç raporlar**. Dondurulan eşikler Faz-0 içindir:

- **Ortak-kazanç kapısı:** bir kolun ilerlemesi için `joint` rejiminde hem
  `gain_vs_zero_port > 0` hem `gain_vs_widen > 0`, eşli CI ile.
- **Seçim kapısı:** ayrıca bütçe-tabakası **içinde** pozitif ve güçlü
  transfer (konsey madde 6). Global transfer yetmez.
- `joint` pozitif ama `island` negatifse: dağıtım vaadi var, **kampanya
  terfisi yok** (konsey madde 1).
- Güç yetersizse **hüküm verilmez** (konsey madde 5); pilotun çıktısı
  "Faz-0 için gereken n" olur.

## Ön-kayıtlı kısıtlar

1. Tek ölçek, tek base ailesi, tek ufuk.
2. 2 tohum -- tarama kanıtı, eleme kanıtı değil (konsey 723 madde 6).
3. `widen_match` eşit-parametreli bir **ekonomik** karşılaştırıcıdır;
   eşit optimizasyon fırsatı **değildir** (konsey madde 7). Gradyan
   geometrisi ve bellek erişimi farklıdır; bu rapora yazılır.
4. Faz-0 **mevcut uygulamayı** değerlendirir, port mekanizmasının tamamını
   değil (konsey madde 3). Öğrenilebilir port seçimi, darboğaz ve sözleşme
   arayüzleri Faz-1'e ertelenir.
5. Eski 471 etiket bu deneyde **seçim ağırlığı 0** taşır (konsey madde 2);
   yalnız bloklama/tabakalama ve ihtiyatlı önsel olarak kullanılır.
6. Ucuz projeksiyon varyantları (paylaşımlı matris, düşük-rank r=32,
   kanal-başı skaler, sabit rastgele yön) bu pilotta **YOK**. Konsey:
   mevcut kapı ortak-kazanç kuralını geçmeden varyant grid'ine
   girilmeyecek.

## Teslimat

`code/`, `results/`, `findings.md`. Motora dokunulmaz: kollar enjekte
edilen registry ve mevcut `dock_freeze_island` / `probe` API'siyle kurulur;
`evolutionai/` içine hiçbir deney bayrağı eklenmez.
