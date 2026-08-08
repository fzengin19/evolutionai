# Protokol -- Temsil çökmesi hangi derinlikte başlıyor, bağlantılar durduruyor mu?

Tarih: 2026-07-28. **Ön-kayıt** -- koşudan ÖNCE yazıldı.

## Neden bu deney var

Bugüne kadarki bütün ölçümlerimiz 6–16 katmanlı modellerde yapıldı ve
"geri uzanmanın tavanı %1–2" sonucunu verdi. **Bu sonuç yanıltıcı olabilir,
çünkü temsil çökmesinin sığ modellerde görünmesi beklenmez.** Bu projenin
hedefi tavansız derinlik; olay 200 katman üst üste yığıldığında ortaya
çıkacaksa, 16 katmanda ölçüp genellemek metodolojik hatadır.

Bu deney o hatayı düzeltir: **derinliği büyümeden ayırır.** Modeli
kademe kademe büyütmek yerine, hedef derinlikte DOĞRUDAN kurup sıfırdan
eğitiriz. Böylece "derinlik" ekseni, büyüme geçmişi / donmuş base /
eğitim bütçesi karışıklıklarından temizlenir.

Fizibilite ölçüldü (RTX 5060 Ti, bf16, seq128, batch 8):

| katman | param | ms/adım | VRAM |
|---|---|---|---|
| 64 | 20,1M | 71,6 | 0,98 GB |
| 200 | 55,8M | 291,0 | 2,25 GB |
| 300 | 82,0M | 352,1 | 3,18 GB |

Yani 300 katmanlı bir model 3000 adımda ~18 dakika. Bu deney pahalı değil.

## Soru

1. **Çökme imzası hangi derinlikte başlıyor?** Sığda yok, derinde var mı,
   varsa nerede başlıyor?
2. **Bağlantılar onu durduruyor mu?** Bugünkü varsayılan (bağlantısız) ile
   bağlantılı kollar derinlik arttıkça ayrışıyor mu?

## Tasarım

**Genişlik sabit, derinlik değişken.** dim=128, 2 kafa, head_dim=64,
ffn çarpanı 2, seq=128, batch 8. Katman tipi tek tip (softmax + rope +
swiglu + pre_rms) -- karışık desen bu deneyde bir eksen DEĞİL, çünkü
ölçtüğümüz şey derinliğin kendisi.

**Derinlik merdiveni:** 16 / 32 / 64 / 128 / 256 katman.
Beş nokta, çünkü tek bir "derin" nokta eğrinin nerede kırıldığını söylemez.

**Kollar (her derinlikte):**

| kol | ne yapıyor | neden var |
|---|---|---|
| `plain` | hiç bağlantı yok (`cross=none`) | **BUGÜNKÜ VARSAYILAN** -- kontrol |
| `hyper` | her katmanda `hyper` cross | canlı olarak kullandığımız tek cross |
| `attn_res` | her katmanda `attn_res` cross | derinlik-softmax, K3'ten alınan |

`plain` kolunun varlığı bu deneyin **en önemli parçası**: kampanya verisinde
bağlantısız bir kontrol kolu HİÇ yok (7819 adayın hepsi en az 1 port
taşıyor), yani "bağlantılar genel olarak işe yarıyor mu" sorusu bugüne
kadar hiç sorulmamış. Burada soruluyor.

**Tohum:** 2 tohum, CRN eşli (aynı veri sırası, aynı init tohumu).
3 kol × 5 derinlik × 2 tohum = 30 koşu. Tahmini toplam ~3 saat.

**Adım:** 3000. Not: derin modeller bu bütçede olgunlaşmayacak. Bu bilinçli
bir kısıttır (aşağıda), çünkü sorulan şey nihai kalite değil, **çökme
imzasının varlığı ve derinlikle seyri.**

## Ölçülecekler

**A. Çökme göstergeleri** (ileri-geçiş, eğitim sonunda, held-out):
1. `‖f_l(h)‖ / ‖h‖` -- katmanın çıktısının akıma göre büyüklüğü. Derinlikle
   düşüyorsa: sulanma.
2. Ardışık katman çıktıları arası kosinüs benzerliği. Derinlikle 1'e
   yaklaşıyorsa: katmanlar aynı şeyi yapıyor.
3. Artık akımın etkin rankı (randomize SVD), derinliğe göre. Düşüyorsa:
   asıl çökme bu.
4. `‖h‖`'nin derinlikle büyümesi (PreNorm şişmesi).

**B. Kalite:** held-out CE (aynı veri, aynı ölçüm noktası).

## Karar kuralı (önceden ilan)

- **Çökme imzası derinlikle güçleniyor** (kosinüs artıyor VE/VEYA etkin rank
  düşüyor, sığda yokken derinde var) → olgu doğrulandı; bağlantı
  mekanizmalarının hedef rejimdeki değeri ciddiye alınır.
- **İmza hiçbir derinlikte çıkmıyor** → bu genişlikte/bu eğitim bütçesinde
  çökme yok; "AttnRes bize gerekmez" gerekçesi güçlenir.
- **Bağlantılı kollar `plain`'den derinlikte ayrışıyorsa** (CE farkı
  derinlikle büyüyorsa) → bağlantılar derinlik ilacı. Bu, bugüne kadarki
  bütün sığ null'ları açıklar.
- **Ayrışmıyorsa** → bağlantılar bu rejimde işe yaramıyor ve derinlik bunu
  değiştirmiyor.

## Ön-kayıtlı kısıtlar

1. **Dar genişlik (128).** Çökme genişlikle de ilgili olabilir; dar model
   çökmeye daha yatkın olabilir. Bu deney "derinlik → çökme" ilişkisini
   sabit genişlikte ölçer, genişlik eksenini kapsamaz.
2. **3000 adım, derin modeller için az.** 256 katmanlı bir model bu bütçede
   olgunlaşmaz. Bu yüzden **CE karşılaştırmaları zayıftır**; asıl çıktı
   çökme göstergeleridir. Olgunluk eksenini bugün ayrıca ölçtük ve
   önemli çıktı (bkz. aşağı).
3. **Derin PreNorm yığınları eğitim başında kararsız olabilir.** Uzun
   ısınma + düşük LR kullanılır; bir kol ıraksarsa bu **veri** olarak
   kaydedilir (çökmenin bir biçimi), gizlenmez.
4. **Tek katman tipi.** Gerçek base karışık desen kullanıyor; buradaki
   sonuç doğrudan ona taşınmaz.
5. **2 tohum.** Yön testi, eleme değil.
6. Bu model **sıfırdan eğitiliyor**, büyütülmüyor. Yani sonuç "derinlik
   çökmeye yol açıyor mu" sorusunu cevaplar; "büyüterek elde edilen
   derinlik" sorusunu değil. İkisi farklı olabilir ve bu bilinçli bir
   ayrımdır -- amaç tam da derinliği büyümeden ayırmaktı.

## İlgili bulgu (bugün ölçüldü, bu protokolü etkiliyor)

`../../port_routing/2026-07-28-depth-curve/` -- geri uzanmanın tavanı
eğitim olgunluğuyla büyüyor: 13 bloklu modelde 3.378 adımda %0,60,
64.628 adımda **%1,72** (~3 kat), ve eğri hâlâ düzleşmemiş. Yani kısıt 2
gerçek bir kısıttır: bu deneyin CE sonuçları alt sınırdır, üst sınır değil.

## Teslimat

`code/`, `results/`, `findings.md`. Motora dokunulmaz; kollar enjekte
edilen registry ile kurulur (deney çağırandır).
