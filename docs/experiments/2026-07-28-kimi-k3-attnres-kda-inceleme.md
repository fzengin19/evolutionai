# Kimi K3 incelemesi — bizim için ne işe yarar? (2026-07-28)

Kod yok, sadece inceleme + öneri sıralaması. Kaynaklar en altta.
Karar isteyen hiçbir şey uygulanmadı; motora dokunulmadı.

## Ne çıktı, ne zaman

- Kimi K3: 2.8T toplam / 104B aktif MoE, 93 katman, 1M bağlam, görme dahil.
  Ağırlıklar 27 Temmuz 2026'da açıldı (MXFP4 ağırlık + MXFP8 aktivasyon, QAT'li).
- Yanında iki teknik doküman var: K3 teknik raporu ve **ayrı bir
  "Attention Residuals" raporu** (arXiv 2603.15031, 16 Mart 2026).
  İkisini de indirip okudum; aşağıdaki sayılar bloglardan değil, bu iki
  belgeden.

K3'ün kendi mimarisi (MoE 896 uzman, görme kolu, 1M bağlam) bizi
ilgilendirmiyor — bizde MoE de görme de yok. İlgilendiren şey, K3'ün
**derinlik** ve **kapı (gate)** tarafında yaptığı iki değişiklik.

---

## 1) AttnRes — bizim büyüme tezimizin tam ortasına düşüyor

### Ne yapıyor

Normal artık-bağlantı (residual) şudur: her katman, kendinden önceki
**tek bir** birikmiş toplamı okur, üstüne kendi çıktısını ekler. Yani
tüm geçmiş katmanlar sabit ve eşit ağırlıkla toplanmış tek bir çorbadır.

AttnRes bunu değiştiriyor: her katman, önceki **her katmanın çıktısına
ayrı ayrı** bakıp softmax ile ağırlık dağıtıyor. Yani katman "bana asıl
3. katmanın çıktısı lazım" diyebiliyor ve bu tercih girdiye göre
değişiyor.

Formül (rapordan, Eq. 8-9):
- Her katmanın **öğrenilen tek bir sorgu vektörü** var: `q_l = w_l ∈ R^d`
  (girdiden hesaplanmıyor, sadece parametre).
- Anahtar ve değer aynı şey: `k_i = v_i = f_i(h_i)` (i. katmanın çıktısı),
  `v_0` = kelime gömme (embedding).
- Ağırlık: `α = softmax( q^T · RMSNorm(k) )`, girdi `h_l = Σ α_i · v_i`.
- `w_l` **sıfırla başlatılıyor** → eğitimin başında ağırlıklar eşit,
  yani düz bir ortalama. Rapor bunun oynaklığı önlediğini söylüyor.

Maliyet: katman başına bir `w_l` vektörü + bir RMSNorm. Parametre olarak
yok denecek kadar az. Çıkarımda gecikme artışı %2'nin altında.

### Neden bizim için önemli — üç sebep

**(a) Derin-dar mimariyi kârlı hale getiriyor.** Raporun Şekil 7'si, sabit
bütçede 25 farklı `d_model/L_b` × `H/L_b` kombinasyonunu tarıyor.
Sonuç: temel modelin en iyisi `d_model/L_b ≈ 60`'ta, AttnRes'inki
`≈ 45`'te. Yani **derinlik-seçici okuma varsa, optimum nokta daha derin
ve daha dar tarafa kayıyor** ve 25 kombinasyonun 25'inde de AttnRes daha
iyi (0.019–0.063 kayıp farkı). Bizim tüm tezimiz "derinlik ekleyerek
büyü" (op-fork bulgusu: depth_add ≫ ffn-widen). Bu, o tezi destekleyen,
bizim dışımızdan gelen sayısal bir kanıt.

**(b) PreNorm sulanması — bizim büyüme yönteminin muhtemel hastalığı.**
Rapor Şekil 5'te şunu ölçüyor: normal modelde katman derinleştikçe
çıktı büyüklüğü tekdüze şekilde büyüyor (O(L)), ve gradyan kütlesi
orantısız biçimde **en baştaki** katmanlarda toplanıyor. AttnRes ikisini
de sınırlıyor.

Bizim durumumuz tam bu: donmuş tabanın üstüne blok istifliyoruz. Taban
derinleştikçe gizli durumun büyüklüğü büyüyor, yeni takılan bloğun
göreli katkısı sulanıyor. "Doğru büyütülürse iyileşmek zorunda"
ilkemize göre, iyileşmiyorsa hata metottadır — bu, adı konmuş bir metot
hatası adayı.

**(c) Yeni blok geçmişe uzanabiliyor.** Bugün üste taktığımız blok,
donmuş tabandan sadece **son gizli durumu** görüyor. Taban ne attıysa
atmış, yeni blok onu geri getiremiyor. AttnRes ile yeni blok, tabanın
ara özetlerine ve kelime gömmesine doğrudan uzanabilir. Raporun öğrenilen
ağırlık haritası (Şekil 8) da tam bunu gösteriyor: köşegen baskın
(komşuluk hâlâ ana yol) ama gömme katmanına (kaynak 0) kalıcı ağırlık ve
ara ara uzağa atlayan bağlantılar var.

### Bizde nasıl olmalı — kritik tasarım notu

Büyütmede işlev-koruma (function preservation) şart. Doğru yol:

> **AttnRes'i sadece yeni bloğun GİRİŞİNDE kullan. Çıkış yolu bugünkü
> gibi kalsın (sıfır-init projeksiyon + normal toplama).**

Sebebi: yeni bloğun çıkışı sıfırdan başlarsa büyüme adımı **tam olarak**
birim dönüşümdür, giriş tarafında ne karışım olursa olsun. Buna karşılık
softmax hiçbir zaman tek kaynağa tam 1.0 veremez; "yeni kaynağı -sonsuz
ile başlat" yaklaşımı sadece yaklaşık korur. Ayrıca **son çıkış
toplamasına dokunmamak gerekir** — oraya yeni bir kaynak eklemek
mevcutların payını yeniden dağıtır, yani işlevi bozar.

Tabanın kendi iç residual'ı standart kalır; sonradan AttnRes'e çevirmeye
gerek yok, taban yeniden eğitilmez.

**Sorgu başlangıcı: sıfır-init BİZDE YANLIŞ.** Raporda `w_l = 0` ile
başlanıyor, çünkü orada eğitimin sıfırıncı adımında **hiçbir şey eğitilmiş
değil**; eşit ağırlıklı ortalama zararsız. Bizde taban EĞİTİLMİŞ. Sıfır
sorgu → düzgün softmax → yeni bloğun girdisi
`ortalama(gömme, b_1, …, b_n)` olur; tabanın hesapladığı anlamlı son özet
1/(n+1) ağırlığa düşer, yani bilgi bulanır. Yeni blok rampasının önemli
kısmını "yeniden son özete odaklanmayı" öğrenmekle harcar — tam da
ölçmek istediğimiz hesabı yakarak. Kol kaybederse de metot hatası
sanırız, oysa hata bu satırdadır.

Doğrusu: **başlangıç = bugünkü davranış, sonra geçmişe uzanmayı öğrensin.**
Softmax'ın içine kaynak-başına bir sapma (bias) ekle; tabanın **son**
özeti için `0`, diğerleri için büyük negatif başlat, sonrasında
öğrenilebilir bırak. Böylece mekanizma gerçek bir "girdiye bağlı softmax"
olarak kalır — ablasyonların taşıyıcı dediği parça budur.

**Blok özetleri kümülatif DEĞİL, ayrık olmalı.** Rapordaki
`b_n = Σ_{j∈B_n} f_j(h_j)`, sadece **o bloğun** katman çıktılarının
toplamıdır. Bizim tabanın blok sınırlarındaki gizli durumları ise
kümülatif ön-eklerdir (her biri kendinden öncekilerin hepsini içerir).
Bunları doğrudan değer olarak vermek, softmax'ı iç içe geçmiş ön-ekler
üzerinde çalıştırır — çok daha fazla tekrar barındıran, farklı bir
mekanizma. Ayrık toplamları geri kazanmak için **ardışık sınır
durumlarının farkını** al.

Donmuş-taban tasarrufu açısından: taban blok özetleri `no_grad` altında
üretilen sabitlerdir, gradyan sadece yeni bloğa ve yeni `w_l`'ye akar.
Yani §2.5'teki bölünmüş ileri-geçiş tasarrufu **korunur** — ama bu
uygulamada mutlaka ölçülmeli, çünkü taban gradyanlarının sessizce geri
gelmesi tam da böyle olur.

### Aynen kopyalanması gereken ayrıntılar (ablasyon tablosu, Tablo 4)

16 katmanlı modelde, aynı bütçede:

| Varyant | Kayıp |
|---|---|
| Temel (PreNorm) | 1.766 |
| DenseFormer (sabit öğrenilen skaler ağırlıklar) | **1.767** (kazanç YOK) |
| mHC (hyper-connections) | 1.747 |
| **Full AttnRes** | **1.737** |
| Block AttnRes (S=4) | 1.746 |
| AttnRes + girdiye bağlı sorgu | 1.731 |
| AttnRes ama girdiden bağımsız skaler karışım | 1.749 |
| AttnRes ama softmax yerine sigmoid | 1.741 |
| AttnRes ama anahtarlarda RMSNorm yok | 1.743 |
| AttnRes ama çok-başlı derinlik-dikkati (H=16) | 1.752 |
| Sadece son 8 katmana bak (kayan pencere) | 1.764 |

Buradan çıkan uyarılar:

- **Ucuz skaler yaklaşımı yapma.** DenseFormer (sabit öğrenilen skaler)
  hiç kazandırmıyor: 1.767 vs 1.766. Kazanç **girdiye bağlı softmax**
  seçiminden geliyor. Bizim ölçekte "ucuza kaçıp katman başına bir skaler
  koyalım" refleksi sonucu sıfır çıkarır ve yanlışlıkla "AttnRes bize
  yaramıyor" diye kayda geçeriz.
- **Softmax kullan, sigmoid değil** (1.741 vs 1.737). Bizim docking
  kapılarımız sigmoid tarzı; buradaki yarışmalı normalizasyon işin
  taşıyıcı parçası.
- **Anahtarlarda RMSNorm şart** (1.743 / 1.750'ye düşüyor).
- **Tek sorgu vektörü, çok-başlı yapma** (1.752 vs 1.746).
- **Block AttnRes'i hiç uygulama.** O varyant 2.8T ölçeğinde boru-hattı
  paralelliğindeki haberleşmeyi kısmak için var. Bizde L < 32 ve tek
  kart; `O(L²d)` bedava. Full AttnRes hem daha basit hem kesin daha iyi
  (1.737 vs 1.746). Bir ortak-tasarım makalesinin altyapı yarısını,
  altyapı derdimiz yokken kopyalamayalım.

### Ölçek uyarısı

Ablasyonlar 194M–528M aktif parametre, 38–119B token aralığında.
Bizim 5M/57M ölçeğimizden büyük. Yani "bizde de çıkar" garanti değil —
ama derinlik-sulanma etkisi derinlikle büyüdüğü için, bizim **büyütülmüş
derin** yığınlarımızda daha da görünür olması beklenir.

---

## 2) KDA — havuzdaki GDN eksenine iki somut yama

K3'ün doğrusal dikkat bloğu KDA, aslında **GDN'in kanal-bazlı kapılı
hali**. Bizde GDN ekseni zaten havuzda (2026-07-13). K3'ün Kimi Linear'a
göre yaptığı iki değişiklik, bizim blokta doğrudan denenebilir:

**(a) Alttan sınırlı sönüm kapısı (Eq. 5).** Eski: `g = -e^A · softplus(z)`,
aralık `(-∞, 0)`. Yeni: `g = g_min · sigmoid(e^A z)`, `g_min = -5` sabit,
`A` başlangıçta 0. Sonuç: her tutma katsayısı `> e^-5 ≈ 0.0067`, 16-token
karonun birikimli log-sönümü `(-80, 0)` aralığında kalıyor, yani ters
ölçekleme çarpanı BF16 aralığını taşırmıyor. Bunun pratik getirisi
**hız**: köşegen karolar da yoğun matris çarpımıyla hesaplanabiliyor,
Kimi Linear'daki "pozisyon-çifti" özel yolu tamamen kalkıyor. Bizim için
hem sayısal sağlamlık hem hız — ve tek satırlık bir parametreleme
değişikliği.

**(b) Tam-ranklı çıkış kapısı.** `y = W_o [ sigmoid(W_g x) ⊙ RMSNorm(õ) ]`
— Kimi Linear'daki düşük-ranklı kapı yerine. Aynı kapı MLA katmanlarına
da eklenmiş (Eq. 7).

**(c) Hibritte NoPE.** 3 KDA + 1 global dikkat deseninde, global katmanlara
**hiç konum kodlaması koymuyorlar**. Konum bilgisini doğrusal katmanlar
taşıyor. Kazanç: bağlamı uzatırken RoPE tabanını yeniden ayarlamak veya
YaRN uygulamak gerekmiyor. Bizim "32–64K hedef bağlamda değerlendir"
kuralımız açısından bu doğrudan ilgili: hibrit desende NoPE, bağlam
uzatmayı bedavaya yakın hale getiriyor.

3:1 doğrusal:global oranı da bizim "mamba↔dikkat dönüşümlü desen"
kataloğumuzla uyumlu.

---

## 3) Per-Head Muon — optimizatörde tek satırlık, ucuz deneme

Rapordan (§2.5): Q, K, V projeksiyonlarının momentum matrisini **baş
(head) boyutunda parçalayıp her başın bloğunu ayrı ayrı** Newton-Schulz
ile diklestiriyorlar. Gerekçe: tam matrisi birlikte diklestirince
gradyan ölçeği büyük olan başlar ortak güncelleme yönüne hâkim oluyor,
küçük ölçekli başlar yetersiz normalize ediliyor.

Bizim için önemli nokta: rapor bunun **optimizatör yükünü biraz
azalttığını** söylüyor (uzun-ince bloklarda NS yinelemesi tam matristen
ucuz). Bizde NorMuon'un başlatma-maliyeti derdi vardı ve çözümü
**NS-toplu-işleme** idi. Baş blokları aynı şekilli olduğu için tek bir
toplu matris çarpımına girer — yani bizim mevcut toplu NS altyapımıza
doğal oturur. Riski düşük, denemesi ucuz.

Ayrıca: K3'ün ölçek-yasası çalışması, **her iki programı ayrı ayrı
optimize ettikten sonra** cosine decay'i WSD'ye tercih ediyor. Metodolojik
not olarak değerli: iki LR programını ortak hiper-parametreyle
karşılaştırmak, hangisi o parametrelere daha yakınsa onu haksız yere
kazandırıyor. Bizim A/B kuralımıza uygun bir uyarı.

---

## 4) Bizi doğrulayan şey: MXFP4 ağırlık + MXFP8 aktivasyon

K3 nicemleme-farkında eğitimi **SFT aşamasından itibaren** yapıyor ve
ağırlıkları MXFP4 / aktivasyonları MXFP8 ile veriyor. Yani ön uçta
4-bit ağırlık, ama **aktivasyon 8-bit — 4-bit değil**.

Bu bizim NVFP4 ön-uçuş bulgumuzun aynısı: naif W4A4 kötüydü (+1.71,
softmax aktivasyon aykırı değeri yüzünden), dengeli kazanan
sadece-ağırlık + dayanıklı blok + softmax bf16 idi (+0.29). Yeni bir
taktik değil, **yön doğrulaması**. Aktarılabilir tek şey: "QAT'i geç
başlat (SFT'den itibaren), A8 kullan A4 değil."

---

## 5) Almayacaklarımız

- **Stable LatentMoE / Quantile Balancing** — MoE'miz yok.
- **Block AttnRes ve tüm boru-hattı/önbellek altyapısı** — o dert bizde yok.
- **MoonViT görme kodlayıcısı ve görme kolu** — konu dışı.
- **SiTU-GLU** — aktivasyon patlamasını bastırmak için; bizde böyle bir
  semptom raporlanmadı, önce semptom görülsün.

---

## Sıralı öneri listesi

1. **[Önce bunu yap] Sulanma teşhisi — iki yarıya ayrılmış hâliyle.**
   K3'ün Şekil 5'i iki şey ölçüyor ve bizde ikisinin **ölçüm yeri farklı**:
   - **(i) Çıktı büyüklüğü (Şekil 5b) — büyütülmüş yığında ölçülür.**
     Sadece ileri-geçiş kancası yeter. Doğru soru "‖h‖ büyüyor mu"
     değil, **"yığın derinleştikçe en yeni bloğun çıktı normu ‖h‖'ye
     göre küçülüyor mu"**. Düzeltilecek sulanma budur.
   - **(ii) Gradyan yığılması (Şekil 5c) — büyütülmüş yığında ÖLÇÜLEMEZ.**
     Donmuş taban `no_grad` altında; yığılacak taban gradyanı yok.
     Kontrol ettim: `predictor_dataset.json` içinde
     `layer_grad_summary__cv/max_share/min_share` **null**,
     `zero_layer_count = n_layers = 3`. Bu yarı ancak **from-scratch-BIG**
     temel kolunda (bütün katmanlar eğitiliyor) anlamlıdır.

   Yani maliyet "mevcut kayıtları oku" değil: **ölçüm ekle + koş**.
   Küçük ama bedava değil. Ayrıca **teşhisin hangi derinlikte
   koşturulduğu yazılmalı**: sulanma derinlikle büyür, raporun 16
   katmanlı ablasyonu bile farkı gösteriyor ama bizim yığınlar daha sığ.
   6 bloklu bir yığında sonuç çıkmaması **o derinlik hakkında** kanıttır,
   AttnRes hakkında değil (kendi "hedef rejimde değerlendir" kuralımız).
2. **AttnRes-giriş büyütme deneyi** (teşhis pozitifse). Yeni blok girişi
   = donmuş tabanın **ayrık** blok özetleri + gömme üzerinden softmax
   karışımı; çıkış yolu bugünkü sıfır-init hâliyle kalır. Full AttnRes,
   tek sorgu vektörü, anahtarlarda RMSNorm, **kaynak sapmaları bugünkü
   davranışa eşit başlatılır** (son özet 0, diğerleri büyük negatif).
   Ayrı deney klasöründe, motora dokunmadan (IntegrationStrategy'yi
   enjekte ederek).
3. **KDA sönüm kapısı yaması** — GDN bloğunda `g_min·sigmoid(e^A z)`
   parametrelemesi. Hem sayısal sağlamlık hem hız beklentisi; küçük ve
   bağımsız test edilebilir.
4. **Per-Head Muon** — mevcut toplu NS altyapısına oturur, ucuz A/B.
5. **Hibritte NoPE** — 32–64K hedef bağlam çalışmasına girerken
   değerlendirilecek; tek başına değil, bağlam-uzatma deneyinin parçası.

Hiçbiri bugün uygulanmadı; sıra ve kapsam senin kararın.

---

## Kaynaklar

- [Attention Residuals — teknik rapor (arXiv 2603.15031)](https://arxiv.org/pdf/2603.15031)
- [Kimi K3 teknik raporu (PDF, GitHub)](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)
- [Kimi K3 model kartı (Hugging Face)](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K3 tanıtım yazısı](https://www.kimi.com/blog/kimi-k3)
- [Kimi Linear — KDA'nın kaynağı (arXiv 2510.26692)](https://arxiv.org/abs/2510.26692)
