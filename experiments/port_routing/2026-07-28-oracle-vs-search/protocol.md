# Protokol -- Arama doğru portlara mı bağlanıyor? (2026-07-28)

**Ön-kayıt.** Koşudan ÖNCE yazıldı. Sayılar `findings.md`'ye gider.

## Soru

Yeni bir lego doğarken hangi eski katmanlara (port) bağlanacağı **arama**
tarafından seçiliyor ve lego'nun ömrü boyunca sabit kalıyor. Soru şu:

> Aramanın fiilen tercih ettiği portlar, donmuş base'in kendi yapısına göre
> gerçekten en bilgilendirici portlar mı?

Cevap "hayır" ise, asıl hata **arama hedefinde**; bloğun o portları nasıl
okuduğunu iyileştirmek (Kimi'den gelen AttnRes / girdiye bağlı yönlendirme
fikirleri) yanlış yeri onarmak olur. Cevap "evet" ise, seçim tarafı sağlam
demektir ve "nasıl okuduğu" tarafına geçmenin gerekçesi güçlenir.

Bu, 2026-07-28 konseyinin (`20260728-134633-council-215`) "önce bunu koş"
dediği iki bedava sondadan biri: **eğitim yok, tek ileri geçiş.**

## Elimizdeki veri (doğrulandı, varsayılmadı)

- `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl`
  -- **7819 aday**, hepsi **TEK** donmuş base'e karşı:
  `runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt` (dosya mevcut).
- Her satırda `lego_spec.hyper_ports` (aramanın seçtiği portlar; scale_1'de
  geçerli port aralığı **0-6**), `tier` (0/1/2/3 merdiven basamağı),
  `probe` (CRN'li gerçek CE serileri), `crn_seed`, `generation_id`.
- Merdiven dağılımı: tier0 5273, tier1 2046, tier2 470, tier3 30.

## İki sıralama üretilecek

### A) ARAMA sıralaması (gözlemsel, veri zaten var)

Her port için: o portu kullanan adayların merdiveni tırmanma oranı.
Basit tanım -- `terfi_orani(p) = |{tier>=1, p kullanan}| / |{p kullanan}|`.

Ham sayım şu an şöyle (ön-bakış, protokolün parçası değil sadece
fizibilite kanıtı): port 6 → 0.537, port 4 → 0.524, port 2 → 0.480,
port 1 → 0.468, port 5 → 0.462, port 0 → 0.459, port 3 → 0.435.

**Zorunlu düzeltme:** portlar eşit örneklenmiyor (port 5 ve 6 diğerlerinin
~2,4 katı). Ayrıca bir aday 1-2 port taşıyabildiği için portlar birbirine
karışıyor. Bu yüzden ham oran YETMEZ; port etkisi diğer eksenlerden
(derinlik, attention türü, param bütçesi, generation) arındırılmalı --
en az `tier>=1` üzerine lojistik regresyon, portlar gösterge değişken,
`generation_id` kontrol değişkeni.

### B) ORACLE sıralaması (donmuş base'den, eğitim yok)

Donmuş base tek ileri geçişte tutuluyor; her blok sınırındaki ara durum
`prior[0..6]` kaydediliyor (held-out `data/dev.bin` üzerinden).

Her port `p` için **marjinal katkı** ölçülüyor: bir sonraki token'ı tahmin
eden ucuz bir doğrusal okuyucu (ridge), iki koşulda karşılaştırılıyor:

- taban: yalnız `prior[-1]` (yani en son ara durum)
- test : `[prior[-1], prior[p]]`

`marjinal_kazanç(p) = CE(taban) - CE(taban + p)`, held-out parçada ölçülür.

Bu, "donmuş base zaten hangi portun ek bilgi taşıdığını söylüyor mu"
sorusunun doğrudan operasyonel hâli. Ridge çözümü kapalı formda, GPU'da
saniyeler sürer.

**İki varyantla koşulacak** (Kimi pilotundan gelen ders):
- `kümülatif`: `prior[p]` ham hâliyle (bugün gate'in gördüğü şey)
- `ayrık`: `prior[p] - prior[p-1]` (fark alınmış; `p=0` için ham)

Böylece aynı koşuda "kaynak biçimi fark ediyor mu" sorusuna da bedava
cevap alınır.

## Karşılaştırma ve karar kuralı (önceden ilan)

Birincil test: A ve B sıralamaları arasında **Spearman rank korelasyonu**,
7 port üzerinden, **permütasyon null'una** karşı (port etiketleri 10.000 kez
karıştırılır).

- **ρ anlamlı biçimde pozitif** → arama, base'in söylediğini zaten dinliyor.
  Seçim tarafı sağlam; sıradaki iş "nasıl okuduğu" tarafında.
- **ρ ≈ 0 (null'dan ayrışmıyor)** → arama, base'de var olan sinyali
  duymuyor. **Arama hedefi asıl aday hata.** Bu, AttnRes/Kademe-2'den daha
  yüksek kaldıraçlı ve sıfır yeni parametre gerektiren bir düzeltme demek.
- **ρ anlamlı biçimde negatif** → arama sistematik olarak yanlış portları
  tercih ediyor. En değerli sonuç; kök-neden aranır.

7 port üzerinde Spearman'ın gücü düşüktür; bu yüzden **ρ tek başına
raporlanmaz**, yanında port-başı marjinal kazanç ve terfi oranı tablosu ve
permütasyon p'si birlikte verilir.

## Ön-kayıtlı kısıtlar (sonradan mazeret üretmemek için)

1. **Oracle, aşağı-akış uyumunu ölçmez.** Konseyin en sert itirazı buydu:
   donmuş base üzerinde ölçülen "bu port bilgilendirici" sonucu, lego o
   portu tüketmek üzere eğitildikten SONRAKİ faydayı garanti etmez. Bu sonda
   **eleme/önceliklendirme** aracıdır, kanıt değil. Bulgular bu dille yazılır.
2. **Arama sıralaması gözlemsel**, randomize değil. Terfi oranı port dışı
   etkenlerle karışır; regresyon bunu azaltır, sıfırlamaz. Nedensellik
   iddia edilmeyecek.
3. **Tek base, tek ölçek** (scale_1, 7 blok). Hedef rejim çok daha derin;
   burada çıkan sıralama derin base'e genellenmez. 24/48 blokta ileriye
   dönük doğrulanmadan ekstrapole edilmeyecek.
4. **Doğrusal okuyucu** kullanılıyor; bir portun bilgisi doğrusal-olmayan
   biçimde kodlanmışsa ridge onu göremez. Negatif sonuç "bilgi yok" değil
   "doğrusal okunabilir bilgi yok" demektir.
5. `tier>=1` merdiven basamağı, aramanın tercihinin **vekil** ölçüsüdür;
   nihai CE kazancı değildir.

## Teslimat

- `code/` -- iki betik: oracle sondası ve arama-sıralaması çıkarımı, artı
  karşılaştırma.
- `results/` -- port başı tablo (JSON) + permütasyon null dağılımı.
- `findings.md` -- yukarıdaki üç karar dalından hangisinin gerçekleştiği,
  kısıtlar bölümüyle birlikte.
