# Protokol -- İki kademeli seçimde verim tabanı hangi seviyede olmalı?

Tarih: 2026-07-29. **Ön-kayıt -- koşudan ÖNCE yazıldı.** Yeni eğitim YOK,
tamamen mevcut kampanya verisi üzerinde yeniden-oynatma (replay).

## Karar bağlamı

Seçim yöntemi karara bağlandı (CLAUDE.md, "SEÇİM YÖNTEMİ" bölümü): en iyi
legoyu önceden tahmin etmeye çalışmıyoruz; her büyüme anında ~50 aday
üretip **birbirlerine karşı** sıralıyoruz. Sıralama iki kademeli:

1. **Sağlık kapısı** -- `identity_pass`, `dead_gradient`,
   `island_grad_alive_ratio`, `max_loss_spike`
2. **Verim tabanı** -- `loss_improvement_per_mparam` ≥ eşik
3. **Kazanç sıralaması** -- tabanı geçenler arasında en çok düşüren

Tabanın **gerekçesi ölçülmüştür**: kazanç katsayısı (drop_N125/drop_N50
medyanı) d1 **16,9×** · d2 9,3× · d3 7,1× · d4 **5,4×** (scale_5, iki
jenerasyonda da tekrarlandı). Kısa prob sığ/verimli adayları sistematik
olarak hafife alıyor; taban bu yanlılığı düzeltmek için var.

**Bu deneyin cevaplayacağı tek soru: taban HANGİ SEVİYEDE olmalı?**
Medyan adayların yarısını eler -- sığları kurtarır ama gerçekten iyi derin
adayları da kesebilir. Seviye bir tahmin değil, ölçüm olmalı.

## Neden yanlılıksız kohort ŞART

Kampanyada terfi eden adayların çoğu (`ranked_promotion`) **test etmek
istediğimiz kuralın kendisiyle** seçilmiş. Onlarla eşik test etmek
dairesel olur: taban zaten elenmiş adayları hiç göremeyiz.

Kampanya bunu öngörmüş ve sonuçtan bağımsız terfi eden kohortlar tutmuş.
Diskte doğrulandı:

| kohort | scale_1 N125 | scale_1 N400 | scale_5 N125 | scale_5 N400 |
|---|---|---|---|---|
| `outcome_blind_audit` | **500** | 100 | 100 | 20 |
| `bottom_audit` | **300** | 100 | 60 | 20 |
| `birth_random_audit` | 46 | 70 | 9 | 15 |
| `ranked_promotion` | 1200 | 200 | 240 | 40 |

**Değerlendirme yalnız ilk üç kohortta yapılır.** `ranked_promotion`
satırları yalnızca tanımlayıcı istatistik için raporlanır, karar için
kullanılmaz.

## Tasarım

Mevcut veriyi yeniden oynat: her (ölçek, jenerasyon) için N50 havuzunu al,
seçim kuralını uygula, seçilenlerin **gerçekte ölçülmüş** N125 / N400
sonucuna bak.

**Değişkenler:**

1. **Taban yüzdeliği** τ ∈ {0, 10, 25, 50, 75, 90}. τ=0 = taban yok
   (bugünkü davranış, kontrol kolu).
2. **Verim paydası:** `loss_improvement_per_mparam` ·
   `loss_improvement_per_second` · `train_flops` başına (satırda varsa).
   Hangi payda daha iyi ayırıyor?
3. **Derinlik düzeltmesi:** ham N50 drop'u ölçülmüş kazanç katsayısıyla
   (d1 16,9× … d4 5,4×) ölçekleyip sıralamak, tabana ek/alternatif olarak
   işe yarıyor mu?

**Ölçülecekler** (her τ ve payda için):

- Seçilen kümenin gerçekleşen N125/N400 drop'u (medyan + ortalama)
- **recall@K**: N400'de gerçekten en iyi K adayın kaçı tabanı geçmiş
- Elenen adaylar arasında N400'de üst çeyreğe girenlerin oranı
  (**yanlış eleme oranı** -- tabanın asıl riski budur)
- Seçilen kümenin ortalama parametre maliyeti (taban gerçekten küçültüyor mu)

**Belirsizlik:** kohort üzerinden eşli bootstrap CI
(`experiments/ab_harness/statistics.paired_bootstrap_ci`). τ'lar aynı
havuz üzerinde eşli karşılaştırılır (CRN mantığı).

## Karar kuralı (önceden ilan)

- Bir τ, τ=0'a göre **seçilen kümenin N400 drop'unu düşürmeden** ortalama
  parametre maliyetini anlamlı azaltıyorsa → o τ kazanır.
- Birden fazla τ bu koşulu sağlıyorsa **en gevşek olanı** seçilir (daha az
  eleme = daha az yanlış eleme riski).
- Hiçbir τ τ=0'ı geçemiyorsa → **taban konmaz**, ve CLAUDE.md'deki
  "verim tabanı" maddesi bu bulguyla güncellenir.
- Yanlılıksız kohort n'i güç için yetersizse **hüküm verilmez**; çıktı
  "gereken n" olur.

## Ön-kayıtlı kısıtlar

1. **Replay, RCT değil.** Farklı τ'ların gerçek turnuvada farklı adaylar
   üretmesi mümkün; burada yalnız ölçülmüş adaylar üzerinden simüle
   ediliyor.
2. Yanlılıksız kohortlarda N400 n'i küçük (scale_1'de 270, scale_5'te 55).
   N125 çok daha güçlü; N400 sonuçları yön göstergesidir.
3. Kazanç katsayıları scale_5'ten ölçüldü; scale_1'de yeniden ölçülmeli,
   varsayılmamalı.
4. İki ölçek ayrı raporlanır, havuzlanmaz.

## Teslimat

`code/`, `results/`, `findings.md`. Yeni eğitim yok, GPU gerekmez, motora
dokunulmaz.
