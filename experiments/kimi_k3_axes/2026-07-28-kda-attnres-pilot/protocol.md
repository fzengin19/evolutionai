# Protokol -- KDA ve AttnRes'in küçük-ölçek pilotu (2026-07-28)

**Ön-kayıt.** Bu dosya koşudan ÖNCE yazıldı; sayılar `findings.md`'ye gider.

## Soru

Kimi K3'ten alınan iki parça, bizim hibrit desenimizde küçük ölçekte bir şey
kazandırıyor mu?

1. **KDA** (`attention="kda"`) -- havuzdaki `gdn`'in yerine.
2. **AttnRes** (`cross="attn_res"`) -- derinlik-softmax artık bağlantısı.

İkisi de kayıtlı ama **havuz-dışı**; bu pilot, havuza girip girmeyeceklerini
tartışmanın ön koşulu. Pilot GO/NO-GO vermez -- yön verir.

## Kollar (4)

Hepsi aynı iskelet: 6 blok, `softmax`/doğrusal-dikkat DÖNÜŞÜMLÜ desen
(katalogdaki mamba↔dikkat kalıbı), `swiglu` + `pre_rms`. Doğrusal katmanlar
`nope`, softmax katmanları `rope`.

| Kol | attention deseni | cross | Rolü |
|---|---|---|---|
| `hybrid_gdn` | softmax, gdn, softmax, gdn, softmax, gdn | none | **KONTROL** (bugünkü mantıklı hibrit) |
| `hybrid_kda` | softmax, kda, softmax, kda, softmax, kda | none | KDA ekseni |
| `gdn_attnres` | kontrol ile aynı | attn_res | AttnRes bağlantısı |
| `gdn_multiskip` | kontrol ile aynı | multi_skip | **NULL KONTROLÜ** |

`gdn_multiskip` neden var: `multi_skip`, aynı kaynakların **girdiden bağımsız**
sabit karışımı -- Kimi'nin ablasyonunda hiçbir şey kazandırmayan DenseFormer
koluna karşılık gelir (1.767 vs 1.766 temel). AttnRes kazanırsa ama multi_skip
kazanmazsa, kazancın "girdiye bağlı softmax"tan geldiği desteklenir. İkisi
birlikte kazanırsa kazanç sadece "fazladan parametre + kısayol"dur.

## Ortak Rastgele Sayılar (CRN)

Her tohum için: aynı ağırlık-init tohumu, aynı veri pencereleri, aynı sıra,
aynı optimizatör ayarı. Kollar arası TEK fark eksen türleridir.

## Ölçüm

- Birincil: **held-out dev CE** (son adım, `data/dev.bin`).
- Eşli fark: her tohumda `kol - kontrol`. 3 tohum → eşli bootstrap %95 GA
  (`experiments/ab_harness/statistics.paired_bootstrap_ci`).
- Her kol için parametre sayısı da kaydedilir.

## Önceden ilan edilen kısıtlar (sonradan mazeret üretmemek için)

1. **Parametre eşit DEĞİL** -- ve fark kollara göre çok farklı. Bu pilotun
   gerçek ölçüleriyle (duman koşusundan, dim256/4 baş/64):

   | Kol | param | kontrole göre |
   |---|---|---|
   | `hybrid_gdn` (kontrol) | 13.783.192 | -- |
   | `hybrid_kda` | 13.880.716 | **+%0,71** |
   | `gdn_attnres` | 13.789.348 | **+%0,04** (blok başı 2d+1) |
   | `gdn_multiskip` | 14.572.696 | **+%5,7** (blok başı d×d izdüşüm) |

   Not: `kda` burada kontrolden BÜYÜK; dock ölçüsünde (dim448/7 baş) ise ~%7
   KÜÇÜK. Yön boyutlara bağlı, o yüzden her koşuda tablo yeniden basılır.

   Bunun en önemli sonucu: **`multi_skip` parametre-eşli bir null kontrolü
   DEĞİL**, kontrolden ~%5,7 daha fazla kapasitesi var. Dolayısıyla asimetrik
   okunur: `attn_res` (+%0,04) `multi_skip`'e (+%5,7) yetişir ya da geçerse,
   bu "kazanç girdiye bağlı softmax'tan geliyor" lehine GÜÇLÜ bir işarettir.
   Tersi -- `multi_skip` kazanıp `attn_res` kazanmazsa -- kapasiteyle
   açıklanabilir ve AttnRes aleyhine kanıt SAYILMAZ.
2. **Tek LR, kollara göre ayarlanmadı.** K3'ün kendi raporu, iki programın
   ortak hiper-parametreyle karşılaştırılmasının haksız olabileceğini söylüyor.
   Burada program aynı, sadece mimari değişiyor; yine de "kaybeden kol kendi
   LR'siyle kazanabilir" olasılığı açık bırakılıyor.
3. **Ölçek küçük ve SIĞ (6 blok).** AttnRes'in etkisi derinlikle büyür;
   raporun en sığ ablasyonu bile 16 katman. Buradaki bir NULL, **bu derinlik
   hakkında** kanıttır, AttnRes hakkında değil.
4. **3 tohum az.** GA geniş çıkacaktır; bu bir eleme değil, yön testidir.
5. GPU'da başka bir süreç çalışıyor (~8.8 GB); pilot kalan alana sığacak
   şekilde küçük tutuldu, "VRAM'i doldur" kuralı bu koşuda bilerek uygulanmadı.

## Karar kuralı (önceden)

- GA tamamen sıfırın **altında** (CE düşmüş) → o eksen izole bir tam A/B'yi
  hak eder.
- GA sıfırı kapsıyor → havuza girmez; not düşülür, park edilir.
- GA tamamen sıfırın **üstünde** → bu ölçekte zararlı; sebebi araştırılır
  (metot hatası mı, rejim mi).
