# Neden eski 33M, güncel 40M'i geçiyor? — Faktör izolasyonu (tiny OFAT)

Tarih: 2026-07-05. Durum: protokol (koşu kodu + launch bekliyor).

## Soru
Arşivdeki 33M (multrenizer tokenizer, seq 256, küçük batch = çok adım) küçük
olmasına rağmen güncel 40M'i (rebuild tokenizer, seq 2048, dev batch = az
adım) HER testte, özellikle Türkçe gramerde geçiyor (eşit-token'da bile
+13.3 gramer pairs). 4 confound var: **tokenizer, seq_length, optimizer-adım
sayısı, mimari**. Hangisi(leri) sürücü? Analiz (tokenizer segmentasyonu,
fertility) sonuçsuz kaldı — eğitim testi şart.

## Tasarım: tek-faktör-bir-anda (OFAT), tek baseline'dan, paired CRN
Tiny model (~10-15M param, dim 256, ~6 katman) — hızlı iterasyon. Tüm kollar
**aynı veri sırası/seed** (CRN → paired). Tek baseline'dan her seferinde TEK
şeyi çevir:

| Kol | tokenizer | seq_len | batch / adım | değişen |
|---|---|---|---|---|
| **B0 baseline** | rebuild | 2048 | dev (az adım) | — |
| **A1 tokenizer** | **multrenizer** | 2048 | dev | tokenizer |
| **A2 seq (iso-adım)** | rebuild | **256** | **batch ×8** | sadece bağlam uzunluğu |
| **A3 adım** | rebuild | 2048 | **batch ÷N (çok adım)** | sadece adım sayısı |

### Kritik izolasyon kuralları (danışman)
1. **A2 seq'i adımdan ayırmak için token/adım'ı SABİT tut** — seq 256'da
   batch'i ×8 yap ki tokens/step = B0 ile aynı → adım sayısı aynı, TEK
   değişken bağlam uzunluğu. (Batch'i sabit tutarsak "seq testi" aslında
   %90 adım-sayısı testi olur.)
2. **A3 ayrı bir kol olmak ZORUNDA** — A2 adımı sabitlediği için, en güçlü
   a-priori şüpheli (schedule-free + 33M'in 4× adımı) test edilmeden kalır.
3. **A1 tokenizer kolu LOSS ile skorlanamaz** — farklı vocab, farklı token
   sayısı; rebuild'in "sıkıştırması" bedavaya düşük loss gibi görünür.
   Tokenizer kolu **bits-per-byte** (loss × n_token / ham_bayt) VEYA yalnız
   downstream probe ile kıyaslanır.
4. **Okuma gücü**: grammar_tr 30 madde = gürültülü, 2-3 çift oynaması
   gürültü. **TurBLiMP(800) havuzlanmış + grammar**, ab_harness paired-CI
   ile. Birincil sinyal: seq/adım kollarında **val-loss**, tokenizer
   kolunda **BPC**. Tiny model ~80M'de TurBLiMP'te şans seviyesinde
   olabilir → o zaman probe sonuçsuz, loss/BPC'ye düş.
5. **Token bütçesi**: sabit saat hedefiyle değil, "baseline probe'larda
   şansı geçiyor mu" ile belirlenir. Başlangıç ~200M, baseline şansı
   geçmiyorsa artır.

## Metrikler
- seq/adım kolları (A2, A3): val-loss eğrisi (aynı tokenizer → kıyaslanır)
  + TurBLiMP/grammar paired-CI.
- tokenizer kolu (A1): **BPC** + probe (loss ASLA).
- Karar: ab_harness `paired_bootstrap_ci` + `evaluate_material_paired_gate`.

## Kullanıcının curriculum hipoteziyle bağ
Kullanıcı fikri: seq 256'da UZUN eğit (temel bilgi kısa bağlamda verimli),
base doyunca SONA doğru yavaşça uzat. A2 (sabit-kısa, iso-adım) bunun
YÖNÜNÜ test eder: kısa bağlam öğrenmeyi hızlandırıyor/iyileştiriyor mu?
Kazanırsa curriculum (kısa-çoğunluk → geç-ramp) yön olarak doğrulanır. Tam
ramp-schedule tiny'de test EDİLMEZ — o, kazanırsa base config ödülüdür.
Ayrıca kısa seq zaten HIZ kazandırır ve A3'ün adım sorununu da hafifletir —
yani seq ve adım hipotezleri aynı yöne çıkıyor.

## Dış geçerlilik (ne YAPMAYACAĞIMIZ)
seq_len ve batch optimumları ölçeğe bağlı (muP'ın var olma sebebi). Tiny/
~200M sonucu **önceliklendirilecek yönü** verir, 40M/20B base config'ini
DEĞİL. Kazanan ne olursa olsun, sıfırdan-restart'a harcamadan önce gerçek
ölçekte (veya muP coord-check ile) doğrulanır. 1 saatlik tiny koşu 20B'yi
BAĞLAMAZ.

## Süre (dürüst)
4 kol, tiny model, ~200M token/kol → **~1 saat toplam** (30 dk değil). GPU
boş olduğunda çalışır; ana base koşusuna dokunmaz.

## Çıktı
`results/` (kol-başı val-loss/BPC + probe + paired-CI) ve `findings.md`
(hangi faktör sürücü + gerçek-ölçek doğrulama önerisi). Kazanan faktör(ler)
belirlenince base'i **bir kez doğru** config'le başlatma kararı.

## IntraDoc notu (kontrol edildi)
Doc-masking referansı sadece attention katmanında (`model/axes/attention/
sparse.py`), base veri-paketleme yolunda açık bir eksik-mask bug'ı YOK. Yani
"2048 çok zor" bir masking-bug değil, gerçek curriculum/verim meselesi —
A2 bunu test eder.
