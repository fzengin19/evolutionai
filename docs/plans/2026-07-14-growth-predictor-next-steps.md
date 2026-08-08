# Büyüme Tahmincisi İçin Sıradaki Adımlar

Bu dosya, scale_1 veri toplama koşusundan sonra ne yapılacağını sade ve sıralı biçimde kaydeder.

## Mevcut Durum

- Base model: direct-tied scale_1, 8.896M parametre.
- Veri dosyası: `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl`.
- Nesil 0: tamamlandı.
- Nesil 1: tamamlandı.
- Nesil 2: N50 tamamlandı (500 aday); N125 devam ediyor.
- Gerçek merdiven: N50, N125, N400, N1000.
- Eski raporlarda görülen N20/N200/N400 merdiveni güncel çalışma merdiveni değildir.

Bu ilk kampanyada nesil 2'nin bütün katmanları bitirilecek. Nesil 3 otomatik olarak başlatılmayacak; önce sonuçlar incelenecek.

## Aşama 1 — Mevcut Koşuyu Bitir

1. Nesil 2'nin N125 katmanı tamamlanacak.
2. N400 ve N1000'e terfi eden adaylar da tamamlanacak.
3. Koşu, yaklaşık olarak şu kapsamda duracak: nesil başına N50=500, N125 yaklaşık 200, N400 yaklaşık 40, N1000=3.
4. Global güvenlik eşiği değiştirilmeyecek.
5. NaN/Inf ve toparlanmayan kalıcı divergence kesin veto olmaya devam edecek.

Bu durma noktası, ilk kampanyayı karşılaştırılabilir bir bütün olarak kapatır. Daha fazla aday toplamadan önce analiz yapılması gerekir.

## Aşama 2 — Veriyi Dondur ve Kontrol Et

1. Dataset'in SHA-256 değeri, satır sayısı ve nesil/katman sayıları kaydedilecek.
2. `analyze_dataset.py` çalıştırılacak.
3. Nesil, seed ve mimari imzasına göre kümeli bootstrap yapılacak. Nesilleri tek havuz gibi göstermek yalnızca yardımcı sonuç olacak.
4. N50/N125 için kör doğrulama; N400/N1000 için şimdilik birikimli analiz yapılacak.
5. N400 için yaklaşık 150–200 satır oluşmadan güçlü doğrulama iddiası kurulmayacak.

## Aşama 3 — Metadata Düzeltmesi (Tamamlandı)

`scale_profile.py` artık kanonik merdiveni `(50, 125, 400, 1000)` olarak taşır.
Eski satırlar ve manifestler silinmedi veya yeniden yazılmadı; denetim bunların
tarihsel metadata'sındaki eski `(20, 50, 200, 400)` değerini yalnızca raporlar.
Yeni veri koşuları için merdiven ve ölçek metadata'sı aynı sözleşmeden üretilir.
Kabul testi bu eşitliği zorunlu kılar.

## Aşama 4 — 40 Adaylık Tarafsız Kontrol

Bir sonraki büyük kampanyadan önce yaklaşık 40 aday tamamen rastgele ve eşit hesap maliyetiyle seçilecek. Bu grup `least_seen` seçimiyle belirlenmeyecek.

Amaç, mevcut seçicinin mimari çeşitliliği gerçekten dengeli sağlayıp sağlamadığını ve N50'nin N125/N400'ü tahmin etme gücünün seçim yöntemine bağlı olup olmadığını ölçmektir.

## Aşama 5 — Tahmin Hedefini Sabitle

Tahmincinin ilk görevi şu olacak:

> N50 koşusunun erken bölümünde görülen ölçümlerden N125 ve N400 sonuçlarını tahmin etmek.

Mevcut kodda N20 ayrı bir probe katmanı değildir. İlk 20 adımın ayrıntılı ölçümleri istenirse N50 koşusunun içinden saklanır; bunun için yeni bir N20 terfi katmanı açılmaz.

İlk sürüm yalnızca sıralama/araştırma modeli olacak. Otomatik büyüme kararı vermeyecek.

Gerçek “en iyi büyüme adayı” hedefi için ayrıca az sayıda adayın gerçek modele eklenip büyüme sonrası eğitilmesi gerekir. Bu sonuçlar gelmeden tahminciyi büyüme kapısına bağlamak yasaktır.

## Aşama 6 — Erken Metriklerin Kaydı

Her adayın N50 koşusunda en az ilk 20 adımın şu ölçümleri tutulacak:

- loss ve loss değişimi,
- ilk 5 adımdaki en büyük sıçrama,
- toparlanma süresi ve eğimi,
- gradient normları ve katman dengesi,
- anchor/retention farkı,
- aktifleşmeyen katman oranı,
- adım süresi ve VRAM,
- NaN/Inf, dead ve divergence durumu.

20. adımda sınırda kalan adaylar, önceden ilan edilmiş kuralla 40–50 adıma kadar izlenebilir. Bu uzatma sonuca bakarak seçilmeyecek.

## Aşama 7 — Sonraki Kohort

Sonraki yaklaşık 500 adayda:

1. Depth ve attention ailesi birlikte dengelenecek.
2. FFN ve norm seçenekleri blok içi değişken olarak tutulacak.
3. Mamba gibi pahalı ailelerde aday sayısı değil hesap süresi dengelenecek.
4. Rastgele, dengeli ve `least_seen` kaynakları ayrı etiketlenecek.
5. N50/N125 için eğitim ve dokunulmamış doğrulama kohortları önceden ayrılacak.
6. N400/N1000, yeterli sayıya ulaşana kadar birikimli tutulacak.
7. Tarihsel rescue satırları analizde ayrı tutulacak; nihai veri fabrikasında
   rescue bütçesi `--disable-rescue` ile kapalı olacak.

## Aşama 8 — Ölçek Aktarımı

Önce scale_1'de erken tahminci doğrulanacak. Sonra aynı protokol 10M civarı modelde dış doğrulama için uygulanacak. Daha küçük model ve farklı learning-rate koşulları ayrı kampanyalar olarak etiketlenecek.

57M modeldeki ilk kampanya, tahmincinin ölçekler arasında çalışıp çalışmadığını görmek için doğrulama olacaktır; scale_1 verisiyle karıştırılmayacaktır.

## Karar Kuralı

Bir sonraki büyük kampanya ancak şu üç koşuldan sonra başlar:

1. Nesil 2 tamamen bitmiş ve analiz raporu alınmış olacak.
2. Metadata merdiveni düzeltilmiş ve mevcut satırlar yeniden doğrulanmış olacak.
3. 40 adaylık tarafsız kontrolün sonucu kaydedilmiş olacak.

Bu üç koşul sağlanmadan global gate gevşetilmez ve tahminci otonom büyüme kararına bağlanmaz.
