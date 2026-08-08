# Walkthrough - GFA vs Softmax Attention Strict Parity Experiment (V6)

Bu walkthrough, **GFA (Geometrodynamic Field Attention)** modelinin Softmax baseline ile strict (tam olarak adil) parametre bütçesi altında karşılaştırıldığı 15-seed'li claim-grade deney süreçlerini ve dürüst bilimsel sonuçlarını içerir.

---

## 1. Uygulanan Bilimsel Düzeltmeler ve Kontroller

*   **Rigor Parametre Eşitlemesi:** GFA-Split katmanı `spatial_dim = 13` yapılarak parametre sayısı Softmax baseline'a (65,536) tam olarak eşlenmiştir (64,528 parametre, %1.54 fark). Önceki modelin %45 daha büyük olmasından kaynaklanan parametre avantajı sıfırlanmıştır.
*   **Relative Position Bias:** Hem baseline hem de varyant modeller `rel_pos_bias` (Embedding) katmanıyla donatılarak dizi mesafelerine göre adil yönlendirme yapmaları sağlanmıştır.
*   **Query-Level Metrik Düzeltmesi:** Causal maskenin $L=0$ adımındaki $1.0$ maks ağırlık artifaktı bypass edilmiş, max attention weight hesaplaması strictly final query index (L-1) adımında ölçülmüştür.
*   **Target Retrieval Ratio:** Salt ortalama yerine, hedef attention ağırlığının uniform olasılığa ($1.0/L$) oranı ölçülmüştür.
*   **15 Seed Disiplini:** İstatistiki geçerlilik için seed sayısı 15'e (42 ila 56) çıkarılmıştır.

---

## 2. Doğrulanan Bilimsel Sonuçlar (Preliminary)

### A. Hiyerarşik Nested Parantez Testi (Bracket Nesting - 15 Seed)
*   **Softmax Test Accuracy:** **$0.942 \pm 0.028$** (loss: $0.113 \pm 0.030$)
*   **GFA-Split Test Accuracy ($S=13$):** $0.931 \pm 0.028$ (loss: $0.142 \pm 0.054$)
*   **GFA-Shared Test Accuracy ($S=28$):** $0.916 \pm 0.063$ (loss: $0.118 \pm 0.045$)
*   **Karar:** Parametre bütçeleri adil şekilde eşlendiğinde, Softmax Attention baseline modelinin **$0.942$** test doğruluğu ile GFA-Split varyantını ($0.931$) geride bıraktığı görülmüştür. GFA-Split modelinin önceki adımdaki yapay başarısının parametre fazlalığından kaynaklandığı kesinleşmiştir.

### B. Performans Sweep (Train Mode, $B=16$)
*   **Throughput (Median):** GFA-Split eager train modunda Softmax baseline'dan **3.2x ila 3.5x daha yavaş** throughput sunmaktadır.
*   **VRAM:** GFA-Split, Softmax baseline'a göre **2.8x katı** daha fazla peak VRAM tüketmiş ve $L=2048$'de OOM almıştır. Softmax ise $L=2048$ context'i 8.6 GB allocated bellek ile tamamlamıştır.

---

## 3. Bilimsel Karar ve Repo Hijyeni
*   **Öncül Sinyal Kararı (Preliminary Verdict):** GFA-Split refaktör edilip relative bias eklense bile, strict parametre adilliği altında Softmax baseline modeline karşı belirgin bir avantaj sergilememektedir. GFA'nın teorik dalga-girişim mekanizmasının eager PyTorch implementasyonu yüksek bellek ve hesaplama maliyeti yaratmaktadır.
