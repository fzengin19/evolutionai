# Walkthrough - Telemetry Plato Detection PoC (Detrended 10-Seed Analysis)

Bu walkthrough, eğitim sırasındaki basit katman bazlı telemetri verilerinin loss platosunu önceden tahmin etme kabiliyetini test ettiğimiz 10-seed'li PoC süreçlerini ve dürüst bilimsel sonuçlarını içerir.

---

## 1. Uygulanan Dosya Yapısı

*   **[model.py](file:///home/cachyos/projects/evolutionai/experiments/telemetry_plato_detection/code/model.py):** Linear, Bilinear ve Gated Residual katmanlarını barındıran ve forward pass sırasında ara aktivasyonları caching mekanizmasıyla saklayan PyTorch modeli.
*   **[train.py](file:///home/cachyos/projects/evolutionai/experiments/telemetry_plato_detection/code/train.py):** `make_moons_pytorch` sentetik Moon veri setini üreten ve 10 seed (42-51) için her adımda gradyan/aktivasyon normlarının EMA ($\beta=0.99$) değerlerini `telemetry_log_{seed}.json` dosyalarına yazan eğitim betiği.
*   **[analyze.py](file:///home/cachyos/projects/evolutionai/experiments/telemetry_plato_detection/code/analyze.py):** Monoton sönümlemeden kaynaklanan yalancı korelasyonları temizlemek adına **birinci farklar detrending** hesaplaması yapan, grafikleri üreten ve gecikmeli cross-correlation değerlerini diske yazan analiz betiği.

---

## 2. Doğrulanan Bilimsel Sonuçlar (Kalibre Edilmiş İfade)

*   **Dürüst Gecikme (Lead/Lag):**
    *   **`gated_residual_gate_mean_ema`** (Gated Residual katmanı kapı ortalaması), loss platosundan ortalama **88.8 adım önce** (yaklaşık 3 epoch) en yüksek korelasyona ulaşmaktadır ($R = +0.1942$).
    *   **Aktivasyon Normları** (örn. bilinear_act_norm_ema) ortalama **92.4 adım** lead süresine sahiptir.
    *   **Gradyan Normları** ise sadece **~11 ila 15 adım** lead süresine sahiptir.
*   **Bilimsel Karar:** Bazı temsil (representation) istatistikleri, özellikle gating ile ilişkili olanlar, optimizasyonun doygunlaşmasından önce zayıf ama tekrarlanabilir sinyaller taşımaktadır. Ancak mevcut etki büyüklüğü ($R \approx 0.19$) ve yüksek varyans ($\sigma_{lag} \approx 122$ steps), bu sinyallerin tek başına güvenilir bir mimari evrim tetikleyicisi olarak kullanılmasını desteklememektedir. Gradyan normları ise plato durumuna dair bir lead (gecikme) avantajına sahip değildir; sadece optimizasyon durduğunda eş zamanlı olarak sönümlenmektedir.
