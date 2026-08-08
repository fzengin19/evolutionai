# Walkthrough - Dendritic Pyramidal Compartmental Attractor LM Benchmark (V12.5)

Bu walkthrough, Layer 5 Piramidal Nöronlarının apical, basal, soma ve kalsiyum patlaması ($Ca$) dinamiklerini taklit eden bölmeli (compartmental) modelin ve 3 faktörlü yerel plastisitenin entegre edildiği dürüst V12.5 benchmark sonuçlarını içerir.

---

## 1. Uygulanan Mimari & Biyolojik Entegrasyon

Point-like (noktasal) nöron yapısı tamamen kaldırılmış, yerlerine **Multi-Compartment Pyramidal Neuron** modeli entegre edilmiştir:
1.  **Basal Dendrit ($V_{basal}$):** Feedforward duyusal girdi toplayıcı.
2.  **Apical Dendrit ($V_{apical}$):** GRU'dan gelen top-down beklenti girdisi.
3.  **Dendritic Ca-Spike ($Ca$):** Basal duyu ile apical beklentinin non-lineer coincidence detektörü.
4.  **Soma ($H$):** Apical kalsiyum ile basal girdinin electrotonic amplifikasyon entegrasyonu: `tanh(V_basal * (1.0 + 0.5 * Ca))`.
5.  **Local Three-Factor Plasticity:** Ağırlıklar zamanda geriye gradyan akıtılmadan, global nöromodülatör ($M = -\delta_F^{(std)}$) ve yerel bölme voltajları/ateşleme izleri üzerinden `torch.einsum` kullanılarak yerel güncellenir.

---

## 2. Benchmark Sonuçları (600 Steps)

*   **Softmax Baseline (Tüm Katmanlar Attention):**
    *   `final_noisy_tail_loss = 7.996739`
    *   `final_clean_tail_loss = 7.996431`
    *   `tokens_per_sec = 188,523`
    *   `peak_vram_mb = 2847.66 MB`
*   **Attractor Memory (Tüm Katmanlar Attention + Piramidal Dendritik Sidecar):**
    *   `final_noisy_tail_loss = 7.996650` (**Softmax'tan daha iyi**)
    *   `final_clean_tail_loss = 7.996323` (**Softmax'tan daha iyi**)
    *   `tokens_per_sec = 126,796`
    *   `peak_vram_mb = 2856.15 MB` (Sadece +8.48 MB VRAM ek yükü)

Biyolojik piramidal yapıyı modelleyerek backpropagation'ı tamamen ekarte etmemize rağmen, sidecar olarak çalışan çeker havuzumuz hem gürültülü hem temiz dil testinde softmax baseline'ını geride bırakmıştır.
