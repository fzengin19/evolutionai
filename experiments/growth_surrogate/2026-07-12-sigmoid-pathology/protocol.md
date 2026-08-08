# Sigmoid attention patolojisi — neden %100 karantina?

**Tarih:** 2026-07-12 · **Durum:** teşhis (Gen-0 kampanyası koşarken, salt-okunur yan analiz)

## Gözlem (Gen-0 verisi, 884 satır)

- Tier-0 karantinaların **tamamı** (151/151) sigmoid attention içeren adaylar;
  sigmoid içeren **her** aday karantinada (iki yönde %100).
- N50 kurtarma verilen 30 sigmoid adayının 30'u yine `gate_delta_fail`.
- Karantinanın tek kırık bayrağı `gate_delta_fail` (+2 loss_spike).

## Hipotez

`SigmoidAttention._attend` ağırlıkları normalize ETMİYOR: softmax'ta ağırlıklar
toplam 1'e normalize; sigmoid'de her pozisyon ~sigmoid(0)=0.5 ağırlık alıyor ve
t pozisyonundaki çıktı ~t/2 adet v vektörünün TOPLAMI. seq_len=256'da çıktı
normu ~10²× şişer. `_gate_delta` ise adanın çıktısını ~1e-4'lük gerçek kapıdan
sızdırıp base çıktısına oranlıyor → dev ada çıktısı × minik kapı > eps
(7.18e-4) → karantina. Yani arıza eşik gürültüsü değil, ölçek patlaması.

Literatür bağlantısı: sigmoid attention'ın kararlı çalışması için sabit bias
b ≈ -log(seq_len) gerekir (Apple, "Theory, Analysis, and Best Practices for
Sigmoid Self-Attention", 2024). Bizim implementasyonda bias yok.

## Test planı (GPU, küçük — kampanya koşarken ~1.5GB içinde)

(A) Katman düzeyi: aynı qkv/out ağırlıklarıyla softmax vs sigmoid, birim-RMS
    girdi; çıktı RMS'i ve pozisyonla büyüme (t=0/63/127/255).
(B) Gerçek dock: d1 sigmoid vs d1 softmax legosu taze scale-1 base'e
    `dock_and_check` → gate_delta vs kalibre eps (karantina nedenini birebir
    yeniden üret).
(C) Düzeltme yönü (deney içi SUBCLASS, üretim koduna dokunulmaz):
    (i) bias'lı `sigmoid(z - log(seq_len))`, (ii) sayaç-normalize (kümülatif
    ortalama). Çıktı RMS softmax ölçeğine dönüyor mu?
