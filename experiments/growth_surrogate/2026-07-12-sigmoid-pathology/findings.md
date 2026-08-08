# Bulgular — sigmoid neden %100 karantina?

**Tarih:** 2026-07-12 · **Verdict:** KÖK NEDEN BULUNDU — normalizasyonsuz
sigmoid ağırlıkları çıktıyı pozisyonla şişiriyor; karantina eşik gürültüsü
değil, gerçek ölçek patlaması.

## Kanıt A — katman düzeyi (aynı ağırlıklar, tek fark attend kuralı)

Birim-RMS girdi, scale-1 boyutları (dim192, 3 head, hd64, seq256), GPU:

| varyant | çıktı RMS | softmax'a oran | t=0 | t=63 | t=127 | t=255 |
|---|---|---|---|---|---|---|
| softmax (referans) | 0.054 | 1.0× | — | — | — | — |
| **sigmoid (mevcut)** | **1.808** | **33.6×** | 0.17 | 1.38 | 1.75 | **2.61** |
| sigmoid + bias(−log s) | 0.016 | 0.3× | 0.00 | 0.01 | 0.02 | 0.02 |
| sigmoid / sayaç | 0.026 | 0.5× | 0.17 | 0.02 | 0.01 | 0.01 |

Mekanizma: softmax ağırlıkları toplam-1'e normalize; sigmoid'de init'te her
ağırlık ~sigmoid(0)=0.5 ve t pozisyonundaki çıktı ~t/2 adet v vektörünün
TOPLAMI → norm pozisyonla lineer büyür (t=0'da 0.17, t=255'te 2.61).
Her iki normalizasyon adayı da ölçeği softmax mertebesine indiriyor.

## Kanıt B — gerçek dock (kampanya yolu birebir)

Taze scale-1 base + d1 lego, kalibre eps = 7.180e-04:

| lego | gate_delta | sonuç |
|---|---|---|
| softmax d1 | 1.372e-05 | GEÇER (~50× marj) |
| **sigmoid d1** | **9.090e-04** | **KARANTİNA** (1.27× aşım) |

`_gate_delta` adanın çıktısını ~1e-4'lük gerçek öğrenilebilir kapıdan sızdırıp
base çıktısına oranlıyor; 33× şişkin ada çıktısı bu sızıntıyı eşiğin üstüne
taşıyor. d1'de bile aşıyor; derin legolarda birikerek büyüyor — Gen-0'da
sigmoid içeren 151/151 adayın karantinası ve N50 kurtarmada 30/30 tekrar
takılması bununla bire bir tutarlı (kurtarma çare olamaz: sorun eğitimle
düzelen bir şey değil, init ölçeği).

## Karar ve onarım (2026-07-12, kullanıcı onayı: "koddan düzelt")

`SigmoidAttention._attend`'e causal-uyumlu bias eklendi: t sorgu pozisyonu
t+1 anahtar görür, bias satır-başına `−log(t+1)` (non-causal dalda sabit
`−log(n)`). Sabit `−log(seq_len)`'e tercih nedeni: erken pozisyonları
öldürmeden her pozisyonda beklenen ağırlık kütlesini O(1) tutar (arXiv
2409.04431 reçetesinin causal'a doğru uyarlaması).

### Kabul (accept_sigmoid_fix.py, GPU, tamamı GREEN)

| test | önce | sonra |
|---|---|---|
| (A) çıktı RMS / softmax (aynı ağırlıklar) | 33.6× | **1.33×** |
| (B) nedensellik (pre-cut fark) | 0.0 | 0.0 (bozulmadı) |
| (C) dock d1 gate_delta | 9.09e-04 → KARANTİNA | **1.20e-05 → GEÇER** (60× marj) |
| (C) dock d2 gate_delta | — | 1.78e-05 → GEÇER |
| (D) gerçek N=20 probe (kampanya batch) | — | temiz, ada canlı, hard/quarantine=(False,False) |

### Veri notu

- Koşan Gen-0 süreci ESKİ kodu bellekte tutuyor → Gen-0 sigmoid satırları
  kırık geni ölçmeye devam eder (tutarlı, sorun değil).
- Onarım bir SONRAKİ kampanya başlatımından itibaren etkili. Gen-0'daki
  sigmoid satırları ile onarım-sonrası sigmoid satırları AYNI GENİ ÖLÇMEZ —
  tahminci eğitiminde sigmoid satırları jenerasyon/git-sha bağlamıyla
  ayrışabilir durumda (her satırda git_sha var).
- Gen-0 karantina kararları doğruydu; havuzdan çıkarma GEREKMEZ, havuz
  değişikliği yok → GENERATOR_VERSION bump gerekmez.

## Tekrar

```
~/.venvs/evolutionai-mamba/bin/python \
  experiments/growth_surrogate/2026-07-12-sigmoid-pathology/code/diagnose_sigmoid.py
```
