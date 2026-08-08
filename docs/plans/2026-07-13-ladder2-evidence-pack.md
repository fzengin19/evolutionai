# LADDER-2 Kanıt Paketi — Gen-0 + Gen-1 verisinin tam analiz sonuçları

Eşlik ettiği plan: `docs/plans/2026-07-13-ladder2-data-protocol.md`
Veri: `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl`
(analiz anında 1900+ satır; Gen-0 TAMAM 1077 satır, Gen-1 koşuyor).
Kurulum: dondurulmuş scale-1 base (8.9M param, dim192/L7, step 7914, 1.49B token),
lego = base üstüne MaskedBlock ada, plastik kapı (~1e-4 init, 200-adım LR rampası,
tepe 0.005, sf_normuon), CRN-seed'li probe, mb128/seq256, RTX 5060 Ti.

## 1) Kampanya akışları

- Gen-0 (eski merdiven 20/50/200/400, kırık sigmoid): 500 aday → N20'de 151
  karantina (hepsi sigmoid'li) → N50 349 + 30 kurtarma → N200 100 + 30 kurtarma
  → N400 38 + 30 kurtarma. stopped_early=False.
- Gen-1 (onarılmış sigmoid + gdn havuzda, şema-6): 500 aday → N20'de 0 (SIFIR)
  karantina → N50 devam ediyordu.
- Ölçülen compute (Gen-0): N20 %10, N50 %23, N200 %36, N400 %31 (toplam ~11 saat).

## 2) Merdiven basamaklarının bilgi değeri

- N20 loss_drop → N50 drop: rho ≈ 0.0 (Gen-1 n=326; Gen-0'da −0.19). GÜRÜLTÜ.
- Gen-1'de N20 aşaması 500 probe koştu, 0 eleme yaptı (havuz sağlıklıyken saf israf).
- Her tier taze dock yapıyor: N20-dock gate_delta ~ N50-dock gate_delta rho=+0.97
  → N20'ye özgü bilgi yok; dock sinyalleri (gate_delta, initial_jump, spike,
  identity) her N50 satırında zaten var.
- N50 → N200: rho +0.74 (n=86; yansız kör-denetim alt-kümesinde +0.68, n=20).
  Ama top-20 örtüşmesi sadece 10/20 → tepe seçimi için tek başına yetersiz.
- N200 → N400: rho +0.93-0.96 (n=38), kazanç çarpanı medyan 1.17× → N400
  sıralı-terfisi neredeyse bilgisiz; compute'un %31'i buna gitti.
- Kesme simülasyonu (Gen-0 N200 ham serilerinden, n=100; N400 finali n=38):
  adım25 rho=−0.62/−0.67 (TERS SİNYAL); adım50 +0.72/+0.75; adım75 +0.92/+0.90;
  adım100 +0.90/+0.88; adım125 +0.97/+0.94; adım150 +0.97/+0.89.
  Tepe-yakalama: adım-100 ilk-30 → gerçek ilk-20'nin 18'i; adım-150 → 20/20.
  LR o anda: adım100=%50, adım125=%62, adım150=%75.

## 3) Erken sinyallerin öngörü gücü

- N50 aşamasında ölçülen → N200 sonucu (Spearman, n=86):
  late_slope −0.75 (drop'un kendisinden GÜÇLÜ), loss_drop +0.74,
  per-Mparam verim +0.64, early_slope +0.62, initial_loss_jump +0.54,
  island_grad istatistikleri ~0, gate_delta ~0, param_count +0.10.
- N20 aşamasında ölçülen → N50 sonucu (Gen-1, n≈300): dock gate_delta +0.52
  (en güçlü!), initial_loss_jump +0.37, max_spike +0.34, N20-drop ≈ 0,
  N20 gate_final −0.30.
- Yorum: eğitim-öncesi pertürbasyon büyüklüğü (dock sinyalleri) erken loss
  hareketinden daha bilgilendirici.

## 4) Derinlik yanlılığı — "geç açan çiçek"

- N50→N200 kazanç çarpanı (medyan): d1 3.98× / d2 2.92× / d3 2.08× / d4 1.54×.
- N50 sıralaması d4>d3>d2>d1 gösterir; N200'de tersine döner (lider tablosu
  tepesi d1-d2). Ham-N50-drop terfisi sığ legoları sistematik eler.
- Mekanizma kapıda: kapı finali derinlikle düşüyor (d1 0.0097 → d4 0.0048,
  N200); kapılar zaten az açılıyor (medyan %0.7, max %2) ve adımların medyan
  %56-64'ünde sınıra yapışık → probe kısmen "kapı açılma hızı" ölçüyor.
- Büyük sıra-sürprizleri hep aynı yönde: d4'ler düşer (N50 12.→N200 54.),
  d1'ler yükselir (37.→3.).

## 5) Sigmoid vakası (başarısızlık verisinin değer kanıtı)

- Kök neden: `SigmoidAttention` ağırlıkları normalizasyonsuzdu → çıktı RMS
  softmax'ın 33.6×'i, pozisyonla lineer büyüme → ada çıktısı ~1e-4'lük
  kapıdan sızıp gate_delta eşiğini aşıyor (d1: 9.09e-4 > eps 7.18e-4).
- Onarım: causal satır-bazlı −log(t+1) bias (arXiv 2409.04431 uyarlaması).
  Kabul: RMS oranı 1.33×, dock gate_delta 1.2e-5 (60× marj), N=20 probe temiz.
- Sahada: P(karantina|sigmoid'li) Gen-0 %100 (151/151; kurtarma 30/30 yine
  başarısız) → Gen-1 %0 (0/135). Onarılmış sigmoid Gen-1 N50'de 8 eksenin
  EN İYİ medyanı (+1.07e-4 vs 0.68-0.81).
- Ders: 241 başarısızlık satırı kök-neden teşhisini ve onarım doğrulamasını
  mümkün kıldı; ama artık tahminci için zehirli çelişki (aynı "sigmoid"
  etiketi iki farklı gen).

## 6) Eksen/etkileşim bulguları (temiz N50 kümesi, n=675)

- Attention (içeren, medyan ×1e-4): Gen-1'de sigmoid 1.07 > sparse/softmax/
  relu2 0.80-0.81 > mamba 0.78 > mamba2 0.76 > gdn 0.70 > differential 0.68.
- mamba1 vs mamba2 (Gen-0 N200): sadece-m1 drop +4.61 / per-param +4.23 ama
  0.539s/adım; sadece-m2 +3.68 / +2.64 ama 0.380s; İKİSİ BİRLİKTE en iyi
  (+5.53). m1 param-verimli/yavaş, m2 saniye-verimli/hızlı — tamamlayıcı.
- gdn: medyanda 8/8'in 7.si ama ilk-20'nin 8'inde var; en iyi kombinasyonları
  sigmoid/mamba2 ile (+5.13, +4.39). Saf d1 gdn zayıf (+0.19) — m1-benzeri
  geç-açan profil olasılığı, N200 doğrulaması bekleniyor. Hız cezası yok
  (0.367 vs 0.349s).
- Komşu-çift (bigram) etkileri: en iyi sigmoid→softmax +1.96, softmax→gdn
  +1.57, softmax→mamba2 +1.54; en kötü gdn→mamba +0.51, mamba→sparse +0.57.
  SIRA ÖNEMLİ (softmax→gdn güçlü, gdn→mamba zayıf).
- ffn_hidden_mult: 4.0 birinci (+0.90 vs 2.5'te +0.66); param_frac ~ drop
  rho=+0.49 (kısmen boyut etkisi).
- hyper_ports: 2 port > 1 port (+0.66 vs +0.57); base'in DERİN katmanlarına
  bağlanan portlar > erken katmanlar (+0.66 vs +0.58).
- norm ekseni: ETKİSİZ (0.75-0.78 dümdüz) — sadeleştirme adayı.
- position: rope/kerple (0.83/0.81) > nope/latent (0.68/0.66) — mamba-ailesi
  nope'a zorunlu olduğundan kısmen karışık (confound).

## 7) Katman telemetrisi (şema-6, Gen-1, n=279+)

- Katman-içi pozisyon payları DENGELİ (d3: 0.34/0.34/0.34; d4: ~0.25×4).
- Eksenin adil-paya oranı (1.0=adil): relu2 1.09 > sparse 1.08 > sigmoid 1.06
  > softmax 1.04 > mamba 1.01 > gdn 0.99 > differential 0.94 > mamba2 0.88.
  mamba2 karışık legolarda en az grad çeken ortak ("verimli ama tembel").
- "Geç ateşleyen" kohort: 25 adayda TÜM katmanlar ilk ~25 adım sıfır grad
  (kapı 0 sınırına yapışık, sonra açılıyor; kuyrukta hepsi canlı). Bu grup
  DAHA İYİ: drop medyanı +1.61e-4 vs +0.58e-4. Türetilmiş zero_layer_count
  (tüm-seri medyanı) bu deseni "ölü katman"la karıştırıyor — kuyruk-pencereli
  varyant gerekli (ham seri duruyor, toplama kodu değişmez).
- Gerçek tek-ölü-katman nadir: 5/279.
- Dengesizlik zararlı: max_share ~ drop rho=−0.28.

## 8) Retention / anchor (Gen-0 N200, n=86; 8 sabit val-anchor)

- Hiçbir adayın ortalama anchor kaybı yok (en kötü aday ortalaması −4e-5,
  yani iyileşmiş). Felaket-unutma SIFIR.
- improved_anchor_fraction medyan 0.62; tekil en kötü anchor delta +3.3e-4
  (hafif, tekil gerilemeler var).
- Probe kazancı ~ anchor kazancı rho=+0.26 (zayıf) → probe-batch ezberi yok.

## 9) Veri kalitesi / provenance anomalileri

- git_sha yazım-anında damgalanıyor: Gen-0 satırlarında 7 farklı sha (koşu
  sırasında yapılan commit'ler sızmış) → satırın kod-iddiası güvenilmez.
  Düzeltme planda: süreç-başı tek damga.
- Gen-1 hijyeni: tek sha, hepsi şema-6, 0 loss_spike, 0 kırık bayrak,
  dock sıçraması ~1e-7, ölü ada 0.
- Jenerasyon tekrarlanabilirliği: Gen-0 vs Gen-1 N50 dağılımları birebir
  (medyan 0.63 vs 0.64, p90 2.13 vs 2.15) — fabrika deterministik-benzeri.
- mamba1 %40 yavaş (0.53 vs 0.38s) — havuz maliyet notu (kalitesi §6).

## 10) Bu kanıtların plana bağlanması

N20 kaldır (§2) + N200→N125 (§2 kesme tablosu) + N400'ü kör-denetim-ağırlıklı
küçült (§2) + eğim-harmanlı terfi (§3, §4) + üç-tabakalı kohort/taban kotası
(§3 kazanan-yanlılığı + §5 başarısızlık-verisi dersi) + N1000 çıpası (yeni,
kanıt yok — öneri) + sıfırdan temiz toplama (§5 çelişki + §9 provenance).
