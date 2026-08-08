# Karantina + Rescue Politikası — Önceden Kayıt (2026-07-12)

Kaynak: ai-team konsey oturumları 20260712-171754-konsey-133 ve
20260712-171920-konsey-204 (4-model müzakere + hakem turu) + canlı Gen-0
dilimi sayısal analizi. Bu politika, scale-1 veri kampanyası SIFIRDAN
başlatılmadan ÖNCE kayda geçirildi; eşik ve sabitler toplanacak veriye göre
ayarlanmayacak.

## Bayrak ayrımı (hakem bulgusu #1 kapatıldı)

- `diverge` (SERT): seri içinde NaN/Inf VEYA son adım kaybı bazın
  `diverge_margin` (0.05) üzerinde biter (kalıcı kötüleşme).
- `loss_spike` (KARANTİNA): kayıp herhangi bir adımda bazı `spike_bound`
  kadar aşar ama kalıcı değildir (geçici şok).
- SERT set: `construct_fail`, `identity_fail`, `diverge`, `dead_gradient`
  → aday kesin elenir (`loser_objective`).
- KARANTİNA seti: `gate_delta_fail`, `loss_spike` → `quarantined_shock`:
  sıralamalı seçime giremez, silinmez, rescue şeridine adaydır.
- `objective_broken` alanı "herhangi bir bayrak" anlamını korur (v2
  kalibrasyon artefaktının geçerliliği değişmez).

## Rescue şeridi

- Tier-0'da karantinaya düşenlerden, tohumlu TEK-DÜZE rastgele örnekle
  en fazla 30 aday (RESCUE_QUOTA) N=50'ye taşınır ("ilk gelen" değil).
- Dahil olma olasılığı (quota/havuz) her rescue kararına yazılır
  (seçim-yanlılığı kontrolü).
- N=200/400'e devam KOŞULLU: yalnız N=50'de ortak kurtarma ölçütünü
  geçen rescue üyeleri (yeni çekiliş yok).

## Ortak kurtarma ölçütü — `joint_recovery_1`

recovered=True için DÖRDÜ birden (asla yalnız kayıp):
1. Hiçbir SERT bayrak ateşlenmemiş.
2. Kayıp fazlası kapanmış: son-pencere medyanı, bazın en fazla
   3 × spike_bound üzerinde.
3. Şok gerçekten iyileşmiş: kayıp, dock-anı (attached) değerine geri
   dönmüş (veya şok hiç yükseltmemiş).
4. Ada canlı: adımların ≥ %90'ında sonlu gradyan.
Ölçülemeyen seri → recovered=None (sessiz geçiş yok).

## Ufuk-farkındalığı (hakem bulgusu #8 kapatıldı)

- `gate_delta` dock anında ölçülür → ufuktan bağımsız; yine de her ufukta
  loglanır ki iddia ampirik denetlenebilir kalsın.
- `spike_bound` yalnız N=50'de kalibre → derin ufuklarda artık yalnız
  KARANTİNA etiketi üretir, veri imha edemez. Her tier sonunda manifest'e
  ufuk-başına clean/karantina dağılımları yazılır
  (`horizon_threshold_stats`) — ileriki yeniden kalibrasyonun girdisi.

## Değişmezler

- Sert-durdurma seti değişmedi; NaN/Inf her koşulda kesin eleme.
- Kalibrasyon artefaktı: threshold_calibration_v2_N50.json (SHA'sı
  manifest'e yazılır); yeniden kalibrasyon GEREKMEDİ (eşik değerleri ve
  any-flag anlamı aynı).
- Politika-öncesi 424 satırlık dilim results/scale_1/
  archive_2026-07-12_gen0_prepolicy/ altında salt-okunur arşivdir;
  predictor eğitimine girmez.
- Analiz aşaması taahhüdü (toplama kodunda değil): rescue kohortu
  değerlendirmesi nokta tahminle değil alt-güven-sınırı (Wilson/
  beta-binomial, küme-dayanıklı) ile yapılır; audit kohortu fit dışı.

## Yanlışlama koşulları (konsey)

Politika revize edilir/durdurulur eğer:
- Ufuk kalibrasyonu, eşiğin clean adayların anlamlı bir payını dıştaladığını
  gösterirse;
- İki kayıp-fazlası tanımı (sustained vs spike) aynı adaylarda maddi olarak
  çelişirse;
- Rescue kohortunda N=400'e kadar kalıcı kazanç hiç çıkmazsa (LCB ile).
