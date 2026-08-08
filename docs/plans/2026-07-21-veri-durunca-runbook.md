# Veri Toplama Durunca Yapılacaklar — Komut Defteri (2026-07-21)

Amaç: fabrika durdurulduğu gün, base eğitimine girmeden önce XGBoost'un
beslenmesi için gereken tüm elle-tetiklenen adımların hazır komutları.
Sıra önemli. Hepsini KULLANICI tetikler; her komut tek satırdır.

## 0) Fabrikayı durdur

Fabrika terminalinde Ctrl+C — satır sınırında güvenli keser; aynı komut
her zaman kaldığı yerden devam edebilir. Durdurunca koşan neslin
manifest'i eksik kalır; bu normaldir (bir sonraki başlatma tamamlar).
Denetim NO_GO'su "manifest satır uyuşmazlığı" bu durumda sahte alarmdır.

## 1) N1000 → N3000 devam koşuları (elle; otomatik DEĞİL)

Kanonik veri setindeki N1000 satırlarını 3000 adıma uzatır (sözleşme:
`n1000_to_n3000_continuation_v1`, fraction=0.5, seed=20260717 — önceki
koşuyla aynı; kayıt: probe_campaign_20260717/n3000_manifest.json).

~/.venvs/evolutionai-mamba/bin/python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/continuation_runner.py --input-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl --output-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/n3000_dataset.jsonl --manifest experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/n3000_manifest.json --fraction 0.5 --seed 20260717 --scale 1 --device cuda --thresholds-path experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/threshold_calibration_v2_N50.json --execute

NOT: önce --execute'suz koş (kuru plan yazdırır), seçilen satır sayısını
gör, sonra --execute ekle.

## 2) Yeni eşleştirilmiş çift basımı (XGBoost etiketleri)

Nesil 3-4-5'in N400 adaylarını base-vs-tedavi çiftlerine çevirir ve
mevcut 93 çiftin üstüne ekler. Girdi olarak kanonik veri setinin
kullanımı sözleşme denetiminden geçmeli — 2026-07-21 hasım-denetçi ve
konsey raporları bu noktayı doğrulayacak; raporlar gelmeden çalıştırma.

~/.venvs/evolutionai-mamba/bin/python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/post_integration_runner.py --input-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl --input-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/n3000_dataset.jsonl --output-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/dataset.jsonl --protocol experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json --base-checkpoint runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt --scale 1 --device cuda --execute

## 3) Paket + XGBoost yeniden eğitimi

~/.venvs/evolutionai-mamba/bin/python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/build_paired_predictor_dataset.py --observation-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl --observation-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/n3000_dataset.jsonl --outcome-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/dataset.jsonl --protocol experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json --output experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/paired_outcomes_predictor_dataset.json

PYTHONPATH=experiments/growth_surrogate/2026-07-06-probe-discrimination/code ~/.venvs/evolutionai-mamba/bin/python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/train_paired_xgboost.py --dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/paired_outcomes_predictor_dataset.json --output-dir experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/xgboost_fit_v_current --execute

Başarı ölçütü: rapor.json'da XGBoost'un kombinasyon RMSE'si hem
"ortalama-tahmini" taban çizgisini hem ridge'i geçmeli; geçmiyorsa
tahminci HÂLÂ teşhis-modunda kalır, ürün koşusu küratörlü döngüyle gider
(tak-hazır planı bundan etkilenmez).

## 4) Ölçek değişimi (ikinci veri ailesi)

Yeni ölçek kendi `scale_<id>` yolunu açar; scale_1 verisiyle ASLA
karışmaz (tek sayısal `scale` çözücüsü). DİKKAT: eşik dosyası ölçeğe
özeldir — yeni ölçekte önce eşik kalibrasyonu gerekir; scale_1'in
threshold dosyasını yeni ölçeğe VERME.

## 5) Base eğitimi öncesi son kontrol listesi

- [ ] Fabrika süreci kapalı (GPU boş: nvidia-smi)
- [ ] Nesil manifest'leri veriyle eşleşiyor (final_data_factory_audit)
- [ ] XGBoost raporu değerlendirildi (adım 3 ölçütü)
- [ ] 2026-07-21 konsey top-10 korumaları uygulanmış
- [ ] Hasım-denetçi DEFECT'leri kapatılmış
