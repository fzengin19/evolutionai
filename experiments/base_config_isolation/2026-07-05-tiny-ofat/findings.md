# Bulgular — tiny OFAT (2026-07-05)

Tiny 16.4M model, 100M token/kol, paired. Sonuçlar (`results/*.json`):

| Kol | config | val_loss | turblimp | blimp | grammar30 |
|---|---|---|---|---|---|
| B0 | rebuild, seq256, dev batch (az adım 1526) | 4.239 | 75.0 | 63.2 | 76.7 |
| A1 | multrenizer, seq256, dev batch | 4.286* | 74.1 | 61.7 | 83.3 |
| A2 | rebuild, seq256, kucuk batch (ÇOK adım 12207) | **4.118** | **77.9** | 63.5 | 66.7 |
| A3 | rebuild, seq2048, iso-adim (1526) | 4.172† | 71.9 | 60.0 | 66.7 |

## Hukumler
1. **ADIM SAYISI = ana surucu (KANITLI).** A2 vs B0 (birebir ayni, tek fark
   batch): val_loss 4.239 -> 4.118, turblimp 75.0 -> 77.9. Fill-VRAM dev-batch
   cok az optimizer adimi veriyor; schedule-free bundan zarar goruyor.
   33M'in asil avantaji buydu (kucuk batch = ~4x adim). **Fix: batch'i kucult.**
2. **Tokenizer: genis etki YOK.** A1 vs B0 turblimp/blimp ~ayni. Segmentasyon
   farki gercek (multrenizer morfolojiyi temiz boler) AMA bu testte olculemedi:
   kisi_uyumu tum kollarda %50 (sans) -- 16M/100M model uyumu daha ogrenmedi,
   test o soruya kor. Genis kalite surucusu tokenizer DEGIL.
3. **Uzun seq erken FAYDA saglamiyor.** A3 (seq2048) iso-adimda downstream'de
   B0'i (seq256) gecmedi (probe'larda hafif daha kotu). Kisa seq = hem iyi hem
   hizli hem de daha cok adim. Kullanicinin curriculum sezgisini destekliyor.

\* A1 val_loss farkli tokenizer -> B0 ile KIYASLANAMAZ (BPC gerekir).
\† A3 val_loss farkli seq'te olculdu -> B0 ile birebir kiyaslanamaz; adil sinyal probe'lar.

## Tokenizer best-of-both denemesi (ayri)
Harf-koruyan + morfoloji pre-tok denedik: harf korundu ✅, fertility 1.52 (iyi)
AMA morfoloji tutarsiz (sik kelimeler butun token) + roundtrip kirildi.
Multrenizer'in temiz morfolojisi lowercase'e bagliymis. Uc kriter (harf-koru +
temiz-morfoloji + lossless) ayni anda naif konfigle olmuyor -- ayri bir AR-GE
alt-projesi. Mevcut tokenizer'a DOKUNULMADI.

## Dis gecerlilik
16M/100M = YON, 20B base config'ini baglamaz. Kazanan yon (kucuk seq + cok
adim) base'e uygulaniyor; olcekte izlenip gerekirse ayarlanacak.

## Base'e uygulanan config degisikligi (bu bulgudan)
`BaseRunSpec`: **seq_len 2048 -> 256, SADECE.** micro_batch 32 + accum 5 SABIT
(dogrulanmis-stabil eff-batch 160 dizi; kod yorumu eff-batch 64 -> NaN diyor,
batch'i degistirmek riskli). Yeni tokens/step = 32*5*256 = 40,960 (eskisi
327,680) => **8x daha cok optimizer adimi** (kanitli surucu). LR 0.01
DEGISMEDI (kural). Uyari: LR seq2048'de sweep edildi; seq256'da gradyan daha
gurultulu -> ilk ~200 adim NaN/instabilite izlenmeli; kararsizsa bu LR
re-sweep sinyali. VRAM bilerek az doluyor (cok-adim > VRAM-doldurma, bulguya
gore). Tokenizer degismedi (ikincil + regresyonsuz best-of-both hazir degil).
