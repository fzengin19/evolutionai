# Kaynak notları -- arXiv 2512.14549 (doğrulanmış / doğrulanamamış)

"Dual-objective Language Models: Training Efficiency Without Overfitting",
David Samuel & Lucas Georges Gabriel Charpentier, ICLR 2026.

Okuma: 2026-07-28, ai-team (3 paralel scout: cc/web, mm/dosya, gx/eleştirel)
+ doğrudan WebFetch. v1, v2 ve v3 PDF'leri karşılaştırıldı.

## Doğrulanan (uygulamaya esas alınanlar)

| Nokta | Değer | Not |
|---|---|---|
| Hedef | `L = α·L_AR + (1−α)·L_MD` | α = AR payı |
| Karışım mekaniği | Her GPU / her dizi TEK hedefe atanır | token-içi karışım YOK |
| α ızgarası | 257 değer: `i/256`, `i=0..256` | |
| Optimal α (Tablo 2) | 1 tekrar → **63/64** · 32 tekrar → **3/4** · 128 tekrar → **1/8** | yalnız bu üç R tabloda |
| "AR ~16 tekrar görsün" | R=128'de tam tutuyor (1/8·128=16); R=64 için α≈1/4 ÖNGÖRÜ | R=64 ölçülmemiş |
| Maskeleme oranı | `t ~ U(0,1)`, token başına i.i.d. | |
| Kayıp ağırlığı | maskelenen token başına `1/t` | ELBO alt sınırı için gerekli |
| **AR 2× ağırlık** | **v2 Ek B bunu GERİ ÇEKİYOR** | v1'deki `E_t[1/t]=2` telafisi yok; çarpan YOK |
| Difüzyon tahmin başı | **MNTP**: `i` konumunun gizli durumu `i+1` token'ını tahmin eder | v2 Ek F, Eq.(4) notasyon kaymasını çözüyor |
| Dikkat | AR = nedensel maske · difüzyon = TAM çift-yönlü maske | tek model, mimari değişiklik yok |
| Ölçek | 470M param (360M gömme-dışı), 32B token, 8192 adım × 4M token | |
| Tekrar seviyeleri | 1, 2, 4, 8, 16, 32, 64, 128 | 50 model |
| Değerlendirme | tutulan-küme kayıp eğrileri + 9 sıfır-atış görev | aşırı-öğrenme, tutulan kayıp yükselirken eğitim kaybının düşmesiyle işaretleniyor |

## Doğrulanamayan (bizim seçimimiz, kaynaktan DEĞİL)

- `[MASK]` kimliğinin sözlüğe yeni satır olarak mı eklendiği, yoksa var olan
  bir kimliğin mi kullanıldığı. → **Bizim seçimimiz:** yeni satır (26112),
  her iki kolda da aynı gömme şekli.
- `t`'nin dizi başına mı yoksa token grubu başına mı örneklendiği.
  → **Bizim seçimimiz:** dizi başına, batch boyunca TABAKALI örnekleme
  (yansız, düşük varyans).
- `1/t`'nin sıfıra yakın `t` için nasıl sınırlandığı. → **Bizim seçimimiz:**
  `t_min=0.01` tabanı (seq 256'da beklenen maskeli token sayısı >2) ve
  maskesiz satırların ZORLANMAMASI. Bir satıra zorla maske koyup `1/t` ile
  çarpmak, tam da `1/t`'nin en büyük olduğu yerde sahte bir terim ekler.
  Taban, integrali `t<0.01` bölgesinde kırpar; birincil koşu bu yüzden
  "sınırlandırılmış" olarak etiketlenir (konsey yargısı 4).
- R ∈ {2,4,8,16,64} için optimal α değerleri (tabloda yok).
- Saf AR'a göre kesin FLOP eşitliği ifadesi.
- RoPE'un çift-yönlü maske altındaki davranışına dair bir uyarı.
- Küçük model / kısa eğitim sonuçları -- **makale bunları hiç koşmuyor.**
  Bu, bizim pilotumuzun bir replikasyon DEĞİL, ölçek-stres testi olduğu
  anlamına gelir.

## Bizim ölçtüğümüz (kaynakta olmayan)

`results/mode_cost.json` -- çift-yönlü mod nedensel moda göre
**%5,2 daha yavaş** (50,1 ms vs 47,6 ms / mikro-adım; RTX 5060 Ti,
mikro-batch 8, seq 256, dim 256, 6 katman, GPU başka bir işle paylaşımlı).
256 GPU'lu bir makale bu farkı hiç raporlamak zorunda değil; tek GPU'da
gerçek ama küçük bir maliyettir.
