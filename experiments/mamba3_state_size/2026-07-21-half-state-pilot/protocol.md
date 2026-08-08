# Mamba-3 yarı-durum pilotu (ön-kayıt) — 2026-07-21

**Soru:** Makalenin iddiası (arXiv 2603.15569) bizim rejimde tutuyor mu:
mamba3, durum boyutu YARIYA inince (d_state 64 → 32) kaliteyi koruyor mu —
ve bu mamba3'e özgü mü (mamba2@32 kontrolü)?

**Tasarım:** 4 kol × 2 tohum, CRN (tüm kollar aynı veri-akışı tohumunu
kullanır; kol içi init tohumu ortak):

- mamba2 d_state=64 (referans)
- mamba2 d_state=32 (kontrol: yarılama zaten bedava mı?)
- mamba3 d_state=64
- mamba3 d_state=32 (test kolu)

Minik LM: embed(26112, 192) → 4 × [RMSNorm → eksen → art. + RMSNorm →
SwiGLU → art.] → norm → bağlı lm_head. seq 256, batch 32, 1500 adım,
AdamW lr 3e-4, warmup 100, bf16, clip 1.0. Gerçek korpus: data/data.bin
(eğitim penceresi), data/dev.bin (sabit 20 val batch).

**Ölçüt:** son değerlendirmedeki sabit-akış val CE. Tohumlar-arası fark =
gürültü tabanı; kol farkı bu tabanın altındaysa "parite".

**Yorum kuralları (ön-kayıt):**
- mamba3@32 ≈ mamba3@64 VE mamba2@32 < mamba2@64 (belirgin kötüleşme) →
  iddia bizim rejimde DESTEKLENİR (yarı-durum mamba3'e özgü bedava).
- mamba2@32 de ≈ mamba2@64 → bu ölçek/probe rejimi durum boyutuna duyarsız;
  pilot iddia hakkında KANIT ÜRETMEZ (daha uzun ufuk/büyük model gerekir).
- mamba3@32 < mamba3@64 → yarı-durum varyantı bu rejimde parkta kalır.

**Sınırlar:** 12M-parametre sınıfı, 1500 adım, seq 256 — kısa-ufuk
ön-uçuş; havuz/terfi kararı DEĞİL. GPU fabrikayla paylaşımlı (küçük ayak
izi), mutlak süreler bu yüzden raporlanmaz.
