# `docs/research/` — Faz Öncesi Araştırma ve Karar Damıtma

Bu klasörün rolü `MIND_V2_MASTER_PLAN.md §0` ve `§11.1` içinde tanımlıdır.

## Akış Kuralı (Tekrar)

```
research/  →  karar netleşir  →  master plan güncellenir (gerekirse)  →  implement edilir  →  specs/ yazılır (damıtılmış sonuç)
```

Ters yön yoktur. Master plan ile araştırma notu çelişirse: **master plan bağlayıcıdır**. Ancak araştırma notu yeni bir bilgi/ölçüm/literatür ortaya koyuyorsa, master plan açıkça **güncellenir** ve diff araştırma notunda kayıt altına alınır.

## Şablon (Her Faz İçin Bir Dosya)

Dosya adı: `fazNN_kisa_isim_research.md`
Örnekler: `faz01_v0_seed_research.md`, `faz04_msg_atom_swap_research.md`.

Önerilen bölümler:

1. **Fazın amacı** — master plandan tek paragraf, kendi sözlerinle yeniden ifade et (anlama testi).
2. **Açık sorular** — master plan §16.1 ve §16.3'ten ilgili maddeler + yeni sorular.
3. **Literatür taraması** — okunan makaleler, kısa özet (3-5 satır), önemli sayısal sonuçlar.
4. **Alternatif yaklaşımlar** — değerlendirdiğin seçenekler (en az 2-3 alternatif).
5. **Karar tablosu** — `Alternatif → Seçilen → Gerekçe → Vazgeçilen Maliyet (trade-off)`.
6. **Hâlâ kararsız kalan noktalar** — implement ederken karşılaşacağın ama şu an cevabı bilmediğin sorular.
7. **Master plan güncellemesi gerekti mi?** — Evet/Hayır. Evetse: tam diff (hangi satır, hangi karar değişti, niye).
8. **Test stratejisi taslağı** — bu fazda yazılacak unit/integration/smoke test başlıkları.

## Dondurma Kuralı

Faz tamamlandıktan sonra araştırma notu **silinmez, değiştirilmez**. Tarihsel kayıt olur:
- "Bu kararı niye verdik?" sorusuna gelecekte cevap verir.
- Geri dönüp benzer karar verilirken hangi alternatifleri elediğimizi hatırlatır.
- Eğer karar yanlış çıkarsa, root cause analizi için dayanak.

Sadece **yeni bir not** eklenerek revize edilir (`fazNN_kisa_isim_revision_YYYYMMDD.md`).

## Hangi Fazda Hangi Araştırma Yapılır?

| Faz | Araştırma Dosyası | Tipik Sorular |
|---|---|---|
| 1 | `faz01_v0_seed_research.md` | V0 param hedefi gerçekten 3.3M mı? Embedding boyutu doğrulaması. FP16 stabilitesi için NaN eşikleri. |
| 2 | `faz02_tokenizer_research.md` | Hangi Türkçe corpus? mC4-TR vs OSCAR-TR vs CulturaX karşılaştırma. BPE vs Unigram. vocab=16384 yeterli mi? |
| 3 | `faz03_training_engine_research.md` | WSD scheduler eğrisi. FP16 underflow olay sıklığı beklentisi. RX 6650 XT throughput baseline (öğrenmek üzere). |
| 4 | `faz04_msg_atom_swap_research.md` | Mask ramp formülü `0.6 × probe_steps` literatür dayanağı. Function preservation byte-exact mi yoksa numerical tolerance mı? |
| 5 | `faz05_selection_engine_research.md` | Composite weights kalibrasyonu (loss_mean vs ppg). Bootstrap CI seed deterministik mi? Pareto stability eşiği. |
| 6 | `faz06_engine_state_machine_research.md` | 6-state SM transition invariant'ları. sm_lock concurrent stress senaryoları. EngineCheckpoint round-trip alanları. |

Sonraki fazlar (7-16) için: ilgili faza başlamadan önce bu README'ye yeni satır eklenir.

---

*Bu dosya akış kuralının canlı dokümanıdır. Akışı değiştirmek isteyen önce master plan §0 ve §11.1'i değiştirir, sonra burayı.*
