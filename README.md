# EvolutionAI

Kuark-tabanlı evrimsel Türkçe SLM — sıfırdan, **AMD RX 6650 XT 8GB ROCm 7.2 FP16** üzerinde local eğitim.

## Felsefe (Tek Cümle)

Üç kuarktan 1024 hadron çıkar. Aşırı küçük bir seed (~4.20M param — embedding 3.34M + 4 blok 0.85M, tek tip kuark konfigürasyonu) beş bağımsız eksende mikro-evrimle, %100 bilişsel bütçeye sahip seçilim baskısı altında, biyolojiden teorik olarak daha verimli bir bilişsel sisteme dönüşür.

**Tokenizer:** Mevcut Unigram tokenizer kullanılır (vocab=26112, `fzengin18/multrenizer` — yerel kopya `tokenizer/v2/`'de). Sıfırdan eğitilmez.

## Bu Klasörde Ne Var?

- **`MIND_V2_MASTER_PLAN.md`** — tek canonical karar dokümanı. Başka her şey buradan türer. Önce bunu sonuna kadar oku.
- **`docs/research/`** — her faza başlamadan önce literatür ve karar damıtma alanı.
- **`docs/specs/`** — faz sırasında/sonrasında yazılan damıtılmış teknik spec.
- **`docs/archive/`** — eski Variant D projesinden ilham/referans (read-only).
- **`mind/`** — runtime kodun ana paketi (şu an iskelet, fazlarda doldurulur).
- **`scripts/`** — CLI tek-seferlik araçlar.
- **`tests/`** — unit / integration / smoke test piramidi.
- **`data/`, `tokenizer/`, `checkpoints/`, `logs/`** — runtime çıktıları (data/checkpoints/logs gitignore).

## Başlangıç Akışı

1. **Master planı oku.** Özellikle §1-§4 (felsefe, donanım, V0), §11 (klasör yapısı) ve §12 (faz sırası).
2. **Faz 0: Ortam kurulumu.** `MIND_V2_MASTER_PLAN.md §3`'teki 10 adımı uygula: ROCm 7.2 kurulumu, venv, PyTorch ROCm wheel, smoke test, `.env`.
3. **Faz 1+ başlangıcında** önce `docs/research/fazNN_*.md` yazılır — literatür, alternatifler, karar damıtması. Karar netleşince master plan güncellenir (gerekirse), sonra implement edilir.
4. **Lansman blokeri:** Faz 0-6 tamamlanınca V0 + ilk tournament çalışır.

## Donanım Notu

8 GB VRAM kısıtlama değil, **A3 ada-evrimi felsefesini gerçek kılan basınçtır**. Bu projenin amacı "büyük model eğitmek" değil, evrim mekanizmasının kendisini test etmektir.

## Lisans

Karar henüz verilmedi (bkz. `MIND_V2_MASTER_PLAN.md §16.3`).
