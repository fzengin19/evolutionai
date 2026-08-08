# EvolutionAI -- project instructions

## ⭐ CORE PARADIGM PRINCIPLE (load-bearing -- read before any growth work)

**If the model is grown CORRECTLY, it MUST improve. Non-improvement is
IMPOSSIBLE under a correct growth method.**

Adding parameters = added capacity = (at least) the same function plus
room to learn more. A function-preserving grow step (new params init to
identity/zero) makes the post-grow model provably **no worse** than the
pre-grow model; the extra capacity can then only help with more training.

Therefore:
- **A growth result that does NOT improve is a bug in HOW we grew, not
  evidence that "growth doesn't work."** The cause is always an
  implementation flaw -- non-function-preserving init, a capacity
  bottleneck (e.g. freezing too much so the new block can't reshape what
  it needs), bad integration/ramp, a wasted-compute backward, wrong block
  placement, or an unfair baseline. Fix the METHOD; never conclude the
  paradigm failed.
- The whole research effort is to **find the RIGHT growth method** (the
  most compute-efficient, correctly-integrated way to grow), not to
  re-litigate whether growth can help. It can; that is guaranteed.
- When a campaign or A/B shows growth losing, the deliverable is "which
  part of the growth method is wrong + the fix," not a NO-GO on growth.

## Efficient frozen-base growth (the RIGHT way -- target state)

Forward runs on the WHOLE model. Backward should STOP at the frozen base:
the frozen base must have `requires_grad=False` AND its sub-forward should
be detached / under `no_grad` so autograd does not build its graph. Then
backward only traverses the newly-added (trainable) blocks. This saves
both VRAM (no base grad buffers, no base activation graph, no base
optimizer state) and compute (no base backward). For this to hold, grow
by TOP-stacking (new trainable blocks downstream of the entire frozen
base) or otherwise ensure everything between the trainable block and the
loss is also trainable. STATUS (2026-06-30, DONE + MEASURED on GPU,
dim320, real dock): §2.5 is now FULLY WIRED. `GrowthControllerImpl.
_freeze_base_params` applies `requires_grad=False` to the base after every
commit (base not updated), AND the controller now calls
`TrainLoop.set_island_start_idx(len(blocks)-1)` after each commit so
`run_segment` routes through `MindNetwork.forward_split_for_backward` --
the frozen base + embed run under explicit `no_grad`, only the newest
(island) block builds an autograd graph. MEASURED: full 5.977 GB -> plain
requires_grad-only 5.526 GB (8%) -> split active 5.226 GB (13%). The
tied-embed (`embed.weight is lm_head.weight`) is handled by the
split-forward's tail (final_norm outside `no_grad`, lm_head produces grad);
13% is the full saving at this depth. The saving GROWS with frozen-base
depth (small at dim320 / 4-block base; large at the 1T vision scale). The
earlier "backward still flows through the base / INERT split" claims are
STALE -- the split is active.

## ⭐ ARCHITECTURE + A/B CONVENTION (load-bearing -- from AGENTS.md + experiments/README.md)

These are the rules I keep violating. The plan `PLAN_EVOLUTIONAI_REBUILD.md`
is the single source of truth; `AGENTS.md` is the working guide. On any
request: check the plan (§3.9 experiment lane + naming, §3.8 ABC/DI/
composition root, §3.7 step-loop ownership) FIRST; if you cannot decide,
ASK the user -- do not guess.

**Experiment / A/B lane (§3.9-A -- this is HOW every A/B is done):**
- Every A/B, bake-off, validation, or quick experiment lives in
  `experiments/<topic>/<YYYY-MM-DD>-<slug>/{protocol.md, code/, results/,
  findings.md}` -- OUTSIDE the `evolutionai/` package. Shared A/B machinery:
  `experiments/ab_harness/` (CRN + paired-CI + Verdict) and
  `experiments/lr_fusion/`.
- One-way import (mechanical, import-linter `experiments_forbidden`):
  `experiments/` MAY import `evolutionai/`; `evolutionai/` MUST NEVER import
  `experiments/`.
- **NEVER add experiment-control logic to production code** (no test/A-B-
  only config fields, CLI flags, or `break`s in `evolutionai/` or
  `scripts/grow.py`'s engine path). To vary behaviour: **SUBCLASS or
  INJECT** (the experiment is the caller). **Monkey-patching `evolutionai/`
  symbols is FORBIDDEN.** An A/B that needs to stop/steer the engine uses
  the engine's OWN modular hooks (e.g. `GrowthController.run(stop_flag=...)`
  + the injectable `SaturationDetector`), driving it IN-PROCESS from the
  experiment's `code/`.
- Promotion to `evolutionai/` is a DELIBERATE, conscious commit, never
  accidental; the experiment folder stays as the audit record forever.

**DI + composition (§3.8):**
- ABC first, impl second -- every component follows a `core/interfaces/`
  contract. Swappable policies (Corpus, Probe, Detector, Gate,
  IntegrationStrategy, LRSchedule) are ABCs -- INJECT to vary them.
- Concrete instantiation lives ONLY in `orchestration/wiring.py` (the
  composition root). No `= SomeConcreteClass(...)` in any other
  `evolutionai/` module. Config is INJECTED through constructors;
  `from evolutionai.config import X` in business logic is FORBIDDEN.
- The step loop has ONE owner: `TrainLoop`. Probe/Integration/experiments
  DRIVE an existing `TrainLoop`; they never rewrite the step loop.
- Mechanical gates that must be green before a phase closes: import-linter,
  `scripts/check_naming.py`, `tests/architecture/test_layering.py`.

## ⭐ ÖLÇEKLER -- ezberle, bir daha sorma (load-bearing)

| ölçek | parametre | dim / katman | not |
|---|---|---|---|
| `scale_1` | **~9M** (8.896.146) | 192 / 7 | veri TOPLANDI |
| `scale_5` | **~28,7M** (28.678.219) | 320 / 13 | veri TOPLANDI (en son, kullanıcı durdurdu) |
| `scale_10` | **~57M** (referans) | -- | veri TOPLANDI (57M/5,15B otonom koşu) |

**"33M" DİYE BİR ŞEY YOK.** O rakam arşiv dönemine (superseded) ait ve
bugünkü hiçbir kampanyayla ilgisi yok. `scale_1`'e 33M demek tekrarlanan
bir hata -- yapma.

Veri üç ölçekte toplandı: `scale_1`, `scale_10` (57M), sonra `scale_5`.
Tek ölçeğe bakıp genelleme yapma; kullanıcı bunu defalarca düzeltti.

## ⭐⭐ SEÇİM YÖNTEMİ: TAHMİN DEĞİL, TURNUVA + 2 KADEMELİ FİLTRE (load-bearing)

**En iyi legoyu önceden tahmin etmeye çalışmıyoruz.** Gerçek eğitimde her
büyüme anında üreteç **~50 rastgele aday** üretir, hepsi aynı base'de aynı
veriyle kısa prob koşar, ve **birbirlerine karşı sıralanır**. Küresel bir
tahminci gerekmez.

Bu, kampanyanın kırık etiketini de atlatır: adaylar birbirine karşı
sıralandığı için "hiç büyütmeseydik ne olurdu" kontrolü (ki kendiliğinden
kötüleşiyor, bkz. [[project_predictor_target_is_size_proxy_2026_07_29]])
denklemin dışında kalır.

### ⛔ KOHORT SEÇİMİ: `bottom_audit`'i yansız sanma (2026-07-30 hatası)

`analyze_dataset.py` yansız ölçüm olarak **yalnız `outcome_blind_audit`**'i
işaretler ("<-- YANSIZ pilot olcumu") ve haklıdır. `bottom_audit` N50
sıralamasının **dibinden** kasten seçilmiş bir dilimdir -- yansız değil,
kısıtlı ve düşmanca bir alt küme. Üçünü (obb + bottom + birth_random)
havuzlamak iki zıt ilişkiyi karıştırır ve rho'yu **yapay olarak sıfıra
çeker**. Bu hata 2026-07-30'da yapıldı: havuzlanmış ölçüm scale_1 gen0 için
+0,066 verdi, oysa yansız kohort tek başına **+0,277**. Ölçüm yaparken
kohortu obb ile sınırla; diğerleri ayrı raporlanır.

### Ölçülmüş merdiven gücü (kaynak: `analyze_dataset.py` §7)

`outcome_blind_audit` (n=50/jenerasyon), N50 -> N125 ham drop rho'su:

| ölçek | jenerasyon başına rho | okuma |
|---|---|---|
| `scale_1` (~9M) | +0,277 · +0,221 · +0,388 · +0,694 · +0,507 | **ZAYIF ve oynak** (script 3 jenerasyonda "merdiven tahmini zayif" bayrağı kaldırıyor) |
| `scale_5` (~28,7M) | **+0,741 · +0,839** | güçlü |

N125 -> N400, `outcome_blind_audit` (n=10/jenerasyon, ÇOK küçük):
scale_1 +0,867 · +0,539 · +0,891 · +0,321 · +0,370 -- oynak ama ortalama
olarak N50'den belirgin **daha iyi**. Karışık kohortta scale_1 N125->N400
+0,53…+0,75, scale_5 +0,942.

**Okuma:** 9M'de 50 adım karar için zayıf, 125 adım belirgin daha iyi;
28,7M'de 50 adım zaten yeterli. Yani ilk eleme basamağı **ölçeğe göre
ayarlanmalı**, ama "9M verisi kullanılamaz" DEĞİL. n=10'luk hücrelerden
kesin hüküm çıkarma.

### Verim tabanı: FİLTRE olarak ETKİSİZ (ölçüldü), SONUÇ testi ise GÜÇSÜZ

⚠️ **Bu bölüm 2026-07-30'da DÜZELTİLDİ.** İlk hâli "DENENDİ, İŞE
YARAMADI / sebep güç değil yapı" diyordu; bu, deneyin kendi
`findings.md`'siyle çelişiyordu. İki AYRI kanıt vardı, tek cümlede
birleştirilmişti. Ayrı tutulmaları şart:

**(A) Filtre etkisi -- MEKANİK, doğrulandı, güce bağlı DEĞİL.**
τ ∈ {0,10,25,50,75,90} yeniden oynatıldı
(`experiments/growth_selection/2026-07-29-efficiency-floor/`; artefaktlar
şu an yalnız worktree `20260729-233528-2411789-4c2e31`'te, depoya
alınmadı -- bkz. B1). Seçilen aday kimlikleri karşılaştırıldı:

- **τ ≤ 75 hiçbir şeyi değiştirmiyor:** scale_1'in 10 jenerasyonunda da,
  scale_5'in 2 jenerasyonunda da seçilen 10 aday τ=0'la **birebir aynı**.
- **Yalnız τ=90 kımıldıyor**, o da 10 scale_1 jenerasyonunun **2'sinde**
  (10 adayın 1-2'si değişiyor); scale_5'te hiç değişmiyor.
  Toplam: 60 karşılaştırmanın 58'i özdeş, scale_5'te 15/15 özdeş.
- Sebebi görünür: N=50'de **verim derinlikten bağımsız** (d1 0,000031 ·
  d2 0,000029 · d3 0,000029 · d4 0,000029) ve drop ile verim aynı yönde
  sıralıyor (Spearman +0,79 / +0,85) -- en yüksek droplu 10 aday zaten
  verimde 94-100. yüzdelikte, taban onları elemiyor.

→ **Bu kohort boyutunda bir verim tabanı seçimi DEĞİŞTİRMİYOR.** Ranking
düzeltmesi olarak eklemenin bir karşılığı yok. Bu ifade güvenli.

**(B) Sonuç testi -- KARARSIZ (güçsüz), "kaybetti" DEĞİL.**
Deneyin `findings.md`'si kelimesi kelimesine şunu diyor: *"no winner is
declared"*, çünkü N400 desteği yetersiz -- en büyük scale_1
karşılaştırması **n=3.881.856** gerektiriyor, elde **270** yansız N400
satırı var; scale_5'te n=360 gerekiyor, elde **55** var. Ayrıca
scale_5'te **τ=90/mparam'ın noktasal tahmini OLUMLU** (sadece güçsüz).

→ Yani "hiçbir τ τ=0'ı geçmedi" ölçülmüş bir YENİLGİ değil, **ölçülemeyen
bir soru**. "Sebep güç değil, yapı" cümlesi (A)'yı anlatırken (B) için
yazılmıştı -- YANLIŞTI, silindi. Kullanıcının iki-kademeli tasarım
sezgisi bu yüzden ÇÜRÜTÜLMÜŞ SAYILMAZ; yalnız "N50'de ucuz bir taban
olarak" işlemiyor.

**Ders (tekrarlanan hata):** ölçülemeyen bir soruyu olumsuz verdict'e
çevirmek. Aynı hata `bottom_audit` havuzlamasında da yapıldı. Kararsız =
kararsız yaz.

Derinlik yanlılığı **gerçek ama bir ZAMAN etkisi**: kazanç katsayısı
(drop_N125/drop_N50 medyanı, kaynak: `gain_multiplier_scale_*.json`)
scale_1 d1 **9,47×** · d2 **5,04×** · d3 **3,50×** · d4 **3,03×**;
scale_5 d1 **16,82×** · d2 **9,16×** · d3 **7,08×** · d4 **5,51×**.
Oran her iki ölçekte de ~3,1× (d1/d4). N50 verimi bunu yakalayamıyor.

### Bugünkü seçim kuralı

1. **Sağlık kapısı (sert eleme):** kaydedilmiş verdict'ler --
   `broken.identity_fail` / `features.identity_pass`,
   `broken.dead_gradient`, `broken.loss_spike`,
   `recovery.island_alive_ok`, `recovery.excess_ok`.
2. **Sıralama: HAM DROP** (`loss_drop_vs_base_last_window`).
   Parametreye bölmek scale_5'te sıralamayı bozuyor.
3. Merdiveni **gerçekten koş** (50 -> en iyi 10'u 125 -> en iyi 3'ü 400);
   uzak ufka ekstrapolasyon yapma. İlk basamak 9M'de 125'e çekilmeli.

Hazır kompozit `analyze_dataset.py: composite_scores()`
(`z(per_mparam) + 0.5·z(improvement_acceleration) +
0.3·island_grad_alive_ratio − 0.5·z(max_loss_spike)`) merdiven tahmininde
ham drop'u **geçmiyor**: scale_5 +0,822/+0,804 vs ham +0,905/+0,919
(karışık kohort). scale_1'de +0,387…+0,548 vs ham +0,405…+0,545.

### ⭐ AÇIK SORU: ölçekten BAĞIMSIZ sıralama

Veri birden çok ölçekte (`scale_1`, `scale_5`, `scale_10`) **tam da bu
yüzden** toplandı: gerçek eğitimde 9M'de de 28,7M'de de büyütmeyeceğiz;
tahmincinin/sıralamanın ölçekten bağımsız olması gerekiyor. Henüz
ölçülmedi: tek bir metrik değil, **33+ prob metriğinin tamamı** kullanılıp
bir ölçekte eğitilip diğerinde test edilirse transfer var mı? Bu ölçülmeden
"şu ölçekte çalışmıyor" demek eksik bir iddiadır.

## ⛔ HAZIR ANALİZ SCRIPT'İ VAR -- amele gibi yeniden yazma

Kampanya verisini analiz etmek için **zaten yazılmış** script:

    experiments/growth_surrogate/2026-07-06-probe-discrimination/code/analyze_dataset.py

Veriye bakman istendiğinde ÖNCE bunu çalıştır. Eksik bir istatistik varsa
**bu script'e EKLE** -- scratchpad'e tek kullanımlık yeni script yazma.
Aynı analizi her seferinde sıfırdan yazmak tekrarlanan bir hata.

## Other standing rules

- See the auto-memory index at the path in the system prompt for the full
  set of feedback/project rules (Turkish responses, GPU-mandatory tests,
  the naming-gate banned-token list enforced by `scripts/check_naming.py`,
  experiment-folder convention, fill-VRAM mandate, etc.). Those memories
  are authoritative.
- Master plan: `PLAN_EVOLUTIONAI_REBUILD.md`. Current focus: Faz 10 (see
  `docs/plans/2026-06-29-faz10-campaign-plan.md`).
