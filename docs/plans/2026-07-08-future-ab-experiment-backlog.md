# Future A/B Experiment Backlog (2026-07-08)

## Status

This is the central parking lot for forward-looking architecture ideas that are
interesting enough to preserve, but not allowed to leak into the active training
path without a measured experiment.

The active near-term path remains:

```text
finish current real-corpus GFA-family gate
-> preserve the result as an audit record
-> continue the growth-surrogate / scale-transfer work
-> promote only mechanisms that clear a pre-registered A/B gate
```

Rules for this backlog:

- No idea here is an implementation order by itself.
- Every idea must enter through `experiments/` first.
- A synthetic task can kill a broken mechanism, but it cannot promote one.
- Real-corpus loss, slope, cost, and regression gates are the promotion path.
- Function-preserving starts are preferred: a new mechanism should begin as an
  exact or near-exact baseline and learn to use its extra path.
- If an idea needs a larger model to be meaningful, record that instead of
  forcing it into the current scale.

## Current Active Gate

### Phase / Memory Attention Family

**Status:** CLOSED 2026-07-09 -- gate ran, NO arm promoted, all parked.

Measured verdict (5 seeds x 2000 steps, 16.38M real tokens/arm, pre-registered
rule; full numbers in the experiment's `findings.md`):

- best arm overall was `softmax_wide` (plain capacity) -- the Parameter Illusion
  reproduced on real corpus;
- `hopfield_m256` lost to its capacity-matched control with a paired CI excluding
  zero (-0.0173, [-0.0314, -0.0031]) -> parked; M-sweeps NOT authorized (the loss
  was at matched capacity, not a capacity shortage);
- `hybrid_phase_bias` tied (CI spans 0, signs 3/5) at 0.75x speed even though its
  alpha knob grew to ~0.033 -> parked as an interesting negative; lr caveat
  recorded (phase params shared the fair lr; a tie is a method result);
- `complex_phase` was worse on 4/5 seeds -> together with the 2026-07-08 strict
  parity study, the replacement family is retired.

Live experiment:

```text
experiments/geometrodynamic_attention/2026-07-09-phase-memory-ablation/
```

Purpose:

- close the last serious GFA-family question under real-corpus supervision,
- distinguish "replace Softmax" from "add phase or memory as a low-risk branch",
- avoid promoting a toy-task-only win.

Arms currently being tested:

- `softmax`,
- `softmax_wide`,
- `complex_phase`,
- `hybrid_phase_bias`,
- `hopfield_m256`.

Promotion gate:

- same deterministic real-corpus batch plan,
- same token budget,
- matched or explicitly controlled capacity,
- no NaN / instability,
- acceptable speed and VRAM,
- end-of-run validation loss or pre-registered slope metric improves consistently
  across the shared seeds.

Expected interpretation:

- If `complex_phase` fails, park GFA as a replacement attention.
- If `hybrid_phase_bias` wins with small overhead, keep phase only as an optional
  Softmax-compatible bias family.
- If `hopfield_m256` wins, treat Hopfield as a memory branch candidate, not as a
  full attention replacement.

## Priority Queue

### P1 -- Gated Kalman-Style Memory vs Current SSM / Mamba Legos

**Why it matters:** the project already has Mamba / Mamba2 / recurrent-memory
families. A Kalman-style or online-ridge memory layer directly tests whether a
state path that tracks uncertainty beats a fading-memory SSM at the same cost.

Design direction:

```text
current SSM / Mamba candidate
vs gated-delta baseline
vs simplified Gated-Kalman / online-ridge memory candidate
```

The first implementation should be conservative. Do not copy classical Kalman
equations naively into bf16; the relevant research direction explicitly warns
that low-precision Kalman updates can be unstable. Prefer a simplified,
bounded, gated, diagonal-or-low-rank uncertainty path first.

Minimum A/B:

- run in the experiment lane,
- use real-corpus micro-LM,
- compare at equal tokens and measured cost,
- include a long-recall / repeated-key task only as a diagnostic,
- compare against Mamba2 or the current best SSM lego, not only Softmax.

Readouts:

- validation loss and loss slope,
- long-recall accuracy,
- state / uncertainty statistics,
- tokens per second,
- peak VRAM,
- NaN / divergence count.

Promotion target:

- future memory/SSM lego family if it beats the current SSM path on real corpus
  or long-recall at acceptable cost.

### P1 -- Softmax + One-Step Belief Propagation Refinement

**Why it matters:** this is a low-risk way to test the belief-propagation idea
without replacing the whole attention mechanism.

Design direction:

```text
attention weights
-> one lightweight message-refinement step over the attention graph
-> refined weights or refined values
```

Preferred start:

```text
output = softmax_attention + lambda * bp_refinement
lambda init = 0
```

This makes the mechanism function-preserving at step 0. If the refinement is
useful, `lambda` should move away from zero; if not, the model can ignore it.

Minimum A/B:

- `softmax`,
- `softmax_wide` capacity control if refinement adds meaningful parameters,
- `softmax_plus_bp_refine_t1`,
- optional `t2` only if `t1` shows signal.

Readouts:

- real-corpus validation loss and slope,
- attention entropy,
- global token dependency / multi-hop contribution proxy,
- learned `lambda`,
- speed and VRAM.

Promotion target:

- optional attention refinement candidate for a small subset of layers.

**Status (2026-07-09):** COMPLETED at 15M parameters, sequence length 1024,
61.44M real tokens per arm, and three seeds. Fixed `bp_refine_t1` was parked.
Content-adaptive `bp_adaptive_t4` beat equal-parameter softmax on all seeds
(paired mean loss advantage `+0.0121`) and passed the pre-registered experiment
gate, but the compute-matched wide control remained better on average. The
adaptive arm is promoted only to a project-native follow-up, not production.
See `experiments/attention_refinement/2026-07-09-bp-one-step/findings.md`.

### P2 -- Complexity-Adaptive Refinement Depth (user idea, 2026-07-09)

**Why it matters:** a FIXED number of refinement hops spends the extra compute on
easy text where softmax already saturates; the theoretical payoff of multi-hop
reads lives in complex inputs. Let the model CHOOSE the depth per input instead.

Design direction:

```text
t = f(input)  (e.g. a cheap learned gate on the window / per-token halting score)
out = W V + sum_{i<=t} lambda_i * W^{i+1} V
```

Falsifiable A/B: adaptive-depth vs fixed-t1 vs softmax_wide at matched AVERAGE
compute, on real corpus, with the difficulty-stratified per-window readout showing
WHERE the depth is spent. Only worth running if the fixed-depth bp-one-step gate
shows any signal (general or hard condition); otherwise the family is parked.

### P2 -- Code-Structural Factor Bias

**Why it matters:** code has cheap structural signals that a generic language
model must otherwise learn statistically: identifier reuse, scope, indentation,
definition/use distance, bracket region, and local block membership.

Design direction:

```text
attention_logits = qk_logits + beta * structural_factor_bias
beta init = 0
```

Candidate factors:

- same identifier span or repeated identifier hash,
- same indentation / block region,
- bracket-scope compatibility,
- definition-use distance proxy,
- same line / nearby line / same function-window bin.

Minimum A/B:

- pure Softmax,
- Softmax plus one structural factor at a time,
- Softmax plus a small learned mixture of factors only after single-factor
  readouts are clean.

Readouts:

- real code-heavy corpus validation loss,
- syntax / bracket diagnostic tasks,
- identifier-copy or definition-use retrieval diagnostics,
- learned factor weights,
- regression anchor drift.

Promotion target:

- a lightweight code-bias attention option, never a mandatory global rule until
  it beats anchors.

### P2 -- Adaptive Exit-Gate Refinement

**Why it matters:** Phase 9c implemented safe fixed recurrence, not true dynamic
halting. The original idea was stronger: loop inside a Lego until the output is
good enough.

Minimum A/B:

1. load a saturated base,
2. enable fixed recurrent refinement with zero-initialized blending,
3. verify insertion is loss-neutral,
4. sweep manual blend values without training,
5. freeze the base and train only exit-gate / blend parameters briefly.

Readouts:

- loss delta,
- average effective iterations,
- blend / halt statistics,
- extra step time,
- regression anchor drift.

Promotion target:

- only after the fixed-gate probe shows signal: a true adaptive halting gate
  with hard `max_iters`, compute penalty, and predictor-visible telemetry.

**Status (2026-07-09):** the saturated-checkpoint transplant path is PARKED.
The learned gate stayed closed over 50M tokens, and a policy-free forced ramp
then produced a monotonic validation collapse from `3.2549` to `5.3861` as the
second pass reached full strength. The surviving hypothesis is narrower:
train recurrence and its policy from initialization so the representation and
shared-weight transition can co-adapt. That requires a new controlled
from-scratch experiment; it is not a production default.

### P2 -- Scale Transfer And Small-Scale Data Factory

**Why it matters:** small models can produce cheap labels, but only if their
rankings transfer back to the real base.

Minimum A/B:

- train / probe at scale 1 or another numeric scale,
- fit a predictor on small-scale labels,
- ask it for top candidates,
- verify those candidates against random on the real reference scale.

Gate:

- small-scale top-k must beat random on the real base at N=50/N=200 probes.
- If not, small-scale data remains analysis-only.

Promotion target:

- small-scale data factory for candidate priors, not direct commit decisions.

### P2 -- Net2Wider / Horizontal Growth

**Why it matters:** append-Lego growth is the current path, but some bottlenecks
may be width-limited rather than depth-limited.

Minimum A/B:

- function-preserving width expansion of a selected block,
- same-cost append-Lego baseline,
- same token budget,
- zero or near-zero insertion loss jump.

Readouts:

- `pre_expand_output ~= post_expand_output`,
- loss jump,
- improvement per added parameter,
- step-time and VRAM,
- optimizer-state policy.

Promotion target:

- a separate candidate family for the growth predictor.

### P3 -- Multi-Scale / Renormalization Pyramid

**Why it matters:** code has multiple natural scales: token, line, block,
function, and file. A learned scale selector could let heads decide which level
of summary to read.

Minimum A/B:

- baseline Softmax,
- pooled K/V at one coarse scale,
- learned mixture over token and coarse scale,
- only then a deeper pyramid.

Readouts:

- real-corpus validation loss,
- long-context code retrieval diagnostics,
- routing weights by layer/head,
- speed and memory overhead.

Promotion target:

- long-context / code-structure candidate, not near-term core attention.

### P3 -- Auxiliary Domain Heads And Learned Fusion

**Why it matters:** domain heads may expose useful diagnostics or later fusion,
but decoding-time fusion can disturb calibration.

Safe staging:

1. auxiliary diagnostic heads only,
2. frozen auxiliary heads with no decoding authority,
3. learned fusion probe on held-out data,
4. decoding-time fusion only if calibration gates pass.

Fusion should treat head outputs as a sequence of sources, not as a fixed-size
projection that breaks when a head is added.

### P3 -- Circadian Adapter / Consolidation Loop

**Why it matters:** temporary day-phase adapters and night-phase replay could
turn hard interaction traces into durable capability without immediately
poisoning persistent weights.

Minimum A/B:

- volatile adapter learns from hard cases,
- filtered replay / consolidation tries to distill only validated traces,
- regression anchors decide acceptance.

Gate:

- no persistent write from raw interaction logs,
- rollbackable memory checkpoints,
- poisoning checks,
- anchor drift checks.

Promotion target:

- future Memory Cortex / consolidation system after growth is already reliable.

## Deferred Brain-Organ Directions

### Internal Memory Cortex

Saved direction:

```text
neocortex backbone
-> learned read/write gates
-> bounded internal memory shards
-> offline consolidation
```

Candidate shard mechanisms:

- Mamba / SSM shards,
- TTT-style fast-weight shards,
- Modern Hopfield / attractor shards,
- sparse memory layers,
- HyperLoRA memory.

Near-term rule:

- only run tiny mechanism checks at the current scale;
- do not mistake a tiny check for evidence that always-on memory is ready.

Activation gate:

- generational growth works,
- at least one grown generation improves cleanly,
- predictor/cascade has real labeled data,
- evals exist for recall, update, poisoning, contradiction repair, and
  consolidation.

### Latent Recurrent Reasoning

Saved direction:

```text
hidden state -> recurrent / memory update -> hidden state
decoded answer only after latent dynamics shaped the distribution
```

Do not rely on visible reasoning tags as the main compute mechanism. This
belongs after internal memory and regression gates exist.

## Parked High-Risk Ideas

These are preserved so they are not forgotten, but they should not receive GPU
time before the P1/P2 queue has produced clear outcomes.

### Hyperbolic / Poincare Attention

Potential value:

- hierarchical code and AST-like structure may embed naturally in hyperbolic
  geometry.

Reason to park:

- unclear implementation path,
- likely numerical and kernel overhead,
- must beat simpler structural-bias and multi-scale tests first.

Minimum future test:

- code-structure retrieval at matched parameters against Softmax plus structural
  factor bias.

### Wasserstein / Optimal Transport Attention

Potential value:

- token meanings represented as distributions instead of points.

Reason to park:

- heavy compute,
- high implementation risk,
- unclear advantage over simpler memory / factor-bias tests.

Minimum future test:

- small distributional attention on a synonym / syntax-noise robustness task.

### Koopman-Style High-Dimensional Dynamics

Potential value:

- nonlinear sequence dynamics linearized in a richer basis.

Reason to park:

- too abstract for the current project stage,
- likely expensive,
- no near-term integration path.

Minimum future test:

- only after simpler state-space / Kalman memory tests establish a state-dynamics
  win.

### Persistent Homology / Topological Attention

Potential value:

- cyclic code dependencies and import loops are topological rather than purely
  geometric.

Reason to park:

- forward-pass topology computation is likely impractical on the current GPU,
- better suited for offline analysis or data-feature extraction than core
  attention.

Minimum future test:

- offline topological features as dataset annotations, not per-token online
  attention.

## Retired Or Negative-Until-Proven Families

### Distance / Cosine GFA As A Softmax Replacement

Current status:

- strict parity tests did not show a reliable advantage,
- training was substantially slower,
- memory use was worse,
- attention was structurally softer than Softmax.

Allowed future use:

- the 2026-07-09 real-corpus phase/memory gate CLOSED with no win for any derived
  variant, so there is currently no allowed promotion path; a future attempt must
  open a NEW pre-registered experiment (e.g. phase-specific lr) and beat the
  `softmax_wide` capacity control.

Not allowed:

- do not promote distance/cos GFA as a direct attention replacement based on toy
  tasks.

### Predictor-Free Search Revival

Current status:

- old tournament / signal-driven search is a NO-GO.

Allowed future use:

- A/B harness and paired-CI machinery remain useful.

Not allowed:

- do not rebuild live mutation tournaments that bypass deterministic safety
  filters, real probes, and logged predictor/cascade gates.

## Backlog Ordering

Recommended order after the active GFA-family real-corpus gate closes:

1. Record the GFA-family verdict exactly as measured.
2. If no GFA-family arm promotes, park GFA replacement work.
3. Run Gated-Kalman-style memory vs current SSM / Mamba candidates.
4. Run Softmax plus one-step BP refinement.
5. Run code-structural factor bias.
6. Run adaptive exit-gate refinement only as a diagnostic on a saturated base.
7. Run small-scale transfer only through real-base verification.
8. Revisit Net2Wider / horizontal growth as a separate candidate family.
9. Defer Memory Cortex, circadian consolidation, fusion heads, multi-scale
   pyramids, and latent reasoning until the growth loop has clean wins.
10. Keep hyperbolic, Wasserstein, Koopman, and topology ideas parked until a
    simpler mechanism in the same family earns the next experiment.

## Source Notes

This backlog consolidates ideas previously scattered across:

- `docs/plans/2026-07-06-generational-growth-campaign-plan.md`,
- `docs/plans/2026-07-06-memory-cortex-deferred-plan.md`,
- `docs/plans/2026-07-07-scale-profile-and-future-organ-roadmap.md`,
- the active GFA-family experiment protocol,
- external-agent brainstorming around Kalman memory, belief propagation,
  renormalization, Hopfield memory, and geometry-based attention.

If a new idea appears in conversation, add it here first with a falsifiable A/B
shape before creating another plan file.

## Ek (2026-07-21): GDA / GDLA (Motif Technologies) degerlendirmesi

Kaynaklar: arXiv 2510.06949 (Grouped Differential Attention), arXiv
2511.07464 (Motif-2 12.7B), HF Motif-3-Beta (GDLA). Uc bilesen, bizim
rejimde ayri ayri degerlendirildi:

- Differential (gurultu iptali): HAVUZDA ZATEN VAR ve kendi verimiz
  aleyhine — base baglama deneyi NO-GO (seq<=256'da softmax'i gecemedi;
  genesis tasarim notu) ve fabrika verisinde differential ust-ceyrek
  payi en dusuklerden. Gurultu problemi uzun baglamda buyur; 256
  token'da getiri yok. Simdi urun hattina GIRMEZ.
- Grouped / dengesiz baslik (3:1, 4:1): differential kazanmadikca tek
  basina anlamsiz; ANCAK makaledeki "group-differentiated growth"
  (buyurken yalniz sinyal basliklarini kopyala) bizim NASIL-buyut
  arastirmamiza dokunan ozgun bir fikir — genislik-buyume ailesi
  yeniden acilirsa (madde 8) birlikte degerlendir.
- Latent KV sikistirma (MLA tarzi): cikarim/uzun-baglam bellek
  optimizasyonu; 256 token + <100M parametrede KV cache onemsiz.
  Seq-len uzatma fazinda (SkyLadder plani) P1 aday olarak yeniden ele
  al.

Ucuz test sekli (istenirse): uretici havuzuna dengesiz `gda` varyanti
eklemek (GENERATOR_VERSION bump; kosan nesil bittikten sonra, scale-2
kampanyasiyla birlikte) — fabrika bedavaya olcer, tahminci verisine
cesitlilik katar. Vendor iddialari (%100 needle, %70 KV dususu) 314B
MoE + 256K rejiminden; bizim rejime transferi kanitsizdir.

## Ek (2026-07-21b): 32-64K hedef-baglam mercegi + Liquid AI (LNN/CfC/LFM2)

DUZELTME (kullanici): fikirler 256-token bugunuyle degil, hedef 32-64K
baglam pencereleriyle de puanlanir. Bu merceğe gore bir onceki GDLA
kaydi guncellenir:

- differential NO-GO'su SADECE seq<=256 kapsaminda gecerlidir; seq-uzatma
  fazinda uzun-baglam yeniden-testi mesrudur (gurultu problemi uzun
  baglamda buyur).
- latent-KV sikistirma (MLA/GDLA tarzi) seq-uzatma fazinda P1'dir; 32-64K
  pencerede 4 softmax katmaninin KV yuku gercek maliyet olur.
- Base'in "yalniz 4 softmax katmani + gerisi lineer-bellek" tasarimi bu
  hedefe zaten hizalidir; uzatma fazinin ana kaldiraci budur.

Liquid AI degerlendirmesi (LNN / CfC / LFM ailesi; MIT spinoff, AMD
Ventures ~250M$):

- Cekirdek "liquid" numara = girdiye bagli zaman-sabiti/sonum dinamigi.
  Bu ihtiyacin GPU-dostu endustriyel hali havuzumuzda ZATEN VAR:
  mamba2 (secici durum/delta) ve gdn (kapili delta kurali) ayni fikir
  soyunun torunlari; O(1)-bellek vaadi bunlarda temsil ediliyor.
  "Cikarimda agirliklar degisir" pazarlama dili: degisen agirlik degil,
  girdiye bagli kapilama — mamba/gdn de bunu yapar.
- ODE/CfC bloklarinin LM gorevinde mamba2/gdn'ye ustunlugune dair
  bagimsiz kanit yok; pur-torch verimli CfC yazmak emek ister. CfC
  lego varyanti = dusuk oncelikli challenger (istenirse scale-2
  GENERATOR_VERSION artisiyla).
- ASIL alinabilecek ders: LFM2 kucuk-model rejiminde agirlikla
  "kapili KISA KONVOLUSYON + az attention" hibritiyle kazaniyor.
  Havuzumuzda kisa-konv ekseni YOK — ucuz, kucuk olcekte kanitli bir
  challenger adayi: `gated_short_conv` lego ekseni (gda ile ayni
  GENERATOR_VERSION artisinda dusunulebilir). Iki-satir kurali:
  bugunku rejimde guclu aday; 32-64K rejiminde de lineer-bellek oldugu
  icin uyumlu.

## Ek (2026-07-21c): mamba3 havuzda, mamba3_mimo olcum-kapili parkta

arXiv 2603.15569 iki varyant olarak entegre edildi (kullanici karari:
"iki versiyon ayri ayri, sistem karar versin" + hiz kaygisi uzerine
olcum-kapisi):

- `mamba3` (SISO; trapez ayriklastirma + veri-bagimli doner durum):
  GENERATOR_VERSION 3 ile HAVUZDA. Mikro-benchmark (b32 s256 dim192,
  fwd+bwd, RTX 5060 Ti): 8.96 ms = mamba2'nin 1.64 kati -> kabul.
- `mamba3_mimo` (rank-4 MIMO): registry'de kayitli, testleri yesil,
  HAVUZ DISI. Ayni benchmark: 31.2 ms = mamba2'nin 5.71 kati -> "<= 2x
  mamba2" kapisini gecemedi. MIMO'nun getirisi decode-ani aritmetik
  yogunlugu (pure-torch egitim probunda gozlemlenemez); dogru yeniden
  degerlendirme ani: (a) fused mamba3 cekirdegi ciktiginda veya biz
  yazdigimizda, (b) 3-4B urun modelinin SERVIS asamasinda. O gune kadar
  havuza sokmak hem nesil suresini sisirir hem tahminciye yanli-aleyhte
  kalite verisi yazdirir.
- Dogrulama: tests/unit/model/test_mamba3_ssd.py — iki varyant da
  adim-adim referansla element esitligi, lam->1 & theta->0 Euler
  indirgemesi, nedensellik, registry+CUDA. Birim 815/815, fabrika
  sozlesmeleri GREEN.
- Kosan fabrika sureci eski kodu (GENERATOR_VERSION 2) bellekte tutar;
  mamba3 orneklemesi kullanicinin durdur/yeniden-baslat aninda (olcek
  gecisiyle birlikte) baslar. catalog_hash yeni kayitlarla degisir —
  beklenen davranis (drift kontrolu yeni kampanyada yeni hash gorur).

## Ek (2026-07-21d): mamba3 hiz muhasebesi + yari-durum varyanti

Dis-AI karsilastirmasi uzerine kayit: makalenin %6/%23 hiz kazanimlari
1.5B/16K DECODE + natif (halka acik olmayan) cekirdek olcumleri; egitim
hizini makale de "karsilastirilabilir" diye verir. Bizim 1.07x (egitim,
fused mamba2 cekirdegi x2 cagri - konv tasarrufu + dondurme maliyeti)
bununla tutarli; atlanmis bir sey yok (fused-vs-saf esitlik testli).
Izlenecek firsat: "yari durumla ayni kalite" iddiasi -> fabrika
mamba3@64 kalite paritesini gosterirse `d_state=32` yari-durum varyanti
(hem mamba2'den hizli hem es-kaliteli olmali). Natif tek-gecis mamba3
cekirdegi decode kazanclariyla birlikte SERVIS asamasinin isi (MIMO ile
ayni sepet).
