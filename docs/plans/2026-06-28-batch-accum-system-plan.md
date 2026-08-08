# Plan: a proper batch + gradient-accumulation system (2026-06-28)

Reopens audit item H2/D2 (grad_accum was deleted as a phantom field). The user
wants it back -- but as a REAL system, not a raw knob: as the model grows, the
VRAM-fitting micro-batch shrinks, so tokens-per-step would drift unless we hold
the EFFECTIVE batch stable with accumulation.

## The problem this solves
Filling VRAM at each growth stage means: small model -> big micro-batch fits;
grown model -> smaller micro-batch fits. With a fixed micro-batch the
tokens-per-step (and therefore the gradient-noise scale / effective LR regime)
would DRIFT across the run -- and worse, it would shrink as the model grows
(the opposite of the beneficial "increase batch over time" recipe), coupling
badly with a fixed LR. That drift also confounds any growth A/B (was it the
growth or the batch change?).

## The design (one sentence)
Pick a TARGET effective batch (tokens-per-step). At each stage, fill VRAM with
the largest micro-batch that fits (`find_max_batch` on the CURRENT model), then
set `accum_steps = ceil(target_tokens / (micro_batch * seq_len))` so the
effective batch -- hence tokens-per-step, gradient-noise scale, effective LR --
stays at or above the target even as the micro-batch shrinks with growth.
Accumulate grads over `accum_steps` micro-batches, then clip + step + zero once.

Default behaviour (the conservative, clean choice): effective batch is STABLE.
The "variable batch as a regularizer" hypothesis the user raised is NOT baked
in -- it is left as a future A/B (stable-effective vs VRAM-fill-variable), so
we never silently confound a growth result with a batch-size artefact.

Standing rules per commit: real-flow tests (no new mocks), 4 gates green
(`pytest -q`, `lint-imports`, `check_naming.py`, `--strict-markers`),
GPU-verified where it touches CUDA, explicit `git add`, one logical commit per
phase.

---

## Phase A0 -- loss accounting contract (must land before accumulation)
**Why this exists:** exact gradient accumulation is a loss-accounting problem
before it is a loop problem. `LossOutput` currently carries `scalar_tensor`,
`scalar`, `per_token`, and `extras`, but NOT the non-ignored token count. That
is enough for telemetry, not enough for exact token-weighted accumulation when
micro-batches contain different numbers of valid targets.

**Change:**
- Extend `LossOutput` with an explicit `token_count: int` field, defaulting to
  1 for backwards-compatible non-token losses.
- `CrossEntropyLoss` default path sets `token_count = int((targets !=
  ignore_index).sum())`. Do not clamp the exposed field; all-ignored batches
  must report `token_count == 0`. Use a local safe denominator only inside the
  loss implementation when needed.
- Expose enough information for accumulation to recover the **sum** loss:
  `sum_loss_tensor = scalar_tensor * token_count` for mean-reduction CE.
  Do not rely on `float(out.scalar)` for gradients.
- `LossOutput.extras` remains auxiliary; token count is first-class, not an
  ad-hoc key.

**perf_fast / Liger rule:** the fused Liger branch currently returns a mean
scalar. That can still be exact for accumulation IF the branch also reports the
same non-ignored denominator used by the mean: compute
`token_count = int((target_flat != ignore_index).sum())` beside the fused call,
then backward `scalar_tensor * token_count`. This preserves the fused no-logits
VRAM win; a `sum` / `none` Liger path is not required unless the equivalence
test proves the mean denominator does not match. If exact equivalence cannot be
proven, reject `perf_fast=True and accum_steps>1` with a clear error instead of
silently running an approximate accumulation.

**Gate:**
- Unit tests for `LossOutput.token_count` on normal CE, all-ignored CE, and
  mixed `ignore_index=-100` targets.
- A regression test that the default CE scalar still matches the prior mean
  value for callers that only read `out.scalar`.
- A perf_fast-specific test that either proves exact token-weighted equivalence
  OR proves the loop refuses `accum_steps > 1` with a clear error.

**Risk:** low-medium -- value-object contract change, but it makes the later
loop change auditable instead of implicit.

## Phase A -- core accumulation in TrainLoopImpl (static, the load-bearing math)
**Change:** `TrainLoopImpl` gains `accum_steps: int = 1` (default = today's
behaviour -> all existing tests unchanged). Split `_step` into:
- `_micro_step(batch)`: forward + loss + backward. NO optimizer.step /
  zero_grad. Returns the micro loss + its non-ignored token count.
- the effective step: zero_grad once, run `accum_steps` micro-steps (each
  drawing its own batch from the corpus), then, if the window is clean,
  grad-clip once + optimizer.step once. The reported per-step loss =
  TOKEN-WEIGHTED mean over the accum window (the growth detectors consume this
  curve, so it must be the window mean, not the last micro loss).
- LR schedule advances per EFFECTIVE step (one optimizer.step), not per
  micro-batch. Profiler/watchdog measure one effective step. Non-finite guard
  handling is window-level for accumulation: it must discard a poisoned window
  without paying an unconditional CPU sync per micro-step in the long-run path.
- Add an explicit `set_accum_steps(accum_steps: int)` or equivalent small setter
  on the loop implementation for Phase C. Validate `accum_steps >= 1`.

**HIGH / load-bearing -- token-weighted accumulation, NOT naive `1/accum`.**
`(1/accum)*sum(L_i)` equals the true full-batch mean ONLY if every micro-batch
has the same number of non-ignored tokens. `losses.py` masks
`ignore_index=-100`; future packed/padded paths may have unequal valid-token
counts even if the current `MemmapCorpus` is fully dense. Therefore the loop
must implement the general exact path:
1. For every micro-batch, compute a mean loss and `token_count`.
2. Backward `scalar_tensor * token_count` (sum-equivalent), accumulating raw
   summed gradients.
3. Track `total_tokens += token_count`.
4. After all micros, divide every accumulated `.grad` by `total_tokens`.
5. If the window is clean, clip once and `optimizer.step()` once; always finish
   with `zero_grad(set_to_none=True)` once.
6. Report `total_loss / total_tokens` as the effective-step loss.

If a micro-batch has `token_count == 0`, it contributes no gradient and no
tokens. If every micro in the window has zero valid tokens, discard the whole
effective step (zero grads, no optimizer step, report a guarded 0.0 with a
warning). This keeps the contract safe for future packed data.

**NaN / guard contract:** if any micro trips the guard or returns a non-finite
loss, discard the whole effective step: `zero_grad(set_to_none=True)`, no clip,
no optimizer step, reported loss `0.0`, and a warning. Do not half-apply a
partially accumulated window.

**Guard result must be observable by the loop.** The current `clip()` contract
returns a float and may zero non-finite gradients, but the train loop cannot
distinguish "non-finite gradients were neutralized" from a legitimate zero norm.
For accumulation, the loop must be able to skip `optimizer.step()` entirely on a
poisoned window. Either extend the guard contract with a small result object
(for example `ClipResult(total_norm, nonfinite_found)`) or add an explicit
`has_nonfinite_grad(params)` pre-step check. Do not rely on "zero grads then
optimizer.step()" as equivalent to "no step"; decoupled weight decay / optimizer
state updates can make those different.

**Sync budget (default = performance-first):** avoid adding a CPU `.item()`
synchronization per micro-step in the long-run path. The default for the
first landing of Phase A is the performance-first path. Implementation
contract:

- Per-micro `.item()` / CPU sync YOK.
- Accum window içinde device-side nonfinite flag biriktirilir VEYA
  pre-step observable guard sonucu kullanılır (GradGuard contract extension,
  yukarıdaki "Guard result must be observable by the loop" maddesinin
  somutlaşmış hali).
- Effective step sonunda en fazla 1 karar noktası (sync) olur.
- `accum_steps == 1` davranışı bugünkü gibi korunur (per-micro `check_forward`
  zaten tek sync — değişiklik yok).
- **Performans iddiası ölçülmeden kapanmaz:** profiler ile `accum_steps =
  1, 2, 4, 8` ölçülür, throughput delta kayıt altına alınır. "Kazanç var"
  iddiası bu ölçüm olmadan kabul edilmez.
- **Güvenlik invariant'ı (ölçümden bağımsız, hard gate):** poisoned window
  testinde `optimizer.step()` çağrı sayısı = 0, `zero_grad(set_to_none=True)`
  en az 1 kez çağrılmış, reported loss = 0.0. Bu invariant profiler'dan
  bağımsız olarak equivalence testinde ispatlanır.

Acceptable alternatives if the performance-first path cannot be made exact:
1. safety-first: keep per-micro `check_forward` only for `accum_steps == 1`,
   and for `accum_steps > 1` rely on the observable pre-step guard result to
   discard the whole window before `optimizer.step()`;
2. partial-fast: device-side predicate for nonfinite grad flag, single
   `.item()` per effective step on the accumulated flag.

Whichever path lands must be measured with the profiler; the test gate below
must assert the poisoned-window path performs no optimizer step.

**Gate (the equivalence test -- load-bearing):** a real-flow test asserting the
accumulated update over `accum_steps` micro-batches equals a SINGLE true
`accum_steps x micro` full-batch step within fp tolerance (same seed, same data,
fresh optimizer). This is THE proof that accumulation == bigger batch. **The
test MUST include a second arm where micro-batches carry DIFFERENT numbers of
`ignore_index` tokens, on the real `ignore_index` loss path** -- a fixed-equal-
shape test passes even with the `1/accum` bug (false confidence). Assert
token-weighted equivalence to the single full-batch step. Plus: loss_curve
length == effective steps; schedule advanced once per effective step; profiler
samples effective steps, not micros; clip called once per effective step;
`optimizer.step()` called once per effective step; `zero_grad(set_to_none=True)`
called once per effective step; poisoned accumulated window calls
`zero_grad(set_to_none=True)` and performs **zero** optimizer steps.
**Risk:** medium -- the per-step semantics (token-weighted scaling, LR cadence,
telemetry cadence) must be exact. The two-arm equivalence test is the safety net.

## Phase B1 -- batch policy helper (pure math, no subprocess coupling)
**Change:** saf math helper + frozen value-object. İki dosya:

- `evolutionai/training/batch_policy.py` — math helper, saf fonksiyonlar
  (CUDA yok, scripts import yok, deterministik).
- `evolutionai/core/types/records.py` (veya yeni `evolutionai/core/types/batch.py`)
  — `BatchPlan` frozen dataclass (value-object, AGENTS.md §1.3 "value-object >
  string" kuralıyla uyumlu). Math helper burada **yalnızca üretici**, kalıcı
  state tutmaz.

**`BatchPlan` (frozen dataclass, 5 alan zorunlu dolu):**
```python
@dataclass(frozen=True)
class BatchPlan:
    micro_batch: int
    accum_steps: int
    seq_len: int
    target_tokens_per_step: int
    effective_tokens: int   # = micro_batch * accum_steps * seq_len
```

`frozen=True` — partial mutation derleme zamanında engellenir. `apply_batch_plan`
her zaman tüm alanları set edilmiş tam bir `BatchPlan` alır.

**Helper functions (`evolutionai/training/batch_policy.py`):**
- `effective_tokens(micro_batch, accum_steps, seq_len) -> int`
- `derive_accum_steps(target_tokens, micro_batch, seq_len) -> int`
- `build_batch_plan(target_tokens, micro_batch, seq_len) -> BatchPlan`

**Apply entry point (composition root, tek giriş noktası):**
`apply_batch_plan(plan: BatchPlan, train_loop, train_corpus, val_corpus,
growth_controller)` — `wiring.build_graph` içinde tanımlı closure. Bu
fonksiyon aşağıdaki 4 update'i senkron yapar:
1. `train_loop.set_accum_steps(plan.accum_steps)`
2. `train_corpus.set_batch_size(plan.micro_batch)` (yeni corpus API,
   default davranış 1:1 back-compat — mevcut `batch_size` set'leme
   constructor'da bir kez yapılıyor; runtime setter eklenir)
3. `val_corpus.set_batch_size(plan.micro_batch)` (eğer tie edilecekse;
   default olarak tie'lı varsayılır — eval corpus train micro-batch'i takip
   eder)
4. `growth_controller._token_batch_fn` closure'ını yeni micro_batch ile
   re-bind et (identity check'in doğru çalışması için)

Bu tek-giriş-noktası, partial update → identity check kırılması riskini
sıfırlar. Implementation'da try/except ile partial rollback mekanizması
da eklenir (Step 4 fail olursa 1-2-3'ün de geri alınması).

**Rules:**
- `accum_steps = max(1, ceil(target_tokens / (micro_batch * seq_len)))`.
  Use `ceil`, not `round`: the effective batch must not silently fall below the
  target. If exact target matching is later desired, that is a separate policy.
- Validate all inputs are positive ints.
- This helper does NOT run `find_max_batch`, import `scripts.*`, or inspect CUDA.
  It is deterministic math only.
- `BatchPlan` field'ları constructor'da zorunlu dolu — `Optional` field YOK
  (değer bilinmiyorsa `derive_*` helper'ı çağırıp üret, dataclass'a None
  geçirme).

**Gate:** unit tests that derivation is minimal while satisfying
`micro * accum * seq_len >= target`; boundary tests for invalid inputs; tests
for exact and non-divisible targets; `BatchPlan` frozen invariant testi
(`__setattr__` raises `FrozenInstanceError`); `apply_batch_plan` entegrasyon
testi (4 consumer senkron update + partial update rollback test).

**Risk:** low -- isolates the policy so the composition root does not parse a
CLI script. `apply_batch_plan` tek giriş noktası sayesinde Phase C'nin
identity-check riski de sıfırlanır.

## Phase B2 -- config + static threading per run
**Change:** `TrainConfig` gains `target_tokens_per_step: int` (baked default,
NO UI knob -- per the no-UI-knobs rule). REINTRODUCE accumulation NOT as a raw
user field but DERIVED at the composition root:
`micro = selected_micro_batch`, `accum = derive_accum_steps(target, micro,
seq_len)`.

**Default target rule:** the default must preserve step-0 behaviour. Set the
default target to the current selected micro-batch times sequence length
(`target_tokens_per_step = batch_size * seq_len`) unless a campaign explicitly
overrides it. With today's script defaults (`batch_size=32`, `seq_len=2048`)
that is `65536`, not `524288`. A larger target is allowed only as an explicit
campaign decision because it changes the effective batch and LR/noise regime at
the very first step.

Wire `accum_steps` through:
`build_train_loop(..., accum_steps=...) -> TrainLoopImpl(accum_steps=...)`.
`train.py` and `grow.py` compute it once at build time from the micro-batch
they are actually going to use. If the current workflow still receives
`--batch-size`, that value is the selected micro-batch. If/when the workflow
uses `find_max_batch`, the probe result becomes the selected micro-batch.

**Important scope rule:** do NOT directly import or shell out to
`scripts/find_max_batch.py` from `wiring.py`. The current finder is a
subprocess-isolated CLI/probing tool; production scripts may call it or consume
its output, but the composition root should receive a micro-batch value and use
the pure batch-policy helper.

**Config cleanup scope:** do NOT bundle unrelated M5 cleanup into the load-bearing
accum commit. `total_steps` and central `amp_dtype` cleanup are separate commits
unless they are mechanically required by this phase. `TrainConfig` is touched
here only for `target_tokens_per_step` and any directly required docs/tests.

**Gate:** unit test that `build_train_loop` threads `accum_steps`; script-level
test or integration test that the selected micro-batch + target derive the
expected accum. Existing training tests with default `accum_steps=1` remain
unchanged. The script checkpoint `extra` must include a `batch_plan` dict:
`micro_batch`, `accum_steps`, `seq_len`, `target_tokens_per_step`, and
`effective_tokens`. On resume, if CLI/config values imply a different plan,
emit a warning and use the freshly derived plan for new steps; strict mismatch
failure can be a later policy.

**Risk:** low-medium -- plumbing plus one config field. The target value is a
real hyperparameter choice. Default recommendation: match the tokens-per-step
of the current single-stage filled batch so step-0 behaviour is unchanged and
growth merely HOLDS it.

## Phase C -- per-growth-stage re-probe (the dynamic part the user wants)
**Change:** after each committed growth (model got bigger -> micro shrinks),
RE-PROBE `find_max_batch` on the grown model and recompute `accum` so the
effective batch stays constant. Integration point: the growth loop, AFTER a
commit, before the next round's training. The controller/wiring exposes a hook
to apply a new `BatchPlan` before the next round.

**Micro-batch rule:** Phase B2 does NOT change `corpus.batch_size`; it only
derives `accum_steps` from the selected micro-batch. Phase C may change the
micro-batch only when the injected re-probe callback returns a new `BatchPlan`.
When that happens, update all batch-size consumers together: the train corpus,
the validation corpus if it is intentionally tied to train micro-batch, and the
identity-check/token-batch configuration used by the growth controller. Never
silently mutate only `train_loop.accum_steps` or only `corpus.batch_size`.

**Design requirement:** the growth controller should not know how to run a GPU
probe. Inject a callback / policy object, e.g.
`on_growth_committed(net) -> BatchPlan | None`, from the composition root or
campaign script. The controller only applies the returned plan to the loop and
corpus. This preserves the composition-root boundary and avoids putting CLI /
CUDA-probe logic into the growth hot path.

**State requirement:** the selected micro-batch and `accum_steps` must be
visible in run metadata/checkpoints/resume state, otherwise a resumed growth run
may continue with a stale effective batch. Extend `RunStateCheckpoint` with a
`batch_plan: BatchPlan` field and restore it into the loop/corpora during growth
resume via the same `apply_batch_plan` entry point.

**Apply entry point (single source of update — see Phase B1):** Phase C'de
callback yeni `BatchPlan` döndürdüğünde, **`apply_batch_plan(plan,
train_loop, train_corpus, val_corpus, growth_controller)`** tek fonksiyonu
çağrılır. Bu fonksiyon composition root'ta (`wiring.build_graph` içinde
closure olarak) tanımlıdır ve §B1'deki 4 update'i senkron yapar (loop
accum_steps, train_corpus batch_size, val_corpus batch_size, growth_controller
token_batch_fn re-bind). Partial update → identity check fail → rollback
senaryosu `apply_batch_plan` içindeki try/except mekanizması ile garanti
altına alınır (Step 4 fail olursa 1-2-3'ün de geri alınması; test ile
kanıtlanır).

**Gate:** a real-flow growth test: grow once, assert the post-grow effective
batch (micro*accum) is within tolerance of the pre-grow effective batch even
though micro shrank (simulate a smaller micro to force accum>1). Assert the
loop actually used the new accum. Add a resume test or metadata test proving
the latest batch plan survives a checkpoint/resume boundary. Add a regression
test that a changed micro-batch does not break the growth identity-check
batch/config agreement.
**Risk:** medium -- touches the growth hot path + adds a per-stage probe
(subprocess, costs seconds per growth event, not per step -- acceptable). Must
not re-probe every step.

## Phase D -- (optional, later) the stable-vs-variable A/B
Not now. Pre-register only: an A/B comparing STABLE effective batch (this
system) vs VRAM-fill VARIABLE batch (no accum, micro = max each stage) on real
data, to test the user's "mixed learning helps generalization" hypothesis. Run
it through `experiments/ab_harness/` (CRN + paired-CI) once the system is in.

---

## Sequencing (relative to the other pending campaign work)
Land batch+accum **Phases A0+A+B1+B2 before** the pending "re-run optimizer A/B
on the real base at WD=0.1", so the A/B runs at the campaign's actual stable
effective batch -- otherwise that A/B gets run twice. Order:

1. A0 -- loss accounting contract.
2. A -- TrainLoop effective-step accumulation.
3. B1 -- pure batch policy helper.
4. B2 -- static config/threading.
5. Validate toy growth with the stable effective batch.
6. Re-run optimizer A/B on the real base at WD=0.1.
7. Phase C alongside the first real grow run.

Do not start with Phase C; dynamic reprobe is only useful once the static
effective-step math is proven.

## Open decisions for the user
- **D-target:** the default `target_tokens_per_step`. Recommendation: set it to
  the tokens-per-step of the selected initial micro-batch (so step-0 is
  unchanged and growth merely HOLDS it), not a new larger number. For today's
  `batch_size=32`, `seq_len=2048` script path, that is `65536`.
- **D-phase-C-now:** do Phase C (dynamic re-probe) in this pass, or land A+B
  (static accum, stable within a stage) first and add C when the real-base
  campaign starts? Recommendation: A+B now (they're the foundation + give a
  stable effective batch), C alongside the first real grow run.
- **D-loss-report:** confirm per-effective-step loss = token-weighted window
  mean (detectors rely on it). Recommendation: yes.
- **D-nan-mid-accum:** if a micro-step hits a forward-NaN mid-accumulation
  (today `_step` returns 0.0 + skips backward, which mid-window would leave a
  partial accumulated grad): skip the bad micro and drop its tokens from the
  denominator, OR discard the whole effective step (zero_grad, no step)?
  Recommendation: discard the whole effective step (simplest, safest -- a NaN
  micro means something is wrong; don't half-apply).
- **D-perf-fast-first:** require exact `perf_fast` accumulation in Phase A, or
  temporarily reject `perf_fast=True and accum_steps>1` until the fused path can
  prove token-weighted equivalence? Recommendation: support it by counting
  non-ignored `target_flat` tokens beside the fused mean and proving
  equivalence. Reject only if the equivalence test fails.
- **D-guard-result:** extend the guard contract now, or add a train-loop-local
  pre-step nonfinite check? Recommendation: extend the contract cleanly enough
  that the loop can skip `optimizer.step()` on poisoned windows.
- **D-phase-C-micro:** may Phase C update corpus micro-batch? Recommendation:
  yes, but only through a returned `BatchPlan` and only if all batch-size
  consumers are updated together.

## What this is NOT
- Not a UI knob (target is a baked default).
- Not per-micro-batch LR or eval changes.
- Not the variable-batch regularizer (that's the future A/B, Phase D).
- Not direct `find_max_batch` imports from `wiring.py`; probing remains a
  campaign/script concern, while batch arithmetic lives in a pure helper.
- Not a silent 8x effective-batch increase at step 0; larger target tokens must
  be an explicit campaign decision.
