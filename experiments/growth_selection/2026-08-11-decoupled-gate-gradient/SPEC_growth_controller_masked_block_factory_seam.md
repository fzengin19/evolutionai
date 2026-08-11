# SPEC: inject an overridable `MaskedBlock` factory into `GrowthControllerImpl` (DI seam, no behavior change)

## 0. Why this SPEC exists

A user-proposed hypothesis for the stuck-gate phenomenon (two councils,
`20260811-090958-council-424` + `20260811-093014-council-917`, converged
on the same "declining marginal contribution" family, C4/C16/C10):
`MaskedBlock.blend()`'s `output = (1-m)*base_out + m*new_out`
(`evolutionai/model/wrappers/base.py:180-181`) uses the SAME scalar `m`
for two DIFFERENT roles -- (a) how much the docked block's output
influences the loss, and (b) how much gradient reaches the docked
block's OWN parameters (chain rule: `∂L/∂new_params = m ·
∂L/∂new_out · ∂new_out/∂params`). A small `m` throttles the Lego's own
learning signal, which can keep its marginal contribution artificially
low, which keeps `m` from growing -- a bootstrapping coupling, not
necessarily a true landscape property. This is a well-known failure
mode in gated-residual/highway architectures.

Testing this needs a `MaskedBlock` subclass that decouples the two
roles (unchanged forward value, independent backward gradient scale
into the `new` branch). Per this project's A/B lane convention (§3.9),
that subclass and the experiment driver live entirely in
`experiments/growth_selection/2026-08-11-decoupled-gate-gradient/code/`,
never in `evolutionai/`. But the ONLY production call site that
constructs a docked block
(`evolutionai/growth/growth_controller.py:891`,
`GrowthControllerImpl._append_lego`) hard-codes the concrete class:

```python
wrapped = MaskedBlock(
    base=IdentityBlock(dim=int(self._net.dim)),
    new=new_block,
    learnable_gate=True,
)
```

**Correction (the original draft's "ONLY production instantiation
site" claim was FALSE, caught by spec-critic):** `MaskedBlock` is also
constructed at `evolutionai/model/network.py:442` (base-block
construction inside `MindNetwork.__init__`'s architecture builder,
`learnable_gate` defaulted `False` -- these are never docked Legos)
and `evolutionai/model/network.py:478` (rebuilding a docked block from
its ARCHITECTURE RECORD on resume/replay, `learnable_gate=True`) and
`evolutionai/mutation/operators/depth_add.py:81` (a DIFFERENT growth
mechanism, the `depth_add` mutation operator, unrelated to Kosu A's
Lego-tournament docking path). None of these three is in scope, and
none should be touched by this SPEC's seam:

- `network.py:442` never runs for a docked Lego (`lego_spec=None`
  branch only).
- `network.py:478`'s replay rebuild MUST always reconstruct the REAL
  production `MaskedBlock`, regardless of what experiment is live in
  the process -- a resumed run has to reproduce the architecture that
  was ACTUALLY committed, not re-apply the current process's
  experimental wrapper choice to history. This SPEC's seam correctly
  does NOT reach this site.
- `depth_add.py:81` is a different operator this experiment does not
  use.

`_append_lego` (`growth_controller.py:891`) remains the correct, and
ONLY, site for a LIVE growth-phase dock -- the precise scope this SPEC
needs. This SPEC adds ONE constructor-injectable factory, mirroring
every other swappable-policy parameter this same constructor already
has (`detector`, `recipe`, `evaluator`, `batch_plan_fn`,
`on_round_end` -- all `Callable | None = None` with a production
default). **This SPEC does not implement or reference the decoupled-
gradient subclass itself** -- that is entirely experiment-lane code,
built and driven separately, after this seam lands.

## 1. Existing pattern this SPEC mirrors (do not invent a new DI shape)

`GrowthControllerImpl.__init__` (`growth_controller.py:181-199`)
already has SIX optional, `Callable`-or-object injectable parameters,
every one `None`-defaulted to the production concrete choice, e.g.:

```python
detector: SaturationDetector | None = None,
...
batch_plan_fn: Callable[[Any], Any] | None = None,
on_round_end: Callable[[int], None] | None = None,
```

This SPEC adds a SEVENTH, in the same style:

```python
masked_block_factory: Callable[..., MaskedBlock] | None = None,
```

## 2. Out of scope for THIS SPEC

- The decoupled-gradient `MaskedBlock` subclass itself (experiment code,
  separate, follow-up work in this same experiment folder's `code/`).
- Any change to `_append_lego`'s OTHER logic (the companion
  `MaskedCross`, registry/topology bookkeeping, `dock_cross_kind`
  resolution -- all untouched, only the ONE `MaskedBlock(...)` call
  changes).

**Correction (verified against the actual caller, not assumed):**
`build_growth_controller` IS in scope, not out of it. `run_kosu_a.py`
(the ONLY driver this experiment will use) constructs its growth
controller via
`evolutionai.orchestration.wiring.build_growth_controller(...)`
(`run_kosu_a.py:2187`), NOT via `GrowthControllerImpl(...)` directly
-- `build_growth_controller` (`wiring.py:601-620`) explicitly lists
every parameter it forwards (no `**kwargs` passthrough), so §3.1's
seam is unreachable from the experiment driver without ALSO threading
it through this factory. §3.3 below adds that.

## 3. Design

### 3.1 `evolutionai/growth/growth_controller.py` -- one new constructor parameter

In `GrowthControllerImpl.__init__` (`growth_controller.py:181-199`),
add, immediately after `on_round_end` (the last existing parameter):

```python
masked_block_factory: Callable[..., MaskedBlock] | None = None,
```

Store it with a production-default fallback, next to where `recipe`
establishes its own default (`growth_controller.py:248`, same style
as `self._recipe = recipe or AlternatingLegoRecipe()`):

```python
# DI seam for the docked block's wrapper class -- production always
# gets None, which resolves to the real MaskedBlock (this line's
# fallback IS the production behavior, not a stub). Experiments that
# need to vary the wrapper's gradient/blend semantics (e.g. testing
# whether decoupling the gate's output-blend role from its
# gradient-scaling role on the new branch changes stuck-gate
# behavior) inject a MaskedBlock subclass here -- never by
# monkeypatching the evolutionai.model.wrappers.base.MaskedBlock
# symbol itself.
self._masked_block_factory = masked_block_factory or MaskedBlock
```

(`MaskedBlock` is already imported in this file -- confirm the import
before assuming; if absent, add it from
`evolutionai.model.wrappers.masked_block`, matching how
`IdentityBlock`/`MaskedCross` are already imported there.)

### 3.2 `_append_lego` -- one call site, no other change

`growth_controller.py:891-895`, replace:

```python
wrapped = MaskedBlock(
    base=IdentityBlock(dim=int(self._net.dim)),
    new=new_block,
    learnable_gate=True,
)
```

with:

```python
wrapped = self._masked_block_factory(
    base=IdentityBlock(dim=int(self._net.dim)),
    new=new_block,
    learnable_gate=True,
)
```

Identical keyword arguments, identical call shape -- the ONLY change
is which callable is invoked. Every line after this in `_append_lego`
(the companion `MaskedCross`, registry bookkeeping, topology cache
resync) is untouched.

**Hard constraint (corrected, spec-critic CRITICAL finding):** a
subclass injected via this factory MUST be an instance of the
CONCRETE `MaskedBlock` class specifically, not merely its `MaskWrapper`
base. Grep-verified: production code checks `isinstance(blk,
MaskedBlock)` (the concrete class) in at least six places --
`network.py:107,385,738,813,852` and `record.py:77` -- every one of
which would SILENTLY skip a `MaskWrapper`-only subclass (e.g.
`step_mask`/`set_mask` calls at `network.py:385,738` would never fire
on it, and axis-tagging at `network.py:852` would misread it as a
plain `Block`). A subclass of `MaskedBlock` itself (`class
Decoupled(MaskedBlock): ...`) satisfies every one of these checks via
normal Python `isinstance` subclass semantics -- this is the ONLY
acceptable shape; a sibling class that merely duplicates
`MaskWrapper`'s interface without inheriting from `MaskedBlock` is
NOT acceptable, regardless of how faithfully it reimplements the
contract. The type hint `Callable[..., MaskedBlock]` (§3.1) already
states this correctly -- do not weaken it to `Callable[..., Any]` or
`Callable[..., MaskWrapper]` "to simplify."

### 3.3 `evolutionai/orchestration/wiring.py` -- thread the seam through `build_growth_controller`

Add the same parameter to `build_growth_controller`'s signature
(`wiring.py:601-619`), in the same position (after `on_round_end`,
the current last parameter):

```python
masked_block_factory: Callable[..., MaskedBlock] | None = None,
```

Forward it verbatim in the `return GrowthControllerImpl(...)` call
(`wiring.py:696` onward -- the call already forwards every other
parameter 1:1, e.g. `batch_plan_fn=batch_plan_fn,
on_round_end=on_round_end,`):

```python
masked_block_factory=masked_block_factory,
```

No default-resolution logic belongs in `wiring.py` for this parameter
-- `None` passes straight through to `GrowthControllerImpl`, which
already does the `masked_block_factory or MaskedBlock` fallback
(§3.1). Do not duplicate that fallback here (`build_growth_controller`
does NOT do this for `batch_plan_fn`/`on_round_end` either -- those
resolve, if at all, inside `GrowthControllerImpl` or are legitimately
`None`-passthrough; match that existing precedent, do not invent a
new one). `MaskedBlock` needs importing into `wiring.py` for the type
hint if not already present -- check first.

### 3.4 `evolutionai/orchestration/wiring.py` -- ALSO thread it through `build_graph`

**Correction, found after §3.3 was drafted:** `run_kosu_a.py` (the
experiment's only driver) does not call `build_growth_controller`
directly either -- it calls the higher-level `build_graph`
(`run_kosu_a.py:2186-2187` imports both; `build_graph` internally
calls `build_growth_controller` at `wiring.py:536-544`, forwarding
`detector`/`recipe`/`evaluator`/`batch_plan_fn`/`on_round_end`
verbatim -- the exact same 1:1-forwarding pattern as §3.3, one layer
up). Without this section the seam is STILL unreachable from
`run_kosu_a.py`.

Add the same parameter to `build_graph`'s signature
(`wiring.py:256-271`), after its existing `evaluator: Evaluator |
None = None` (the current last parameter):

```python
masked_block_factory: Callable[..., MaskedBlock] | None = None,
```

Forward it into the existing `build_growth_controller(...)` call
inside `build_graph`'s body (`wiring.py:536-544`, same 1:1 style as
`detector=detector,`):

```python
masked_block_factory=masked_block_factory,
```

Add one short paragraph to `build_graph`'s docstring, in the same
style as the existing `detector` paragraph (`wiring.py:303-309`:
"injected verbatim into `build_growth_controller` so an experiment
harness can swap the stop policy... IN-PROCESS without polluting the
engine with experiment-control logic") -- this new parameter is the
same shape of seam for the docked block's wrapper class, not a
special case.

This is now a THREE-LAYER passthrough
(`build_graph` → `build_growth_controller` → `GrowthControllerImpl`),
matching the exact depth every other swappable policy on this path
(`detector`, `batch_plan_fn`, `on_round_end`) already has -- not a
deeper or shallower seam than its siblings.

### 3.5 `run_kosu_a.py` -- thread the seam one hop further, to the driver itself

**Correction, found after §3.4 was drafted:** the seam's only intended
consumer is an experiment driver in
`experiments/growth_selection/2026-08-11-decoupled-gate-gradient/code/`,
which needs `KosuADriver` (`experiments/growth_tournament/2026-07-30-
live-tournament/code/run_kosu_a.py`) itself to expose one more
constructor seam and thread it into its OWN `build_graph(...)` call
site (`run_kosu_a.py:2494-2519`) -- otherwise §3.1-3.4 add a seam
nothing outside a hand-written test can reach. `KosuADriver.__init__`
already has this exact pattern for several instance-level DI params
(`corpus_factory`, `batch_plan_apply_fn`, `observed_predicate`, and
the recently-landed `stop_sentinel`) -- add ONE more, at the end of
the existing keyword-only parameter list:

```python
masked_block_factory: Callable[..., MaskedBlock] | None = None,
```

stored as `self._masked_block_factory = masked_block_factory` (no
fallback resolution here -- `None` passes straight through `build_graph`
→ `build_growth_controller` → `GrowthControllerImpl`, which already
resolves the production default per §3.1). Thread it into the existing
`build_graph(...)` call (`run_kosu_a.py:2494-2519`, same 1:1 style as
the existing `batch_plan_fn=self._refit_batch_plan,` / `on_round_end=
self._on_round_end,` lines already there):

```python
masked_block_factory=self._masked_block_factory,
```

`MaskedBlock` needs importing into `run_kosu_a.py` for the type hint
if not already present -- check first (the module docstring already
references `MaskedBlock` in prose at line ~15-20; confirm whether that
implies a real import or just a comment).

This closes the full chain: `KosuADriver.__init__` →
`_build_growth_session`'s `build_graph(...)` call → `build_graph` →
`build_growth_controller` → `GrowthControllerImpl._append_lego`. A
follow-up experiment driver script
(`experiments/growth_selection/2026-08-11-decoupled-gate-gradient/code/
run_kosu_a_decoupled_gradient_debug.py`, NOT part of this SPEC --
written directly by the requester after this lands, mirroring
`run_kosu_a_scale1_debug.py`'s existing shape) will pass
`masked_block_factory=DecoupledGradientMaskedBlock` at construction
time.

## TEST PLAN

### (a) Purpose

Prove the `masked_block_factory` seam is (i) inert by default at
every one of its four layers (`GrowthControllerImpl` →
`build_growth_controller` → `build_graph` → `KosuADriver`), and (ii)
genuinely reaches a REAL docked block when supplied -- not just
stored-but-unused. Two distinct fixture weights are needed for this,
corrected from the original draft's contradiction (spec-critic
CRITICAL finding: `test_batch_plan_fn.py`'s `net=None` fixture cannot
drive `_append_lego`, which dereferences `self._net.dim/.blocks/.
_registry`):

- **Binding-contract tests** (items 1-2, 5-7 below): mirror
  `tests/unit/growth/test_batch_plan_fn.py`'s `net=None` fixture
  EXACTLY (`_make_controller`-style helper) -- these only need to
  prove the constructor STORES and can INVOKE the injected callable,
  never touching `_append_lego`.
- **Real-dock tests** (items 3-4 below): use
  `tests/unit/growth/test_footgun_closure.py`'s `_make_net()` helper
  (a real, CPU-cheap `MindNetwork(dim=32, vocab_size=64, max_seq_len=8,
  n_blocks=2, ...)`, already proven to drive a real
  `GrowthControllerImpl` in that file's `test_per_round_reseed_offset_
  advances_with_round`) -- these need `_append_lego` to genuinely run.

### (b) Named mutations this plan must catch

- Moving `masked_block_factory` resolution INTO `build_graph` or
  `build_growth_controller` (duplicating §3.1's `or MaskedBlock`
  fallback there) -- item 5/6's default-omitted case must still prove
  the REAL `MaskedBlock` is what a driven `_append_lego` produces, not
  merely that `None` was passed through unchanged.
- Swapping `self._masked_block_factory(...)` for a hard-coded
  `MaskedBlock(...)` anywhere along the four-layer chain -- items 3-4
  (real-dock, spy-return-value) are the only items that catch this;
  the binding-contract items alone would NOT (they never call
  `_append_lego`).
- Reordering `_append_lego`'s call so the factory receives different
  kwargs than today's hard-coded call (e.g. a stale `base`, or
  `learnable_gate` dropped) -- item 3's exact-kwargs assertion catches
  this.
- Weakening the type hint from `Callable[..., MaskedBlock]` to
  `Callable[..., Any]`/`MaskWrapper` (§3.2's hard constraint) -- not
  mechanically test-catchable (a type hint has no runtime effect); the
  reviewer must check this by reading the diff, not a test.

### (c) Explicit out of scope for this test plan

- Exercising the DECOUPLED-GRADIENT subclass itself (`Decoupled
  GradientMaskedBlock`) -- that class lives entirely in
  `experiments/growth_selection/2026-08-11-decoupled-gate-gradient/
  code/` and has its OWN test file in that same experiment folder,
  already written and passing (`test_decoupled_masked_block.py`, not
  part of this SPEC's diff).
- A full GPU growth-flow run exercising this seam end-to-end (that is
  the follow-up experiment driver's job, run manually by the
  requester after this SPEC merges -- not a `pytest`-collected test).
- `network.py:442,478` / `depth_add.py:81` (§0's correction) -- none
  of these call sites are touched by this SPEC, so none need a test
  here.

### Test items

1. **Constructor default is `None`, resolves to real `MaskedBlock`
   internally (binding-contract, `net=None`).** Mirror
   `test_batch_plan_fn.py`'s `_make_controller`-style helper; assert
   `hasattr(controller, "_masked_block_factory")` and
   `controller._masked_block_factory is MaskedBlock` (the resolved
   attribute, per §3.1's `masked_block_factory or MaskedBlock`
   fallback -- NOT `None`, since the fallback already ran in
   `__init__`).
2. **Constructor stores an injected factory verbatim
   (binding-contract, `net=None`).** Inject a sentinel callable;
   assert `controller._masked_block_factory is <the sentinel>`.
3. **Real dock: default produces a genuine `MaskedBlock`, exact kwargs
   (real-dock, `_make_net()`).** Build a real controller via
   `_make_net()` (mirror `test_footgun_closure.py`'s construction
   exactly); drive `_append_lego(spec)` with a minimal real `LegoSpec`
   (mirror the one built inline in `network.py`'s `_build_block`,
   `~network.py:456-465`: `LegoSpec(name="t", layers=(), gate_type=
   "plastic", hyper_ports=(), exit_gate=False, exit_gate_max_iters=2,
   extras={})` -- check this against the ACTUAL current `LegoSpec`
   field contract before using it verbatim, field names/requirements
   may have drifted). Wrap `MaskedBlock` with a call-recording spy
   (`lambda **kw: (calls.append(kw), MaskedBlock(**kw))[-1]`) injected
   as `masked_block_factory`; assert the spy fired exactly once with
   `base` (an `IdentityBlock` of `net.dim`), `new` (the just-built
   `LegoBlockImpl`), `learnable_gate=True` -- §3.2's call shape
   verbatim -- and that `type(net.blocks[-1]) is MaskedBlock`.
4. **Real dock: injected factory's return value is what gets appended
   (real-dock, `_make_net()`).** Same fixture as item 3; inject a
   factory returning a distinguishable test-local `class _Spy
   (MaskedBlock): pass` instance; assert `net.blocks[-1] is` that
   exact instance (not a copy, not the production default) -- proves
   the factory's RETURN VALUE, not a hard-coded fallback, is what
   actually gets docked.
5. **`build_growth_controller` threads the seam (binding-contract,
   `net=None`).** Extend `test_batch_plan_fn.py`'s pattern: call
   `build_growth_controller(..., masked_block_factory=<spy>)` (with
   whatever minimal `detector=StepBudgetSaturationDetector(...)`-style
   args that file's `_make_controller` already uses to avoid the
   `SlopeSaturationDetector`-needs-`Evaluator` guard); assert the
   returned controller's `_masked_block_factory is <spy>`. A
   companion default-omitted case asserts it resolves to real
   `MaskedBlock` (mirrors item 1, one layer up).
6. **`build_graph` threads the seam (binding-contract or the
   lightest-weight existing `build_graph` test fixture in the repo --
   locate it first via `grep -rn "build_graph(" tests/`; do not assume
   `test_batch_plan_fn.py` covers this layer, it tests
   `GrowthControllerImpl` directly).** Same shape as item 5, one layer
   further out: `build_graph(..., masked_block_factory=<spy>)`
   forwards to `build_growth_controller`'s call, spy-observable the
   same way.
7. **`run_kosu_a.py` threads the seam (§3.5).** `py_compile` the file
   at minimum; if this experiment folder already has a cheap
   construction-only test pattern for `KosuADriver`'s other DI
   constructor params (grep for how `corpus_factory`/`stop_sentinel`
   are tested in `test_run_kosu_a.py`), extend it with one case
   asserting `driver._masked_block_factory is <injected callable>` --
   no full growth run needed for this item.

### Test classification

Per `pyproject.toml`'s strict marker set (`unit`, `integration`,
`properties`, `e2e`, `gpu` -- there is no "Tier 1/2" concept in THIS
part of the repo; that language belongs only to the
`experiments/growth_tournament/.../code/` folder's own convention,
do not import it here): items 1-2, 5-7 are `@pytest.mark.unit` (no
torch-heavy construction, matches `test_batch_plan_fn.py`'s own
marking). Items 3-4 build a real (tiny, CPU) `MindNetwork` -- confirm
against `test_footgun_closure.py`'s own marking (it is NOT GPU-marked
there; `_make_net()`'s `dim=32, n_blocks=2` net runs on CPU) before
assuming `unit` also fits items 3-4; mark accordingly, don't guess.

## 5. Explicit reuse audit

| Existing component | File:line | Reused how | New code needed |
|---|---|---|---|
| `GrowthControllerImpl.__init__`'s existing 6 `Callable \| None = None` DI params | growth_controller.py:181-199 | 7th parameter, identical shape | 1 line |
| `self._recipe = recipe or AlternatingLegoRecipe()` default-fallback pattern | growth_controller.py:248 | mirrored for the new field | 1 line |
| `_append_lego`'s existing `MaskedBlock(...)` call | growth_controller.py:891-895 | swapped to `self._masked_block_factory(...)`, same kwargs | 1 line changed |
| `build_growth_controller`'s existing 1:1 parameter passthrough (e.g. `batch_plan_fn=batch_plan_fn`) | wiring.py:601-619, ~696+ | 8th parameter, identical passthrough shape | 2 lines |
| `build_graph`'s existing 1:1 passthrough to `build_growth_controller` (e.g. `detector=detector`) | wiring.py:256-271, 536-544 | new parameter + one forwarded line + one docstring paragraph | ~4 lines |
| `KosuADriver.__init__`'s existing instance-level DI params (`corpus_factory`, `batch_plan_apply_fn`, `stop_sentinel`, ...) + its `build_graph(...)` call | run_kosu_a.py:1708-1721ish, 2494-2519 | 1 new constructor param + 1 forwarded line | ~3 lines |

If any implementer's diff does not fit in this table, the SPEC has
been violated -- stop and ask.
