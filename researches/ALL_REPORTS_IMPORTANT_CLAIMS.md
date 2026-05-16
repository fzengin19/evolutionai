# Research Reports Important Claims Audit

Date: 2026-05-16

Scope: all 91 markdown reports under `researches/`.

Purpose: collect the important claims, gaps, risks, and improvement ideas from the per-file research reports into one working file. This is not an implementation plan by itself; it is the claim ledger that future implementation plans should use.

Legend:
- `REAL`: the claim appears relevant to the current codebase.
- `STALE`: the report claim appears outdated versus current code.
- `DESIGN`: the claim is a real design choice/tradeoff, not necessarily a bug.
- `LOW`: cleanup or documentation item.
- `CHECK`: needs a targeted code/test verification before action.

## Highest Priority Claims

1. `mind/model/attention/differential.py` is mathematically incomplete. Missing RMS/GroupNorm post-processing, paper-style lambda reparameterization, output scaling, layer-dependent lambda init, and mask caching. This is a real selectable-model correctness risk. Status: `REAL`.
2. `mind/model/cross_layer.py` does not match the stronger wording of the topology design. `SingleSkip` uses unbounded scalar alpha, `MultiSkip` does not use entropy-based source routing, and `HyperConnection` is not manifold-constrained mHC. This affects stability and selection semantics, not just documentation. Status: `REAL`.
3. `mind/signals/candidates.py` is missing. Several reports point to this as the intended place for topology source/target heuristics using layer signals or entropy deltas. Status: `REAL`.
4. `mind/signals/monitors.py` only has plateau detection. Composite pre-tournament gate and train-val gap monitor are absent as monitor-level concepts. Post-probe train-val veto exists elsewhere, but the pre-tournament health gate is not implemented. Status: `REAL`.
5. Evolution selection lacks a single replay/audit harness that proves selection changes improve no-op-relative material gain, family diversity, topology runtime cost, and growth-promotion outcomes. Status: `REAL`.
6. `mind/training/optimizer.py` lacks width/depth growth optimizer-state surgery. Current rebuild works, but loses AdamW momentum/adaptive history for widened Net2WiderNet parameters. Status: `REAL`.
7. `mind/training/precision.py` has a latent double-unscale API hazard if `PrecisionContext.step()` is used after manual unscale. Engine currently bypasses it, so this is not an active training bug. Status: `REAL`.
8. `mind/server/routes/tokenizer.py` only exposes smoke verification; encode/decode/vocab/chat-template endpoints are missing. Status: `REAL`.
9. `mind/data/quality.py` is intentionally lightweight but weak: Turkish detection is fragile, n-gram repetition is missing, dedup/perplexity filters are absent. Status: `REAL`.
10. Several package export reports are stale because current code already has exports (`mind/model`, `mind/data`, `mind/inference`). But `mind/evolution/__init__.py`, `mind/training/__init__.py`, `mind/server/__init__.py`, `mind/server/routes/__init__.py`, and `mind/signals/__init__.py` are still empty. Status: mixed `STALE/REAL`.

## Model Reports

### `mind_model___init___py.md`
- Claim: `mind/model/__init__.py` and subpackage initializers are empty and block public API.
- Current check: `mind/model/__init__.py`, `attention/__init__.py`, `position/__init__.py`, `ffn/__init__.py`, and `norm/__init__.py` are now non-empty.
- Status: `STALE` for current code. Keep only as reminder to maintain lazy exports.

### `mind_model_attention___init___py.md`
- Claim: attention package exports are structurally sound.
- Claim: `DifferentialAttention` is incomplete: missing normalization and `(1 - lambda_init)` scaling.
- Claim: `SigmoidAttention` has fragile per-forward tensor log creation and possible normalization/LayerScale discussion.
- Status: `REAL` for differential; `REAL LOW` for sigmoid performance cleanup.

### `mind_model_attention_differential_py.md`
- Claim: current differential attention is closer to "differential-like" than the paper implementation.
- Missing: GroupNorm/RMSNorm after differential attention, lambda vectors with exp-dot reparameterization, output scaling, layer-index scheduling, attention dropout, dtype handling, cached causal mask.
- Risk: can produce unstable raw `attn1 - lambda * attn2` outputs and pollute the evolution search space.
- Status: `REAL P0/P1`.

### `mind_model_attention_relu2_py.md`
- Claim: implementation is correct and production-ready.
- Risk: squared ReLU can overflow FP16 in extreme patterns at larger scale.
- Recommendation: add optional scale cap/clamp if overflow appears.
- Status: `REAL LOW`, defensive only.

### `mind_model_attention_sigmoid_py.md`
- Claim: implementation is fundamentally correct.
- Issue: `torch.log(torch.tensor(float(s)))` creates a tensor each forward; use `math.log(s)` or cache.
- Note: LayerScale is important in vision but not clearly required for language modeling.
- Status: `REAL LOW`.

### `mind_model_attention_softmax_py.md`
- Claim: canonical SDPA softmax attention is correct.
- Notes: KV cache size is not a current concern; no refactor needed.
- Status: no action.

### `mind_model_block_py.md`
- Claim: block composition and registry are high quality.
- Minor issue: `position` parameter typing is loose.
- Optional: better error messages and axis validation.
- Status: `LOW`.

### `mind_model_cross_layer_py.md`
- Claim: zero-init MSG contract is correct.
- Claim: `SingleSkip` deviates from spec by using raw learned scalar instead of sigmoid/bounded gate; alpha can become negative or arbitrarily large.
- Claim: `MultiSkip` uses fixed depths and learned alphas, not entropy/source heuristic routing.
- Claim: `HyperConnection` is not true mHC: no manifold constraint, no Sinkhorn-Knopp, no doubly-stochastic projection.
- Risk: topology search semantics are misleading; unbounded scalar skips can destabilize deeper/grown models.
- Recommendation: either document as scalar-gated multi-source skips or implement bounded gates and source heuristic. Better fix: bounded `tanh`/scaled gates plus `signals/candidates.py` for entropy/stress target selection.
- Status: `REAL P1`.

### `mind_model_ffn___init___py.md`
- Claim: FFN package exports all four variants cleanly.
- Optional: future experts/extra variants, not current blocker.
- Status: no action.

### `mind_model_ffn_geglu_py.md`
- Claim: GeGLU implementation is correct.
- Important calibration: GeGLU/SwiGLU use three matrices; hidden dim should be calibrated for parameter parity where needed.
- Status: `DESIGN`.

### `mind_model_ffn_relu2_ffn_py.md`
- Claim: squared-ReLU FFN is correct and sparse.
- Risk: positive activations are quadratically amplified; current scale OK.
- Status: no immediate action.

### `mind_model_ffn_swiglu_py.md`
- Claim: canonical SwiGLU is correct.
- Note: if VRAM tight, hidden dim reduction can maintain parameter parity.
- Status: `DESIGN`.

### `mind_model_ffn_vanilla_py.md`
- Claim: vanilla MLP is correct baseline and useful for parameter-efficiency pressure.
- Warning: no bias terms; matches modern practice but not explicitly specified.
- Status: no action.

### `mind_model_masked_block_py.md`
- Claim: MSG block wrapper is correct and function-preserving at mask 0.
- Optional VRAM idea: detach `base_out` during ramp to reduce activation memory, but this weakens gradient behavior and is not recommended by default.
- Status: no action unless probe VRAM becomes tight.

### `mind_model_masked_cross_py.md`
- Claim: `MaskedCross` is architecturally correct and necessary for topology MSG.
- Claim: it is missing from older plan file tree.
- Status: `REAL LOW` documentation/spec update only.

### `mind_model_mind_model_py.md`
- Claim: model is architecturally sound; tied embeddings are correct and memory-efficient.
- Claim: `kuark_summary()` is important for checkpointing evolved architecture.
- Minor issue: `prior` list grows with layers and sequence activations; manageable now but watch for depth growth.
- Status: `REAL LOW`.

### `mind_model_norm___init___py.md`
- Claim: normalization package exports all four strategies correctly.
- Suggestion: future QK-norm option.
- Status: optional.

### `mind_model_norm_deep_py.md`
- Claim: DeepNorm strategy is mathematically correct; useful mainly for deep stacks.
- Status: no immediate action.

### `mind_model_norm_post_rms_py.md`
- Claim: PostRMS is correct but historically less stable unless tuned.
- Status: keep as mutation candidate; no bug.

### `mind_model_norm_pre_rms_py.md`
- Claim: PreRMS is correct and recommended default; FP32 RMS computation is critical for FP16 stability.
- Status: no action.

### `mind_model_norm_sandwich_py.md`
- Claim: Sandwich norm is correct; useful for deep/value explosion scenarios.
- Minor typing note only.
- Status: no action.

### `mind_model_position___init___py.md`
- Claim: position package is sound; latent position is intentionally deferred.
- Note: KERPLE is the strongest current default; RoPE context length constraints matter.
- Status: no action.

### `mind_model_position_base_py.md`
- Claim: base position interface is sound.
- Recommendations: abstract methods/interface enforcement and standardized init could catch future implementation mistakes.
- Status: `LOW`.

### `mind_model_position_kerple_py.md`
- Claim: KERPLE implementation is correct and memory efficient.
- Note: doc typo ACL vs NeurIPS.
- Status: `LOW`.

### `mind_model_position_latent_py.md`
- Claim: latent position is a correct stub; real implementation requires attention co-design.
- Risk when implemented: latent dimension tuning is critical.
- Status: no action now.

### `mind_model_position_nope_py.md`
- Claim: NoPE is correct zero-param variant; valid only for causal decoder position learning.
- Status: no action.

### `mind_model_position_rope_py.md`
- Claim: RoPE is correct but `reallocate()` may hardcode default base instead of preserving custom base.
- Fix: store `self.base = base` and reuse during reallocation.
- Status: `REAL LOW/P2`.

### `mind_model_primitives_py.md`
- Claim: RMSNorm is correct, FP32 internal computation is important for FP16.
- Status: no action.

## Evolution Reports

### `mind_evolution___init___py.md`
- Claim: evolution package initializer is empty despite implemented modules.
- Current check: `mind/evolution/__init__.py` is still 0 lines.
- Status: `REAL LOW`, public API hygiene.

### `mind_evolution_action_utils_py.md`
- Claim: parsing helpers are well-designed.
- Issues: wrappers in consumers create DRY drift; dedicated tests missing; `width:` inverse returning `None` should be explicit/documented.
- Status: `REAL P2`.

### `mind_evolution_adaptive_k_py.md`
- Claim: module adapts probe depth, not tournament size; naming can confuse.
- Recommendation: rename/document `K` as probe depth or clarify spec.
- Status: `LOW`.

### `mind_evolution_arena_log_py.md`
- Claim: JSONL append/truncate design is correct.
- Improvement: `append_many` for tournament bursts; `__slots__` optional; schema evolution is useful.
- Status: `LOW`.

### `mind_evolution_orchestrator_py.md`
- Claim: tournament lifecycle is correct.
- Issues: import inside function; growth promotion mutates verdict after evaluation; progress callback type loose.
- Recommendation: make promotion return explicit outcome instead of mutating verdict.
- Status: `REAL P2`.

### `mind_evolution_probe_py.md`
- Claim: probe implementation is sound; OOM handling and veto propagation are correct.
- Risk: probe VRAM is medium by nature.
- Minor: cfg typing/default style.
- Status: no urgent action.

### `mind_evolution_sampling_py.md`
- Claim: defaults diverge from plan because exploit/smart-explore are off.
- Current judgment: this is an intentional change after observed positive-feedback repetition. Do not re-enable exploit by default without replay proof.
- Legit issue: distinguish true stochastic slot from generic uniform fallback; document why exploit default is zero.
- Status: `DESIGN`.

### `mind_evolution_season_py.md`
- Claim: curriculum calculator is correct.
- Minor: period calibration and assertion for positive period.
- Status: `LOW`.

### `mind_evolution_snapshot_py.md`
- Claim: snapshot freeze/restore is correct.
- Gap: GPU RNG state is not captured; CPU torch and numpy RNG are captured.
- Recommendation: add `torch.cuda.get_rng_state_all()` / restore for strict tournament reproducibility on ROCm/CUDA.
- Status: `REAL P2`.

### `mind_evolution_throughput_py.md`
- Claim: throughput ledger is sound.
- Issue: documentation discrepancy around 15% vs 25% tournament budget.
- Status: `LOW`.

### `mind_evolution_tournament_py.md`
- Claim: scoring pipeline is strong: hard veto, composite z-score, Pareto, CI, anti-stagnation.
- Important limitation: small bucket count weakens statistical confidence; material gate/replay must validate real gain.
- Status: keep, but add replay harness.

### `mind_evolution_triage_py.md`
- Claim: two-stage triage is production-ready and family-balanced.
- Risk: medium VRAM because probes run, but design is sequential.
- Status: no immediate action.

### `mind_evolution_watchdog_py.md`
- Claim: watchdog rollback/blacklist implementation is correct.
- Status: no action.

## Mutation Reports

### `mind_mutations___init___py.md`
- Claim: mutations package initializer was empty and missing exports.
- Current check: `mind/mutations/__init__.py` is now 31 lines, so main claim appears stale.
- Apoptosis missing is deferred, not a current bug.
- Status: mostly `STALE`.

### `mind_mutations__shape_py.md`
- Claim: shape helper is correct and should not cache because cached shapes would go stale after mutations.
- Note: future FFN variants without `gate_proj` could make fallback wrong.
- Status: no action now.

### `mind_mutations_atom_swap_py.md`
- Claim: atom swap is correct, single-axis, zero-param-delta, and function-preserving via warm init/MSG.
- Minor: backward aliases can be cleaned.
- Status: `LOW`.

### `mind_mutations_dispatcher_py.md`
- Claim: dispatcher lacks watchdog blacklist and anti-stagnation.
- Current judgment: those policies exist in state machine, engine, sampler, and tournament, not dispatcher. The report flags file-local absence, not system absence.
- Real issue: dispatcher docstring is stale (`future:` for already-supported mutations) and responsibility boundary should be documented/tested.
- Status: `DESIGN/LOW`, do not move policy into dispatcher.

### `mind_mutations_duplication_py.md`
- Claim: duplication mutation is correct and delegates to depth add.
- Status: no action.

### `mind_mutations_identity_py.md`
- Claim: identity block is correct no-op baseline and rollback/placeholder primitive.
- Status: no action.

### `mind_mutations_macro_depth_py.md`
- Claim: depth add/remove are well-designed Net2Deeper-like MSG mutations.
- Known debt: stale `n_layers_hint` after add; currently disciplined debt but should be revisited if layer-dependent init matters.
- Status: `REAL LOW/P2`.

### `mind_mutations_macro_width_py.md`
- Claim: width grow is correct Net2WiderNet.
- Critical detail: SwiGLU gate and up projections must use identical replication maps.
- Status: no action; pair with optimizer state surgery later.

### `mind_mutations_micro_py.md`
- Claim: micro mutations are sound and near-value filter prevents no-op wins.
- Issue: `_rebuild_rope_tables` has odd `head_dim` silent failure; add assert.
- Issue: helper docstrings missing.
- Status: `REAL LOW/P2`.

### `mind_mutations_topology_py.md`
- Claim: topology mutation implementation is correct and zero-init gates are critical.
- Gap: `signals/candidates.py` source/target heuristic is missing.
- Status: `REAL P1`.

### `mind_mutations_warm_init_py.md`
- Claim: warm init is strong and correct; no critical issues.
- Status: no action.

## Training Reports

### `mind_training___init___py.md`
- Claim: training package is empty and all modules missing.
- Current check: implementation modules exist, but `mind/training/__init__.py` remains empty.
- Status: core missing-modules claim is `STALE`; export hygiene is `REAL LOW`.

### `mind_training_checkpoint_py.md`
- Claim: checkpoint system is high quality, atomic, topology-aware, and two-phase.
- Gap: no explicit `sm_lock`, but in-loop polling architecture makes it unnecessary.
- Recommendation: document why no file lock exists.
- Status: `LOW`.

### `mind_training_engine_py.md`
- Claim: engine is production-ready and VRAM-conscious.
- Notes: freeze/stutter instrumentation is debug-only and should remain gated or be removable.
- Note: UI phase string and SM phase are separate namespaces.
- Status: `REAL LOW`.

### `mind_training_optimizer_py.md`
- Claim: AdamW groups and periodic Kerple regularization are good.
- Gap: no state surgery helpers for width/depth growth; optimizer rebuild cold-starts momentum.
- Status: `REAL P1/P2`.

### `mind_training_precision_py.md`
- Claim: FP16 precision module is correct.
- Issue: `step()` internal unscale creates latent double-unscale hazard if API used after manual unscale.
- Optional: fail-fast NaN check before backward adds sync, so use carefully.
- Status: `REAL P2`.

### `mind_training_scheduler_py.md`
- Claim: WSD and post-commit damping are correct.
- Gap: post-grow new-param rewarmup is not implemented; distinct from global post-commit damping.
- Status: `REAL P2`, especially after growth mutations become common.

### `mind_training_skyladder_py.md`
- Claim: SkyLadder is correct.
- Risk: VRAM medium at long context due positional buffers.
- Recommendation: guarded `torch.cuda.empty_cache()` after large ramp; ensure MaskedBlock/rollback branches reallocate safely.
- Status: `REAL P2`.

### `mind_training_state_machine_py.md`
- Claim: state machine is high quality; in-loop polling deviation is documented.
- Gap: full cycle integration tests should stay present.
- Status: no immediate action.

## Signals Reports

### `mind_signals___init___py.md`
- Claim: signals package is incomplete; `signals/candidates.py` missing and `__init__.py` empty.
- Current check: `mind/signals/__init__.py` still 0 lines and candidates file absent.
- Status: `REAL P1`.

### `mind_signals_collector_py.md`
- Claim: collector is well-built but uses output-std proxy for attention entropy, not true attention entropy.
- Risk: proxy can diverge for ReLU2/Sigmoid/Differential attention.
- Issue: saturation threshold doc/code mismatch (5 sigma vs 6 sigma); expose config or align docs.
- Hot-path concern: hook reductions and `.item()` can sync GPU; throttle collection to measurement windows if stutter appears.
- Status: `REAL P1/P2`.

### `mind_signals_monitors_py.md`
- Claim: only plateau detector exists; composite gate and train-val gap monitor are missing.
- This is a real gap even though tournament has post-probe gap veto.
- Status: `REAL P1`.

## Data Reports

### `mind_data___init___py.md`
- Claim: data exports/curriculum missing.
- Current check: `mind/data/__init__.py` and `mind/data/curriculum.py` now exist.
- Status: `STALE`.

### `mind_data_buckets_py.md`
- Claim: bucket system is clean and production-ready.
- Status: no action.

### `mind_data_corpus_py.md`
- Claim: memmap corpus loader is correct.
- Deviation: corpus sources differ from older spec; reports justify it due source deprecation/quality.
- Status: `DESIGN`.

### `mind_data_quality_py.md`
- Claim: rule-based filter is lightweight and deterministic.
- Weaknesses: Turkish char ratio too weak, no probabilistic language detection, no n-gram repetition, no dedup, no perplexity.
- Status: `REAL P1/P2` for data quality.

### `mind_data_tokenizer_py.md`
- Claim: tokenizer wrapper is production-ready.
- Minor: `decode(skip_special_tokens=False)` can surface special tokens to direct callers; left padding not set but training path OK.
- Status: `LOW`.

## Server and Inference Reports

### `mind_inference___init___py.md`
- Claim: inference package missing generate/chat.
- Current check: `mind/inference/generate.py`, `chat.py`, and exports exist.
- Status: `STALE`.

### `mind_server___init___py.md`
- Claim: server package exports missing; `ws.py` and orchestrator/manager missing.
- Current check: `mind/server/__init__.py` is still empty. `ws.py` absent. There are live-state modules and route-level runner logic.
- Status: `REAL P2` for package/API organization; not core training blocker.

### `mind_server_app_py.md`
- Claim: FastAPI factory is correct.
- Issues: `train.py` and `data.py` exceed route file size; migrate startup event to lifespan; extract shared task registry.
- Status: `REAL P2`.

### `mind_server_routes___init___py.md`
- Claim: routes initializer empty and plan route tree differs from actual app import pattern.
- Current check: file still empty, but app directly imports routes successfully.
- Status: `REAL LOW`, public API hygiene.

### `mind_server_routes_arena_py.md`
- Claim: arena observer routes are good.
- Gap: raw JSONL download endpoint missing.
- Status: `REAL P2`.

### `mind_server_routes_data_py.md`
- Claim: data route is production-ready but large.
- Improvements: task cancellation endpoint, task TTL cleanup, response models, helper docstrings.
- Status: `REAL P2`.

### `mind_server_routes_signals_py.md`
- Claim: signals route is lean.
- Gap: no historical endpoint; signal entropy proxy limitations.
- Status: `LOW/P2`.

### `mind_server_routes_tokenizer_py.md`
- Claim: tokenizer route is incomplete; only smoke endpoint exists.
- Missing: encode, decode, vocab-info, chat-template/roundtrip endpoints.
- Current check confirms only `/smoke`.
- Status: `REAL P1/P2`.

### `mind_server_routes_train_py.md`
- Claim: train route works but is large and thread-based.
- Notes: daemon threads can be killed abruptly on server exit; split runner/service later; checkpoint reset is destructive by design but should be guarded/documented.
- Status: `REAL P2`.

### `mind_server_routes_v0_py.md`
- Claim: smoke wrapper is fine.
- Gap: no chat API route; inference package exists but HTTP endpoint missing.
- Status: `REAL P2`.

### `mind_server_routes_verify_py.md`
- Claim: verify route is fine but could add GET health variant and structured degraded states.
- Status: `LOW`.

### `mind_server_signals_live_py.md`
- Claim: live singleton is sound.
- Gap: shared `ws.py` missing; collector entropy proxy limitations inherited.
- Status: `LOW/P2`.

### `mind_server_skyladder_live_py.md`
- Claim: live singleton is sound.
- Gap: no WebSocket/shared live push infrastructure.
- Status: `LOW`.

### `mind_server_tournament_live_py.md`
- Claim: live tracker is sound for single-process polling.
- Gap: promotion events (`promotion_start`, `promotion_end`) are not handled by UI live callback.
- Status: `REAL P2`.

### `mind_server_warmup_py.md`
- Claim: warmup/prefetch pattern is sound.
- Recommendation: consider lifespan startup, but keep non-fatal failures.
- Status: `LOW`.

## Script Reports

### `scripts_prepare_data_py.md`
- Claim: streaming data preparation is good.
- Deviation: English target/source differs from older spec.
- Improvement: keep progress diagnostics and failure isolation.
- Status: `DESIGN/LOW`.

### `scripts_run_train_py.md`
- Claim: CLI duplicates preset defaults instead of consuming `TrainPreset`; risk of config drift.
- Status: `REAL P2`.

### `scripts_serve_py.md`
- Claim: server launcher is good.
- Improvement: production multi-worker guidance only.
- Status: `LOW`.

### `scripts_verify_rocm_py.md`
- Claim: ROCm verifier is correct.
- Improvement: SDPA check may pass math backend; expose preferred ROCm FA backend or force backend context.
- Status: `REAL LOW/P2`.

### `scripts_verify_tokenizer_py.md`
- Claim: tokenizer verifier is correct.
- Minor: private API coupling to `REQUIRED_SPECIALS`.
- Status: `LOW`.

### `scripts_verify_v0_py.md`
- Claim: model smoke tests are good.
- Improvement: add explicit GPU memory profiling and embedding parameter count check.
- Current note: `kuark_summary()` exists.
- Status: `REAL LOW/P2`.

## Config and Root Reports

### `mind___init___py.md`
- Claim: empty root package marker is intentional and okay.
- Status: no action.

### `mind_config_py.md`
- Claim: config module is strong and immutable.
- Gap: missing validation such as `dim % n_heads == 0`, `head_dim == dim // n_heads`, range checks.
- Status: `REAL P2`.

## Consolidated Implementation Themes

### Theme A: Correct selectable architecture variants
- Fix `DifferentialAttention`.
- Stabilize/correct `cross_layer` semantics: bounded gates, honest naming, topology source heuristic outside forward path.
- Add RoPE base persistence fix.
- Add config validation.

### Theme B: Make evolution decisions auditable
- Add replay harness over arena logs.
- Report no-op-relative material gain, worst bucket delta, family distribution, cooldown/blacklist action coverage, topology runtime cost, and growth promotion outcomes.
- Keep exploit/smart feedback disabled by default until replay proves benefit.

### Theme C: Topology selection and signals
- Implement `mind/signals/candidates.py`.
- Add monitor-level train-val gap and composite gate.
- Throttle/guard signal collector hot-path syncs.
- Clarify entropy proxy vs true attention entropy.

### Theme D: Growth stability
- Add optimizer state surgery helpers for width/depth growth or explicitly document rebuild+damping as chosen tradeoff.
- Add post-grow new-param LR warmup if growth commits become common.

### Theme E: API and tooling hygiene
- Add tokenizer encode/decode/vocab/chat-template endpoints.
- Add arena raw-log download.
- Split oversized train/data route logic into services.
- Add task cancellation/TTL to data prep.
- Fill empty package `__init__.py` where public API is useful.

### Theme F: Data quality
- Strengthen language detection.
- Add n-gram repetition checks.
- Plan dedup/perplexity as heavier optional stages.

## Reports With Mostly No Action

- `mind_data_buckets_py.md`
- `mind_data_tokenizer_py.md`
- `mind_evolution_triage_py.md`
- `mind_evolution_watchdog_py.md`
- `mind_model_attention_softmax_py.md`
- `mind_model_ffn_geglu_py.md`
- `mind_model_ffn_relu2_ffn_py.md`
- `mind_model_ffn_swiglu_py.md`
- `mind_model_ffn_vanilla_py.md`
- `mind_model_norm_*` except optional future QK-norm
- `mind_model_position_kerple_py.md` except doc typo
- `mind_model_position_nope_py.md`
- `mind_model_primitives_py.md`
- `mind_mutations_atom_swap_py.md`
- `mind_mutations_duplication_py.md`
- `mind_mutations_identity_py.md`
- `mind_mutations_macro_width_py.md`
- `mind_mutations_warm_init_py.md`
- `mind_training_state_machine_py.md`
- `scripts_serve_py.md`
- `scripts_verify_tokenizer_py.md`
