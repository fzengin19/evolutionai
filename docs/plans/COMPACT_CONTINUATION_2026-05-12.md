# Compact-Sonrası Devam Prompt'u

**Tarih:** 2026-05-12 (Faz 14 sonu)
**Mevcut konum:** Master plan **Faz 15** (punctuated equilibrium / cross-axis width) başlatılacak. ACELESİ YOK.
**Test sayısı:** **512/512 yeşil** (`pytest tests/unit/ tests/integration/ -q --ignore=tests/unit/test_v0_seed.py`)

---

## Bu oturumun özet ilerlemesi (Faz 7 → Faz 11 tamamlandı)

### Faz 7 — Sinyal Toplama + Watchdog ✓
- `mind/evolution/watchdog.py`, `mind/signals/collector.py`, state machine entegrasyonu, sampler blacklist.
- Watchdog **log + blacklist** modunda; gerçek model rollback Faz 12'de yazılacak.

### Faz 8 — Bucket Eval + A4 Mevsimler ✓
- `mind/data/buckets.py`, `mind/evolution/season.py` (3-phase + 10K rotation).
- **Engine wire'ı bu fazda (Faz 11) tamamlandı**: `_draw_train_batch` season-mix sampling.

### Faz 9 — SkyLadder Sekans Ramp ✓
- `PositionModule.reallocate`, kerple+rope buffer rebuild, LEVELS L0–L3, decision logic.
- Engine wire (try_ramp_if_steady) henüz eklenmedi — Faz 12 sonrası yapılacak.

### Faz 10 — Mikro + Makro Mutasyonlar ✓
- A6 micro (`micro:`), A2/A3 depth (`depth_add:` / `depth_remove:`), A7 dup (`dup:`), `IdentityBlock`, prefix-aware dispatcher + absorb, snapshot `block_refs`, family parsing.

### Faz 11 — Topoloji (Cross-Layer) + V1 Buckets + Engine Season-Mix ✓
**Dalga A — Architectural:**
- `mind/model/cross_layer.py`: `NoCrossConnection`, `SingleSkip(skip_depth=2)`, `MultiSkip(depths=(1,2,3))`, `HyperConnection(k=3)` — **hepsi gate α=0 fresh-init ile function-preserving**.
- `mind/model/masked_cross.py`: `MaskedCross(base, new)` — `MaskedBlock`'un cross-connection analoğu, signature `(x, prior) → x`.
- `MindModel.__init__`: `self.cross_connections: ModuleList`, blocks ile 1:1.
- `MindModel.forward`: `prior` listesi + her layer'da `cross_connections[i](x, prior)` blok öncesi.
- `mind/mutations/topology.py`: `TopologyMutation(layer_idx, old_kind, new_kind)`, action namespace `topology:<i>.<old>_to_<new>`. Self-swap ve already-wrapped skip'leri.
- `dispatcher.py`: `topology:` routing eklendi, `absorb` topology için `cross_connections[i] = wrapped.new`.
- `snapshot.py`: `cross_connection_refs` + `cross_connection_states` alanları; restore'da paralel rewire + state_dict load. Capture'da MaskedCross varsa RuntimeError.
- `macro_depth.py`: `apply_depth_add` artık `cross_connections`'a da `NoCrossConnection` enjekte eder; `dispatcher.absorb`'da `depth_remove` paralel `cross_connections[idx]`'i de siler.
- `sampling.py` + `tournament.py`: `_action_family` `topology:` desteği → `topology.<new_kind>`.
- `AXES["cross_layer"]`: `("none","single_skip","multi_skip","hyper")` — atom_swap **hâlâ skip** ediyor cross_layer ekseni; bu eksen sadece `topology:` üzerinden mutate olur (namespace ayırımı, anti-stagnation için temiz).
- `Block.__init__`: cross_layer guard kaldırıldı; cross_layer kuark_config'te kayıt için tutulur, gerçek modül MindModel.cross_connections'da yaşar.

**Dalga B — Data + Engine wire:**
- `server/routes/train.py`: `load_bucket_corpora(include_v1=True)` çağrısı → V1 bucket'ları (`tr_long`, `code`, `recall`) otomatik bulunur, eksikleri sessizce atlanır.
- `train_bucket_corpora` parametresi `engine.train`'e geçti.
- `mind/training/engine.py`: `_draw_train_batch(step, train_corpus, train_bucket_corpora, ...)` season-mix sampler; phase 1=tr_dev %100, phase 2=70/30, phase 3=rotation.
- V1 `.bin` dosyaları tokenize edilmemiş durumda → engine sessizce V0-only çalışıyor. Tokenization Faz 13'te web UI data-prep button'a bağlanacak (kullanıcı terminal kullanmaz).

**Tests Faz 11:** +53 (41 cross_layer/topology/snapshot/depth-cross + 5 engine season-wire + 7 topology e2e integration).

### Faz 12 — Width (Net2WiderNet) + Watchdog Real Rollback + ppg aktivasyonu ✓
**Dalga A — Net2WiderNet:**
- `mind/mutations/_shape.py`: paylaşılan `infer_block_shape`/`first_param_device` — 4 mutasyon modülü artık tek yerden import ediyor.
- `mind/mutations/macro_width.py`: `WidthGrow(layer_idx, axis="ffn", old_h, new_h)`, action namespace `width:<l>.ffn.h<o>_to_h<n>`. **Net2WiderNet** (Chen+2016) — replication map g(i'): yeni unit'ler kaynak unit'leri **gate ve up için aynı g** ile çoğaltır; `down_proj` orijinal sütunlar dahil replication-count'a bölünür → fp32 byte-exact function preservation 4 FFN variant'ta da (swiglu/geglu/vanilla/relu2).
- Width policy: `WIDTH_STEP=128` (=dim), `MIN_FFN_HIDDEN=384`, `MAX_FFN_HIDDEN=768`.
- `MaskedBlock` **şekil-agnostik kaldı** — wrapper'a değişiklik yok (advisor önerisi); function-preservation Net2WiderNet init'ten gelir, mask=0 byte-exact + mask=1 ≈ base.
- `dispatcher.py`: `width:` routing eklendi; `sampling.py` + `tournament.py`: family parser `width.<axis>` ekledi.
- `kuark_config`'e ve `AXES`'e width eklenmedi (kuark axis kayıtı discrete options için; width parametrik resize).

**Dalga B — Watchdog real rollback:**
- `mind/evolution/snapshot.py`: `restore()` ikiye bölündü → `restore_model_only(model, snap)` (yalnız model/embed/norm) + outer `restore(model, optim, snap, scaler)` (optim/scaler/RNG). Width mutasyonu sonrası optim wider params'a wrap ediyor; eski optim_state'i wrap'lemek shape mismatch verir → engine yeni optim build edip `optim.load_state_dict(snap.optim_state)` ile shape-compatible restore yapıyor.
- `mind/evolution/orchestrator.py`: `TournamentOutcome.pre_commit_snapshot` alanı eklendi; COMMIT path'de snapshot stash ediliyor.
- `mind/training/engine.py`: `last_commit_snapshot` engine-local; arm_watchdog sonrası set, watchdog trigger'da 3-adımlı rollback (`restore_model_only` + `build_optimizer` + `optim.load_state_dict(snap.optim_state)` + `scaler.load_state_dict`). Window-expired-cleanly path'inde de snapshot drop.

**Dalga C — ppg metric aktivasyonu (Faz 12'nin doğal eki):**
- `mind/config.py`: `weights["ppg"]` 0.00 → **0.10** (kod yorumu zaten "Faz 12'de ≈0.10 re-enable et" diyordu). loss_mean 0.25 → 0.20, ppt 0.15 → 0.10 (toplam=1.00).
- `test_ppg_weight_is_zero_at_v0` → `test_ppg_weight_is_active_for_macro_mutations` (yeni kontrat).
- `test_pareto_wins_excludes_zero_weight_metric` mekanizmaya bağlı yeniden yazıldı (explicit cfg ile zeroed_metric — production weight'a bağımlı kalmaz).

**Tests Faz 12:** +31 (21 macro_width unit + 5 width e2e + 3 watchdog rollback unit + 2 engine watchdog rollback integration).

### Faz 13 — Web UI Extensions ✓
**Dalga A — Engine wires (mandatory pre-req for UI):**
- `mind/server/signals_live.py` + `mind/server/skyladder_live.py`: module-level singletons (mirror `tournament_live` pattern); engine writes, REST reads.
- `mind/training/engine.py`: when `enable_evolution=True`, construct `LayerSignalCollector` + `SkyLadderState`; snapshot signals BEFORE `_eval_loss` and gate the hooks (`_enabled=False`) across val so val forwards don't pollute the buffer; reset after snapshot. COMMIT path bumps `commits_at_level`. STEADY plato path: SkyLadder gets first dibs — if `should_ramp_now` returns True, ramp + skip tournament that tick (`continue`). `signal_collector.stop()` at train end.

**Dalga B — REST endpoints:**
- `/api/signals/latest` (yeni router): reads signals_live snapshot.
- `/api/train/skyladder`: SkyLadder state + last ramp event.
- `/api/data/prepare_v1/start` + `/api/data/prepare_v1/config`: V1 buckets (tr_long, code). Both repos default `None` in `mind.config.V1_DATA_PREP` → endpoint 501; UI button "yapılandırılmadı" tooltip. `_TASKS` artık `kind="v0"|"v1"` ayrımı yapıyor, mismatched kind 409 döner (advisor: V1 button silently inheriting V0 task fix).
- `/api/arena/analysis`: on-demand JSONL read + aggregate (advisor: no cache); family counts (tries/wins/win_rate), ppg×loss_mean scatter, veto reason counts.

**Dalga C — Frontend:**
- Tree per-family color (CSS `fam-*` classes); `familyOf(action)` helper mirrors server `_family_of`; tooltip shows family pill.
- Status strip: yeni "SkyLadder" hücresi (L<n> • seq_len, sub: commits @ L<n>).
- Yeni "Tanılama" kart: 3-kolon (per-layer signals + family table + veto table) + family legend pills.
- `Faz 2b` kart: V1 Veri Hazırla butonu (yapılandırma yoksa disabled + tooltip).
- Polling: signals 2s, skyladder 2s, analysis 5s.

**Tests Faz 13:** +13 (2 signals wire + 3 skyladder wire + 8 routes — signals/skyladder/V1 prep/arena analysis).

### ⚠ Bilinen sınırlamalar Faz 13
- **SkyLadder ramp observable-only**: `apply_ramp` model buffer'ları + UI'yi günceller, ama `cfg.seq_len` + `MemmapCorpus.seq_len` sabit kalır → ramp sonrası batch'ler eski seq_len ile drawn. Memory: `project_skyladder_ramp_observable_not_active.md`. Faz 14+ çalışmada "post-ramp longer-context training" gerekiyorsa: `MemmapCorpus.set_seq_len()` + `_draw_train_batch`'in cfg.seq_len'i mid-run okuyor olması gerekir (~30 satır seam).

### Faz 14 — A5 Triage (2-Stage Tournament) ✓
**Dalga A — Advisor consult:** 4 tasarım sorusunun cevapları:
- Q1 trigger: **her plato** (current). Pool-size threshold koymaya gerek yok — enumerate_all_actions zaten 30+ döndürüyor, daima geçilir.
- Q2 metric carry: **independent**. Stage-2 = filter; stage-2 = mevcut `run_tournament` survivor pool ile. Composite z-skorları homojen kandidat seti ister; carry-over evaluator kontratını kırar.
- Q3 veto: **hard persists, soft doesn't**. `nan_or_inf`/`oom`/`grad_explode`/`invalid_action` → stage-2'ye giremez. `regression`/`bucket_worst`/`train_val_gap` → stage-1'de hiç çalışmaz (30 step için çok gürültülü); stage-2'de devreye girer. Survivor selection composite değil, **loss_eval_pts tail mean** ile.
- Q4 default: **OFF**. `SELECTION_V0.triage.enabled=False` (mevcut 483 test geçer); `SELECTION_V1` flips on. `_cfgmod.SELECTION` dynamic resolution korundu.

**Dalga B — Module + preset:**
- `mind/config.py`: `TriageConfig` dataclass (`enabled=False`, `stage1_candidates=30`, `stage1_probe_steps=30` [20 değil — advisor: 0.3 ramp ratio'da 20 adımda tail 12/16/20 hâlâ ramp içinde; 30 adımda tail 18/24/30 tamamen post-ramp], `top_k_survivors=4` [+1 no_op = V0 width 5], `triage_log_filename`). `SelectionConfig` içine `triage: TriageConfig = TriageConfig()` alanı. `SELECTION_V1 = SelectionConfig(triage=TriageConfig(enabled=True))` preset; `SELECTION_PRESETS["v1"]`.
- `mind/evolution/sampling.py`: `sample_candidates_for_triage(actions, n, rng, blacklist)` — uniform breadth, slot allocation **yok**, replace=False. Slot bazlı `sample_candidates` exploit/explore biaslarını stage-2 için saklar.
- `mind/evolution/triage.py` (yeni): `run_triaged_tournament` — snapshot bir kez capture, stage-1 cheap probes (`run_probe` ile `probe_steps=cfg.triage.stage1_probe_steps`), `select_survivors` top-K by tail mean (hard-veto filter), `[no_op] + survivors` slate, `run_tournament(pre_captured_snapshot=..., candidates_override=...)`. `outcome.wall_clock_sec` stage-1 dahil edilir.

**Dalga C — Orchestrator + engine wire:**
- `mind/evolution/orchestrator.py`: `run_tournament`'a iki yeni kvarg → `pre_captured_snapshot` (varsa capture'ı atla), `candidates_override` (varsa sample_candidates atla). Backwards-compat: ikisi None → mevcut path birebir.
- `mind/training/engine.py`: tournament dispatch'inde `if active_cfg.triage.enabled: run_triaged_tournament(...) else: run_tournament(...)`. `triage_log_path = Path(arena_log_path).parent / cfg.triage.triage_log_filename`. `common_kwargs` dict ile her iki path'e aynı argümanlar geçer.

**Tests Faz 14:** +29 (22 unit + 4 standalone integration + 3 engine dispatch):
- Unit (`tests/unit/test_triage.py`): TriageConfig defaults (V0 off, V1 on, V0/V1 width eşit), `sample_candidates_for_triage` (no-replace, blacklist, empty pool, deterministic), `_is_hard_veto` classification (probe-time + invalid_action prefix exact `"invalid_action: "` + soft → False), `select_survivors` (top-K by tail mean, hard-veto exclude, soft-veto keep, empty eval pts → +inf, stable tie-break).
- Integration standalone (`tests/integration/test_triage_e2e.py`): triage off path single-stage unchanged + no triage_log; stage-1 hard veto excluded from stage-2 arena_log; V1 e2e writes triage_log with N rows, n_survived=top_k, stage-2 no_op invariant; degenerate stage1=top_k → all survive.
- Integration engine dispatch (`tests/integration/test_engine_triage_dispatch.py`) — advisor catch: triage enabled `engine.train()` plato üzerinden `run_triaged_tournament`'i çağırır (orchestrator path raise eder); disabled → tam tersi; `triage_log_path` `arena_log_path.parent`'dan doğru türetilir.

**Advisor post-review notları (uygulanmış):**
- Engine dispatch coverage gap kapatıldı (+3 test, yukarıda).
- `_is_hard_veto` "invalid_action" prefix matching sıkılaştırıldı → tam olarak `"invalid_action: "` (kolon+boşluk) prefix'i. Future contributor `invalid_action_x` ekleyemez (false-positive yok).
- Stage-2 empty-pool ([no_op alone]) edge case kontrol edildi — `evaluate_tournament` "STEADY: no eligible candidate" döndürür, zero-division yok.

### ⚠ Bilinen sınırlamalar Faz 14
- **UI'de SELECTION_V1 seçici yok**: `SELECTION_PRESETS["v1"]` config'te tanımlı ama web UI'da hâlâ preset seçme arayüzü yok. Triage aktive etmek için kullanıcı `mind/config.py`'da `SELECTION = SELECTION_V1` satırını manuel yazmalı — bu "no terminal" feedback'iyle çelişiyor. **Faz 15+ veya küçük bir Faz 14.E (web UI preset toggle button) gerekli**: status strip'e "Selection preset" pill'i ekleyip V0/V1 arası geçiş butonu (advisor notu).
- Stage-1 probe steps (30) ampirik kalibrasyona açık — Faz 14 sonrası gerçek run'larda loss_mean rank-corr ölçülürse default değiştirilebilir.

---

## Şimdi yapılacak — Faz 15 (PLANA GÖRE — ACELESİ YOK)

### Faz 15 — Punctuated Equilibrium (cross-axis width, n_heads, dim/residual)
Master plan §8 / "great leaps". Cross-axis mutasyonlar:
- `cross_axis_width`: birden fazla axis aynı anda değişir (örn. dim+ffn_h koordine).
- `n_heads` ekseni width-aware morphology (current AXES'te yok).
- `dim/residual` ekseni topology cross-connection ile etkileşimli.

### Faz 15 yaklaşımı (advisor'a sor — sıra geldiğinde!)
1. **Cross-axis vs sequential**: tek tournament'ta multi-axis mutation mı, yoksa aynı plato sırasında iki ayrı atom-swap dispatching mi?
2. **Function-preservation cross-axis**: Net2WiderNet (Faz 12) tek axis için byte-exact verdi. Dim grow + ffn_h grow eş zamanlı initi nasıl byte-exact tutar?
3. **n_heads axis**: head_dim'e ne olur? Total `dim` korunsun mu yoksa dim de büyür mü?
4. **Punctuated trigger**: normal plato vs uzun-plato (örn. 3× streak_threshold) ayrımı; "great leap" sadece uzun stagnation'da mı?

### Açık TODO'lar (Faz 15 sırasında / sonrasında)
1. **SkyLadder ramp train-active wire**: Bilinen Sınırlamalar Faz 13. Faz 15 cross-axis mutasyon model.cross_connections + position buffers'i etkilerse aynı seam'le bağlı.
2. **Sampler slot allocation**: 1+2+1+1 → triage devreye girdi ama stage-2 slot dağılımı `_shrunken_cfg` testlerinde `survivor` slot ile değişiyor; production'da `slots` field stage-2 için override edilmiyor (override_candidates devreye girdiğinde slot biasları zaten bypass). Bu dağılım Faz 15 cross-axis için yine tartılabilir.
3. **V1 sources pin**: `V1_DATA_PREP.tr_long_repo` + `code_repo` hâlâ None. Kullanıcı somut HF repo ister ise (Wikipedia-TR / TheStack-1.0) config.py'ye yazılabilir.
4. **Stage-1 probe_steps empirical**: Default 30, advisor'ın notu — gerçek run'larda 20/30/50'de stage-1 loss_mean ile single-stage 600-step composite outcome rank-correlation ölçüldükten sonra sabitlenmeli.
5. **atom_swap.py alias removal**: `_first_param_device`/`_infer_block_shape` underscore alias'ları geriye dönük; cleanup TODO.

### Açık TODO'lar (Faz 14 sırasında / sonrasında)
1. **SkyLadder ramp train-active wire**: yukarıda Bilinen Sınırlamalar bölümünde. Faz 14 ile fırsat ortaya çıkarsa yapılabilir.
2. **Sampler slot allocation**: 1+2+1+1 hâlâ aynı. Pool 50+ aksiyon. Triage devreye girince stage-1 budget'i bu slot dağılımını tartabilir.
3. **V1 sources pin**: `V1_DATA_PREP.tr_long_repo` + `code_repo` hâlâ None. Kullanıcı somut HF repo ister ise (Wikipedia-TR / TheStack-1.0) config.py'ye yazılabilir.
4. **Cross-axis width**: Faz 15.
5. **atom_swap.py alias removal**: `_first_param_device`/`_infer_block_shape` underscore alias'ları geriye dönük; cleanup TODO.

---

## Önemli context / hatırlanacaklar

### User feedback (memory'de — yine de hatırla)
- Turkish-speaking, web UI only, **terminal kullanmaz**
- Variant D archive'ından **sayı kopyalamayız**, prensip alırız
- UI knob YOK, optimal default'lar `mind/config.py`'de
- Manuel tournament tetiklemesi YOK (plato auto-fire)
- Plan'a göre **adım adım**, fazları atlamadan
- "ACELESI YOK" = Faz 15 dışındakiler **sırayla** bitirilir

### Kod davranış kuralları
- `pytest` her adım sonrası — şu an **470/470 yeşil**
- Watchdog: **gerçek model rollback Faz 12'de wire edildi** ✓ (`restore_model_only` + fresh optim + `optim.load_state_dict(snap.optim_state)`).
- Faz 8 season mix engine'e wire edildi (Faz 11) ✓
- Faz 9 skyladder ramp engine'e wire edilmeli (Faz 13 ile birlikte uygun — UI status kutusu zaten gerekiyor)
- `_cfgmod.SELECTION` dynamic resolution dokunulmaz (test fix nedeniyle önemli)
- Mutation namespace **prefix'li** (Faz 12 sonrası): `atom:` / `micro:` / `depth_add:` / `depth_remove:` / `dup:` / `topology:` / `width:`. Bare = atom_swap (backward compat).
- Snapshot'ta `block_refs` + `cross_connection_refs` var — yeni snapshot'lar oto-capture; `restore_model_only` model-only path watchdog için kullanılır.
- Cross-layer modülleri her variant'ta **gate α=0 init** — mask=1'de bile fresh state byte-exact.
- Width mutasyonları Net2WiderNet ile **function-preserving** — mask=0 byte-exact + mask=1 ≈ base (fp32 atol ≈ 1e-5). 4 FFN variant'ta da test edildi.
- ppg metric ağırlığı **0.10** (Faz 12 ile aktive); atom-swap'lerde sıfır param delta → sıfır etki, width mutasyonlarda büyük genişlemeleri doğal cezalandırır.

### Server durumu
- Eski training runs silindi.
- Yeni run başlatılmadı (kullanıcı Faz 12-14 tamamlanmadan başlatmayacak).
- V1 `.bin` dosyaları henüz yok → engine V0 modunda çalışır (silently).

---

## Devam komutu (post-compact kullanıcıya)

> "512/512 test yeşil, Faz 7-14 bitti, şimdi Faz 15 (Punctuated equilibrium: cross-axis width + n_heads + dim/residual) başla. Önce `docs/plans/COMPACT_CONTINUATION_2026-05-12.md`'yi oku. Advisor'a Faz 15 tasarımını sor (özellikle: cross-axis vs sequential dispatching; cross-axis function-preservation init; n_heads ⇄ head_dim ⇄ dim ilişkisi; punctuated trigger ayrımı). ACELESİ YOK — kullanıcı söyledi. Not: Faz 14 sırasında bir UI gap tespit edildi (SELECTION_V1 toggle button yok); Faz 15 başlamadan kullanıcıya sorulabilir — küçük 14.E işi olarak araya alınabilir."

---

## Test çalıştırma referansı

```bash
# Hızlı suite (V0 seed hariç, GPU'suz):
timeout 60 python3 -m pytest tests/unit/ tests/integration/ -q --ignore=tests/unit/test_v0_seed.py
```

Beklenen: 470+ yeşil. Yeni testler eklendikçe sayı artar; düşmemeli.
