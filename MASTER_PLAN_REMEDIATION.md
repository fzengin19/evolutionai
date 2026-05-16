# Master Plan Compliance — Gap Remediation Planı

**Tarih:** 2026-05-16
**Statü:** `MASTER_PLAN_COMPLIANCE_IMPLEMENTATION_PLAN.md`'in commit `f5e5269`'a kadar uygulanan kapsamından **eksik kalan kalemleri** kapatmak için tek canonical remediation planı.
**Bağlayıcılık:** Bu plan ana plan ile çelişirse ana plan kazanır (master plan tek source-of-truth zinciri korunur). Bu plan yalnızca **boşluk doldurur**, hiçbir kararı yeniden açmaz. Versiyonlama yasağı (`v0/v1/draft/mvp`) aynen geçerli. "Kalan iş" diye listelenen her madde tamamlanmadan plan kapanmış sayılmaz.
**Önkoşul referans:** `MASTER_PLAN_COMPLIANCE_IMPLEMENTATION_PLAN.md` Bölüm 0 invariantları + `MIND_V2_MASTER_PLAN.md` spec'i.
**Doğrulama notu:** Bu plan, kapsamı belirlerken her şüpheli kalemde ilgili kaynak dosyayı **gerçekten okuyarak** spekülasyondan kurtarılmıştır (advisor önerisi). Doğrulanan ve gap olmayan maddeler §1B'ye kayıtlıdır; tekrar açılmaz.

---

## 0. Remediation-Spesifik Bağlayıcı Kurallar

R1. **Hiçbir madde "ertelendi" / "P2" / "sonra" notu ile kapatılamaz.** Memory'deki `[[project_skyladder_ramp_observable_not_active]]` istisnası **plan kararı olarak korunur** (Faz E çerçevelenirken bu invariant doğrudan rol oynar); yeni "observable-only" istisnası yaratılamaz.
R2. **Web-first sözleşmesi.** Her yeni gözlemlenebilir (Adaptive K kararı, signal snapshot içeriği, composite gate sonucu, scaler collapse veto) web UI'dan erişilebilir hale gelir. Buton-only kuralı (`[[feedback_no_ui_knobs]]`) ihlal edilmez.
R3. **Sözleşme bütünlüğü.** Plan dokümanı ile kod arasındaki adlandırma çelişkisi (örn. `phase` vs `tournament_stage`) kod değişikliği ile çözülür; doküman ana planı zayıflatamaz.
R4. **Backward checkpoint.** Hiçbir madde mevcut ckpt'leri okunamaz hale getiremez. Yeni şema alanları `row.get(field, default)` toleransı ile okunur.
R5. **Engine'e geçirilen `signal_snapshot=None` plan ihlalidir;** Faz A'da kapatılır. Sonradan açılırsa otomatik ölüme döner.
R6. **Test backfill bağımsız adım değildir.** Her Faz, ilgili testleri **kendi içinde** yeşil bitirir; toplu test backfill faz'ı yok.
R7. **Hiçbir ekleme yeni mandatory dependency getirmez** (ana plan §0.4).
R8. **Önkoşul kod arkeolojisi zorunlu.** Her gap için "ilgili dosyayı oku → varsayımı doğrula → fix kararını ver" sırası izlenir. Spekülatif fix yasak.

---

## 1A. Gerçek Gap Envanteri (Doğrulanmış)

| # | Plan Bölümü | Mevcut Durum | Risk |
|---|---|---|---|
| **G1** | Engine `signal_snapshot` passthrough | ❌ Engine `None` geçiyor → tüm signal pipeline ölü | **Yüksek** |
| **G2** | `AdaptiveKController` Pattern 8 refactor | ❌ Eski `decide_probe_steps` (probe_steps controller) | **Yüksek** |
| **G4** | `gradient_underflow_collapse` veto wiring | ❌ `detect_scale_collapse()` var, `probe.py` çağırmıyor, `_HARD_VETO_REASONS` set'inde yok | **Yüksek** |
| **G6** | `CompositePreTournamentGate` + `TrainValGapMonitor` | ❌ Yok; engine sadece plato detector çağırıyor | Orta |
| **G7** | `WSDSchedule.apply_new_param_rewarmup` + commit-family-bazlı growth_damp | ❌ Preset alanları var, scheduler API yok, engine commit family ayırmıyor | Orta |
| **G8** | `surgical_widen_optimizer_state` ayrı API | ⚠ `orchestrator._map_width_tensor` inline (fonksiyonel doğru, API yerleştirmesi farklı) | Düşük |
| **G9** | Bölüm 14 SkyLadder + IntraDoc + SDPA toggle | ❌ Yok (R1 ile etkileşim: §3.E'ye bak) | Orta |
| **G10** | `mind/server/ws.py` LiveBroadcaster | ❌ Yok | Düşük |
| **G11** | `GET /api/verify/health` structured degraded | ❌ Doğrulanmadı (büyük olasılıkla yok) | Düşük |
| **G12** | `ArenaRecord.phase` plan vs `tournament_stage` kod | ⚠ Tutarsız (kod `tournament_stage`, plan `phase`) | Düşük |
| **G13** | `commit_id` + `rolled_back_at` yazıcı entegrasyonu | ❌ Alan var (`ArenaRecord`), yazan yok | Düşük |
| **G14** | `demoted_stage2` enum değeri kullanımı | ❌ Hiçbir yerde set edilmiyor | Düşük |
| **G16** | Promotion satır `phase="promotion"` ayrı kayıt | ❌ Tek satır, metadata olarak ekleniyor | Düşük |
| **G22** | Engine instrumentation `EVOL_FREEZE_DEBUG` gating | ❓ Doğrulanmadı (instrumentation kodu varsa env-gate eklenir) | Düşük |
| **G23** | `__init__.py` public exports + dispatcher re-export | ❓ Kısmi doğrulanmadı | Düşük |
| **G24** | Web UI sayfaları (replay, tokenizer, topology, signals) | ❓ Doğrulanmadı | Düşük |
| **GA0** | ROCm env hardening (full config) | ⚠ Sadece `max_split_size_mb:128`; `expandable_segments:True` ve `garbage_collection_threshold:0.8` eksik | Orta |
| **G25** | Plan §22 yeni testler (~50 unit + 15 integration) | ❌ Çoğu yok | **Yüksek** (kabul kriteri için) |

---

## 1B. Doğrulanmış / Gap Olmayan Kalemler (Tekrar Açılmaz)

Bu kalemler önceki turn raporunda "doğrulanmadı" ya da "spekülatif gap" sınıfındaydı; ilgili dosyaları okuduktan sonra **zaten doğru uygulanmış** oldukları görüldü. Plan kapsamından çıkarıldı:

| Eski Madde # | Plan Bölümü | Doğrulama Notu |
|---|---|---|
| ~~G3~~ | MindModel `_init_weights` baseline drift | **YANLIŞ TEŞHİS.** `mind/model/block.py:147-153` `_init_local_linears()` Block.__init__ sonunda çağrılıyor; tüm Linear modüllerine `_custom_init` tag-aware std=0.02 init uyguluyor. Yani MindModel-level recursive init kaldırılsa bile Block kendi içinde halletti. Baseline drift YOK. |
| ~~G5~~ | `step_ramp` engine wiring | **YANLIŞ TEŞHİS.** `mind/evolution/probe.py:214-215` her step `masked_block.step_mask(ramp_steps)` çağırıyor. Mevcut probe pattern'inde tek-wrap aktif olduğu için bu yeterli. `model.step_ramp()` çağrısı multi-wrap senaryosu (örn. promotion + base wrap) **şu an mevcut değil**; ek wiring gereksiz. Sadece §3.A3 minimum dokümantasyon kararı kalır. |
| ~~G15~~ | HyperConnection `take==1` fallback projection | **NO-OP FIX.** Fallback fonksiyonel doğru, route_proj atıl ama performans daha iyi (extra forward yok). Sadece mevcut koda comment eklenebilir; aksi halde değişiklik gereksiz. |
| ~~G17~~ | RoPE base persistence | **DOĞRU.** `rope.py:24,66` `self.base = float(base)` constructor + `reallocate` `self.base` kullanıyor. |
| ~~G18~~ | Snapshot GPU RNG | **DOĞRU.** `snapshot.py:145,225-228` `torch.cuda.get_rng_state_all() / set_rng_state_all` mevcut. |
| ~~G19~~ | generate.py top-k mask shape | **DOĞRU.** `generate.py:71-76` `top_k_vals[:, -1:].expand_as(scaled_logits)` doğru shape. |
| ~~G20~~ | Data quality (`ngram` + `turkish_score` + `HashDeduplicator`) | **DOĞRU.** `quality.py:123-162` üç fonksiyon da var. |

**Sonuç:** Önceki turn'de "Yüksek risk" sınıfına aldığım G3 + spekülatif olarak listelediğim G15/G17-G20 doğrulama sonrası planın kapsamından çıktı. Bu, plan'ı yaklaşık **6 madde + 8 test dosyası** kadar küçülttü.

---

## 2. Bağımlılık Sırası (Atlanamaz)

**Faz A → B → C → D → E → F → G → H.** Her Faz kendinden öncekinin testleri yeşil olmadan başlamaz. Her madde tamamlandığında ilgili **smoke run** + **kendi unit testi** + (uygulanabilirse) **replay raporu kontrol pas** koşulu aranır.

---

## 3. Faz A — Atıl Olanı Canlandır (Engine Wiring)

**Hedef:** Ana planın Bölüm 4, 5 ve 14A.2'sinin fiilen ölü olan tarafları engine'e bağlanır. Bu Faz'a kadar yapılan diğer fix'ler etkisiz kalır.

### A0. ROCm env hardening tamamlama (GA0)

**Sorun:** `mind/runtime_env.py:8-9` sadece `PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:128` set ediyor. Plan §14A.1 tam config istiyor:
```
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128
```

**Karar:**
- `configure_torch_runtime()` plan'ın tam değerini set eder (`setdefault` ile mevcut env override etmez):
  ```python
  os.environ.setdefault(
      "PYTORCH_HIP_ALLOC_CONF",
      "expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128",
  )
  ```
- Aynısı `PYTORCH_CUDA_ALLOC_CONF` için.
- `scripts/verify_rocm.py`: env'i okur, eksik veya farklı değerle çalışırsa **warning** üretir (engine startup'ı bloklamaz).

**Test kabul:**
- `tests/unit/test_runtime_env_alloc_conf.py`: `configure_torch_runtime()` sonrası env değeri tam string eşleşir.

### A1. SignalSnapshot capture + engine passthrough (G1) — KRİTİK

**Sorun:** `mind/training/engine.py:579-608` her tournament çağrısında `signal_snapshot=None` geçiyor; `signals/candidates.py::SignalSnapshot` üreten kod hiçbir yerden çağrılmıyor.

**Önkoşul kod arkeoloji:**
- `mind/signals/collector.py::LayerSignalCollector` mevcut. `snapshot(step)` metodu var; dönen object schema'sı `SignalSnapshot` ile uyumlu mu doğrula.
- Uyumlu değilse: adapter metod `snapshot_for_candidates(...)` ekle.
- Uyumlu ise: doğrudan `signal_collector.snapshot(step)` engine'den geçirilir.

**Karar (adapter varsayımı):**
```python
# mind/signals/collector.py'a:
def snapshot_for_candidates(self, step: int, val_loss: float, train_loss: float) -> SignalSnapshot:
    raw = self.snapshot(step)
    return SignalSnapshot(
        per_layer_entropy=raw.entropy_by_layer,
        per_layer_grad_norm=raw.grad_norm_by_layer,
        per_layer_saturation=raw.saturation_by_layer,
        val_loss=val_loss, train_loss=train_loss, step=step,
    )
```

```python
# engine.py tournament tetiklenmeden hemen önce:
signal_snapshot = None
if signal_collector is not None and active_cfg.triage.topology_signal_bias_n > 0:
    signal_snapshot = signal_collector.snapshot_for_candidates(
        step=progress.step,
        val_loss=float(progress.val_loss) if np.isfinite(progress.val_loss) else float("nan"),
        train_loss=float(last_loss_t.item()) if last_loss_t is not None else float("nan"),
    )
common_kwargs["signal_snapshot"] = signal_snapshot
```

**Yan etki:** `dispatcher.enumerate_all_actions(..., signal_snapshot=snap)` zaten parametre alıyor; topology enumerate sırası snapshot'a göre değişir. `apply_topology` ve `apply_mutation` snapshot'ı `build_cross_connection`'a forward eder; MultiSkip depth'leri snapshot'tan türetilir.

**Test kabul:**
- `tests/integration/test_engine_signal_snapshot_passthrough.py`: 1-tournament fake engine run → `apply_topology` çağrısının `signal_snapshot` parametresi `None` olmamalı (mock üzerinden assert).
- `tests/unit/test_collector_snapshot_for_candidates.py`: collector → `SignalSnapshot` schema round-trip.

### A2. `gradient_underflow_collapse` veto entegrasyonu (G4)

**Sorun:** `PrecisionContext.detect_scale_collapse()` ve `cfg.scaler_underflow_floor=8.0` mevcut; `probe.py` her step sonunda kontrol etmiyor; `triage._HARD_VETO_REASONS` (line 54) underflow değerini içermiyor.

**Karar:**

1. `mind/evolution/probe.py::run_probe` step döngüsünde optimizer.step çağrısından sonra:
   ```python
   if precision is not None and precision.detect_scale_collapse():
       return {
           "veto_reason": "gradient_underflow_collapse",
           "bucket_val_loss": bucket_losses, "loss_eval_pts": loss_eval_pts,
           "grad_norm_history": grad_norm_history,
           "param_delta_M": float(probe_param_delta_M),
           "probe_param_delta_M": float(probe_param_delta_M),
           "net_param_delta_M": float(net_param_delta_M),
           "probe_wall_clock_sec": time.time() - t0,
           "during_ramp": (masked_block is not None and step < ramp_steps),
       }
   ```

2. `mind/evolution/triage.py:54` `_HARD_VETO_REASONS` set'ine `"gradient_underflow_collapse"` eklenir.

3. **Tek otorite ilkesi:** `SelectionConfig`'e `hard_veto_reasons: frozenset[str]` alanı eklenir, `triage._HARD_VETO_REASONS` ve `tournament` benzeri set'ler buradan okuyacak şekilde refactor edilir. Hardcode + config çift kaynak yasak. (Bu refactor küçük; mevcut iki kullanım noktası var.)

**Test kabul:**
- `tests/unit/test_precision_scale_collapse.py`: scaler scale < 8.0 → `detect_scale_collapse()` True.
- `tests/integration/test_probe_underflow_veto.py`: mock'lu fake forward → `veto_reason="gradient_underflow_collapse"`.
- `tests/unit/test_triage_hard_veto_includes_underflow.py`: stage-1 underflow → survivor pool'a girmez.

### A3. `step_ramp` durum notu — fix gereksiz (eski G5 azaltılmış)

**Doğrulama sonucu:** `mind/evolution/probe.py:214-215` zaten `masked_block.step_mask(ramp_steps)` çağırıyor. Pratikte tek-wrap aktif olduğu için `model.step_ramp(ramp_steps)` çağrısı **gerekli değil**.

**Tek aksiyon:** `MindModel.step_ramp(ramp_steps)` metoduna docstring güncellemesi — "şu an aktif çağıran yok; gelecekte multi-wrap senaryolar için API yüzeyi olarak korunuyor". Aksi halde değişiklik yok.

---

## 4. Faz B — AdaptiveKController Pattern 8 (G2)

**Hedef:** Plan §6.7'nin tam karşılığı. Mevcut `adaptive_k.py` eski probe_steps controller — silinmeden, sorumluluk ayrımı yapılır.

### B1. Yeni `AdaptiveKController` class

**Dosya:** `mind/evolution/adaptive_k.py` (full rewrite + backward-compat shim).

```python
@dataclass(frozen=True)
class AdaptiveKDecision:
    next_k: int
    rationale: str
    success_rate: float

class AdaptiveKController:
    def __init__(self, history_window: int = 10):
        self.history_window = history_window
        self.outcomes: collections.deque[bool] = collections.deque(maxlen=history_window)

    def register_tournament_outcome(self, mutation_committed: bool) -> None: ...

    def decide_k(self, cfg: SelectionConfig = SELECTION) -> AdaptiveKDecision:
        # min_k / max_k / default_k / hi_thr / lo_thr ← cfg.adaptive_k_*
        # history yetersizse default_k
        # p >= hi_thr → min_k (exploit)
        # p <= lo_thr → max_k (explore)
        # arada → default_k
        ...

    def serialize(self) -> dict: ...
    @classmethod
    def restore(cls, data: dict) -> "AdaptiveKController": ...
```

`SelectionConfig.adaptive_k_*` zaten plan kapsamında eklendi — Faz B sadece tüketiciyi yazıyor.

### B2. Engine entegrasyonu

```python
# engine.py tournament tetiklenmeden hemen önce:
k_decision = engine.k_controller.decide_k(active_cfg)
active_k = k_decision.next_k
# sampling slot allocation: ("no_op", 1) + ("uniform", active_k - 1)
```

`sampling.py::sample_candidates` ve `triage.py::sample_candidates_for_triage` `k_override: int | None = None` parametresi alır; verilmezse `cfg.candidates_per_tournament` ya da `cfg.triage.stage1_candidates` kullanılır.

Tournament sonu:
```python
engine.k_controller.register_tournament_outcome(outcome.verdict.winner_idx is not None)
```

### B3. Eski `decide_probe_steps` deprecation

- `mind/evolution/adaptive_k.py::decide_probe_steps` silinmez (caller'lar bozulmasın).
- İçi `throughput.py::decide_probe_steps_from_wallclock` (yeni) çağrısına delege olur + `DeprecationWarning`.
- `throughput.py`'ye yeni fonksiyon eklenir; Pattern 9 (wall-clock %15 budget) sorumluluğunu açıkça üstlenir.
- Mevcut `tests/unit/test_adaptive_k_throughput.py` eski API'yi test ediyor: yeni API'ya migrate edilir (`test_adaptive_k_controller.py` adıyla); eski test deprecation warning + delegate path doğrulayan minimal hale gelir.

### B4. EngineSMState'e adaptive_k_state serialize

`mind/training/state_machine.py::EngineSMState`'e:
```python
adaptive_k_state: dict | None = None
```
- `to_dict()` ve `from_dict()` round-trip eder.
- Engine her tournament sonunda `sm_state.adaptive_k_state = engine.k_controller.serialize()`.
- Checkpoint resume sonrası `engine.k_controller = AdaptiveKController.restore(sm_state.adaptive_k_state)`.
- Backward compat: `from_dict` defensive `data.get("adaptive_k_state", None)` ile yükler; eski ckpt'ler fresh controller ile başlar.

**Test kabul:**
- `tests/unit/test_adaptive_k_controller.py`: 10/10 success → K=4; 1/10 → K=6; 4/10 → K=5.
- `tests/unit/test_adaptive_k_config_authority.py`: `cfg.adaptive_k_high_threshold=0.4` inject → 3/10 K=5, 5/10 K=4.
- `tests/unit/test_adaptive_k_history_build.py`: < 5 outcome → default, rationale "history-building".
- `tests/unit/test_adaptive_k_serialize.py`: round-trip.
- `tests/integration/test_engine_adaptive_k_wiring.py`: 20 tournament fake run → winner-rate'e bağlı K trajectory.
- `tests/unit/test_adaptive_k_deprecation.py`: eski `decide_probe_steps` çağrısı `DeprecationWarning` + doğru delegate.

---

## 5. Faz C — Sözleşme Düzeltmeleri

### C1. CompositePreTournamentGate + TrainValGapMonitor (G6)

**Dosya:** `mind/signals/monitors.py` (mevcut, plato detector var; sadece eklenir).

```python
@dataclass
class CompositePreTournamentGate:
    grad_max_factor: float = 5.0
    gap_max_factor: float = 2.0
    gap_window: int = 1000
    step_window: int = 500

    def evaluate(
        self,
        history: list[dict],
        prec_ctx: PrecisionContext,
        last_tournament_step: int,
        current_step: int,
        cfg: SelectionConfig,
    ) -> GateDecision:
        # Şartlar (hepsi tatmin):
        #   - val_loss sonlu
        #   - son gap_window: train_val_gap < gap_max_factor × baseline
        #   - son step_window: grad_norm p99 < grad_max_factor × no_op p99
        #   - rearm_after_tournament_steps geçmiş
        #   - prec_ctx.detect_scale_collapse() False
        ...

@dataclass
class TrainValGapMonitor:
    window: int = 1000
    def update(self, train_loss: float, val_loss: float, step: int) -> None: ...
    def is_drifting(self) -> bool: ...
```

**Engine entegrasyonu:** plato + composite gate **AND** mantığı:
```python
if sig.fired and composite_gate.evaluate(...).fire:
    ... tournament tetikle ...
```

**Risk:** Gate çok sıkı olursa tournament hiç firelanmaz. Default değerler `[[reference_evolutionai_runtime]]` baseline'larından çıkarılır; gerçek bir 10-tournament run'dan sonra tune edilir.

**Test kabul:**
- `tests/unit/test_composite_gate.py`: drifting gap → FIRE etmez; healthy → FIRE.
- `tests/unit/test_train_val_gap_monitor.py`: pozitif/negatif/sabit gap.
- `tests/integration/test_engine_composite_gate_blocks_tournament.py`: scale collapse durumunda plato fire olsa bile tournament açılmaz.

### C2. ArenaRecord `phase` rename + promotion satırı + commit_id + demoted_stage2 (G12 + G13 + G14 + G16) — ATOMİK PAKET

**Önemli:** Bu 4 madde aynı `ArenaRecord` alanları üzerinde çalışıyor; advisor uyarısı (C3↔C7 collision) bunun atomik tek-commit olmasını gerektiriyor. Bireysel ilerletme yasak.

#### C2.1 `tournament_stage` → `phase` rename (G12)

- `ArenaRecord.tournament_stage` → `ArenaRecord.phase` (default `"stage2"`).
- `orchestrator._record_to_arena` `tournament_stage="stage2"` → `phase="stage2"`.
- `triage._write_triage_log` `"tournament_stage": "stage1"` → `"phase": "stage1"`.
- `replay.py` field okumalarında defensive read: `r.get("phase") or r.get("tournament_stage")`. Eski log satırları backward compat.

#### C2.2 Promotion ayrı satır + `phase="promotion"` (G16)

- `_run_growth_promotion` sonunda, promotion attempted ise **ayrı bir `ArenaRecord`** üretilir:
  ```python
  promo_record = ArenaRecord(
      tournament_id=tournament_id,
      candidate_idx=idx,
      action=action,
      phase="promotion",
      promotion_outcome="promoted" if stats.gate_pass else "demoted_final",
      promotion_mean_gain=float(stats.mean_gain),
      ...
  )
  log.append(promo_record)
  ```
- Orijinal `_record_to_arena` satırları `phase="stage2"` kalır; `promotion_outcome` yine doldurulur (tutarsızlık olmasın, dual-view).
- Replay aracı `phase=="promotion"` satırlarını ayrı sayar; `growth_promotion_success_rate` doğru hesaplanır.

#### C2.3 `demoted_stage2` enum kullanımı (G14)

- `orchestrator._record_to_arena` promotion_outcome belirleyici genişler:
  ```python
  promotion_outcome = "n/a"
  if probe.get("promotion_attempted"):
      promotion_outcome = "promoted" if probe.get("promotion_passed") else "demoted_final"
  elif probe.get("eliminated_at_stage2"):    # YENİ flag
      promotion_outcome = "demoted_stage2"
  ```
- `probe["eliminated_at_stage2"]`: stage-2'de eleme yiyip promotion'a hiç gitmemiş adaylar için orchestrator set eder.

#### C2.4 `commit_id` + `rolled_back_at` yazıcı (G13)

**Rollback netleştirme:** "Rollback" = master plan §9 watchdog mekanizmasının evrim geri alması. COMMIT sonrası 8000 step val_loss izlenir; threshold aşılırsa model pre-commit snapshot'a döner. Bu **mevcut sürecin parçası** (`mind/training/state_machine.py::tick_watchdog`, `mind/evolution/watchdog.py`). Plan §1.1 alan listesinde `commit_id` + `rolled_back_at` zaten istiyor; sadece **yazıcı entegrasyonu** eksik.

- COMMIT path'inde:
  ```python
  import secrets
  commit_id = secrets.token_hex(8)
  # winner record yazılırken: commit_id=commit_id
  ```

- Engine watchdog rollback tetiklendiğinde: **yeni satır** ekle (orijinal commit satırı immutable kalır). `phase` enum genişletilmez (advisor önerisi); rollback satırı `phase="stage2"` kalır, `rolled_back_at` alanı tek başına discriminator görevi yapar:
  ```python
  rollback_record = ArenaRecord(
      tournament_id=original_tid,
      candidate_idx=original_winner_idx,
      action=original_action,
      phase="stage2",                  # plan §1.1 enum'u bozulmaz
      commit_id=original_commit_id,
      rolled_back_at=current_step,
  )
  log.append(rollback_record)
  ```

- Replay aracı aynı `commit_id` için iki+ satır görürse: ilki commit (`rolled_back_at=None`), ikincisi rollback (`rolled_back_at=<step>`). Discriminator tek alanlı: `if r.get("rolled_back_at") is not None: # rollback event`.

**`phase` enum değişmez:** Plan §1.1'in `"stage1" | "stage2" | "promotion"` üçlüsü korunur. Rollback olayı semantik olarak "stage2 commit'in geri çevrilmesi"dir; `rolled_back_at` zaten alan olarak var, ek enum değeri gerekmez.

**Test kabul (C2 paketi):**
- `tests/unit/test_arena_phase_rename.py`: yazılan log satırlarında `phase` field doğru; eski log satırları (`tournament_stage`) replay'de düzgün okunur.
- `tests/integration/test_promotion_logs_dedicated_row.py`: promotion attempted bir tournament → arena log'da `phase="promotion"` satırı var.
- `tests/integration/test_arena_rollback_event.py`: commit + watchdog rollback → 2 satır aynı commit_id, ikincide `rolled_back_at` dolu, `phase="rollback"`.
- `tests/unit/test_arena_commit_id_unique.py`: 100 commit → 100 unique commit_id.
- `tests/integration/test_replay_phase_aware_counting.py`: replay raporu `growth_promotion_success_rate` doğru hesaplar (sadece `phase="promotion"` satırlarından).

### C3. `__init__.py` exports + dispatcher re-export (G23)

- `mind/mutations/dispatcher.py` __all__'a `mutation_type`, `same_type_streak` eklenir.
- `mind/evolution/__init__.py`, `mind/training/__init__.py`, `mind/server/__init__.py` plan §15.8 listesindeki public API'ları export eder.
- `mind/server/routes/__init__.py` `__all__ = []`.

**Test kabul:**
- `tests/unit/test_public_api_exports.py`: her __init__.py'nin export ettiği isimleri import edebilmek.

### C4. HyperConnection `take==1` fallback comment (G15)

Sadece comment ekle, kod değişmez:
```python
if take == 1:
    # route_proj atıl: tek-kaynak fallback'inde gate*prior[-1] yeterli
    # (softmax(1-vec)=1.0; ek forward gereksiz, performans tercihi).
    return x + gate * prior[-1]
```

---

## 6. Faz D — Scheduler + Width Surgery Polish

### D1. `surgical_widen_optimizer_state` separate API (G8)

**Karar:**
- `mind/training/optimizer.py`'ye eklenir:
  ```python
  @torch.no_grad()
  def surgical_widen_optimizer_state(
      optimizer: torch.optim.AdamW,
      model: nn.Module,
      width_metadata: dict,    # layer_idx + src_idx + counts
  ) -> None:
      """Width grow sonrası AdamW exp_avg/exp_avg_sq tensörlerine yeni satırları
      replication_map'ten kopyala (src_counts bölünmesi dahil). Uyuşmazlıkta
      optimizer rebuild + warning fallback."""
      ...
  ```
- `orchestrator._map_width_tensor` mantığı bu fonksiyona taşınır; orchestrator çağrı yapar.
- Backward compat: `_map_width_tensor` private helper silinir, kullanım `surgical_widen_optimizer_state` üzerinden.

**Test kabul:**
- `tests/unit/test_width_optimizer_surgery.py`: width grow → AdamW exp_avg yeni satırlarda src ile aynı (src_counts bölünmüş).
- `tests/unit/test_width_optimizer_surgery_fallback.py`: bozulmuş width_metadata → rebuild + warning.

### D2. `WSDSchedule.apply_new_param_rewarmup` (G7 partial)

**Karar:**
- `mind/training/scheduler.py::WSDSchedule`'a eklenir:
  ```python
  def apply_new_param_rewarmup(
      self,
      new_param_groups: list[dict],
      rewarmup_steps: int,
      rewarmup_floor_factor: float = 0.1,
  ) -> None:
      """Yeni param'lar için ayrı LR ramp; mevcut param'ları etkilemez."""
      ...
  ```
- `build_optimizer` yeni param'ları ayrı group oluşturabilir (parameter `new_param_names: set[str] | None = None`).

### D3. Engine commit family → growth_damp seçimi (G7 partial)

`engine.py:610-639` commit ailesine bakar:
```python
from mind.mutations._classify import mutation_type
commit_family = mutation_type(outcome.verdict.winner_action)
if commit_family in ("width", "depth", "dup", "topology"):
    sched.set_post_commit_damp(window=cfg.post_growth_damp_window, factor=cfg.post_growth_damp_factor)
else:
    sched.set_post_commit_damp(window=cfg.post_commit_damp_window, factor=cfg.post_commit_damp_factor)
last_commit_step = progress.step
```

`WSDSchedule.set_post_commit_damp(window, factor)` runtime'da damp parametrelerini değiştirir.

**Test kabul:**
- `tests/unit/test_post_growth_damp_window.py`: width commit → window=200 factor=0.70; atom commit → window=100 factor=0.85.
- `tests/integration/test_post_grow_rewarmup.py`: width grow → yeni param'lar 200-step rewarmup; mevcut param'ların LR damped global.

---

## 7. Faz E — Bölüm 14: SkyLadder + IntraDoc + SDPA Toggle (G9)

**D2 kararı (kullanıcı onayı, 2026-05-16):** E1-E4 hepsi tam uygulanır. Memory invariant `[[project_skyladder_ramp_observable_not_active]]` **kaldırılır**; SkyLadder ramp gerçek aktif moda geçer. Plan §14 master plan'la tam uyumlu hale gelir.

**Memory update:** D2 kararı sonrası `project_skyladder_ramp_observable_not_active.md` memory dosyası **yeniden yazılır**: "Faz E ile artık aktif; IntraDoc + SDPA toggle implement edildi; eski observable-only notu tarihsel".

### E1. SkyLadderConfig + aktif ramp schedule + corpus seq_len bumping

**Eski observable-only sınırı genişletmesi:** Memory `project_skyladder_ramp_active.md` notu, eski "deferred corpus extension" kararını da kapatıyor. Faz E1 hem **model buffer** hem **corpus** seq_len'ini günceller. Aksi halde ramp event fire'lasa bile train batch'leri eski seq_len kalır → görünüşte aktif, gerçekte observable (eski sorunun aynısı).

`mind/config.py`'a:
```python
@dataclass(frozen=True)
class SkyLadderConfig:
    start_seq_len: int = 8
    end_seq_len: int = 2048
    expansion_step_interval: int = 8
    expansion_step_delta: int = 1
    expansion_token_budget_fraction: float = 0.60
    enabled: bool = True   # Faz E ile aktif (D2 kararı)
```

`mind/data/corpus.py::MemmapCorpus`'a yeni metod:
```python
def set_seq_len(self, new_seq_len: int) -> None:
    """Update the slicing window without touching the memmap data.

    Memmap dosyası değişmez; sadece random_batch'in pencere uzunluğu güncellenir.
    Yeni seq_len mevcut data boundary'sini aşmıyorsa O(1) op."""
    if new_seq_len <= 0:
        raise ValueError(f"new_seq_len must be > 0, got {new_seq_len}")
    self.seq_len = int(new_seq_len)
```

`mind/training/skyladder.py::apply_ramp` (engine entegrasyonu):
- Schedule: `w(t) = min(w_e, w_s + (t / expansion_step_interval) * expansion_step_delta)`.
- `enabled=True` ramp tetiklendiğinde **üç adım**:
  1. Her `model.modules()`'da `reallocate(new_max_seq)` çağrısı (RoPE, Kerple, position bias buffers).
  2. Engine'in `train_corpus` + `val_corpus` + `bucket_corpora` (her bir bucket için) `set_seq_len(new_max_seq)` çağırır.
  3. `EngineConfig.seq_len` mutable wrapper üzerinden güncellenir (progress objesine yansır).
- `empty_cache()` sadece "büyük" rampa adımlarında (≥%50 artış); küçük adımlarda değil.
- TournamentSnapshot freeze sırasında `apply_ramp` no-op (mevcut `should_ramp_now(tournament_active=True)` kontrolü zaten var).

**Risk:** `set_seq_len(new_len)` data boundary'sini aşıyorsa (memmap toplam token sayısı yetersizse) `IndexError` riski. Defensive: `MemmapCorpus.set_seq_len` `new_seq_len > self.total_tokens` durumunda `ValueError` fırlatır.

**Test:**
- `tests/unit/test_skyladder_active_schedule.py`: schedule doğru hesaplanır.
- `tests/unit/test_memmap_set_seq_len.py`: `set_seq_len(512)` sonrası `random_batch` 512-token döner.
- `tests/integration/test_skyladder_active_ramp.py`: `apply_ramp` → model RoPE buffer reallocated **AND** `_draw_train_batch` yeni seq_len ile çalışır (eski observable-only durumu kapanır).
- `tests/unit/test_skyladder_freeze_safety.py`: TournamentSnapshot içinde ramp_step no-op.
- `tests/integration/test_skyladder_ramp_corpus_sync.py`: `apply_ramp` sonrası `train_corpus.seq_len == new_max_seq` **ve** model RoPE.max_seq_len == new_max_seq.

### E2. IntraDoc masking

**Dosya:** `mind/data/masking.py` (yeni) veya `mind/data/buckets.py`'a ek:
```python
def build_intradoc_mask(token_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Returns (B, S, S) bool mask. True = attention YASAK."""
    B, S = token_ids.shape
    doc_id = (token_ids == eos_token_id).long().cumsum(dim=1)
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=token_ids.device), diagonal=1)
    return causal | (~same_doc)
```

**Block forward entegrasyonu:** `mind/model/block.py` + tüm attention modülleri (`softmax.py`, `relu2.py`, `sigmoid.py`, `differential.py`) opsiyonel `intradoc_mask` parametre alır. SDPA çağrıları `is_causal=True` → `attn_mask=combined_mask` refactor.

**Toggle:** `TrainPreset.intradoc_masking: bool = True` zaten config'te tanımlı. Engine bu flag'i okuyup model forward'a geçirir. Tokenizer'dan `eos_token_id` alınır.

**Test:**
- `tests/unit/test_intradoc_mask.py`: 2-doc packed sekans → doc-1 token'ları doc-2'yi göremez.
- `tests/integration/test_block_intradoc_forward.py`: intradoc_mask aktif → attention pattern doğru.

### E3. SDPA backend dynamic toggle

**Dosya:** `mind/model/attention/_sdp_kernel.py` (yeni) veya block'a inline:
```python
@contextmanager
def select_sdp_backend(seq_len: int, threshold: int = 512):
    if seq_len <= threshold:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            yield
    else:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=True, enable_math=True
        ):
            yield
```

`RuntimeConfig.sdp_math_threshold_seq_len = 512` zaten config'te (line 39). Block forward `select_sdp_backend(x.shape[1], threshold=RUNTIME.sdp_math_threshold_seq_len)` kullanır.

E4 pretest sonucuna göre threshold runtime'da ayarlanır (efficient backend mask honor etmiyorsa → threshold=2048, math zorunlu).

**Test:**
- `tests/integration/test_sdp_backend_toggle.py`: seq=256 → math kullanılır; seq=1024 → efficient.

### E4. `verify_efficient_attn_honors_mask()` pretest

`scripts/verify_rocm.py`'a eklenir; çıktısı `logs/rocm_pretest.json`'a yazılır. Engine startup pretest sonucuna göre `RuntimeConfig.sdp_math_threshold_seq_len` değerini ayarlar (efficient mask honor etmiyorsa → 2048, math zorunlu).

**Test:** `tests/integration/test_verify_rocm_efficient_pretest.py`: pretest exit code 0; JSON çıktısı `attn_mask_honored: bool` içerir.

---

## 8. Faz F — Server WS Broadcaster + Verify Health (G10, G11)

### F1. `mind/server/ws.py` LiveBroadcaster

```python
class LiveBroadcaster:
    def __init__(self):
        self.subscribers: set[asyncio.Queue] = set()
    async def subscribe(self) -> AsyncIterator[dict]: ...
    async def publish(self, channel: str, event: dict) -> None: ...

LIVE = LiveBroadcaster()
```

Mevcut `signals_live.py`, `skyladder_live.py`, `tournament_live.py` `LIVE.publish(channel, event)` çağırır (ek olarak; eski API'lar geçiş süresince korunur).

### F2. `GET /ws/live?channel=...` endpoint

`mind/server/app.py`'ye WebSocket endpoint eklenir. Channel filter: `tournament|signals|skyladder|all`.

### F3. `GET /api/verify/health` structured degraded

`mind/server/routes/verify.py`:
```python
@router.get("/health")
def verify_health() -> dict:
    checks = {
        "rocm": _check_rocm(),
        "tokenizer": _check_tokenizer(),
        "checkpoint_dir": _check_ckpt_dir(),
        "scaler_floor": _check_scaler_floor(),
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    status = "ok" if not failed else "degraded" if len(failed) < len(checks) else "down"
    return {"status": status, "checks": checks}
```

`POST /api/verify/full` mevcut tam check (değişmez).

**Test kabul:**
- `tests/integration/test_verify_health.py`: missing tokenizer → status=degraded, checks.tokenizer.pass=False.
- `tests/integration/test_ws_live_publish.py`: publish → subscriber message alır.

---

## 9. Faz G — Doğrulanmamış Küçük Maddeler (G22, G24)

### G.1 Engine instrumentation `EVOL_FREEZE_DEBUG` gating (G22)

**Önce kontrol:** `mind/training/engine.py` içinde freeze/stutter instrumentation kodu var mı? Yoksa: hiçbir aksiyon (gating gereksiz). Varsa: env-gated wrap.

### G.2 Web UI sayfaları (G24)

**Önce kontrol:** `mind/server/static/app.js` + HTML mevcut sayfalar nedir? Plan §20: `/replay`, `/tokenizer`, `/topology`, `/signals/snapshot` — eksik olan için minimum HTML + fetch eklenir. Buton-only kuralı.

---

## 10. Faz H — Kabul Kriteri + Çapraz (G25 — kısmi)

### H1. Kabul kriteri replay run (Bölüm 22.4)

**Önkoşul:** Faz A-G yeşil.

**D3 kararı (kullanıcı onayı, 2026-05-16):** Direkt **full preset** ile tek run (600-step probe × 5 candidate × 50 tournament). Tahmini wall-clock: ~8 saat (RX 6650 XT, ~10 dk/tournament). Tune cycle olursa her iter +8 saat.

**Kabul kriterleri:**
- `winners_worse_than_no_op_bucket_mean == 0`
- `winners_worse_than_no_op_worst_bucket == 0`
- `topology_commit_after_material_gate_rate < topology_commit_rate` (gate filtreliyor)
- `growth_promotion_success_rate > 0` (growth canlı)
- En yüksek `family_repeat_rate` < 0.5 (anti-stagnation)

Kabul edilmezse: en küçük gap'i geriye dönüp tune et (config eşikleri). Bu adım Faz H'in **bekleme noktasıdır** — kabul kriteri sağlanmadan plan tamamlanmaz.

### H2. Çapraz integration testleri

- `tests/integration/test_full_tournament_v2_log.py`: tournament → tüm yeni alanlar (commit_id, phase, demoted_stage2) doğru yazılır.
- `tests/integration/test_topology_signal_pipeline.py`: snapshot → enumerate → triage shortlist → apply → forward → commit → arena log target_layer doğru.
- `tests/integration/test_width_full_pipeline.py`: width grow → surgical_widen → post-grow rewarmup → damping → commit → ckpt save/load.
- `tests/integration/test_cross_layer_migration_end_to_end.py`: eski ckpt (single+multi+hyper) → yeni kod → load → forward → train 100 step.

### H3. Smoke run + verify_v0

`scripts/verify_v0.py` ve `tests/smoke/test_engine_100step.py` her büyük Faz sonunda yeşil olmak zorunda. Faz tamamlanma kriteri.

---

## 11. Bağımlılık Sırası Özeti

```
Faz A (engine wiring)                                — KRİTİK
  ├─ A0  ROCm env hardening tamamlama (GA0)
  ├─ A1  SignalSnapshot capture + passthrough (G1)
  ├─ A2  underflow veto wiring (G4)
  └─ A3  step_ramp docstring (G5 azaltılmış)
       [test backfill, A testleri yeşil]

Faz B (Adaptive K Pattern 8)
  ├─ B1  AdaptiveKController class (G2)
  ├─ B2  Engine entegrasyonu (k_override)
  ├─ B3  decide_probe_steps deprecation
  └─ B4  EngineSMState adaptive_k_state serialize
       [test backfill]

Faz C (sözleşme — atomik C2 paketi içinde)
  ├─ C1  CompositePreTournamentGate + TrainValGapMonitor (G6)
  ├─ C2  ArenaRecord phase paketi (G12+G13+G14+G16)  ← ATOMİK
  ├─ C3  __init__.py exports (G23)
  └─ C4  HyperConnection take==1 comment (G15)
       [test backfill]

Faz D (scheduler + width)
  ├─ D1  surgical_widen_optimizer_state (G8)
  ├─ D2  apply_new_param_rewarmup (G7)
  └─ D3  growth_damp seçimi (G7)
       [test backfill]

Faz E (SkyLadder + IntraDoc + SDPA) — D2 KARARI: E1-E4 tam
  ├─ E1  SkyLadderConfig + aktif ramp schedule
  ├─ E2  IntraDoc masking
  ├─ E3  SDPA dynamic toggle
  ├─ E4  verify_efficient_attn pretest
       [test backfill — hepsi]

Faz F (server)
  ├─ F1  LiveBroadcaster + ws.py (G10)
  ├─ F2  /ws/live endpoint
  └─ F3  /api/verify/health degraded (G11)
       [test backfill]

Faz G (küçük gap)
  └─ G24 Web UI sayfaları (replay/tokenizer/topology/signals)
       [G22 §1B'ye taşındı — instrumentation kodu yok, gating gereksiz]
       [test backfill]

Faz H (kabul + çapraz)
  ├─ H1  Kabul run [D3: direkt full preset, ~8+ saat]
  ├─ H2  Çapraz integration testleri
  └─ H3  Smoke run + verify_v0
```

---

## 12. Kapatılan Kararlar (kullanıcı onayı 2026-05-16)

| # | Karar | Sonuç |
|---|---|---|
| **D1** | Uygulama yetkisi | **Claude** (ben) Faz A'dan başlayarak uygular; her Faz sonu rapor + onay isterim |
| **D2** | Faz E kapsamı | **E1-E4 tam** — IntraDoc + SDPA toggle dahil. Memory invariant `[[project_skyladder_ramp_observable_not_active]]` kaldırılır/güncellenir |
| **D3** | Faz H1 kabul run | **Direkt full preset** (~8+ saat tek run) |
| **G13** | Rollback arena log'a yazılsın mı | **Evet** (G13 plan'da) — `commit_id` + `rolled_back_at` yazıcı entegrasyonu; `phase` enum genişletilmez, `rolled_back_at` discriminator |

---

## 13. Risk ve Kabul Edilen Trade-off'lar

1. **Faz E E2+E3 askıda** (D2 kararı bekleniyor); plan §14 tam karşılığı bu Faz'da değil — kullanıcı kararı gerekiyor.
2. **`commit_id` yeni alan**: backward compat reader `r.get("commit_id", None)` ile tolere eder; eski log satırları "commit_id eksik" olarak işaretlenir.
3. **Kabul kriteri H1 başarısız olursa plan kapanmaz**: en küçük gap'i geriye dön, config eşiklerini tune et. "Eksiltme yasak" invariant'ı (§0.10) replay kabul edilmediği sürece sonraki Faz'lara geçişi engeller.
4. **Test backfill volüm**: ~30+ yeni test dosyası (önceki taslak ~50'ydi; doğrulama sonrası küçüldü); her Faz kendi içinde küçük partilerle ilerler; tek seferlik patlama yok.
5. **C2 atomik paket**: rename + promotion satırı + commit_id + demoted_stage2 aynı `ArenaRecord` üzerinde çalışıyor; advisor uyarısı C3↔C7 collision'ı tek-commit ile çözüldü.
6. **`step_ramp` ileride multi-wrap senaryolar için API yüzeyi olarak duruyor**; şu an çağıran yok ama bilinçli karar (advisor doğrulamasıyla).

---

## 14. Doc Update Pasajları

Faz tamamlandıkça:
- `MASTER_PLAN_COMPLIANCE_IMPLEMENTATION_PLAN.md`: ilgili bölümlerin yanına `[remediation: Faz X tamamlandı, commit <hash>]` rozeti. Spec zayıflatılmaz.
- `MIND_V2_MASTER_PLAN.md`: hiç değişmez (spec).
- `researches/ALL_REPORTS_IMPORTANT_CLAIMS.md`: gap kapatıldıkça `confirmed → fixed` statüsü.
- Memory: D2 kararı "Y" çıkarsa `[[project_skyladder_ramp_observable_not_active]]` memory'si güncellenir.

---

## 15. Tamamlanma Tanımı

Bu plan ancak şu koşullar **hepsi** sağlanırsa tamamlanmış sayılır:

1. Faz A-G'nin tüm test suite'i yeşil.
2. Faz H1 kabul kriteri (50-tournament replay) Bölüm 22.4 eşiklerini karşılar.
3. `MASTER_PLAN_COMPLIANCE_IMPLEMENTATION_PLAN.md`'in 14 invariant'ı kodda canlı — özellikle §0.10 (eksiltme yasak; memory invariant istisnası hariç) ve §0.14 (surgical init).
4. Engine'den geçirilen `signal_snapshot` artık `None` değil (smoke run telemetrisinde doğrulanır).
5. AdaptiveKController state checkpoint serialize/restore round-trip pass.
6. Web UI'da Bölüm 20'deki sayfaların hepsi erişilebilir (en az minimum HTML + fetch).
7. `git status` temiz; tüm değişiklikler commit'li; her Faz ayrı commit veya birleşik PR.

Bu noktaya kadar planın hiçbir maddesi atlanamaz, ertelenemez, "sonraki sürüme" alınamaz. Memory `[[project_skyladder_ramp_observable_not_active]]` istisnası D2 kararı ile yönetilir.
