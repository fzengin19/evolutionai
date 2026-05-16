# Master Plan Compliance — Nihai Implementasyon Planı

**Tarih:** 2026-05-16
**Statü:** Tek canonical karar. Master Plan'a (MIND_V2_MASTER_PLAN.md) tam sadık, atlamasız, **nihai** implementasyon planı. Bu plan dilimlenmez, MVP'ye bölünmez, "deneme/v1/v2/draft" diye etiketlenmez; aşağıdaki sıra **bağımlılık sırasıdır**, öncelik değil.
**Bağlayıcılık:** Bu plan ile Master Plan arasında çelişki çıkarsa Master Plan kazanır; bu plan güncellenir. Bu plan ile herhangi bir araştırma raporu (Gemini Research §1-§6 dahil) çelişirse bu plan kazanır.

**Versiyonlama yasağı:** Plan, kod, dosya/sınıf/fonksiyon adı, config alanı, test adı, web sayfası veya log şemasında `v0`, `v1`, `v2`, `version`, `draft`, `mvp`, `deneme`, `attempt`, `prototype` gibi versiyonlama/aşamalama terimleri **yasaktır**. Tek istisna: Master Plan'da geçen "V0 Genesis Cell" ifadesi seed mimarinin tarihsel adıdır, terminoloji olarak korunur (yeni eklenmez). Şema güncellemeleri "şema güncellendi, yeni alanlar X" diye anılır; numerik versiyon eklenmez. Yazıcı/okuyucu eski şema satırlarını **alan varlığı kontrolü** ile (`row.get("field", default)`) tolere eder — versiyon numarası karşılaştırması yapılmaz.

---

## 0. Bağlayıcı Invariants (Tüm Maddeler İçin)

Aşağıdaki kurallar tüm bölümlerin üzerindedir. Hiçbir bölüm bunları gevşetemez.

1. **MSG byte-exact contract.** Her mutasyon `mask=0` ile başlatılır; eklendiği anda ana model çıktısı tek bir bit kaymaz. Cross-layer variant'ları için bu, hem mask=0 wrapper'da hem de mask=1 anında (gates=0 ile) korunur.
2. **Selection engine tek skor otoritesidir.** Hiçbir mutator, dispatcher, signal modülü skor üretmez veya ceza uygulamaz. Yardımcı fonksiyonlar (helper) saf hesaplama yapar; karar selection engine'de verilir.
3. **Master Plan source-of-truth.** Spec'te yazan davranış kodda eksikse, kod uygulanır; spec asla zayıflatılmaz.
4. **Yeni mandatory dependency yok.** Tüm yeni iş, mevcut `requirements.txt` ile gerçekleşir. Heuristic'ler saf Python/NumPy/Torch ile yazılır.
5. **No UI knobs.** Hiçbir hyperparameter web UI'a sızmaz; tüm değerler `mind/config.py` preset'lerine girer. Web UI sadece preset seçimi ve gözlem yapar.
6. **No archive number-imports.** Sayılar bu projenin profilinden türetilir (Variant D dosyalarından kopyalanmaz); ilkeler `docs/archive`'dan alınabilir.
7. **Backward checkpoint compatibility zorunlu.** Hiçbir mimari değişiklik mevcut ckpt'leri okunamaz hale getiremez; her şema değişikliği migration ile gelir.
8. **GPU freeze koruması.** Per-forward büyük (activation-sized) yeni allocation yok. Sinkhorn vb. ağır iş sadece K×K (K≤3) scalar matrix üzerinde, apply-time veya signal anında çalışır.
9. **Web-first ortam.** Her yeni gözlemlenebilir (replay raporu, signal candidate çıktısı, topology grafiği) web UI'dan görüntülenebilir hale getirilir.
10. **Eksiltme yasak.** Aşağıda listelenen tüm maddeler eksiksiz uygulanır. "Sonra bakarız", "P2 ertelendi" gibi notlar yoktur.
11. **Sinkhorn-Knopp iteratif normalization YASAK.** HyperConnection ve tüm doubly-stochastic ihtiyacı **exact Birkhoff–von Neumann decomposition** (precomputed permutation matrix basis + softmax convex weights) ile çözülür. Iteratif autograd-içi normalize 8GB RDNA2'de fragmentation üretir.
12. **Causal LM contract.** Routing/gating/auxiliary herhangi bir per-token karar **kendi token'ından sonraki token'ların** bilgisini kullanamaz. `x.mean(dim=1)`, `x[..., -1, :]` (decoder context'inde), packed-sequence cross-doc okuma — yasak. Per-token routing zorunlu.
13. **ROCm env mandatory.** `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128` engine startup'ında set edilmemişse `verify_rocm` warning üretir; mandatory test'ler için CI/local çalıştırmada bu env zorunludur.
14. **MindModel top-level init surgical.** Recursive `for m in self.modules(): if isinstance(m, nn.Linear): init.normal_(...)` pattern'i **yasak**. Submodule init'leri kendi `__init__`'lerinde yapılır; top-level sadece embedding ve lm_head.

---

## 1. Arena Log Şeması (Nihai) + Replay Harness

### 1.1 Arena log nihai şema

Mevcut `arena_log.jsonl` ve `triage_log.jsonl` şemaları replay için yetersiz alanlar taşıyor. Aşağıdaki **nihai zorunlu alan kümesi** yazıcı taraflarınca her satıra yazılır. Eski log satırları okumada `row.get("field", default)` ile tolere edilir; numerik versiyon alanı YOK (invariant: versiyonlama yasağı).

**Zorunlu alanlar (her tournament satırında):**
- `tournament_id: int`
- `phase: "stage1" | "stage2" | "promotion"`
- `action: str | None`
- `family: str` (atom/micro/depth/dup/topology/width parsing'ten)
- `slot_role: str`
- `is_winner: bool`
- `is_no_op: bool`
- `composite_score: float | None`
- `bucket_losses: dict[str, float]` (probe sonu, per bucket)
- `bucket_gains_vs_no_op: dict[str, float]`
- `mean_gain: float | None`
- `risk_adjusted_gain: float | None`
- `worst_bucket_delta: float | None`
- `loss_eval_pts: list[float]`
- `grad_norm_history: list[float]`
- `train_val_gap: float | None`
- `param_delta_M: float`
- `probe_wall_clock_sec: float`
- `veto_reason: str | None`
- `material_gate_decision: "accept" | "reject_normal" | "reject_topology" | "reject_growth" | "n/a"`
- `pareto_wins: int`
- `pareto_bypass_fired: bool`
- `blacklist_hit: bool`
- `cooldown_active: bool`
- `streak_penalty_applied: float`
- `promotion_outcome: "n/a" | "promoted" | "demoted_stage2" | "demoted_final"`
- `commit_id: str | None` (commit edildiyse benzersiz hash; rollback edildiyse `commit_id` aynı kalır + `rolled_back_at: int`)

**Geriye dönük okuma:** Eski şemadaki log satırları okunduğunda eksik alanlar `row.get(field, None)` ile tolere edilir. Replay aracı eksik alanlı satırları "incomplete record" sınıfına alır, bu alanları gerektiren metrikleri "unknown" olarak raporlar. Numerik şema versiyonu kullanılmaz — alan varlığı tek kriter.

**Yazıcı taraf değişiklikleri:**
- `mind/evolution/orchestrator.py`: tournament finalize sırasında v2 alanlarını üretir.
- `mind/evolution/tournament.py`: composite skor + Pareto + material gate kararlarını v2 alanlarına serialize eder.
- `mind/evolution/triage.py`: stage-1 satırlarına `phase="stage1"` etiketi koyar.
- Promotion path: `mind/evolution/probe.py` veya orchestrator'da promotion sonuçları `phase="promotion"` ile yazılır.

### 1.2 Replay aracı

Yeni modül: `mind/evolution/replay.py` (eğitim koduna yan etki yok, sadece okuma/raporlama).

Public API:
```
replay_arena(
    arena_log_path: Path,
    triage_log_path: Path | None = None,
    *,
    window: tuple[int, int] | None = None,   # (min_tournament_id, max_tournament_id)
    output_path: Path | None = None,         # JSON + markdown rapor
) -> ReplayReport
```

`ReplayReport` dataclass alanları:
- `n_tournaments: int`
- `winner_count: int`
- `no_op_winner_count: int`
- `winners_worse_than_no_op_bucket_mean: int` ← hedef: 0
- `winners_worse_than_no_op_worst_bucket: int` ← hedef: 0
- `mean_gain_distribution: dict[str, float]` (p10/p25/p50/p75/p90)
- `risk_adjusted_gain_distribution: dict[str, float]`
- `worst_bucket_delta_distribution: dict[str, float]`
- `family_repeat_rate: dict[str, float]` (her ailenin ardışık tekrar yüzdesi)
- `action_repeat_rate: dict[str, float]` (top 10 en sık tekrar eden action)
- `blacklist_coverage: float` (blacklist'teki action'ların pool'daki oranı)
- `cooldown_coverage: float`
- `topology_commit_rate: float` ve `topology_commit_after_material_gate_rate: float`
- `growth_commit_rate: float`
- `growth_promotion_success_rate: float`
- `material_gate_pass_rate_by_family: dict[str, float]`
- `pareto_bypass_fire_count: int`
- `rollback_rate: float`
- `mean_probe_wall_clock_sec: float`
- `underflow_collapse_count: int` — `gradient_underflow_collapse` veto sayısı (Bölüm 14A.2 tune kuralı için).
- `underflow_collapse_during_ramp_count: int` — bunlardan kaçı SkyLadder ramp window'unda gerçekleşti (ramp + underflow eş zamanlı → false-positive sinyali). %5 eşiği aşılırsa `cfg.scaler_underflow_floor` düşürülür.

Çıktı: JSON (programatik) + Markdown rapor (web UI için).

### 1.2.1 Arena log yazıcı/okuyucu performans katmanı

Mevcut `mind/evolution/arena_log.py` üç ciddi sorun taşıyor (Gemini Research §3 teyit edildi):

- `read_all()` her çağrıda tüm JSONL'i RAM'e yükler. `last_n_tournaments()` ve `__len__()` de bunu çağırır → O(N) memory. 50K tournament × ~25KB/row ≈ 1.2GB RAM tahmini; bu 8GB sistemde ROCm GART page swap'ına yol açar.
- `append_many` her record için ayrı `f.write` yapıyor; tek-shot yazıma çevrilirse sistem-call sayısı düşer.
- Text mode I/O ("a", encoding="utf-8") UTF8 encode katmanı geçer; binary mode + msgspec-style önceden encode edilmiş bytes daha verimli ama **yeni dependency yasak** (invariant §0.4).

**Saf Python çözüm (yeni dependency yok):**

```
class ArenaLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ArenaRecord) -> None:
        line = (json.dumps(record.to_dict(), ensure_ascii=False) + "\n").encode("utf-8")
        with self.path.open("ab") as f:
            f.write(line)

    def append_many(self, records: list[ArenaRecord]) -> None:
        if not records:
            return
        payload = b"".join(
            (json.dumps(r.to_dict(), ensure_ascii=False) + "\n").encode("utf-8")
            for r in records
        )
        with self.path.open("ab") as f:
            f.write(payload)

    def _read_backwards_lines(self, buf_size: int = 8192) -> Iterator[bytes]:
        """O(1) memory, reverse-order line iterator. Çıktı: ham bytes, en yeni → en eski."""
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            leftover = b""
            while pos > 0:
                read_size = min(buf_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size) + leftover
                lines = chunk.split(b"\n")
                leftover = lines[0]
                for line in reversed(lines[1:]):
                    if line:
                        yield line
            if leftover:
                yield leftover

    def last_n_tournaments(self, n: int) -> list[dict]:
        """Reverse-stream; n farklı tournament_id görünce dur. O(1) memory."""
        if n <= 0:
            return []
        collected: list[dict] = []
        seen_ids: set[int] = set()
        for line in self._read_backwards_lines():
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue  # crash-tear korunması
            tid = int(row.get("tournament_id", -1))
            if len(seen_ids) == n and tid not in seen_ids:
                break
            seen_ids.add(tid)
            collected.append(row)
        collected.reverse()
        return collected

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open("rb") as f:
            return sum(1 for _ in f)
```

`truncate_jsonl_to_tournament_index` zaten `os.fsync` + atomic `os.replace` kullanıyor; iyi. Sadece tüm dosyayı RAM'e alan `rows: list[dict]` toplamasını streaming write'a çevirir:

```
def truncate_jsonl_to_tournament_index(path, next_tournament_id) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    tmp = p.with_suffix(p.suffix + ".tmp")
    removed = 0
    with p.open("rb") as f_in, tmp.open("wb") as f_out:
        for line in f_in:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                removed += 1
                continue
            if int(row.get("tournament_id", -1)) >= int(next_tournament_id):
                removed += 1
                continue
            f_out.write(stripped + b"\n")
        f_out.flush()
        os.fsync(f_out.fileno())
    if removed == 0:
        tmp.unlink(missing_ok=True)
        return 0
    os.replace(tmp, p)
    return removed
```

**Test kabul:**
- `tests/unit/test_arena_log_reverse_read.py`: 10K-satırlık log → `last_n_tournaments(5)` peak RAM < 1MB (`tracemalloc` ile ölç).
- `tests/unit/test_arena_log_append_many_atomic.py`: 1000 record `append_many` → tek `f.write` → byte-byte aynı.
- `tests/unit/test_arena_log_corrupted_line_skip.py`: ortada bozuk satır → reverse iterator atlar, sonraki satır okunur.

**msgspec REJECT gerekçesi:** Gemini Research §3 `msgspec.Struct` öneriyor (5-60× hız). Invariant §0.4 (no new mandatory dependency) gereği reddedildi. Saf Python binary I/O + reverse-read yeterli performans katar; tournament/saniye oranı asla bottleneck değil (10 dakikada bir tournament).

### 1.3 Replay web endpoint

- `GET /api/arena/replay?window_start=...&window_end=...` → JSON `ReplayReport`
- `GET /api/arena/replay/report.md` → markdown render
- `GET /api/arena/raw.jsonl?since_tournament=N` → ham log download (Bölüm 15'te de listeli)
- Web UI tarafında basit bir "Replay Raporu" sayfası: pencere seçici + tablolar.

### 1.4 Test kabul

- `tests/unit/test_replay.py`: bilinen sentetik arena_log üzerinde her metriğin beklenen değeri.
- `tests/integration/test_arena_schema_full.py`: tournament çalıştır → tüm nihai alanlar yazılı + okunabilir.
- `tests/unit/test_arena_legacy_record_read.py`: eski şema satırı reader'a verildiğinde eksik alanlar `None`/default, exception fırlatmaz.

---

## 2. Dispatcher: Master Plan Compliance

### 2.1 İmza değişiklikleri

Mevcut: `enumerate_all_actions(model) -> list[str]`
Yeni: `enumerate_all_actions(model, *, watchdog_blacklist: set[str] | None = None, signal_snapshot: SignalSnapshot | None = None) -> list[str]`

Davranış:
- `watchdog_blacklist=None` → mevcut davranış byte-exact aynı.
- `watchdog_blacklist={...}` → blacklist'teki action'lar pool'dan filtrelenir.
- `signal_snapshot=None` → topology mutation enumeration eskisi gibi (tüm kombinasyonlar).
- `signal_snapshot=<snapshot>` → topology mutation enumeration'da target/source layer önceliği bu snapshot'tan gelir (Bölüm 4 ile entegre).

`signal_snapshot` parametresinin amacı **shortlist üretmek değil**; enumeration tamdır, **sıralama** değişir. Selection engine yine kendi sırasını kurar; sadece `triage.sample_candidates_for_triage` snapshot-aware sıraya bias verebilir.

### 2.2 Yardımcı helper'lar (saf, state'siz)

Yeni dosya: `mind/mutations/_classify.py`

```
def mutation_type(action: str) -> Literal["atom","micro","depth","dup","topology","width"]:
    """Action prefix'ine bakar; bilinmeyen prefix'te ValueError fırlatır."""

def same_type_streak(
    candidate_action: str,
    recent_commits: list[str | None],
    *,
    threshold: int = 3,
) -> int:
    """Son `recent_commits` içinde candidate ile aynı tipte ardışık kaç commit var?
    `threshold`'a ulaşmamışsa 0 döner; ulaşmışsa streak uzunluğunu döner.
    Bu fonksiyon ceza UYGULAMAZ; sadece sayı verir."""
```

Dispatcher'ın `dispatcher.py` modülü bu helper'ları **re-export eder**:
```
from mind.mutations._classify import mutation_type, same_type_streak
```

### 2.3 Selection engine tek ceza otoritesi

`mind/evolution/tournament.py` veya `sampling.py` içindeki mevcut anti-stagnation inline mantığı, helper'ları **çağıracak** şekilde refactor edilir. İki yer ceza uygulayamaz. Refactor sonrası:

- Dispatcher: helper'ları sağlar, **ceza uygulamaz**.
- Selection: helper sonucuna göre composite z-score'a ceza ekler (`cfg.streak_penalty`).

Test: aynı tip 3 ardışık commit varsa selection penalty bir kere uygulanır; dispatcher'ın enumerate sonucu cezasız aynı kalır.

### 2.4 Watchdog blacklist akışı

Engine, watchdog rollback sırasında geçici blacklist seti tutar (zaten `EngineSMState` benzeri yapıda). Tournament hazırlığında:

```
actions = enumerate_all_actions(model, watchdog_blacklist=engine.blacklist, signal_snapshot=snap)
```

`triage.run_triaged_tournament` ve `orchestrator.run_tournament` bu çağrıyı kullanır. Eski `blacklist=` parametresi de gerçek bir filtreye dönüşür (şu an sadece `triage.sample_candidates_for_triage` içinde uygulanıyor; enumerate-time filtreleme de eklenir).

### 2.5 Action parsing optimization (`action_utils.py`)

Mevcut `mind/evolution/action_utils.py` üç sorun taşıyor (Gemini Research §1):

- Her çağrıda string `split`/`partition` zinciri çalışır; `enumerate_all_actions` + `sample_candidates_for_triage` + scoring döngülerinde aynı action defalarca parse edilir.
- Malformed action `None` döner — selection engine ile sampler arasında silent failure vektörü oluşturur (Master Plan §1.4 #3 "deterministik tek otorite" ilkesi).
- `_micro_inverse_value` continuous hyperparameter inversion için sadece iki hardcoded değer çiftine bakar (`kerple ±1`, `rope 5000/20000`); A6 continuous mutasyon iniyle uyumsuz.

**Çözüm:**

```
# mind/evolution/action_utils.py

import re
from functools import lru_cache
from typing import Final

MICRO_REGEX:    Final = re.compile(r"^micro:(\d+)\.([^.]+)\.(.+)$")
ATOM_REGEX:     Final = re.compile(r"^(?:atom:)?(\d+)\.([^.]+)\.(.+)$")
TOPOLOGY_REGEX: Final = re.compile(r"^topology:(\d+)\.(.+)$")
WIDTH_REGEX:    Final = re.compile(r"^width:(\d+)\.([^.]+)$")
DEPTH_PREFIXES: Final = ("depth_add:", "depth_remove:", "dup:")


class MalformedActionError(ValueError):
    """Action string Kuark taxonomy'sini ihlal ediyor."""


def _action_family_inner(action: str | None, *, strict: bool) -> str | None:
    """Ortak parse; strict=True malformed'da raise, False → None."""
    if action is None:
        return None
    try:
        if action.startswith("micro:"):
            m = MICRO_REGEX.match(action)
            if not m: raise MalformedActionError(f"micro: {action!r}")
            return f"micro.{m.group(2)}"
        if action.startswith("depth_add:"):    return "depth_add"
        if action.startswith("depth_remove:"): return "depth_remove"
        if action.startswith("dup:"):          return "dup"
        if action.startswith("topology:"):
            m = TOPOLOGY_REGEX.match(action)
            if not m: raise MalformedActionError(f"topology: {action!r}")
            op = m.group(2)
            if "_to_" in op:
                _, _, new = op.partition("_to_")
                return f"topology.{new}"
            return f"topology.{op}"   # additive ops (gelecek genişleme için tolere)
        if action.startswith("width:"):
            m = WIDTH_REGEX.match(action)
            if not m: raise MalformedActionError(f"width: {action!r}")
            return f"width.{m.group(2)}"
        m = ATOM_REGEX.match(action)
        if not m: raise MalformedActionError(f"atom: {action!r}")
        axis, swap = m.group(2), m.group(3)
        if "_to_" not in swap:
            raise MalformedActionError(f"atom swap missing _to_: {action!r}")
        _, _, new = swap.partition("_to_")
        return f"{axis}.{new}"
    except MalformedActionError:
        if strict:
            raise
        return None


@lru_cache(maxsize=4096)
def action_family(action: str | None) -> str | None:
    """**Backward-compat varyant** — malformed'da `None` döner. Mevcut tüm
    caller'lar (sampling.py, tournament scoring, watchdog inverse lookup) bu
    formu None-tolerant kullanıyor; davranış byte-exact aynı kalır."""
    return _action_family_inner(action, strict=False)


@lru_cache(maxsize=4096)
def action_family_strict(action: str | None) -> str | None:
    """**Strict varyant** — malformed'da `MalformedActionError` fırlatır.
    Yeni kod (dispatcher refactor sonrası `enumerate_all_actions`, replay
    validator, schema test'leri) bu formu kullanır. Action contract'ı zorla
    enforce edilmesi gereken yerlerde tercih edilir."""
    return _action_family_inner(action, strict=True)


@lru_cache(maxsize=4096)
def triage_family(action: str | None) -> str:
    if action is None: return "noop"
    if action.startswith("width:"):     return "width"
    if action.startswith("topology:"):  return "topology"
    if action.startswith(DEPTH_PREFIXES): return "depth"
    if action.startswith("micro:"):     return "micro"
    if ".ffn." in action:       return "ffn_act"
    if ".attention." in action: return "attn_act"
    if ".position." in action:  return "position"
    if ".norm." in action:      return "norm"
    return "other"


@lru_cache(maxsize=4096)
def inverse_action(action: str | None) -> str | None:
    """Logical inverse, atomic same-layer swap'lar için. Continuous için None."""
    ...   # (atom/topology ters çevirme aynı; micro için aşağıda)


_MICRO_DISCRETE_INVERSES: Final[dict[str, dict[float, str]]] = {
    "kerple_slope":   {-1.0: "1", 1.0: "-1"},
    "rope_base_freq": {5000.0: "20000", 20000.0: "5000"},
    # Yeni A6 mutation registerlandığında buraya tek-satırla eklenir.
}


def _micro_inverse_value(param: str, value: str) -> str | None:
    """Discrete map → exact inverse; continuous mutation → None (caller pre-mutation
    snapshot'ından okuyarak inversion yapar). MalformedActionError fırlatmaz —
    inverse_action zaten None tolere ediyor."""
    try:
        v = float(value)
    except ValueError:
        return None
    table = _MICRO_DISCRETE_INVERSES.get(param)
    if table is None:
        # prefix fallback (kerple_bias → kerple_slope mapping varsa)
        for key, val_table in _MICRO_DISCRETE_INVERSES.items():
            if param.startswith(key.split("_", 1)[0] + "_"):
                table = val_table
                break
    if table is None or v not in table:
        return None
    return table[v]
```

**Continuous inverse gerçek çözüm:** A6 continuous hyperparameter mutasyonları için inverse string-tabanlı çözümle hiçbir zaman güvenilir olmayacak. Watchdog rollback **pre-event snapshot** (zaten `TournamentSnapshot.pre_event_val_loss` ve checkpoint state'i taşıyor) üzerinden yapılır; `inverse_action` sadece **blacklist** için kullanılır (aynı discrete action'ı tekrar denememek). Bu kontrat dokümante edilir; continuous için fonksiyon sessizce `None` döner ve caller "exact inverse yok → blacklist'e ekleme" yapar.

**LRU cache invalidation:** `action_family` çıktısı modelin durumuna bağlı değil, sadece string'e bağlı; invalidation gereksiz. `maxsize=4096` V0'da ~50 action × birkaç tournament window'una rahat sığar; gelecekte havuz büyüse de 4K saturated cache RAM'de < 1MB.

**Test kabul:**
- `tests/unit/test_action_utils_regex.py`: tüm prefix'ler için doğru parse.
- `tests/unit/test_action_utils_strict_vs_lenient.py`: malformed action → `action_family` `None` (eski caller'lar bozulmaz), `action_family_strict` `MalformedActionError` (yeni kod sıkı).
- `tests/unit/test_action_utils_cache_hit.py`: aynı string 1000× çağır → 1 parse, 999 cache hit (`cache_info().hits == 999`).
- `tests/unit/test_action_utils_topology_additive.py`: `topology:2.future_op` parse → `family = "topology.future_op"` (gelecek genişleme toleransı).
- `tests/unit/test_action_utils_inverse_continuous.py`: continuous micro action → `inverse_action` `None`, error fırlatmaz.

### 2.6 Test kabul

- `tests/unit/test_dispatcher_blacklist.py`: blacklist'teki action enumerate sonucundan çıkar.
- `tests/unit/test_dispatcher_signal_bias.py`: snapshot verildiğinde topology action'larının sırası snapshot'taki stres skoruna göre değişir; içerik aynı kalır.
- `tests/unit/test_mutation_type.py`: tüm prefix'ler için doğru tip; bilinmeyen prefix'te `ValueError`.
- `tests/unit/test_same_type_streak.py`: 0 commit, 2 commit, 3 commit, karma commit senaryoları.
- `tests/unit/test_anti_stagnation_single_authority.py`: ceza sadece selection'da uygulanır (mock dispatcher → enumerate edilen pool'un score'u olmadığını gösterir).

---

## 3. Cross-Layer: Master Plan §5.5 Tam Uyum

### 3.1 SingleSkip — learned projection + centered sigmoid gate

**Yeni mimari:**
```
out = x + gate(s) * proj(prior[-skip_depth])
```
- `proj: nn.Linear(dim, dim, bias=False)` — identity-init (W = I)
- `gate(s) = 2 * sigmoid(s) - 1`, `s = nn.Parameter(torch.zeros(()))` — centered sigmoid, init 0 → gate output = 0 → out = x byte-exact
- Range: gate ∈ (-1, 1); unbounded scalar drift yok.

**Forward:**
```
if len(prior) < self.skip_depth: return x
skip = prior[-self.skip_depth]
g = 2 * torch.sigmoid(self.gate_param) - 1
return x + g * self.proj(skip)
```

**Parametre maliyeti:** dim² + 1. V0 (dim=128): 16K params. Master Plan §5'in "Faz 11 minimal" bütçesi içinde.

### 3.2 SingleSkip checkpoint migration

Eski şema sadece `alpha` skaleri taşır. Migration kuralı (deterministik, kayıpsız aralıkta):

```
def migrate_single_skip_state(old_state: dict, new_module: SingleSkip) -> None:
    alpha = float(old_state["alpha"].item())
    # Projection identity ile başlar (zaten init'te öyle), state_dict'e elle koyalım:
    eye = torch.eye(new_module.proj.weight.shape[0])
    new_module.proj.weight.copy_(eye)
    # alpha'yı centered sigmoid gate.bias'a kaydet:
    # gate(s) = 2σ(s) - 1 ⇒ s = atanh(alpha)
    # |alpha| ≥ 1 ise atanh patlar — clamp + log warning + saturate
    safe = max(min(alpha, 0.999), -0.999)
    if safe != alpha:
        log.warning(f"SingleSkip migration: alpha={alpha:.4f} clamped to {safe:.4f}")
    new_module.gate_param.fill_(math.atanh(safe))
```

`mind/training/checkpoint.py` içinde shema detection: ckpt'te `single_skip.*.alpha` varsa `proj`/`gate_param` yok → migration tetiklenir.

Test: eski ckpt yükle → forward(x, prior) çıktısı eski modelin çıktısı ile rtol=1e-6 eşit (alpha tipik aralığında).

### 3.3 MultiSkip — entropy/source heuristic + bounded gates

**Yeni mimari:**
```
out = x + sum_j gate(s_j) * proj_j(prior[-depths[j]])
```
- `depths: tuple[int, ...]` — `__init__`'te alınır, ayrıca `register_buffer("depths_buf", torch.tensor(depths))` ile state_dict'e yazılır (per-instance, signal-derived olabilir).
- `proj_j: ModuleList` of `nn.Linear(dim, dim, bias=False)` — identity init (her j için W_j = I)
- `gate_params: nn.Parameter(torch.zeros(K))` — centered sigmoid per source
- K en fazla `max_multi_skip_sources` (config'te default 3).

**Forward:** önceki ile aynı, gate centered sigmoid, identity proj.

**Source seçimi (apply-time):**
- Snapshot varsa: target layer'ın yukarısındaki K kaynak, entropy + (target - source) distance metriğine göre seçilir (Bölüm 4).
- Snapshot yoksa: fallback `depths = (1, 2, 3)`.

**Checkpoint migration:** Eski `MultiSkip` ckpt'te `alphas` (K-vector) + sabit `depths`. Migration:
- `depths_buf` ← eski depths
- her `proj_j.weight` ← I
- her `gate_params[j]` ← `atanh(clamp(alphas[j], ±0.999))`

### 3.4 HyperConnection — softmax-routed K-source skip

**Tasarım kararı (Sinkhorn-Knopp + Birkhoff–von Neumann REJECT):** Önceki iki tasarım önerisi de reddedildi:
- **Sinkhorn-Knopp (orijinal mHC):** Iteratif autograd-içi normalizasyon 8GB RDNA2'de fragmentation hazardı.
- **Birkhoff–von Neumann exact decomposition (önceki bu plan revizyonu):** Tek-akış (single-stream) rezidüel mimaride doubly-stochastic kısıt **fonksiyonel olarak uniform mixing'e çöker**. İspat:
  - Doubly-stochastic K×K matrix H'nin her kolon toplamı: `Σ_i H[i,j] = 1` (DSM tanımı).
  - Tek-akış aggregate: `mixed = Σ_j (Σ_i H[i,j]) · sources[j] = Σ_j 1 · sources[j] = Σ_j sources[j]`.
  - Yani `route_proj` ne öğrenirse öğrensin, çıktı = K kaynak toplamı × output gate. Routing parametrelerinin tamamı atıl; sadece gate çalışır. Bu, MultiSkip'in per-source bağımsız gate'lerinden **strict olarak daha zayıf**.
  - DSM ifade gücü ancak **multi-stream rezidüel** mimaride (K paralel residual stream maintain edilirse) açığa çıkar; bu MindModel'in single-stream `prior: list[Tensor]` yapısını derinden değiştirir → Faz 11 budget'ı dışında.

**Sonuç:** Tek-akış mimarisinde HyperConnection için doğru tasarım **K-boyutlu softmax routing**: K kaynak için yarışan konveks ağırlık üretilir (toplam = 1). MultiSkip ile farkı: MultiSkip K bağımsız gate ∈ (-1, 1) (yarışmayan, signed), HyperConnection K-simplex'te softmax (yarışan, non-negative, toplam 1). Anlamlı bir alternative routing semantiği kalır.

**Mimari (`mind/model/cross_layer.py::HyperConnection`):**

```
import torch
from torch import nn
import torch.nn.functional as F

class HyperConnection(nn.Module):
    """Softmax-routed K-source skip connection.

    K kaynak için yarışan per-token konveks routing üretir; çıktı kaynakların
    softmax-ağırlıklı toplamıdır. MultiSkip'ten farkı:
      - MultiSkip: K bağımsız centered-sigmoid gate ∈ (-1, 1), kaynaklar yarışmaz.
      - HyperConnection: K-simplex softmax routing (toplam=1, non-negative),
        kaynaklar yarışır; tek aktif source pattern (one-hot near) öğrenilebilir.

    Master Plan §5.5 'hyper-connection' axis kontratını fonksiyonel olarak
    karşılar. İsim Master Plan/Variant D tarihsel terminolojiyle uyumlu kalır;
    matematiksel temel doubly-stochastic değil, K-simplex routing.
    """

    def __init__(self, dim: int, k: int = 3) -> None:
        super().__init__()
        if k < 2:
            raise ValueError(f"HyperConnection k must be >= 2 (got {k})")
        if k > 8:
            raise ValueError(f"HyperConnection k must be <= 8 (got {k}); larger K serves no purpose")
        self.dim = dim
        self.k = k

        # Routing head: per-token K-boyutlu logits → K-simplex softmax.
        # Causal-safe (x mean YOK, per-token).
        self.route_proj = nn.Linear(dim, k, bias=True)
        nn.init.zeros_(self.route_proj.weight)
        nn.init.zeros_(self.route_proj.bias)
        self.route_proj._custom_init = True   # opt-out tag (Bölüm 3A)

        # Centered sigmoid output gate — mask=0 byte-exact için.
        self.gate_param = nn.Parameter(torch.zeros(()))

        self.kuark_kind = "hyper"

    def forward(self, x: torch.Tensor, prior) -> torch.Tensor:
        """x: (B, S, D); prior: list[Tensor (B, S, D)]"""
        if not prior:
            return x

        take = min(self.k, len(prior))
        if take == 1:
            # Sadece tek prior var — degenerate softmax(1-vector)=1.0; doğrudan
            # tek-kaynak skip'e düş.
            g = 2.0 * torch.sigmoid(self.gate_param) - 1.0
            return x + g * prior[-1]

        # Sources: take tensor, en yeni → en eski. Shape: (take, B, S, D).
        sources = torch.stack([prior[-1 - j] for j in range(take)], dim=0)

        # Per-token K-simplex routing. take < K ise sadece ilk `take` logit alınır
        # (route_proj.weight'in tüm K kolonu eğitime açık; eksik prior durumunda
        # yalnızca subset aktive).
        logits = self.route_proj(x)[..., :take]         # (B, S, take)
        a = F.softmax(logits, dim=-1)                   # konveks, toplam=1

        # Aggregate: mixed[b,s,d] = sum_k a[b,s,k] * sources[k,b,s,d]
        w = a.permute(2, 0, 1).unsqueeze(-1)            # (take, B, S, 1)
        mixed = (w * sources).sum(dim=0)                # (B, S, D)

        g = 2.0 * torch.sigmoid(self.gate_param) - 1.0
        return x + g * mixed
```

**Mask=0 byte-exact identity (iki katmanlı koruma):**
- **MaskedCross wrapper katmanı:** `apply_topology` ile inşa edilen `MaskedCross(base=current, new=HyperConnection(...))` `mask=0` iken yalnızca `base`'i çalıştırır; yeni `HyperConnection.forward` HİÇ çağrılmaz. Bu, mevcut `topology.py` kontratı.
- **HyperConnection iç katmanı (mask>0 ramp anlarında):** `gate_param=0` → `g = 2σ(0) - 1 = 0` → `x + 0·mixed = x`. `route_proj.weight=0, bias=0` → uniform routing (her source 1/take), ama gate sıfırladığı için irrelevant.

Bu çift koruma sayesinde fresh-init bir HyperConnection MSG ramp boyunca byte-exact identity verir; gradient gate'i yavaşça canlandırır.

**Re-init safety:** `MindModel._init_weights` yalnızca ilk model build'inde çağrılır; topology mutation sonrası eklenen yeni HyperConnection instance'ları bu çağrıya maruz kalmaz. `build_cross_connection` her seferinde fresh `__init__` koşturur (zero init garantili). Test koruması: `test_post_mutation_hyper_init.py` (Bölüm 3A test listesinde).

**Causal-safety:** Routing kararı her token için **kendi pozisyonundaki** `x` ile alınır. `x.mean(dim=1)` YOK; geleceğin token'ları geçmişin routing'ine etki edemez.

**Param sayısı:** `dim * k + k + 1`. dim=128, K=3: 128·3 + 3 + 1 = **388 params**. K=2: 259. K=4: 517. Tüm parametreler **gerçekten çalışıyor** (önceki BvN tasarımının aksine, routing argmax değişimi forward çıktısını değiştirir).

**Bellek izi forward'da:** `sources` (take, B, S, D), `logits/a` (B, S, take), `mixed` (B, S, D). Hepsi küçük — 8GB tavanda zararsız. Iteratif normalizasyon yok.

**Checkpoint migration (eski → yeni HyperConnection):**

Eski şema: `weights: nn.Parameter(K)` + `out_gate: nn.Parameter(())`. Yeni şema: `route_proj.weight (dim, K) + route_proj.bias (K) + gate_param`. Migration kuralı:

```
@torch.no_grad()
def migrate_hyper_state(old_state: dict, new_module: HyperConnection) -> None:
    import math
    old_weights = old_state["weights"]                  # (K_old,)
    old_gate = float(old_state["out_gate"].item())
    K_new = new_module.k
    K_min = min(K_new, old_weights.shape[0])
    # Eski form: out = x + out_gate * Σ_j weights[j] * prior[-1-j]  (lineer, signed)
    # Yeni form: out = x + g_new * Σ_j softmax(bias)[j] * prior[-1-j]  (konveks, non-neg)
    # Tam bir map yok (eski weights negatif olabilir, yeni softmax≥0). En anlamlı
    # projeksiyon: |weights|'in en büyük olanını highlight et, gate eski out_gate
    # yön bilgisini taşır.
    new_module.route_proj.weight.zero_()
    eps = 1e-6
    abs_w = old_weights[:K_min].abs()
    norm = abs_w.sum().clamp_min(eps)
    target = abs_w / norm                                # konveks hedef (K_min,)
    new_module.route_proj.bias.zero_()
    new_module.route_proj.bias[:K_min] = torch.log(target + eps)
    if K_new > K_min:
        new_module.route_proj.bias[K_min:] = -10.0      # ≈ 0 softmax weight
    safe = max(min(old_gate, 0.999), -0.999)
    new_module.gate_param.fill_(math.atanh(safe))
```

Migration byte-exact **değil**: eski lineer karışım yeni konveks karışıma yaklaşık projekte edilir; üstelik eski `weights` negatif olabilirken yeni softmax non-negative. Eski HyperConnection committed kazanan sayısı zaten az (committed olmuşsa loglardan tespit edilir); migration sonrası kısa damping window (Bölüm 6.4) gradient farkı absorbe eder.

**Migration ckpt path:** `mind/training/checkpoint.py` HyperConnection sub-state shape detect ettiğinde (`"weights" in state and "out_gate" in state and "route_proj.weight" not in state`) → `migrate_hyper_state` tetiklenir, ardından bir-defaya mahsus warning log'lanır.

### 3.5 `build_cross_connection` API genişletmesi

```
def build_cross_connection(
    kind: str,
    *,
    dim: int | None = None,
    layer_idx: int | None = None,
    signal_snapshot: SignalSnapshot | None = None,
    max_sources: int = 3,
) -> nn.Module:
```

- `dim`: SingleSkip ve MultiSkip projection boyutu için zorunlu (yeni mimaride). Verilmezse `model.config.dim` aranır; bulunamazsa `ValueError`.
- `layer_idx`: source heuristic için.
- `signal_snapshot`: MultiSkip için kaynak seçimi; verilmezse fallback.
- `max_sources`: MultiSkip ve HyperConnection K'sı.

**Backward compat:** `build_cross_connection("single_skip")` çağrısı (eski) hâlâ çalışır; `dim` eksikse model context'ten arar, bulamazsa açık hata verir (sessiz default yok).

Tüm çağrı yerleri (`mind/mutations/topology.py`, `mind/model/mind_model.py`, ckpt restore) `dim=model.config.dim, layer_idx=i, signal_snapshot=snap_or_none` geçirmek için güncellenir.

### 3.6 GPU freeze koruması

- HyperConnection iteratif normalizasyon **kullanmaz** (Sinkhorn-Knopp tamamen çıkarıldı); Birkhoff–von Neumann exact decomposition tek softmax + tek matmul ile çalışır.
- Source heuristic (Bölüm 4) **forward'da değil**, candidate enumeration/apply anında çalışır.
- HyperConnection forward'da `torch.stack(sources)` yapar — K küçük (≤3) tutulduğu için 3·(B,S,D) tensor ekstra; 8GB tavanda zararsız.
- Inert topology prune (`simplify_cross_connections`) korunur, gate threshold default 0.01.
- `route_proj` küçük lineer (dim × K!) — K! ≤ 6 garantili (Bölüm 3.4 sınırı `k ≤ 4`).

### 3.7 Test kabul

- `tests/unit/test_cross_layer_identity_init.py`: SingleSkip/MultiSkip/HyperConnection fresh init → forward(x, prior) byte-exact x (atol=0).
- `tests/unit/test_cross_layer_migration.py`: 3 variant için eski → yeni state_dict migration → forward yakınlık.
- `tests/unit/test_hyper_softmax_simplex.py`: forward'da `a = softmax(logits)` her token için `a.sum(dim=-1) == 1.0` (±1e-6) ve tüm `a >= 0`.
- `tests/unit/test_hyper_routing_effective.py`: **regression koruması** — gate=1.0 fix edip `route_proj.weight`'i değiştir → forward çıkışı değişmeli. (Önceki BvN tasarım bug'ında bu test kırılırdı; routing bilgi taşımıyordu.)
- `tests/unit/test_hyper_causal_safety.py`: rastgele x → her token'ın routing'i sadece kendi x[..., t, :] üzerinden alınır; t+1 değişince t'nin routing'i değişmez.
- `tests/unit/test_hyper_param_count.py`: K=2 → 259, K=3 → 388, K=4 → 517 (dim=128).
- `tests/unit/test_hyper_partial_prior.py`: prior'da 2 element varken K=3 ile init edildi → forward error vermez, ilk 2 logit'le softmax çalışır.
- `tests/unit/test_multi_skip_state_roundtrip.py`: `depths_buf` save/load.
- `tests/unit/test_hyper_no_forward_alloc.py`: forward sırasında activation-sized yeni allocation yok (`torch.cuda.memory_allocated` delta ölç).

---

## 3A. MindModel Container Refactor (Surgical Init + Ramp + Dtype Safety)

**Sorun (kod doğrulandı, `mind/model/mind_model.py:80-87`):** Mevcut `_init_weights` global recursive pattern kullanıyor:

```
for m in self.modules():
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
```

Bu pattern:
- **SingleSkip.proj.weight = I** (identity init) yeni mimaride MSG byte-exact contract için kritik → std=0.02 ile bozar.
- **DifferentialAttention.lambda_q1/k1/...** lineer değil ama, attention'ın output projection'ı (`o_proj`) eski paper'a göre Xavier ile init edilmeli (tipik baseline) → std=0.02 ile override edilir.
- **Kerple `log_p`/`log_r`** Parameter (Linear değil), bu pattern dokunmuyor — şanslı, ama tasarımda garanti yok.
- **HyperConnection.route_proj.weight = 0** (Bölüm 3.4) MSG identity için kritik → std=0.02 ile bozar.

**Çözüm — opt-out tag pattern (baseline drift koruması):** Recursive Linear init **kaldırılmaz**; aksi halde Block içindeki Q/K/V/O ve FFN gate/up/down Linear'ları PyTorch default `kaiming_uniform_(a=sqrt(5))` ile init olur. Mevcut V0 baseline `std=0.02`'ye kalibre; bu sessiz değişim arena log karşılaştırılabilirliğini bozar.

Yerine: delicate-init taşıyan modüller `__init__` sonunda `self.<param_owner>._custom_init = True` tag'ler. `_init_weights` bu tag'i tarar, atlar:

```
def _init_weights(self) -> None:
    """Top-level init: embedding + lm_head + std=0.02 default for unflagged Linears.

    `_custom_init = True` tag'i olan Linear modüller atlanır. Bu pattern:
      - Mevcut V0 baseline (std=0.02) korunur → arena log eskiyle karşılaştırılabilir.
      - SingleSkip.proj (identity), HyperConnection.route_proj (zero),
        DifferentialAttention head_norm/lambda_qk gibi custom init'ler bozulmaz.

    Custom init kullanan modüller __init__ sonunda ilgili child Linear'ı işaretler:
        self.proj._custom_init = True
    """
    nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
    if not self.tied_embeddings and self.lm_head is not None:
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
    for m in self.modules():
        if isinstance(m, nn.Linear) and not getattr(m, "_custom_init", False):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
```

**Tag konulan modüller (zorunlu):**
- `SingleSkip.__init__` → `self.proj._custom_init = True` (identity init).
- `MultiSkip.__init__` → her `proj_j._custom_init = True`.
- `HyperConnection.__init__` → `self.route_proj._custom_init = True` (zero init).
- `DifferentialAttention.__init__` → `self.o_proj._custom_init = True` opsiyonel; paper'a uygun Xavier init kullanacaksa zorunlu.

`Block` içindeki standart attention/FFN Linear'ları tag SET ETMEZ → std=0.02 default uygulanır (eski davranış korunur).

**MSG ramp propagation:** Engine her training step'te tournament aktif probe içinde her `MaskedBlock` ve `MaskedCross` için ramp adımlatmak zorunda. Şu an bu çağrılar tournament/probe modülünde dağınık; model-level tek noktaya alınır. **API kontrat uyumu:** mevcut `MaskedBlock.step_mask(ramp_steps: int) -> float` ve Bölüm 3B'deki `MaskedCross.step_mask(ramp_steps: int) -> float` imzaları korunur; `step_ramp` parametre forward eder:

```
def step_ramp(self, ramp_steps: int) -> None:
    """Tüm aktif MaskedBlock/MaskedCross ramp'larını eşzamanlı adımla.

    Engine probe loop'unda her step sonrası çağırır. `ramp_steps` engine'in
    `msg_ramp_steps(probe_steps, ratio)` ile hesapladığı linear ramp toplam
    adım sayısı (default ratio=0.3 → probe_steps=600 için ramp_steps=180).
    MaskedBlock/MaskedCross olmayan modüller etkisiz geçilir (hasattr check)."""
    for block in self.blocks:
        if hasattr(block, "step_mask"):
            block.step_mask(ramp_steps)
    for cc in self.cross_connections:
        if hasattr(cc, "step_mask"):
            cc.step_mask(ramp_steps)
```

Engine probe loop entegrasyonu:
```
ramp_steps = msg_ramp_steps(cfg.probe_steps, cfg.mask_ramp_ratio)
for step in range(cfg.probe_steps):
    ...
    model.step_ramp(ramp_steps=ramp_steps)
```

**FP16 dtype safety (tied embedding edge case):** Mevcut forward:
```
weight = self.tok_embed.weight if self.tied_embeddings else self.lm_head.weight
return x @ weight.T
```

Eğer `x` FP16 (AMP context), `weight` FP32 (master weight) ise matmul implicit cast yapar — pratikte çalışır ama ROCm autograd bazı kombinasyonlarda dtype mismatch warning üretir. Açık cast:

```
weight = self.tok_embed.weight if self.tied_embeddings else self.lm_head.weight
return x @ weight.to(x.dtype).T
```

`weight.to(x.dtype)` AMP içinde aynı dtype'sa no-op; aksi halde tek cast. Ek allocation yok (PyTorch caster optimizes).

**NoCrossConnection korunur, nn.Identity REJECT:** Gemini Research §5 cross_layer "none" için `nn.Identity()` öneriyor. **Reddedildi** çünkü:
- `NoCrossConnection.kuark_kind = "none"` taşır; `kuark_summary()` bu attribute'u okur. `nn.Identity` taşımaz → telemetri kırılır.
- `NoCrossConnection.forward(x, prior)` iki argümanlı; `nn.Identity.forward(x)` tek argümanlı → tip uyumsuzluğu.
- §22A'da gerekçeli ret olarak kayıtlı.

**Test kabul:**
- `tests/unit/test_mind_model_init_surgical.py`: model build sonrası `SingleSkip.proj.weight == I` (tag korudu), `HyperConnection.route_proj.weight == 0` (tag korudu), ve **Block içindeki q_proj.weight.std() ≈ 0.02** (tag yok → recursive init uygulandı; baseline drift YOK).
- `tests/unit/test_mind_model_step_ramp.py`: 2 MaskedBlock + 1 MaskedCross varken `model.step_ramp(ramp_steps=180)` çağrısı 3 `step_mask(180)` çağrısı yapar. `ramp_steps` parametresi MaskedBlock/MaskedCross'a doğru forward edilir.
- `tests/unit/test_mind_model_dtype_safety.py`: FP16 AMP context'inde forward warning üretmez; çıkış dtype eşleşir.
- `tests/integration/test_mind_model_no_cross_connection_telemetry.py`: cross_layer="none" build edilmiş model → `kuark_summary()` "none" döner (Identity REJECT etkisi).
- `tests/unit/test_post_mutation_hyper_init.py`: model build → `topology:0.none_to_hyper` apply → eklenen yeni `HyperConnection.route_proj.weight == 0` ve `gate_param == 0`. Model `_init_weights` çağrısı topology mutation sonrası tetiklenmediğini ispatlar (gelecek refactor koruması).

---

## 3B. MaskedBlock + MaskedCross Hot-Path Optimization

**Sorun (kod doğrulandı, Gemini Research §7+§8):**

- `mind/model/masked_block.py:48,61` ve `mind/model/masked_cross.py:39,51` — her forward'da `float(self.mask.item())` çağrısı yapılıyor. Bu PCIe round-trip sync; RDNA2 async execution queue'sunu bloklar. Tournament aktif probe'da her step bu sync → throughput düşer.
- Fast-path `mask=0` var (her iki dosyada line 61/51); **`mask=1` fast-path yok** — commit sonrası MSG ramp tamamlandığında hâlâ dual-branch koşar. Gereksiz `base(x)` çağrısı + activation buffer.
- Cihaz yerleşimi implicit: `register_buffer` çağrısı `MaskedBlock.__init__`'te yapılıyor, ama parent module zaten CUDA'daysa explicit `target_device` yok → ilk `.to(device)` çağrısına kadar mask CPU'da kalır. Bu pencerede forward edilirse cihaz uyuşmazlık crash'i.
- **YANLIŞ pozitif (Gemini Research §7 iddiası):** `.fill()` syntax bug — kod zaten `.fill_()` kullanıyor; bu false alarm, §22A.11'de red.

**Çözüm — host-side shadow + fast-path m=1 + target device:**

```
# mind/model/masked_block.py

class MaskedBlock(nn.Module):
    def __init__(self, base: nn.Module, new: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.new = new
        # Cihaz: base modülün parametrelerinin cihazını tespit et; yoksa CPU.
        target_device = torch.device("cpu")
        for p in base.parameters():
            target_device = p.device
            break
        self.register_buffer(
            "mask",
            torch.zeros((), dtype=torch.float32, device=target_device),
        )
        # Host-side shadow: forward'da .item() sync'i bypass eder.
        # set_mask/step_mask buffer ile birlikte günceller; load_state_dict
        # sonrası __setstate_post__ ile yeniden senkronize edilir (aşağıda).
        self._mask_val: float = 0.0

    @torch.no_grad()
    def set_mask(self, value: float) -> None:
        v = min(1.0, max(0.0, float(value)))
        self._mask_val = v
        self.mask.fill_(v)

    @torch.no_grad()
    def step_mask(self, ramp_steps: int) -> float:
        if ramp_steps <= 0:
            self._mask_val = 1.0
            self.mask.fill_(1.0)
            return 1.0
        v = min(1.0, self._mask_val + 1.0 / float(ramp_steps))
        self._mask_val = v
        self.mask.fill_(v)
        return v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fast-path m=0: yeni branch hiç çalıştırılmaz (commit öncesi default).
        if self._mask_val == 0.0:
            return self.base(x)
        # Fast-path m=1: eski branch hiç çalıştırılmaz (commit sonrası tam aktivasyon).
        if self._mask_val == 1.0:
            return self.new(x)
        # Geçiş bölgesi (0 < m < 1): dual-branch + konveks blend.
        base_out = self.base(x)
        new_out = self.new(x)
        m = self.mask.to(dtype=base_out.dtype, device=base_out.device)
        return (1.0 - m) * base_out + m * new_out

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ) -> None:
        """Shadow değişkeni ckpt yüklemesinden senkronize et.

        Defansif: ckpt'te mask key yoksa shadow reset (önceki set_mask çağrısının
        kalıntısı state drift'e yol açmasın). Buffer da super delegate'i sırasında
        rolled-back model'in default'una (sıfır) düşürülür çünkü `register_buffer`
        kendi init değerini korur."""
        mask_key = f"{prefix}mask"
        if mask_key in state_dict:
            try:
                self._mask_val = float(state_dict[mask_key].item())
            except Exception:
                self._mask_val = 0.0
        else:
            # Mask ckpt'te yok → shadow + buffer reset (drift koruması).
            self._mask_val = 0.0
            self.mask.fill_(0.0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
```

`MaskedCross` da aynı pattern'i uygular (forward signature `forward(x, prior)` farkı dışında).

**Legacy ckpt routing REJECT (Gemini §7 önerisi):** Gemini `_load_from_state_dict` içinde "checkpoint'te düz block keys varsa base'e route et" mantığı öneriyor. Bu **gereksiz**: mevcut commit pipeline `absorb` ile `model.blocks[i] = wrapped.new` yapıyor; MaskedBlock ckpt'lerde **görünmüyor**. Senaryo sentetik. §22A.12'de red.

**`unwrap()` API REJECT (Gemini §8 önerisi):** MaskedCross.unwrap() = "mask değerine göre base ya da new'i döner". Bu işi `absorb` (orchestrator çağırır) zaten yapıyor; ek API yüzey alanı kirletir. §22A.13'te red.

**Test kabul:**
- `tests/unit/test_masked_block_no_pcie_sync.py`: `torch.profiler.profile(activities=[CPU, CUDA])` ile forward 100 kez koştur → `aten::item` event sayısı = 0 (set_mask/step_mask hariç tutulur; sadece forward path izlenir). `_mask_val` host-side değişken üzerinden okunduğunu kanıtlar.
- `tests/unit/test_masked_block_fastpath_m1.py`: `set_mask(1.0)` sonrası forward → `base(x)` hiç çağrılmaz (`base = unittest.mock.MagicMock()`, `base.assert_not_called()`).
- `tests/unit/test_masked_block_fastpath_m0.py`: fresh init forward → `new(x)` hiç çağrılmaz (mock assert).
- `tests/unit/test_masked_block_target_device.py`: CUDA modülden `MaskedBlock(base, new)` inşa → `self.mask.device == cuda` (`.to()` öncesi).
- `tests/unit/test_masked_block_shadow_sync_on_load.py`: ckpt'te `mask=0.5` → `load_state_dict` sonrası `_mask_val == 0.5`.
- `tests/unit/test_masked_block_shadow_no_mask_key.py`: `set_mask(0.7)` ile shadow=0.7'ye getir → mask key'siz state_dict yükle (`strict=False`) → `_mask_val == 0.0` ve `mask.item() == 0.0` (drift reset).
- Aynı 6 test `tests/unit/test_masked_cross_*.py` olarak da koşturulur (forward signature `(x, prior)` farkı dışında aynı).

---

## 4. Signals: `candidates.py` + Monitors

### 4.1 `mind/signals/candidates.py` (yeni dosya)

Public API:

```
@dataclass(frozen=True)
class SignalSnapshot:
    per_layer_entropy: dict[int, float]
    per_layer_grad_norm: dict[int, float]
    per_layer_saturation: dict[int, float]
    val_loss: float
    train_loss: float
    step: int

def topology_target_candidates(
    snapshot: SignalSnapshot,
    *,
    top_k: int = 4,
    min_layer: int = 1,
) -> list[int]:
    """Hedef layer adayları: saturation + grad_norm yüksek layer'lar (stresli)."""

def topology_source_candidates(
    snapshot: SignalSnapshot,
    target_layer: int,
    *,
    top_k: int = 3,
    min_distance: int = 1,
) -> list[int]:
    """Kaynak layer adayları: entropy yüksek + target'tan yeterince uzak."""

def select_multi_skip_depths(
    snapshot: SignalSnapshot,
    target_layer: int,
    *,
    k: int = 3,
    fallback: tuple[int, ...] = (1, 2, 3),
) -> tuple[int, ...]:
    """MultiSkip apply anında çağrılır; deterministik, snapshot yoksa fallback."""
```

Skorlar normalize edilir (z-score across layers); ağırlıklar:
- target stress = 0.6 * sat_z + 0.4 * grad_z
- source quality = 0.7 * entropy_z - 0.3 * |target - source|_normalized

### 4.2 `mind/signals/monitors.py` genişletme

Mevcut: sadece plateau detector.
Eklenen:

```
@dataclass
class CompositePreTournamentGate:
    """Tournament tetiklenmeden önce composite sağlık kontrolü.

    Şartlar (hepsi tatmin olmalı):
      - val_loss sonsuz değil, NaN değil
      - son `gap_window` adımda train-val gap < `gap_max_factor` × baseline gap
      - son `step_window` adımda grad_norm p99 < `grad_max_factor` × no_op p99
      - son tournament üzerinden en az `cfg.rearm_after_tournament_steps` geçmiş
      - GradScaler scale ≥ `SCALE_UNDERFLOW_FLOOR=128.0` (Bölüm 14A.2 ile uyumlu)
        — scale collapse altında tournament açmak yeni mutation'ı baştan ölü gradient'le
        değerlendirir, anlamsız.
    """
    def evaluate(self, history: TrainingHistory, prec_ctx: PrecisionContext) -> GateDecision: ...

@dataclass
class TrainValGapMonitor:
    """Steady-state'te gap'in zamanla artıp artmadığını izler."""
    def update(self, train_loss: float, val_loss: float, step: int) -> None: ...
    def is_drifting(self) -> bool: ...
```

Engine, plato detection + `CompositePreTournamentGate.evaluate()` her ikisi de "fire" diyorsa tournament tetikler. Aksi halde tournament ertelenir.

### 4.3 `collector.py` düzeltmeleri

- **Doc/code mismatch:** saturation threshold 5σ vs 6σ — `cfg.signals.saturation_sigma: float = 5.0` config'e eklenir; doc ve code aynı kaynaktan okur.
- **Hot-path sync:** Hook reduction'lar ve `.item()` çağrıları "measurement window" pattern'ine alınır:
  ```
  if step % cfg.signals.collect_every == 0:
      ... .item() çağrıları ...
  ```
  Default `collect_every=20` (her 20 adımda bir).
- **Entropy proxy → true attention entropy:** Softmax-tabanlı attention için gerçek `H = -Σ p log p` hesabı. ReLU²/Sigmoid/Differential için proxy olarak kalır + `is_proxy: bool` alanı snapshot'a girer. Replay raporu proxy oranını gösterir.

### 4.4 Signal snapshot akışı

```
engine.training_loop():
    if monitors.composite_gate.evaluate() == FIRE:
        snapshot = collector.snapshot()      # ucuz, son measurement window
        run_triaged_tournament(model, ..., signal_snapshot=snapshot)
```

`run_triaged_tournament` ve `run_tournament` `signal_snapshot` parametresi alır; aşağı `enumerate_all_actions` ve `apply_topology` ile `apply_mutation` zincirine ulaşır. Apply anında `MultiSkip` construction `select_multi_skip_depths(snapshot, target_layer)` çağırır.

### 4.5 `mind/signals/__init__.py` exports

```
from mind.signals.collector import SignalCollector, collect_snapshot
from mind.signals.monitors import PlateauDetector, CompositePreTournamentGate, TrainValGapMonitor
from mind.signals.candidates import (
    SignalSnapshot,
    topology_target_candidates,
    topology_source_candidates,
    select_multi_skip_depths,
)
__all__ = [...]
```

### 4.6 Test kabul

- `tests/unit/test_candidates_deterministic.py`: aynı snapshot → aynı target/source/depths.
- `tests/unit/test_candidates_fallback.py`: snapshot None → fallback (1,2,3).
- `tests/unit/test_composite_gate.py`: drifting gap → gate FIRE etmez.
- `tests/unit/test_train_val_gap_monitor.py`: pozitif drift, negatif drift, sabit gap senaryoları.
- `tests/unit/test_collector_collect_every.py`: collect_every=20 ile `.item()` çağrı sayısı doğru.

---

## 5. Topology Candidate Selection

### 5.1 Stage-1 signal-biased shortlist

`mind/evolution/triage.py::sample_candidates_for_triage` genişletilir:

```
def sample_candidates_for_triage(
    available_actions: Iterable[str],
    n: int,
    rng: np.random.Generator,
    blacklist: set[str] | None = None,
    recent_rows: list[dict] | None = None,
    family_bias_n: int = 0,
    *,
    signal_snapshot: SignalSnapshot | None = None,
    topology_signal_bias_n: int = 4,
) -> list[Candidate]:
```

Davranış:
- `signal_snapshot` ve `topology_signal_bias_n > 0` ise, `topology_target_candidates(snapshot, top_k=topology_signal_bias_n)` ile topology action shortlist'i öncelenir.
- Pool'dan ilk `topology_signal_bias_n` topology action'ı target_layer ∈ shortlist olanlardan çekilir.
- Geri kalan slotlar mevcut uniform/near-miss bias mantığıyla doldurulur.

### 5.2 Config eklenenleri

`TriageConfig`:
```
topology_signal_bias_n: int = 4
```

### 5.3 Pareto-bypass kuralı korunur

Topology action'ları signal bias ile shortlist'e girse bile material gate'i (`material_topology_*` eşikleri) bypass edemez. Mevcut `pareto_bypass_wins=5` davranışı aynen kalır. Sadece **enumeration sırası** değişir; gate'ler hiç değişmez.

### 5.4 Blacklist / cooldown / family balance

Hepsi korunur:
- `blacklist`: enumerate-time + sampler-time filtreleme (Bölüm 2.4).
- `micro_commit_cooldown_tournaments=8` ve `commit_action_cooldown_tournaments=8` korunur.
- `select_survivors` family-balanced round-robin korunur.
- No-replace (`tried` set'i) korunur.

### 5.5 Test kabul

- `tests/unit/test_triage_signal_bias.py`: stresli target layer için topology action shortlist'te ilk sırada.
- `tests/unit/test_triage_pareto_bypass.py`: signal-biased topology winner material gate'te düşer.

---

## 6. Selection & Growth Stabilitesi

### 6.1 Pozitif feedback kapalı

Mevcut davranış korunur, doğrulanır:
- `cfg.slots = (("no_op", 1), ("uniform", 4))` — exploit yok, smart_explore yok.
- `cfg.explore_bonus = 0.0`
- `cfg.bonus_every = 0`

Replay aracı (Bölüm 1) eğer "pozitif feedback açıldı" varyantında daha iyi sonuç gösterirse re-evaluate; o zamana kadar kapalı.

### 6.2 Material gain gate adaptive policy korunur

Mevcut `material_normal_*`, `material_topology_*`, `material_growth_*` üçlüsü korunur. Her tournament sonunda v2 arena log `material_gate_decision` alanı bunlardan birini taşır.

### 6.3 Width grow optimizer state surgery

**Önkoşul refactor:** `mind/mutations/macro_width.py` mevcut `apply_width_grow` fonksiyonu `WidthGrowResult` dataclass döndürecek şekilde refactor edilir:

```
@dataclass
class WidthGrowResult:
    masked_block: MaskedBlock
    replication_map: dict[str, torch.Tensor]   # param_name → indices for new rows
    new_param_names: list[str]
```

`replication_map`, hangi yeni nöron eski hangi nörondan kopyalandığını söyler (Net2WiderNet deterministik).

**Optimizer surgery** (`mind/training/optimizer.py` içine eklenir):

```
@torch.no_grad()
def surgical_widen_optimizer_state(
    optimizer: torch.optim.AdamW,
    model: nn.Module,
    width_result: WidthGrowResult,
) -> None:
    """AdamW exp_avg / exp_avg_sq tensörlerine yeni satırları replication_map'ten kopyala.
    Uyuşmazlıkta optimizer rebuild + warning fallback."""
    try:
        for param_name, indices in width_result.replication_map.items():
            param = _find_param(model, param_name)
            state = optimizer.state.get(param)
            if state is None or "exp_avg" not in state:
                continue
            # exp_avg / exp_avg_sq'ye yeni satırlar source row'lardan kopyala
            for new_idx, src_idx in indices:
                state["exp_avg"][new_idx] = state["exp_avg"][src_idx]
                state["exp_avg_sq"][new_idx] = state["exp_avg_sq"][src_idx]
    except Exception as e:
        log.warning(f"width optimizer surgery failed ({e}); rebuilding")
        _rebuild_optimizer(optimizer, model)
```

Engine commit path: width grow commit ettiğinde `surgical_widen_optimizer_state` çağrılır. Test edilir.

### 6.4 Post-growth LR damping

Yeni preset alanları:
```
post_growth_damp_window: int = 200
post_growth_damp_factor: float = 0.70
```

`mind/training/scheduler.py::WSDSchedule` zaten `post_commit_damp_*` taşıyor. Growth commit özelinde ayrı bir damp window kullanılır:
- Atom/micro commit → `post_commit_damp_window=100, post_commit_damp_factor=0.85` (mevcut).
- Width/depth/dup/topology commit → `post_growth_damp_window=200, post_growth_damp_factor=0.70`.

Engine commit path commit ailesine göre seçer.

### 6.5 Promotion probe korunur

`promotion_enabled=True`, `promotion_probe_steps=1200`, promotion path arena log'a `phase="promotion"` ve `promotion_outcome` yazar (Bölüm 1.1).

### 6.7 Adaptive K Controller — Master Plan §14 Pattern 8 Compliance

**Mevcut durum (kod doğrulaması):** `mind/evolution/adaptive_k.py::decide_probe_steps` `recent_composite_spreads` üzerinden **probe_steps**'i modüle ediyor. Bu, Master Plan §14 Pattern 8'in açık ihlali (Gemini Research §2 teyit edildi):

> Pattern 8: "Adaptive K controller: Winner-rate tabanlı, K ∈ {4,5,6} arasında dinamik ayar"
> Pattern 9: "Throughput budget controller: Probe overhead %15 hedef, aşılırsa probe_steps düşer"

Yani K = candidate sayısı, **adaptive_k.py'nin sorumluluğu**; probe_steps = wall-clock bütçesi, **throughput.py'nin sorumluluğu**. Mevcut kod ikisini de adaptive_k.py'da birleştirmiş; ayrılır.

**Refactor (full file rewrite):**

```
# mind/evolution/adaptive_k.py
"""Adaptive K controller — winner-rate tabanlı discrete population sizing.

Master Plan §14 Pattern 8: K ∈ {4, 5, 6}, winner-rate'e göre.
Rechenberg'in 1/5th success rule'unun discrete adaptasyonu.

Sorumluluk SADECE K (candidate sayısı). probe_steps üzerinde otorite YOK;
o `mind/evolution/throughput.py`'ye aittir.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Deque

from mind.config import SELECTION, SelectionConfig


@dataclass(frozen=True)
class AdaptiveKDecision:
    next_k: int
    rationale: str
    success_rate: float


class AdaptiveKController:
    """Rolling-window winner outcome history → K decision.

    Tüm threshold ve K bounds `cfg.adaptive_k_*` config alanlarından okunur.
    Class attribute olarak hardcode YASAK (drift kaynağı)."""

    def __init__(self, history_window: int = 10):
        self.history_window = history_window
        self.outcomes: Deque[bool] = collections.deque(maxlen=history_window)

    def register_tournament_outcome(self, mutation_committed: bool) -> None:
        """Engine her tournament sonunda çağırır. True = COMMIT, False = STEADY."""
        self.outcomes.append(bool(mutation_committed))

    def decide_k(self, cfg: SelectionConfig = SELECTION) -> AdaptiveKDecision:
        min_k     = cfg.adaptive_k_min
        max_k     = cfg.adaptive_k_max
        default_k = cfg.adaptive_k_default
        hi_thr    = cfg.adaptive_k_high_threshold
        lo_thr    = cfg.adaptive_k_low_threshold
        # Yetersiz history → default K, no decision
        if len(self.outcomes) < self.history_window // 2:
            return AdaptiveKDecision(default_k, "history-building", 0.0)
        p = sum(self.outcomes) / len(self.outcomes)
        if p >= hi_thr:
            return AdaptiveKDecision(min_k, f"exploit (p={p:.2f} >= {hi_thr})", p)
        if p <= lo_thr:
            return AdaptiveKDecision(max_k, f"explore (p={p:.2f} <= {lo_thr})", p)
        return AdaptiveKDecision(default_k, f"equilibrium (p={p:.2f})", p)

    def serialize(self) -> dict:
        return {"history_window": self.history_window, "outcomes": list(self.outcomes)}

    @classmethod
    def restore(cls, data: dict) -> "AdaptiveKController":
        ctrl = cls(history_window=data["history_window"])
        for o in data["outcomes"]:
            ctrl.outcomes.append(bool(o))
        return ctrl
```

**Engine entegrasyonu:**
- Tournament sonunda: `k_controller.register_tournament_outcome(verdict.winner_idx is not None)`.
- Sonraki tournament başında: `k = k_controller.decide_k().next_k` → `sample_candidates(..., k_override=k)`.
- `Candidate` slot allocation `("no_op", 1)` + `("uniform", k-1)` olarak K'ya bağlanır.

**Probe_steps separation:** `mind/evolution/throughput.py` ayrı sorumluluk; tournament wall-clock %15 budget'i aştığında probe_steps'i tek-yönlü düşürür. İki controller asla aynı parametre üzerinde çekişmez.

**Snapshot/restore:** AdaptiveKController state'i `EngineSMState`'e serialize edilir; checkpoint restore sonrası history korunur. Aksi halde fresh restart yanlış K seçer.

**SelectionConfig genişletme:**
```
# config.py SelectionConfig içine (tek otorite — class attribute hardcode YASAK):
adaptive_k_min: int = 4
adaptive_k_max: int = 6
adaptive_k_default: int = 5
adaptive_k_history_window: int = 10
adaptive_k_high_threshold: float = 0.25
adaptive_k_low_threshold: float = 0.15
```

**Test kabul:**
- `tests/unit/test_adaptive_k_controller.py`: 10/10 success → K=4; 1/10 success → K=6; 4/10 → K=5.
- `tests/unit/test_adaptive_k_config_authority.py`: `cfg.adaptive_k_high_threshold=0.4` ile inject → 3/10 success K=4 yerine K=5 (eşik kaydı), 5/10 success K=4 olur. Class attribute drift testi.
- `tests/unit/test_adaptive_k_history_build.py`: < 5 outcome → default K, rationale "history-building".
- `tests/unit/test_adaptive_k_serialize.py`: serialize → restore round-trip.
- `tests/integration/test_engine_adaptive_k_wiring.py`: 20 tournament'lık fake engine run sonrası winner-rate'e bağlı K trajectory.

**Backward compat:** Eski `decide_probe_steps` fonksiyonu **silinmez**, deprecation warning ile `throughput.py`'ye delege olur (Pattern 9'un sahibi orada). Bu, eski caller'ları kırmadan sorumluluk transferini tamamlar.

### 6.8 Tournament Hot Path VRAM Sanitation (ROCm RDNA2)

**Sorun (Gemini Research §4 + kod doğrulandı):** `mind/evolution/tournament.py::run_tournament` ve `triage.py::run_triaged_tournament` candidate döngülerinde her probe sonrası **explicit `gc.collect()` + `torch.cuda.empty_cache()` yapmıyor**. 8GB FP16 VRAM'de RDNA2 caching allocator fragmentation birikir; 5 candidate sekansiyel probe sonra Width grow gibi büyük mutation OOM verir.

**Çözüm (her iki dosyaya patch):**

```
# tournament.py içinde, her candidate probe'undan SONRA:
probe = run_probe(...)
probe["action"] = cand.action
records.append(probe)
masked_blocks.append(masked_block)

# --- VRAM sanitation (RDNA2 gfx1032 8GB tavanı için zorunlu) ---
del probe, masked_block   # local reference'ları düşür
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

Aynı pattern `triage.py` stage-1 probe döngüsünde (her probe sonrası) ve stage-1 → stage-2 geçişinde de uygulanır. Mevcut `triage_cfg.empty_cache_after_reroll_veto` bayrağı zaten reroll path'i için doğru iş yapıyor; bu davranış **her** probe sonrasına yayılır.

**Tournament sonu final sanitation:** `run_tournament` `return` öncesi bir kez daha `gc.collect()` + `empty_cache()` çağırır; engine SETTLING/STEADY state'e defragmente bir allocator ile döner.

**FP16 NaN-safe percentile:**

```
# no_op grad p99 hesabı:
no_op_grads = records[0].get("grad_norm_history") or []
if no_op_grads:
    arr = np.asarray(no_op_grads, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    records[0]["grad_norm_p99"] = (
        float(np.percentile(finite, 99)) if finite.size > 0 else float("inf")
    )
```

FP16 overflow `inf`/`nan` üretirse `np.percentile` `nan` döner → downstream `grad_explode_factor=5.0` karşılaştırması her zaman `False` → veto kaçar. Finite filter bunu kapatır.

**Config:**
```
# config.py SelectionConfig:
empty_cache_after_each_probe: bool = True   # ROCm default; CUDA'da kapatılabilir
```

**Test kabul:**
- `tests/integration/test_tournament_vram_no_growth.py`: 3 ardışık tournament çalıştır → `torch.cuda.max_memory_allocated()` arası max delta < %5 (fragmentation kontrol altında).
- `tests/unit/test_no_op_grad_p99_nan_safe.py`: `grad_norm_history = [1.0, float("nan"), 2.0]` → p99 finite döner.

### 6.9 Selection & Growth (Bölüm 6) genel test kabul

- `tests/unit/test_width_optimizer_surgery.py`: width grow sonrası AdamW exp_avg yeni satırlarda src ile aynı.
- `tests/unit/test_width_optimizer_surgery_fallback.py`: bozulmuş replication_map → rebuild + warning.
- `tests/unit/test_post_growth_damp.py`: growth commit sonrası LR ramp factor=0.70 window=200.
- `tests/integration/test_promotion_pipeline.py`: weak/strong promotion senaryoları arena log'a doğru `promotion_outcome` yazar.
- Adaptive K (6.7) ve VRAM sanitation (6.8) test kabulleri kendi alt bölümlerinde.

---

## 7. Attention: Differential + Sigmoid Düzeltmeleri

### 7.1 DifferentialAttention tam paper formu

Mevcut: `attn = attn1 - λ * attn2` (per-head scalar λ), RMSNorm yok, output scaling yok, mask buffer cache yok.

Yeni mimari (`mind/model/attention/differential.py`):

```
class DifferentialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        lambda_init: float = 0.8,
        layer_idx: int = 0,
        depth: int = 12,
    ) -> None:
        ...
        # Paper-canonical layer-dependent init (Ye et al. 2024, eq. 5):
        #   λ_init(l) = 0.8 - 0.6 * exp(-0.3 * (l - 1))    (paper 1-tabanlı l)
        # Block factory `layer_idx` 0-tabanlı (Python convention) geçirir.
        # Doğrudan formül: 0-tabanlı idx için `(l - 1) ≡ layer_idx`:
        #   layer_idx=0 → exp(0)=1 → λ_init=0.2 (paper'ın l=1 layer'ı)
        #   layer_idx=1 → exp(-0.3)≈0.741 → λ_init≈0.355
        #   layer_idx→∞ → λ_init=0.8
        # Eski (`lambda_init * 0.9^l`) heuristic paper'a uygun değildi; reddedildi
        # (§22A.10). max(0, ...) bandı yok — layer_idx zaten ≥0 garanti.
        import math as _m
        self.lambda_init = 0.8 - 0.6 * _m.exp(-0.3 * layer_idx) if depth > 1 else lambda_init
        # Per-head lambda vektörleri (exp-dot reparam)
        self.lambda_q1 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        # Output RMSNorm
        from mind.model.primitives import RMSNorm
        self.head_norm = RMSNorm(head_dim, eps=1e-6)
        # Causal mask buffer cache
        self.register_buffer("_causal_mask", torch.empty(0, 0, dtype=torch.bool), persistent=False)
        self._last_seq_len = 0

    def _get_causal_mask(self, s: int, device, dtype) -> torch.Tensor:
        if self._last_seq_len != s:
            self._causal_mask = torch.triu(
                torch.ones(s, s, dtype=torch.bool, device=device), diagonal=1
            )
            self._last_seq_len = s
        return self._causal_mask

    def forward(self, x, position):
        b, s, _ = x.shape
        h, d, split = self.n_heads, self.head_dim, self.split
        q = self.q_proj(x).view(b, s, h, d).transpose(1, 2)
        k = self.k_proj(x).view(b, s, h, d).transpose(1, 2)
        v = self.v_proj(x).view(b, s, h, d).transpose(1, 2)
        q, k = position.transform_qk(q, k)
        q1, q2 = q[..., :split], q[..., split:]
        k1, k2 = k[..., :split], k[..., split:]
        scale = 1.0 / (split ** 0.5)
        scores1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
        scores2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale
        bias = position.attn_bias(s)
        if bias is not None:
            b_ = bias.to(scores1.dtype)
            scores1 = scores1 + b_
            scores2 = scores2 + b_
        causal = self._get_causal_mask(s, x.device, scores1.dtype)
        neg = torch.finfo(scores1.dtype).min
        scores1 = scores1.masked_fill(causal, neg)
        scores2 = scores2.masked_fill(causal, neg)
        attn1 = F.softmax(scores1, dim=-1)
        attn2 = F.softmax(scores2, dim=-1)
        # Per-head lambda: λ_h = exp(⟨λ_q1_h, λ_k1_h⟩) - exp(⟨λ_q2_h, λ_k2_h⟩) + λ_init
        lam = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum(-1))
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum(-1))
            + self.lambda_init
        )  # (h,)
        lam = lam.view(1, h, 1, 1).to(attn1.dtype)
        attn = attn1 - lam * attn2
        out = torch.matmul(attn, v)
        # Per-head RMSNorm + (1 - lambda_init) output scaling
        out = self.head_norm(out)
        out = out * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).contiguous().view(b, s, h * d)
        return self.o_proj(out)
```

**Backward compat:** constructor kwargs (`lambda_init`, `layer_idx`, `depth`) default'lu. Eski ckpt'te bu parametreler olmadığı için migration:
- `lambda_param` (eski) → silinir
- `lambda_q1/k1/q2/k2` random init (yeni training noise)
- `head_norm.weight` ← 1.0 (RMSNorm identity)

Bu byte-exact migration değil; o yüzden differential committed kazanan ckpt'leri için bir warning + post-migration short damping window önerilir. Eski differential committed yoksa (sade run) migration zararsız.

### 7.2 SigmoidAttention hot-path temizliği

`mind/model/attention/sigmoid.py`:
- `torch.log(torch.tensor(float(s)))` → `math.log(s)` (scalar Python float)
- Eğer seq_len değişiyorsa cache:
  ```
  def _log_seq_len(self, s: int) -> float:
      if self._cached_s != s:
          self._cached_log = math.log(s)
          self._cached_s = s
      return self._cached_log
  ```

### 7.3 Test kabul

- `tests/unit/test_differential_attention_form.py`: paper formülünün tam çıktısı.
- `tests/unit/test_differential_mask_cache.py`: aynı s için mask aynı buffer'dan, farklı s için yeniden.
- `tests/unit/test_sigmoid_no_per_forward_alloc.py`: forward sırasında tensor allocation yok.

---

## 8. Inference & Generation

### 8.1 `mind/inference/generate.py` top-k mask shape bug

Mevcut bug: top-k mask shape mismatch (varsa). Bug onarımı: `top_k` filtreleme sırasında `gather`/`scatter` shape uyumu sağlanır:

```
def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """logits: (B, V). Return logits with all but top-k set to -inf, per batch row."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    topk_vals, _ = torch.topk(logits, k, dim=-1)
    threshold = topk_vals[:, -1:].expand_as(logits)
    mask = logits < threshold
    return logits.masked_fill(mask, float("-inf"))
```

Test: `tests/unit/test_generate_top_k.py` — B=3, V=100, k=10 → her satırda tam 10 finite değer.

### 8.2 Chat API HTTP endpoint

`mind/server/routes/v0.py` veya yeni `mind/server/routes/chat.py`:

```
POST /api/inference/chat
body: { "preset": "default", "messages": [{"role": ..., "content": ...}], "max_new_tokens": 256 }
returns: { "text": "...", "tokens_per_sec": float, "stop_reason": "eos"|"length" }
```

Inference modülünden `chat.run_chat(model, tokenizer, messages, ...)` çağırır.

---

## 9. Position: RoPE Base Persistence

`mind/model/position/rope.py`:

```
class RoPE(PositionModule):
    def __init__(self, ..., base: float = 10000.0):
        super().__init__()
        self.base = float(base)   # store!
        self._build_tables(self.base)

    def reallocate(self, new_max_seq: int) -> None:
        # Eski: hardcoded default base. Yeni: self.base kullan.
        self._build_tables(self.base, max_seq=new_max_seq)
```

Test: `tests/unit/test_rope_base_persistence.py` — `RoPE(base=50000)` reallocate sonrası base hâlâ 50000.

---

## 10. Config Validation

`mind/config.py::ModelConfig` `__post_init__` eklenir (frozen=True ile uyumlu, `object.__setattr__` kullanılmaz; sadece assertion):

```
def __post_init__(self):
    assert self.dim % self.n_heads == 0, f"dim={self.dim} not divisible by n_heads={self.n_heads}"
    assert self.head_dim == self.dim // self.n_heads, (
        f"head_dim={self.head_dim} mismatches dim/n_heads={self.dim//self.n_heads}"
    )
    if self.attention_kind == "differential":
        assert self.head_dim % 2 == 0, "differential attention needs even head_dim"
    assert self.vocab_size > 0
    assert self.n_layers > 0
    assert self.max_seq_len > 0
    assert self.ffn_mult > 0
    assert self.position_kind in {"kerple", "rope", "latent", "nope"}
    assert self.attention_kind in {"softmax", "relu2", "differential", "sigmoid"}
    assert self.ffn_kind in {"swiglu", "geglu", "vanilla", "relu2_ffn"}
    assert self.norm_kind in {"pre_rms", "post_rms", "sandwich", "deep"}
    assert self.cross_layer_kind in {"none", "single_skip", "multi_skip", "hyper"}
```

`TrainPreset` ve `SelectionConfig` için de aynı pattern.

Test: `tests/unit/test_config_validation.py`.

---

## 11. Snapshot: GPU RNG State

`mind/evolution/snapshot.py`:

```
def capture(model, optim, scaler, ...) -> Snapshot:
    return Snapshot(
        ...,
        cpu_rng=torch.random.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
    )

def restore(model, optim, snapshot, scaler):
    ...
    torch.random.set_rng_state(snapshot.cpu_rng)
    if snapshot.cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot.cuda_rng)
    np.random.set_state(snapshot.numpy_rng)
    random.setstate(snapshot.python_rng)
```

Test: `tests/unit/test_snapshot_cuda_rng.py`.

---

## 12. Precision: Double-Unscale Guard

`mind/training/precision.py::PrecisionContext.step()`:

```
def step(self, optimizer, loss):
    if self._unscaled_this_step:
        raise RuntimeError(
            "PrecisionContext.step() called after manual unscale_(); "
            "use scaler.step() directly or skip the manual unscale."
        )
    self.scaler.unscale_(optimizer)
    self._unscaled_this_step = True
    ...

def unscale_(self, optimizer):
    self.scaler.unscale_(optimizer)
    self._unscaled_this_step = True

def reset_at_step_end(self):
    self._unscaled_this_step = False
```

Engine her step sonunda `prec_ctx.reset_at_step_end()` çağırır. Test: çift unscale RuntimeError fırlatır.

---

## 13. Scheduler: Post-Grow New-Param Rewarmup

`mind/training/scheduler.py`'a eklenir:

```
class WSDSchedule:
    ...
    def apply_new_param_rewarmup(
        self,
        new_param_groups: list[dict],
        rewarmup_steps: int,
        rewarmup_floor_factor: float = 0.1,
    ) -> None:
        """Yeni param'lar için ayrı bir LR ramp.
        Mevcut param'ların LR'sini etkilemez."""
```

Bu, post_growth_damp'ten farklı: damping global, rewarmup sadece yeni param'lar (width/depth grow ürettiği yeni satırlar).

`build_optimizer` yeni param'lar için ayrı group oluşturabilmeli. Width grow sonrası engine:
1. `surgical_widen_optimizer_state` (Bölüm 6.3)
2. Yeni param'ları ayrı group'a taşı + `apply_new_param_rewarmup(...)`
3. Global `post_growth_damp` window'u başlat (Bölüm 6.4)

Test: `tests/integration/test_post_grow_rewarmup.py`.

---

## 14. SkyLadder: Curriculum + Empty Cache + IntraDoc + SDPA Backend

### 14.1 SkyLadder ramp parametreleri (paper-canonical)

Master Plan Faz 9 SkyLadder sekans rampı için kanonik değerler (arXiv:2503.15450 + Gemini Research §6):

```
# mind/config.py içine yeni preset:
@dataclass(frozen=True)
class SkyLadderConfig:
    start_seq_len: int = 8                # w_s — minimal başlangıç
    end_seq_len: int = 2048               # w_e — hedef
    expansion_rate_tokens_per_step: int = 1 / 8 token/step ifadesini step başına seq uzaması olarak kodla
    # Pratik kod: her N_step'te +M token; N=8, M=1 → α=1/8.
    expansion_step_interval: int = 8
    expansion_step_delta: int = 1
    # Toplam token budget'ının ne kadarı expansion'a ayrılsın:
    expansion_token_budget_fraction: float = 0.60
```

`SkyLadder.ramp_step()` formülü: `w(t) = min(w_e, w_s + (t / expansion_step_interval) * expansion_step_delta)`. `t > expansion_token_budget_fraction * total_steps` ise seq_len `w_e`'de sabitlenir (final stable region).

### 14.2 Buffer reallocation + empty_cache

```
def ramp_step(self, model, new_seq_len):
    old_seq = self.current_seq_len
    if new_seq_len == old_seq:
        return
    for module in model.modules():
        if hasattr(module, "reallocate_buffers"):
            module.reallocate_buffers(new_seq_len)
    # KV cache + position bias buffer'ları yenilenmiş; eski blok'lar serbest.
    if torch.cuda.is_available() and new_seq_len > old_seq * 1.5:
        torch.cuda.empty_cache()
    self.current_seq_len = new_seq_len
```

**Kritik:** `empty_cache()` sadece "büyük" rampa adımlarında (≥%50 artış) çağrılır; her küçük adımda değil — yoksa GPU pipeline stall'ı eğitim hızını düşürür (Gemini Research §6 uyarısı). `ramp_step()` tournament aktif değilken (engine STEADY/SETTLING) çağrılır — TournamentSnapshot freeze'i sırasında **asla** ramp olmaz.

### 14.3 IntraDoc masking

SkyLadder ile birlikte paket içi document isolation:

```
# mind/data/buckets.py içine ekle:
def build_intradoc_mask(
    token_ids: torch.Tensor,         # (B, S)
    eos_token_id: int,
) -> torch.Tensor:
    """Returns (B, S, S) bool mask. True = bu pozisyonlar arası attention YASAK.

    Aynı document içindeki token'lar normal causal kuralla görüşür; document
    sınırını (EOS) geçen attention engellenir. Bu, packed-sequence eğitimde
    semantic noise'u keser ve SkyLadder kısa-bağlam aşamasının istatistiksel
    bütünlüğünü korur."""
    B, S = token_ids.shape
    # Her token için "hangi document segment'inde" id hesapla (cumulative EOS sayısı):
    doc_id = (token_ids == eos_token_id).long().cumsum(dim=1)  # (B, S)
    # Attention izinli mi: aynı document_id'deki query/key çiftleri.
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)      # (B, S, S)
    # Causal (üst üçgen yasak):
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=token_ids.device), diagonal=1)
    # Final mask: causal yasak VEYA cross-document → yasak.
    return causal | (~same_doc)
```

Block forward'da `additive_mask = mask.to(scores.dtype) * neg_inf` → scores'a eklenir. Mevcut SDPA çağrıları `is_causal=True` yerine explicit mask alacak şekilde refactor edilir.

Config:
```
@dataclass(frozen=True)
class TrainPreset:
    ...
    intradoc_masking: bool = True   # SkyLadder ile birlikte default açık
```

### 14.4 SDPA backend dynamic toggle

RDNA2'de:
- `flash_attention`: yasak (ROCm 7.2'de gfx1032 desteklemiyor).
- `math`: O(N²) VRAM, ama küçük seq'te (≤512) en hızlı (overhead'siz).
- `efficient_attention`: O(N) VRAM, blok-tiled, büyük seq için (>512) zorunlu.

Block forward'ında dinamik switch:

```
SDP_THRESHOLD = 512

@contextmanager
def select_sdp_backend(seq_len: int):
    if seq_len <= SDP_THRESHOLD:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            yield
    else:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=True, enable_math=True   # fallback
        ):
            yield

# Block.forward içinde:
with select_sdp_backend(x.shape[1]):
    attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
```

Eşik `SDP_THRESHOLD=512` config'e bağlanır:
```
@dataclass(frozen=True)
class RuntimeConfig:
    ...
    sdp_math_threshold_seq_len: int = 512
```

### 14.5 Test kabul

- `tests/unit/test_skyladder_ramp_schedule.py`: w_s=8, w_e=2048, α=1/8 → step 0=8, step 8=9, ..., step 16320=2048 (60% budget × 50K = 30K step'te dolar).
- `tests/integration/test_skyladder_vram.py`: ramp sonrası VRAM monoton artmaz.
- `tests/unit/test_intradoc_mask.py`: 2-doc packed sekans → doc-1 token'ları doc-2 token'larıyla attention yapamaz.
- `tests/integration/test_sdp_backend_toggle.py`: seq=256 → math backend kullanılır; seq=1024 → efficient.
- `tests/unit/test_skyladder_freeze_safety.py`: TournamentSnapshot içinde `ramp_step()` çağrısı no-op.

---

## 14A. ROCm Runtime Env Hardening + Scaler Underflow Monitoring

### 14A.1 PYTORCH_HIP_ALLOC_CONF tam config

Gemini Research §6 doğru tespit: mevcut `expandable_segments:True` yetersiz; dinamik mutasyon graph'ı altında fragmentation hâlâ olur.

`.env.example` ve `scripts/serve.py` startup:

```
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128
```

- `expandable_segments:True`: HIP allocator VMM ile sayfa-bazlı remap yapar; fragmentation azalır.
- `garbage_collection_threshold:0.8`: %80 doluluk → otomatik GC tetiklenir; tournament arası birikim engellenir.
- `max_split_size_mb:128`: 128MB'tan büyük block'lar split edilmez; widened width grow mutasyonlarının arkadaki büyük tensorları (FFN expand) parçalanmaz.

`verify_rocm.py` bu env var'larını okur; eksik veya farklı değerle çalışırsa warning verir (engine başlatma blok değil, sadece uyarı).

### 14A.2 GradScaler underflow collapse veto

FP16 AMP eğitiminde, mutasyon kararsızlık üretirse `GradScaler` otomatik scale halver. Scale `init_scale=2^16=65536` başlar; kararlı eğitimde 32K-64K aralığında salınır. SkyLadder ramp gibi olaylarda 3-5 halving normal (scale ≈ 2K-8K). **Scale < 8** sürekli underflow → 13 halving → gradient korupsiyon işareti (yanlış pozitif olmayacak kadar düşük).

Floor değeri config'e bağlanır (tek otorite, class attribute hardcode YASAK):

```
# config.py SelectionConfig içine:
scaler_underflow_floor: float = 8.0   # 13 halving → gerçek collapse; tune via replay
```

```
# mind/training/precision.py
class PrecisionContext:
    def __init__(self, scaler: torch.amp.GradScaler | None = None,
                 *, underflow_floor: float = 8.0) -> None:
        self.scaler = scaler
        self.underflow_floor = underflow_floor
        ...

    def detect_scale_collapse(self) -> bool:
        """True → scale tabanına çöktü, gradient güvenilmez."""
        if self.scaler is None:
            return False
        return self.scaler.get_scale() < self.underflow_floor
```

Engine PrecisionContext'i `underflow_floor=cfg.scaler_underflow_floor` ile inşa eder. Tune kuralı: ilk 50-tournament replay raporunda `gradient_underflow_collapse` veto'larının %5'inden fazlası SkyLadder ramp adımıyla eş zamanlıysa floor düşürülür (yanlış pozitif var); aksi halde sabit kalır.

`mind/evolution/probe.py::run_probe` her step sonu:

```
if prec_ctx.detect_scale_collapse():
    return {
        "veto_reason": "gradient_underflow_collapse",
        ...
    }
```

Selection engine bu veto'yu hard veto olarak işler (mevcut `_HARD_VETO_REASONS` set'ine eklenir).

`TriageConfig` ve `SelectionConfig`'e:
```
hard_veto_reasons: frozenset[str] = frozenset({
    "nan_or_inf", "oom", "grad_explode", "invalid_action",
    "gradient_underflow_collapse",
})
```

### 14A.3 Test kabul

- `tests/unit/test_precision_scale_collapse.py`: scaler.get_scale() < 128 → `detect_scale_collapse()` True.
- `tests/integration/test_probe_underflow_veto.py`: yapay NaN-loss üreten mock probe → `veto_reason: gradient_underflow_collapse`.
- `tests/unit/test_rocm_env_check.py`: missing PYTORCH_HIP_ALLOC_CONF → warning (engine devam eder).

---

## 15. Server / Data / Exports

### 15.1 Tokenizer endpoints (`mind/server/routes/tokenizer.py`)

```
POST /api/tokenizer/encode      body: {"text": "..."} → {"ids": [...], "len": N}
POST /api/tokenizer/decode      body: {"ids": [...]} → {"text": "..."}
GET  /api/tokenizer/vocab       → {"size": N, "specials": [...], "sample": [...10...]}
POST /api/tokenizer/chat-template
  body: {"messages": [{"role": ..., "content": ...}]}
  → {"rendered": "...", "ids": [...], "roundtrip_ok": bool}
GET  /api/tokenizer/smoke       (mevcut, kalır)
```

### 15.2 Arena raw log download

`mind/server/routes/arena.py`:

```
GET /api/arena/raw.jsonl?since_tournament=N&limit=M
  → StreamingResponse(content_type="application/x-ndjson")
```

### 15.3 Train/Data route refactor

- `mind/server/routes/train.py` (büyük) içindeki shared task registry, `mind/server/services/task_registry.py`'a çıkarılır.
- `mind/server/routes/data.py` aynı registry'yi kullanır.
- `mind/server/app.py::on_startup` event → FastAPI `lifespan` async context manager'ına taşınır.
- Task cancellation endpoint: `POST /api/data/cancel/{task_id}` ve `POST /api/train/cancel/{task_id}`.
- Task TTL cleanup: 24 saat eski tamamlanmış task'lar otomatik silinir (lifespan içinde periyodik task).

### 15.4 Chat API (Bölüm 8.2'de tanımlandı) — `mind/server/routes/v0.py` veya `chat.py`

### 15.5 Verify route GET + structured degraded

`mind/server/routes/verify.py`:

```
GET /api/verify/health → {"status": "ok"|"degraded"|"down", "checks": {...}}
POST /api/verify/full → mevcut tam check
```

`degraded`: ROCm OK ama tokenizer yok, ya da tersi. `checks` dict her bileşenin pass/fail/skip durumunu içerir.

### 15.6 Shared `ws.py` infrastructure

`mind/server/ws.py` (yeni):

```
class LiveBroadcaster:
    """Subscriber set + asyncio queue. Tournament/signals/skyladder live modülleri buradan publish eder."""
    async def subscribe(self) -> AsyncIterator[dict]: ...
    async def publish(self, channel: str, event: dict) -> None: ...

LIVE = LiveBroadcaster()
```

`mind/server/signals_live.py`, `mind/server/skyladder_live.py`, `mind/server/tournament_live.py` `LIVE.publish(...)` kullanır.

WebSocket endpoint'i: `GET /ws/live?channel=tournament|signals|skyladder|all`.

### 15.7 Tournament live promotion events

`tournament_live.py` callback şu eventleri publish eder:
- `tournament_start`
- `triage_stage1_start/end`
- `triage_probe_end`
- `stage2_start/end`
- `commit / no_commit / rolled_back`
- `promotion_start / promotion_end` (yeni — bu modül şu an handle etmiyor)
- `winner_decided`

UI tarafı `promotion_*` event'lerini ayrı bir rozet/satır olarak gösterir.

### 15.8 Empty __init__.py exports

Tamamı doldurulur, public API açıklanır:

```
# mind/evolution/__init__.py
from mind.evolution.orchestrator import run_tournament
from mind.evolution.triage import run_triaged_tournament
from mind.evolution.tournament import TournamentOutcome
from mind.evolution.sampling import Candidate, sample_candidates, sample_candidates_for_triage
from mind.evolution.snapshot import Snapshot, capture, restore
from mind.evolution.watchdog import Watchdog
from mind.evolution.replay import replay_arena, ReplayReport
__all__ = [...]

# mind/training/__init__.py
from mind.training.engine import TrainEngine
from mind.training.optimizer import build_optimizer, surgical_widen_optimizer_state
from mind.training.scheduler import WSDSchedule
from mind.training.checkpoint import save_checkpoint, load_checkpoint
from mind.training.skyladder import SkyLadder
from mind.training.precision import PrecisionContext
from mind.training.state_machine import EngineSMState
__all__ = [...]

# mind/server/__init__.py
from mind.server.app import create_app
__all__ = ["create_app"]

# mind/server/routes/__init__.py
__all__ = []  # route modülleri app.py içinde import edilir; explicit export gerekmez.

# mind/signals/__init__.py — Bölüm 4.5'te tanımlandı
```

### 15.9 Test kabul

- `tests/integration/test_tokenizer_routes.py`: 4 yeni endpoint smoke.
- `tests/integration/test_arena_raw_download.py`.
- `tests/integration/test_chat_api.py`.
- `tests/integration/test_verify_health.py`.
- `tests/integration/test_ws_live.py`.
- `tests/integration/test_train_lifespan.py`.

---

## 16. Data Quality

`mind/data/quality.py` zenginleştirilir (zero-dependency):

### 16.1 N-gram repetition filter

```
def has_excessive_ngram_repetition(text: str, n: int = 4, threshold: float = 0.3) -> bool:
    """En sık n-gram'ın oranı threshold'u aşıyorsa True. Saf Python."""
    tokens = text.split()
    if len(tokens) < n:
        return False
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    if not ngrams:
        return False
    counts = Counter(ngrams)
    top_count = counts.most_common(1)[0][1]
    return (top_count / len(ngrams)) > threshold
```

### 16.2 Daha güçlü TR dil detection

```
def turkish_score(text: str) -> float:
    """0..1 arası Türkçe olma skoru. Char-trigram heuristic + Türkçe-özgü diyakritikler."""
    # Türkçe-özgü diyakritikler ağırlıklı: ı ş ğ ç ö ü İ Ş Ğ Ç Ö Ü
    # Türkçe-tipik trigram'lar: " bir", " ve ", "lar ", "ler ", "dır", "dir", "yor"
    diacritic_chars = set("ışğçöüİŞĞÇÖÜ")
    n_diacritic = sum(1 for c in text if c in diacritic_chars)
    n_alpha = sum(1 for c in text if c.isalpha())
    if n_alpha == 0:
        return 0.0
    diacritic_ratio = n_diacritic / n_alpha
    turkish_trigrams = (" bir", " ve ", "lar ", "ler ", "dır", "dir", "yor", "mek", "mak")
    trigram_hits = sum(text.lower().count(t) for t in turkish_trigrams)
    trigram_score = min(1.0, trigram_hits / max(1, len(text) // 200))
    return 0.6 * min(1.0, diacritic_ratio * 10) + 0.4 * trigram_score
```

### 16.3 Hash-based deduplication (opsiyonel stage, default off)

```
class HashDeduplicator:
    """In-memory MinHash benzeri basit hash dedup. Cap=100k unique."""
    def __init__(self, max_size: int = 100_000): ...
    def is_duplicate(self, text: str) -> bool: ...
```

Default kapalı; `DataPrepPreset.dedup_enabled: bool = False`.

### 16.4 Perplexity filter — config slot

Şimdilik implement edilmez (gerçek perp hesabı küçük LM gerektirir), ama config'te yer ayrılır:

```
@dataclass(frozen=True)
class DataQualityConfig:
    min_turkish_score: float = 0.4
    ngram_n: int = 4
    ngram_repetition_threshold: float = 0.3
    dedup_enabled: bool = False
    perplexity_filter_enabled: bool = False   # placeholder; not implemented
    perplexity_max: float | None = None
```

### 16.5 Test kabul

- `tests/unit/test_quality_ngram.py`: tekrar eden metin → True, normal metin → False.
- `tests/unit/test_quality_turkish_score.py`: TR text > 0.5, EN text < 0.3, karışık ortada.
- `tests/unit/test_quality_dedup.py`.

---

## 17. Scripts Cleanups

### 17.1 `scripts/run_train.py`

CLI doğrudan `TrainPreset` consume eder; default'lar CLI'da duplicate edilmez:

```
parser.add_argument("--preset", choices=list(TRAIN_PRESETS), default="full")
args = parser.parse_args()
preset = TRAIN_PRESETS[args.preset]
# preset'i doğrudan engine'e ver
```

### 17.2 `scripts/verify_rocm.py`

SDPA backend tercihi explicit:

```
with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
    # smoke attention
    ...
```

Çıktıda hangi backend'in kullanıldığını raporla.

**Ek pretest: efficient_attention `attn_mask` honor kontrolü.**

ROCm 7.2 `efficient_attention` backend'i bazı durumlarda explicit `attn_mask` parametresini onurlamayabilir (sessizce math fallback'e düşebilir veya maskeyi atlayabilir). Bu, §14.4 SDPA dynamic toggle + §14.3 IntraDoc masking eşleşmesi için kritik. Pretest:

```
def verify_efficient_attn_honors_mask() -> bool:
    """efficient_attention backend'i attn_mask'ı uyguluyor mu?

    Yöntem: rastgele q/k/v hazırla. Tüm-False (her şey izinli) vs
    yarı-bloklu mask ile aynı q/k/v üzerinde forward. Çıktılar farklı olmalı.
    Aynıysa backend mask'ı atlıyor demek; §14.4 toggle eşiği seq>2048'e çekilir
    (efficient artık yok), math backend kullanılır (O(N²) accept edilir; 8GB'da
    seq=2048 hâlâ sığar: 2048² × 4byte × n_heads ≈ 67MB attention buffer).
    """
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    q = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.float16)
    mask_none = torch.zeros(64, 64, dtype=torch.bool, device="cuda")
    mask_half = torch.zeros(64, 64, dtype=torch.bool, device="cuda")
    mask_half[:, 32:] = True   # son yarıyı blokla
    with torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_mem_efficient=True, enable_math=False
    ):
        try:
            out_none = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask_none)
            out_half = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask_half)
        except RuntimeError:
            return False   # efficient backend bu config'i hiç koşturmadı
    return not torch.allclose(out_none, out_half, atol=1e-3)
```

Pretest `False` dönerse `RuntimeConfig.sdp_math_threshold_seq_len` 2048'e çekilir; IntraDoc + math backend kombinasyonu zorunlu. Bu karar bir kez verilir, log'lanır, `cfg.sdp_*` alanları üzerinden engine'e yayılır. Çıktı: console raporu + `logs/rocm_pretest.json`.

### 17.3 `scripts/verify_v0.py`

GPU memory profiling + embedding param count check:

```
print(f"VRAM allocated after model build: {torch.cuda.memory_allocated()/1e6:.1f} MB")
emb_params = sum(p.numel() for n, p in model.named_parameters() if "embed" in n)
total_params = sum(p.numel() for p in model.parameters())
print(f"Embedding params: {emb_params/1e6:.2f}M ({100*emb_params/total_params:.1f}%)")
```

---

## 18. Engine: Instrumentation Gating

`mind/training/engine.py` içindeki freeze/stutter instrumentation:

```
self._instrument = os.environ.get("EVOL_FREEZE_DEBUG", "0") == "1"
```

Production'da kapalı (varsayılan). Debug için `EVOL_FREEZE_DEBUG=1` ile açılır.

UI phase string ≠ SM phase: namespacing dokümante edilir; her ikisi de ayrı dict alanlarında live event'e gider.

---

## 19. Checkpoint: sm_lock Decision Doc

`mind/training/checkpoint.py` docstring'inde neden file lock olmadığı dokümante edilir:

```
"""...
**No sm_lock by design.** Checkpoint yazımı atomic (tmp + rename); engine
in-loop polling pattern'i (state machine her step'te checkpoint queue'sunu
kontrol eder) ile aynı process içinde yarış yoktur. Multi-process erişim
desteklenmez ve gereksizdir (engine tek process'tir).
..."""
```

---

## 20. Web UI Co-development

Per `feedback_web_first_workflow` ve `feedback_no_ui_knobs`:

### 20.1 Yeni web sayfaları

- **Replay Report Page** (`/replay`): tournament aralığı seçici → `ReplayReport` tabloları + family/action repeat charts.
- **Tokenizer Playground** (`/tokenizer`): encode/decode/chat-template denenir, vocab info gösterilir.
- **Topology Graph** (`/topology`): mevcut cross-connections görsel olarak gösterilir (layer i → layer j).
- **Signal Snapshot Viewer** (`/signals/snapshot`): son snapshot'ı tablo + ısı haritası olarak.

### 20.2 Live event panel genişletmesi

Tournament panel'i `promotion_*` event'lerini ayrı rozetle gösterir. Triage stage-1/stage-2 ayrı sütunlarda.

### 20.3 Buton-only kuralı

Hiçbir input alanı eklenmez. Sayfa seçicileri (pencere, layer, tournament_id) dropdown / radio / pre-defined butonlardır.

---

## 21. Bağımlılık Sırası (Tek Yön, Atlanamaz)

Aşağıdaki sıra dependency graph'ından çıkar. Her adım kendinden önceki adımların testlerinin geçtiğine bağlıdır. Her adım sonrası tüm test suite + smoke run + (mümkünse) kısa replay raporu çalıştırılır.

1. **ROCm runtime env hardening** (Bölüm 14A.1) — `.env` ve `serve.py` startup'a expandable_segments + GC threshold + max_split. Her şeyden önce; sonraki test/probelerin tabanı.
2. **Arena log nihai şema + binary I/O + reverse-read** (Bölüm 1.1 + 1.2.1) — replay'in temeli + memory koruması.
3. **Replay harness** (Bölüm 1.2-1.3) — kabul kriteri ölçer.
4. **`action_utils.py` regex+cache+MalformedActionError** (Bölüm 2.5) — dispatcher refactor'undan önce stable parsing.
5. **Mutation classify helper'ları + dispatcher refactor** (Bölüm 2.1-2.4).
6. **Adaptive K controller refactor (Pattern 8)** (Bölüm 6.7) — engine wiring değişiyor; sample slot allocation K'ya bağlanıyor.
7. **`mind/signals/candidates.py` + monitors + `__init__.py`** (Bölüm 4) — cross-layer apply-time bunlara muhtaç. CompositePreTournamentGate'in scaler hook'u Bölüm 14A.2'ye bağlı.
8. **MindModel container refactor: surgical init + step_ramp + dtype safety** (Bölüm 3A) — cross-layer rewrite global init pattern'i bozduğu için ÖNCE bu hazır olmalı.
9. **MaskedBlock + MaskedCross hot-path optimization (shadow value + fast-path m=1 + target device)** (Bölüm 3B) — tournament throughput'unun sıhhati cross-layer testlerinden ÖNCE doğrulanmalı; aksi halde sonraki probelar yanlış wall-clock raporlar.
10. **Cross-layer rewrite + softmax-routed HyperConnection + ckpt migration** (Bölüm 3 — SingleSkip, MultiSkip, HyperConnection).
11. **`build_cross_connection` API + tüm çağrı yerleri** (Bölüm 3.5).
12. **Topology signal-biased shortlist** (Bölüm 5).
13. **Tournament VRAM sanitation (gc + empty_cache + NaN-safe percentile)** (Bölüm 6.8) — büyük mutation testlerinden ÖNCE; aksi halde width grow OOM verir.
14. **Scaler underflow detector + gradient_underflow_collapse veto** (Bölüm 14A.2) — selection engine hard-veto pool'una entegre.
15. **Width optimizer surgery + scheduler post-grow rewarmup + post-growth damp** (Bölüm 6.3-6.4 + 13).
16. **DifferentialAttention paper-canonical (per-head λ vektör + RMSNorm + (1-λ_init) scale + cached mask + layer-dependent init formülü)** (Bölüm 7.1).
17. **SigmoidAttention hot-path** (Bölüm 7.2).
18. **`generate.py` top-k fix + chat API** (Bölüm 8).
19. **RoPE base persistence** (Bölüm 9).
20. **Config validation** (Bölüm 10).
21. **Snapshot GPU RNG + AdaptiveK state serialize** (Bölüm 11 + 6.7).
22. **Precision step() guard** (Bölüm 12) — Bölüm 14A.2 scaler hook bu refactor üstüne oturur.
23. **SkyLadder ramp schedule + IntraDoc masking + SDPA dynamic toggle** (Bölüm 14).
    - **Ön-adım (zorunlu):** §17.2 `verify_efficient_attn_honors_mask()` pretest. False dönerse `RuntimeConfig.sdp_math_threshold_seq_len = 2048`, math backend zorunlu.
24. **Server routes (tokenizer + arena + chat + verify + lifespan + services/task_registry + ws.py)** (Bölüm 15.1-15.6).
25. **Live broadcaster + promotion events** (Bölüm 15.6-15.7).
26. **Empty __init__.py exports** (Bölüm 15.8).
27. **Data quality** (Bölüm 16).
28. **Scripts cleanups** (Bölüm 17).
29. **Engine instrumentation gating + checkpoint doc** (Bölüm 18-19).
30. **Web UI co-development** (Bölüm 20) — backend hazır oldukça paralel ilerler.

---

## 22. Genel Test Plan

### 22.1 Unit (her bölümde listelendi)

Toplam tahmini yeni test sayısı: ~50 unit + ~15 integration.

### 22.2 Integration

- `tests/integration/test_full_tournament_v2_log.py`: tournament çalıştır → v2 arena log + triage log + replay raporu.
- `tests/integration/test_topology_signal_pipeline.py`: snapshot → enumerate → triage shortlist → apply → forward → commit → arena log doğru `target_layer` ile.
- `tests/integration/test_width_full_pipeline.py`: width grow → optimizer surgery → post-grow rewarmup → damping → commit → ckpt save/load.
- `tests/integration/test_cross_layer_migration_end_to_end.py`: eski ckpt (single+multi+hyper varyantları içeren) → yeni kod → load → forward → train 100 step.

### 22.3 Smoke

`scripts/verify_v0.py` ve `tests/smoke/test_engine_100step.py` her büyük bölümün sonunda geçmek zorunda.

### 22.4 Replay acceptance kriteri

Bölümler 1-7 tamamlandıktan sonra 50-tournament gerçek run + replay raporu çalıştırılır. Kabul kriteri:
- `winners_worse_than_no_op_bucket_mean == 0`
- `winners_worse_than_no_op_worst_bucket == 0`
- `topology_commit_after_material_gate_rate < topology_commit_rate` (gate gerçekten filtreliyor)
- Width/depth aday promotion success rate > 0 (canlı kalıyorlar)
- `family_repeat_rate` en yüksek aile için < 0.5 (anti-stagnation çalışıyor)

---

## 22A. Dış Araştırmalardan Reddedilen Öneriler (Gerekçeli)

Bu plan dış araştırma raporlarındaki (Gemini Research §1-§4) doğru olan iddiaları içeri aldı (Bölüm 1.2.1, 2.5, 6.7, 6.8). Aşağıdaki öneriler **kasıtlı olarak reddedildi**:

### 22A.1 `msgspec` dependency — RED
**İddia (Gemini §3):** `msgspec.Struct` JSON'a göre 5-60× hızlı; arena_log için kritik.
**Gerekçe (reject):** Invariant §0.4 yeni mandatory dependency yasak. Saf Python `json` + binary I/O + reverse-read (Bölüm 1.2.1) tournament/saniye oranı asla bottleneck olmadığı için yeterli. msgspec faydası ölçülebilir ama "olmadan çökecek" iddiası abartı.

### 22A.2 Promotion gate'lerini "purge" et — RED
**İddia (Gemini §3, §4):** `promotion_eligible`, `material_gate_pass`, `_run_growth_promotion` "Zero Artificial Gates" ihlali; çıkarılmalı.
**Gerekçe (reject):** Master Plan §1.4 #2 "büyüme kilidi terk edildi" demek = **implementation-time waiting yok** (yeni mutation tip implement edildiğinde havuza Day-1 girer, "X tournament bekle" kapısı yok). Promotion probe = **selection engine'in bir parçası**; growth mutasyonlarını 1200 step ile re-evaluate ediyor. Bu, "ekstra meta-controller" değil, selection authority'sinin **kendi içinde** uzun probe. Material gate de aynı şekilde — bucket worst delta'sını composite skor üzerinden değil, post-hoc filtre olarak uygulayan **selection** kararı.
**Ek ampirik delil:** Mevcut `config.py` `("ppg", 0.00)` — PPG skorda **sıfır ağırlığa** sahip. Gemini "PPG growth'u doğal frenler" iddiası bu projedeki gerçek konfigürasyonla uyuşmuyor. Material gate olmadan growth filtreleyen tek kuvvet kalmaz; commit oranı bozulur.

### 22A.3 Topology için `_to_` paradigmasını **şimdi** ek operasyonlarla genişlet — KISMI RED
**İddia (Gemini §1):** mHC-lite gibi additive ops için `topology:4.mhc_lite_add` desteklensin.
**Gerekçe (kısmi):** Action *parsing* `_to_` olmayan operasyonu MalformedActionError fırlatmadan kabul edecek hale getirildi (Bölüm 2.5 `topology.{op}` fallback). Ama **dispatcher.apply/enumerate tarafında** şu an additive op yok — mevcut topology mutation `_to_` enumeration üretiyor. Yeni additive op gelirse o zaman dispatcher tarafı eklenir. **Pre-emptive değişiklik yapılmaz** (invariant §0.10 atlamasız ≠ ileriye-tahminci).

### 22A.4 `1/5th rule` eşiklerini master-planmış gibi yaz — KISMI RED
**İddia (Gemini §2):** `0.25 / 0.15` eşikleri "1/5th rule'dan türetilmiş, optimal".
**Gerekçe (kısmi):** Pattern 8 `K ∈ {4, 5, 6}` istiyor ama spesifik eşik vermiyor. Plan'da eşikler `cfg.adaptive_k_high_threshold = 0.25` ve `cfg.adaptive_k_low_threshold = 0.15` olarak config'e bağlandı; "optimal" iddiası yok. Replay raporu sonrası tune edilir.

### 22A.5 "GIL Python parsing GPU starve eder, throughput %12-18 düşer" — RED
**İddia (Gemini §1):** String parsing CPU bottleneck'i tournament GPU saturation'unu bozar.
**Gerekçe (reject):** Tournament wall-clock'unun büyük çoğunluğu probe forward/backward'a gidiyor (~10 dk/tournament). Action parsing toplam < 1ms. lru_cache + regex eklendi (Bölüm 2.5) çünkü **kod kalitesi** ve **MalformedActionError** için doğru; "GPU starvation" gerekçesi gerçek değil. Performans iddiası abartıdır.

### 22A.6 "FlashAttention RDNA2'de tamamen güvensiz" — REVISITED
**İddia (Gemini §4):** flash backend RDNA2'de unstable; sadece efficient_attention.
**Gerekçe (kabul, plana zaten dahil):** Master Plan §2.1 zaten flash backend'i RDNA2 için yasak diyor. `verify_rocm` (Bölüm 17.2) bu backend tercihi açıkça raporluyor. Ek olarak Bölüm 14.4 SDPA dynamic toggle: seq≤512 math, seq>512 efficient. Yeni eylem gerekmiyor.

### 22A.7 HyperConnection Sinkhorn-Knopp — RED
**İddia (önceki bu plan §3.4, eski hali):** K×K routing logits + 3 iter Sinkhorn normalize.
**Gerekçe (reject):** Gemini Research §6 ve §3 doğru tespit: autograd-içi iterative normalization 8GB RDNA2'de fragmentation hazardı, üstelik approximate. Plan §3.4 tamamen yenilendi.

### 22A.7b HyperConnection Birkhoff–von Neumann exact decomposition — RED (advisor catch)
**İddia (Gemini Research §6, kabul edip plana koymuş — sonra advisor cuid):** K! permutation matris konveks kombinasyonu ile exact doubly-stochastic matrix → tek softmax + tek matmul.
**Gerekçe (reject):** **Matematik bug**. Single-stream rezidüel mimaride doubly-stochastic matrisin kolon marginal'i tanımı gereği daima `[1, 1, ..., 1]`. Tek-aggregate çıkış `Σ_j (Σ_i H[i,j]) · sources[j] = Σ_j sources[j]` — yani routing parametrelerinin tamamı atıl; çıkış sadece kaynak toplamı × gate. Routing semantiği uniform mixing'e çöker.
**Yerine (Bölüm 3.4 nihai):** Doğrudan K-boyutlu softmax routing (`route_proj: dim → K`, simplex sum=1). MultiSkip'ten anlamlı fark korunur (yarışan vs yarışmayan kaynaklar), routing parametreleri gerçekten çalışır. Permutation matrisleri tamamen atıldı.

**Multi-stream notu (gelecek refactor için):** BvN'nin asıl matematiksel gücü H'nin tüm K² entry'sinde — multi-stream rezidüel mimaride H'nin K satırı K farklı çıkış üretir (her stream'in routing'i farklı) → satır farklılığı gözlenir. Tek-akış aggregate alındığında bu satır farklılığı i-axis marginal'ında kaybolur ve uniform mixing'e çöker. MindAI'nin Faz 11 budget'ı tek-akış kalır; multi-stream'e geçilirse (uzun vadeli major refactor) BvN tasarımı yeniden değerlendirilir.

**Test kanıt:** `tests/unit/test_hyper_routing_effective.py` — gate sabit tutulduğunda route_proj.weight değişimi forward çıkışını değiştirir. BvN tasarımında bu test kırılırdı; yeni softmax tasarımda geçer.

### 22A.8 mHC-lite `x_mean` routing — RED (causal leak)
**İddia (Gemini Research §5):** `x_mean = x.mean(dim=1, keepdim=True)` üzerinden routing logits üret (B, 1, K!) — tek routing per sequence.
**Gerekçe (reject):** Causal LM'de mean(dim=1) sequence boyunca, geleceğin token'larındaki bilgiyi geçmişin routing kararına sızdırır. Causal autoregressive contract'ı ihlal eder. **Yerine per-token routing** kullanıldı (`self.route_proj(x)` → (B, S, K!)). Maliyet bir miktar daha yüksek (B·S·K! softmax) ama K!≤6 olduğu için yine ucuz. Bölüm 3.4 yeni implementasyon bu doğru pattern'i içerir.

### 22A.9 `nn.Identity()` for cross_layer "none" — RED
**İddia (Gemini Research §5):** `build_cross_connection("none")` → `nn.Identity()`.
**Gerekçe (reject):** `NoCrossConnection.kuark_kind = "none"` attribute'u `kuark_summary()` ve telemetri tarafından okunuyor; `nn.Identity` taşımaz → ölü-loop. Ayrıca signature uyumsuz (`forward(x)` vs `forward(x, prior)`). Bölüm 3A'da gerekçeli reddedildi.

### 22A.11 MaskedBlock `.fill()` syntax bug (Gemini §7) — RED (false positive)
**İddia (Gemini Research §7):** Mevcut `masked_block.py` `.fill()` (non-in-place) çağırıyor; fatal syntax error.
**Gerekçe (reject):** Kod doğrulandı (`mind/model/masked_block.py:40,46,47,49`) — zaten `.fill_()` (in-place) kullanılıyor. Gemini'nin tespit ettiği "bug" gerçek değil. Bölüm 3B doğru `.fill_()` formunu korur; bu öneri irrelevant.

### 22A.12 MaskedBlock `_load_from_state_dict` legacy flat-key routing (Gemini §7) — RED
**İddia (Gemini Research §7):** Ckpt'te `blocks.0.weight` gibi düz keys varsa MaskedBlock'a yüklenirken `base.weight`'e route et.
**Gerekçe (reject):** Senaryo sentetik. Mevcut commit pipeline (`mind/mutations/dispatcher.py::absorb`) MaskedBlock'u kaldırıp `model.blocks[i] = wrapped.new` yapıyor. Ckpt'ler MaskedBlock **içermez** (sadece `Block` veya `nn.Identity` benzeri concrete modüller). Bu routing logic'i gereksiz karmaşıklık + bakım yükü. Bölüm 3B sadece shadow value sync için `_load_from_state_dict` override ediyor; legacy key routing içermiyor.

### 22A.13 MaskedCross `unwrap()` API (Gemini §8) — RED
**İddia (Gemini Research §8):** MaskedCross'a `unwrap()` metodu ekle; mask değerine göre base ya da new döner.
**Gerekçe (reject):** `mind/mutations/dispatcher.py::absorb` zaten bu işi yapıyor (orchestrator commit kararından sonra çağırır, `cross_connections[idx] = wrapped.new` ile temizler). `unwrap()` redundant ve yanıltıcı API yüzeyi (`mask=0.5`'te ne döneceği belirsiz; absorb mask değerine değil verdict'e bakar). Bölüm 3B unwrap içermez.

### 22A.14 HyperConnection BvN/Sinkhorn — RED (3. tekrar, Gemini §9)
**İddia (Gemini Research §9):** mHC-lite Birkhoff–von Neumann decomposition; permutation matrislerinin softmax-konveks kombinasyonu.
**Gerekçe (reject — 3. tekrar):** §22A.7b'de matematik bug zaten çözüldü: single-stream rezidüel mimaride doubly-stochastic kısıt uniform mixing'e çöker. Plan §3.4 K-boyutlu softmax routing kullanıyor.

**Gemini §9'da ek bug (kod örneğinde):** `mixed = M @ stacked_flat` → shape `(N, B*S*D)`, reshape `mixed.view(N, B, S, D)`. Sonra `return x + alpha * mixed` ifadesi: `x` shape (B, S, D), `mixed` shape (N, B, S, D) → broadcast crash. Gemini implementation'ı test etmemiş. Plan §3.4 bu hatadan da arınmış.

**Static padding mikro-optimizasyonu (Gemini §9'dan kabul edilebilir kısım):** "Eksik prior'ları x ile doldur, static shape koru" önerisi kernel re-compilation tehlikesini azaltır. Plan §3.4 `take == 1` fallback kullanıyor; bu, take ∈ {1, 2, 3} için 3 farklı code path. Eğer dynamic-shape recompile profiler'da problem çıkarsa Bölüm 3.4 forward'ına opsiyonel static padding eklenebilir; şimdilik gereksiz ek karmaşıklık olarak ertelendi (invariant §0.10 "atlamasız" ile uyumlu: yapılırsa tam yapılır, yapılmazsa hiç değil — profile ihtiyacı doğmadan eklenmez).

### 22A.10 DifferentialAttention `λ_init * 0.9^l` heuristic — RED
**İddia (önceki bu plan §7.1 eski hali):** `lambda_init * (0.9 ** layer_idx)` ile layer-dependent init.
**Gerekçe (reject):** Paper formülü değil. Ye et al. 2024 eq. 5: `λ_init(l) = 0.8 - 0.6 * exp(-0.3*(l-1))`. Bölüm 7.1 paper-canonical formüle güncellendi.

---

## 23. Risk ve Kabul Edilen Trade-off'lar

1. **HyperConnection migration byte-exact değil.** Kabul: commit edilmiş hyper az; damping window absorbe eder.
2. **Differential attention migration eski random init'i değiştirir.** Kabul: committed differential nadirdir; post-migration damping çözer.
3. **Replay harness arena log yazımına bağlı.** v2 schema sırada 1. olmalı; aksi halde geri kalan adımlar eksik veriyle çalışır.
4. **Width optimizer surgery refactor önkoşulu.** macro_width.py değişmeden surgery yazılmaz; sıra (Bölüm 6.3) bunu yansıtıyor.
5. **Signal snapshot collect_every=20.** Hot-path sync'i azaltır ama snapshot ufak gecikir. Tournament tetiklenmesi 100+ step'te değerlendirildiği için zararsız.
6. **Sinkhorn n_iter=3.** K=3 için yeterli; K artarsa (gelecek) re-evaluate.

---

## 24. Doc Update Pasajları (İmplementasyon Bittikçe)

Her bölüm tamamlandığında ilgili doc dosyaları güncellenir:
- `MIND_V2_MASTER_PLAN.md`: sadece "implemented in Bölüm X" rozeti + invariant satırı; spec zayıflatılmaz.
- `researches/ALL_REPORTS_IMPORTANT_CLAIMS.md`: ilgili madde `confirmed → fixed` statüsüne çekilir.
- Web UI `/docs` sayfası replay raporu + nihai arena log şemasını dokümante eder.

---

## 25. Tamamlanma Tanımı

Bu plan ancak şu koşullar **hepsi** sağlanırsa tamamlanmış sayılır:

1. Tüm 22 bölümün test suite'i yeşil.
2. 50-tournament gerçek run replay raporu Bölüm 22.4 kabul kriterlerini karşılıyor.
3. Master Plan §5.5 (cross-layer) ve §5.2 (differential attention) ile kod tabanı **harf harf uyumlu**.
4. Hiçbir ham warning (migration, deprecated, "TODO") production engine yolunda kalmadı.
5. Web UI'da Bölüm 20'deki tüm sayfalar erişilebilir.
6. `git status` temiz; tüm değişiklikler commit'li.

Bu noktaya kadar planın hiçbir maddesi atlanamaz, ertelenemez, "sonraki sürüme" alınamaz.
