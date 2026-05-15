# Plan — Triage Stage-1 Genişletme + Anında Yeniden Çekim (Instant Re-roll)

## 0. Hedef cümlesi (biyolojik analoji)

Stage-1 (cheap survey) havuzunu **30 → 50** adaya çıkar. Bir aday probun ilk
saniyelerinde `nan_or_inf` / `grad_explode` / `invalid_action` vetosu yerse,
slotu boş bırakmak yerine **anında havuzdan başka bir aday çekip o slota koy**.
Böylece 50 adaylık bütçenin **50 *geçerli* evaluation** üretmesini garanti edelim.

Biyolojik karşılık: DNA mismatch repair — hatalı dizilim parçalanır, yerine
yenisi sentezlenir. Sistem patlamış adayın "kara izini" mevcut turnuva
boyunca hatırlar ki sampler aynı patlayıcı geni tesadüfen tekrar çekmesin.

> Not: "İlk tur" = stage-1 (cheap survey turnuva-içi ilk aşama), **T0**
> turnuvası değil. Yeni davranış **her turnuvaya** uygulanır.

---

## 1. Mevcut durum (kod gerçeği)

`mind/evolution/triage.py:209` `run_triaged_tournament`:

```
stage1_candidates = sample_candidates_for_triage(actions, n=triage_cfg.stage1_candidates, ...)
for i, cand in enumerate(stage1_candidates):
    restore(model, optim, snapshot, scaler)
    try:
        masked = apply_mutation(model, cand.action)
    except (...):
        records.append((cand, {"veto_reason": "invalid_action: ..."}))
        continue
    probe = run_probe(...)            # <-- NaN yer → veto_reason="nan_or_inf", BREAK
    records.append((cand, probe))
# survivor seçimi: _is_hard_veto → filter out
```

Bugünkü `_HARD_VETO_REASONS = {nan_or_inf, oom, grad_explode, invalid_action}`
bunlar **survivor pool'undan eleniyor**, ama slot **boş kalıyor**. 30 aday
çektik diyelim, 5'i NaN yerse stage-2 yarışına 25 sağlam adaydan top-4
yerine 25-içi top-4 seçilir. **GPU'da o 5 NaN slot = 5 × ~0.4 sn boş zaman**.

`run_probe` (`mind/evolution/probe.py:140`) NaN tespitinde `break` ediyor →
probe ~3 step (yaklaşık 30-50 ms) içinde temiz çıkış yapıyor. Yani anlık
NaN re-roll'ün maliyeti çok düşük.

---

## 2. Üç altın kural (kullanıcı + diğer AI çerçevesi)

### 2.1. Re-roll bütçesi (sonsuz döngü tuzağına karşı)

- **`reroll_budget: int = 20`** — turnuva başına toplam ekstra çekim sayısı.
- Yeni çekilen aday da NaN yerse bütçeden 1 düşülür, başka yenisini çek.
- Bütçe biterse: kalan başarısız slotlar **vetolu kalır** (mevcut davranış).
- Worst-case yük: pool=50 + 20 ekstra = 70 probe. Çoğu NaN probe ~30-50 ms
  → toplam ekstra ~1 sn. Acceptable.

> Per-slot retry limit **eklenmeyecek**. Bütçe global çünkü slot bağımsız
> değil (hep aynı havuzdan çekiliyor). "Tek slot 5 kez patladıysa dur" demek
> "global 5 ekstra" demekle aynı; tek sayaç yeterli.

### 2.2. Mikro kara liste (tournament-içi blacklist)

- Patlamış action stringi (`micro:1.attention.softmax_to_relu2` gibi) bu
  turnuva boyunca havuzdan **silinir**.
- Persistent değil: `run_triaged_tournament` dönerken kara liste imha edilir.
- Mevcut **kalıcı** `blacklist: set[str]` parametresiyle birleşik kullanılır:
  yeni aday çekerken havuz =
  `actions − persistent_blacklist − tried_in_this_tournament − micro_blacklist`.
- **Family-seviye blacklist yapılmıyor** (kullanıcı metni: "başka tip
  bir şey ver" → aynı tipi de denesin ama o spesifik action'ı değil).
  Family disrupted ise zaten `family_quota` survivor selection (mevcut)
  bunu stage-2'de adilce dengeliyor.

### 2.3. Temiz state koruması (state leakage)

- **`restore(model, optim, snapshot, scaler)`** her probe öncesi çağrılıyor
  zaten (triage.py:283) — yani NaN'lı gradient/optimizer state'i taşınmıyor.
- **Yeni eklenir:** her başarısız probe'tan sonra (NaN/grad_explode dalında),
  `torch.cuda.empty_cache()` çağrılır. Allocator fragmantasyonu birikmesin
  diye. OOM dalında zaten `probe.py:204`'te yapılıyor; biz bu çağrıyı NaN
  durumuna da yayıyoruz.
- `restore` byte-exact roll-back yapıyor (snapshot.py:201–220) — model
  blocks/cross_connections/embed/norm/optimizer/scaler/RNG hepsi geri yükleniyor.
- Per-probe `AdamW` `run_probe` içinde **yeniden inşa ediliyor**
  (probe.py:117–119) → patlamış optim state otomatik atılıyor. Risk yok.

---

## 3. Hangi veto sebepleri re-roll tetikler?

| Veto | Re-roll? | Gerekçe |
|---|---|---|
| `nan_or_inf` | ✅ Evet | Gen-kalite sorunu; aynı tipi değil ama başka bir aday denenebilir |
| `grad_explode` | ✅ Evet | Aynı sınıf — patlayıcı gen, kara listeye |
| `invalid_action` | ✅ Evet | Dispatcher reddi; aksiyon bazlı kara listeye al |
| `oom` | ❌ Hayır | VRAM darlığı; başka aday çekmek de OOM olabilir, dahası fragmentasyon zaten oluşmuş — empty_cache + slot vetolu kalsın |

Yeni config alanı:

```python
reroll_veto_reasons: tuple[str, ...] = ("nan_or_inf", "grad_explode", "invalid_action")
```

`invalid_action` prefix matching ile yakalanır (örneğin `invalid_action: KeyError`).

---

## 4. Değişecek dosyalar (somut diff seviyesi)

### 4.1. `mind/config.py` — `TriageConfig`

```python
stage1_candidates: int = 50   # was 30
reroll_budget: int = 20
reroll_veto_reasons: tuple[str, ...] = (
    "nan_or_inf", "grad_explode", "invalid_action",
)
empty_cache_after_reroll_veto: bool = True
```

Yorum güncellemesi: `stage1_candidates=50 × stage1_probe_steps=40 = 2000`
probe-step bütçesi + ortalama 5 re-roll × 40 step ≈ +200 step. Toplam ~2200
vs eski 1200. Wall-clock: ~14s → ~26s/turnuva (kabul).

### 4.2. `mind/evolution/triage.py` — yeni iç fonksiyon + loop refactor

```python
def _draw_replacement_action(
    pool: list[str],          # full action enumeration
    tried: set[str | None],
    micro_blacklist: set[str],
    persistent_blacklist: set[str] | None,
    rng: np.random.Generator,
) -> str | None:
    """Pool'dan denenmemiş + kara-listesiz tek action çek. Pool tükendiyse None."""
    persistent = persistent_blacklist or set()
    remaining = [a for a in pool if a not in tried and a not in micro_blacklist and a not in persistent]
    if not remaining:
        return None
    return str(rng.choice(remaining))
```

Loop refactor (kavramsal pseudo-code):

```python
import collections

all_actions = enumerate_all_actions(model)
stage1_candidates = sample_candidates_for_triage(
    all_actions, n=triage_cfg.stage1_candidates, ...
)
# CRITICAL: tried = ilk 50'nin TÜMÜ, daha probe çalıştırmadan.
# Aksi halde re-roll henüz işlenmemiş queue üyesinin action'ını çekebilir
# → aynı aday iki kez evaluate edilir. (advisor-flagged bug)
tried: set[str | None] = {c.action for c in stage1_candidates}
micro_blacklist: set[str] = set()
reroll_budget = triage_cfg.reroll_budget
stage1_records: list[tuple[Candidate, dict[str, Any]]] = []

queue = collections.deque(stage1_candidates)
while queue:
    cand = queue.popleft()
    restore(model, optim, snapshot, scaler)
    try:
        masked = apply_mutation(model, cand.action)
        probe = run_probe(model, train_corpus, bucket_corpora, masked_block=masked, ...)
    except (KeyError, ValueError, TypeError, NotImplementedError) as exc:
        probe = {"veto_reason": f"invalid_action: {type(exc).__name__}", ...}

    veto = probe.get("veto_reason")
    is_reroll_trigger = (
        veto in triage_cfg.reroll_veto_reasons
        or (veto and veto.startswith("invalid_action: "))
    )

    if is_reroll_trigger and reroll_budget > 0:
        if cand.action is not None:
            micro_blacklist.add(cand.action)
        if triage_cfg.empty_cache_after_reroll_veto and torch.cuda.is_available():
            torch.cuda.empty_cache()
        replacement_action = _draw_replacement_action(
            all_actions, tried, micro_blacklist, blacklist, rng,
        )
        if replacement_action is not None:
            reroll_budget -= 1
            tried.add(replacement_action)   # queue'ya girmeden önce — ileride re-roll yine bunu çekmesin
            queue.append(Candidate(slot_role="triage_reroll", action=replacement_action))
            # Failed probe'ı YİNE KAYDET (advisor-committed karar — bkz. §4.2.1)
            failed_cand = Candidate(slot_role="triage_reroll_failed", action=cand.action)
            probe["action"] = cand.action
            stage1_records.append((failed_cand, probe))
            if progress_cb is not None:
                progress_cb({
                    "event": "triage_reroll",
                    "tournament_id": tournament_id,
                    "failed_action": cand.action,
                    "veto_reason": veto,
                    "replacement_action": replacement_action,
                    "budget_remaining": reroll_budget,
                })
            continue
        else:
            if progress_cb is not None:
                progress_cb({
                    "event": "triage_reroll_pool_exhausted",
                    "failed_action": cand.action,
                })
            # düşmeye devam → aşağıda normal kayıt yolu (slot vetolu kalır)

    # Normal path: record the probe result
    probe["action"] = cand.action
    stage1_records.append((cand, probe))
    if progress_cb is not None:
        progress_cb({...})  # existing triage_probe_end event
```

#### 4.2.1. Failed re-roll probe kayıt politikası (advisor-committed)

Başarısız probe `stage1_records`'a **yazılır**, ama `slot_role="triage_reroll_failed"`
ile. Sebepler:

- `select_survivors` zaten `_is_hard_veto` filtresi uyguluyor (triage.py:148)
  → bu kayıtlar otomatik survivor pool'undan eleniyor. Yan etki yok.
- `triage_log.jsonl`'de "hangi family ne kadar patlıyor" post-hoc analizi
  kalıcı kalır. Re-roll telemetrisi disk dışında progress_cb'de uçucu olmaz.
- Log boyutu: turnuva başına ortalama ~5 ekstra satır. Yıllık binlerce
  satır ölçeğinde önemsiz.

#### 4.2.2. `tried` set başlatma bug'ı (advisor-flagged)

İlk versiyonda `tried` döngü içinde `cand` işlenirken eklenirken
**queue'da bekleyen aday'ları içermiyordu**. Re-roll çağrısı queue[15]'in
action'ını tesadüfen çekip o aday'ı iki kez evaluate edebilirdi (bir kez
re-roll olarak şimdi, bir kez orijinal sıra geldiğinde — orijinali zaten
queue'da olduğundan tekrar pop edilir → çift probe = bütçe israfı +
deterministik olmayan davranış).

Düzeltme: `tried = {c.action for c in stage1_candidates}` döngüden ÖNCE,
**replacement çekildiğinde queue'ya append ETMEDEN önce `tried.add` yap**.

Re-rollarda `family_quota` etkilenmiyor — survivor seçimi tüm
`stage1_records` üzerinden işliyor zaten; `_is_hard_veto` filtresi
re-rolled failed kayıtları otomatik atıyor.

### 4.3. `mind/evolution/sampling.py` — değişiklik yok

`sample_candidates_for_triage` zaten `blacklist` parametresi alıyor; ilk
çekimi yapan o, re-roll çekimi `_draw_replacement_action` ile triage.py'da
yapılıyor. Sampling tarafına dokunmaya gerek yok.

### 4.4. `mind/evolution/probe.py` — değişiklik yok

`run_probe` zaten NaN'da temiz break ediyor. `torch.cuda.empty_cache()`
çağrısı **probe içinde değil**, **triage döngüsünün re-roll dalında** yapılır
ki normal akışı yavaşlatmasın.

### 4.5. Telemetri / UI yansıması

- `progress_cb` event'leri: `triage_reroll`, `triage_reroll_pool_exhausted`
- `mind/server/static/app.js` `pollSignals` / `pollAnalysis` zaten progress
  callback verisini çekiyor. Yeni event'leri görmek için `Faz 2/3` panellerinden
  birine küçük bir "Re-roll: 3 / 20" sayacı eklenebilir (faz 2 — şimdi değil).
- Şimdilik server tarafı: `mind/server/...` (server endpoint) sadece event'i
  log'a düşürsün, UI dokunulmasın → minimum surface.

### 4.6. Test (smoke)

`tests/` altında muhtemelen `test_triage.py` var. Bir test ekle:
- Mock probe ki ilk 3 çağrıda "nan_or_inf" döndürsün, sonrasında temiz.
- `run_triaged_tournament` çalıştır, `stage1_records` uzunluğunun
  `stage1_candidates` (50) **olduğunu** doğrula (re-roll sayesinde).
- Mikro-blacklist kontrolü: NaN'lı action ikinci kez çekilmiş mi (HAYIR olmalı).
- Bütçe tükenmesi: 25 NaN üst üste → 20'sinde re-roll yapılır, 5'i veto kalır.

---

## 5. Kalibrasyon / risk listesi

### 5.1. Pool=50'nin near_miss_family_bias ile etkileşimi

`near_miss_family_bias_n: int = 5` — 50'lik pool'da 5/50=%10 bias. 30'da
%17 idi. Bias gücü zayıfladı — istenmiyorsa `near_miss_family_bias_n: 8`'e
çekilebilir (8/50=%16). **Default 5 bırakıyorum**, değişiklik gerekirse
ilk gerçek turnuvalardan sonra kalibrasyon.

### 5.2. Determinizm

Re-roll, NaN olup olmamasına bağlı → CUDA kernel zamanlamasına dolaylı
bağımlı → bit-exact tekrarlanabilirlik kaybı. Evolutionary search için
problem değil; ama `tests/` deterministik çalışmalı. **Çözüm:** testler
`use_amp=False` modunda fp32 koştuğunda NaN deterministik. Mevcut testler
zaten CPU/fp32 yolu kullanıyor, kırılmamalı.

### 5.3. "Tüm havuz NaN" felaketi

Adaptive_k veya season config çok agresif gelirse pool'un %80'i NaN yiyebilir.
Bütçe 20'yi geçince slotlar boş kalır → stage-2'ye 1 no_op + 0 survivor
girer → tournament STEADY ile biter (zaten tournament.py:439'da bu
durumda `STEADY: no candidates` reason'ı dönüyor). **Yeterli güvenlik.**

### 5.4. Wall-clock bütçesi

| Senaryo | Pool | NaN sayısı | Re-roll | Wall-clock |
|---|---|---|---|---|
| Eski default | 30 | 0 | 0 | ~14 s |
| Yeni default sağlıklı | 50 | 0 | 0 | ~24 s |
| Yeni default tipik | 50 | 5 | 5 | ~24.3 s |
| Yeni default kötü | 50 | 20 | 20 | ~25.4 s |
| Yeni default felaket | 50 | 40 | 20 (bütçe biter) | ~25.4 s |

NaN probe ~30-50 ms (3 step'te break) — re-roll'lar handik ucuz.

### 5.5. Mevcut testler kırılır mı? (grep'lendi)

- `tests/unit/test_triage.py:35` — `assert cfg.stage1_candidates == 30` →
  **`== 50` yap**. Tek kırılma.
- `tests/unit/test_triage.py:39, :42` — `top_k_survivors == 4`,
  `near_miss_family_bias_n == 5` → **değişmiyor** (§7 kararları). Test güvende.
- `tests/integration/test_triage_e2e.py:70, :203, :262, :265, :269` →
  test mock probe'ları NaN üretmiyor → re-roll tetiklenmiyor →
  `len(triage_rows) == cfg.triage.stage1_candidates` korunur. **Güvende.**
- `tests/integration/test_engine_triage_dispatch.py:95` — fixture override
  ile `stage1_candidates=3` zaten yerel set ediyor. **Güvende.**
- **Yeni test eklenmeli** (re-roll davranışı): mock probe ilk 3 çağrıda
  `nan_or_inf` döndürsün, sonrasında temiz → `stage1_records` uzunluğu
  yine `stage1_candidates`. `triage_reroll_failed` slot rolü 3 kayıtta
  beklenir. Mikro-blacklist: NaN'lı action ikinci kez evaluate edilmez.

### 5.6. `cfg.triage` immutable mı?

`@dataclass(frozen=True)` — değişiklik yok, sadece default değer güncellemesi
yapıyoruz. Mevcut çağrı yerleri etkilenmez.

---

## 6. Uygulama sırası

1. **(A) Config** — `mind/config.py` `TriageConfig`'e 4 yeni alan + `stage1_candidates=50`. Yorum güncelle.
2. **(B) Triage loop refactor** — `mind/evolution/triage.py`'de loop'u while-queue tabanlı re-roll mantığıyla değiştir + `_draw_replacement_action` helper.
3. **(C) Test** — yeni test case'leri ekle / mevcutları config'e bağla.
4. **(D) Telemetri** — `progress_cb` event isimleri sabit (`triage_reroll`,
   `triage_reroll_pool_exhausted`); UI değişikliği yok (Faz 2).
5. **(E) Verify** — kuru deneme: 1 turnuva çalıştır, log'da `triage_reroll`
   event'lerini gözlemle, `survived_to_stage2` istatistiklerine bak.

---

## 7. Kararlar (advisor sonrası — açık soru kalmadı)

1. **Re-roll log'u** → `slot_role="triage_reroll_failed"` ile **kaydedilir**.
   Sebepler: `_is_hard_veto` zaten süzüyor (yan etki yok), post-hoc family
   patlama analizi değerli, log boyutu önemsiz.

2. **`top_k_survivors`** → **4'te sabit kalır**. Stage-2 width composite
   scoring + significance gate'e bağlı; pool genişlemesi (50) sadece
   `family_quota`'nın daha güçlü çalışmasını sağlıyor (50/4 = 12.5 cand/family
   ortalama), top-K artırmaya gerek yok. Stage-2 hâlâ 1 no_op + 4 survivor
   = `candidates_per_tournament=5` (unit test:28 invariant'ı korunur).

3. **`grad_explode` re-roll** → **listede tutulur**. Pratikte turnuva
   ortasında tetiklenir (`len(grad_norm_history) >= 3` koşulu), ama
   tetiklendiğinde gen kalitesi sorunu olduğu için re-roll mantıklı —
   re-roll değil silme cezası değildir, başka aday denemeye verilen ikinci
   şans.

4. **OOM** → re-roll listesine **alınmaz**. Fragmantasyon birikimi
   senaryosunda bile başka aday OOM olmaya yatkın; `empty_cache` yine
   probe.py'de çağrılıyor, slot vetolu kalır.

5. **`near_miss_family_bias_n=5`** → **default değiştirilmez**. 50 pool'da
   %10 bias yeterli (eskiden 30 pool'da %17). Bias zayıflaması felaket
   değil, bias zaten "near-miss family" varsa devreye giriyor; cold start
   tarafında uniform behavior çoğunlukta. İlk 5 turnuva sonrası gerçek
   verilerle revize edilebilir.

6. **`reroll_budget=20`** → **sabit tutulur** (adaptif yapılmaz). Worst-case
   ekstra ~1 sn; adaptif formül karmaşıklık katar, fayda marjinal.
