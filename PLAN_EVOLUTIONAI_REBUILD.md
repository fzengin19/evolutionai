# PLAN — EvolutionAI Temiz Mimari Yeniden-Kuruluş

> **★ ARŞİV DURUMU (2026-06-25):** Eski projenin TAMAMI — tüm kod (`mind/`, `scripts/`,
> `tests/`, …), tüm referans dokümanlar (`models.md`, `new project reference.md`,
> `researches/`, eski `docs/`), tokenizer (`tokenizer/v2/`), veri (`data/tokenized/*.bin`),
> checkpoint'ler ve eski **`.git`** dahil — `/home/cachyos/projects/evolutionai/_archive/`
> klasörüne taşındı. Ana dizinde **yalnız bu plan dosyası** + `_archive/` var.
> Eski paket: `_archive/mind/`. Tokenizer: `_archive/tokenizer/v2/`. Veri:
> `_archive/data/tokenized/` (yeni proje bunlara symlink/`Paths` ile bağlanır, kopyalamaz).
> Ana dizinde git **sıfırdan** kurulacak (eski geçmiş `_archive/.git`'te durur).
> **`_archive/` yalnız GÖZLE referans — import/çalıştırma YOK (§5.0).**
>
> **Durum (güncel 2026-06-29):** Plan ONAYLANDI ve uygulanıyor. Repo **Faz 0–10.a'ya kadar
> İNŞA EDİLDİ + bağımsız gerçek-akış testleriyle doğrulandı** (285 unit + integration yeşil,
> mimari kapılar 9/9 yeşil, lint-imports 2 kept, naming 0). İskele + büyüme makinesinin temeli
> (Lego + docking) + **batch-accum sistemi** (LossOutput.token_count, effective step,
> BatchPlan, apply_batch_plan 4-tüketicili kompozisyon, RunStateCheckpoint.batch_plan
> + post-commit hook) + **10.a dynamic re-probe production wiring QA-fix-forward** çalışıyor.
> **Tarih:** 2026-06-24 (arşivleme: 2026-06-25; uygulama başlangıcı: 2026-06-26; son senkron:
> 2026-06-29 — 9.6 batch-accum + 10.a dynamic re-probe QA-fix-forward eklendi).
>
> **★ 9.6 batch-accum alt-fazları (master plan referansı; detay plan: `docs/plans/2026-06-28-batch-accum-system-plan.md`):**
> | Alt | İçerik | Commit |
> |---|---|---|
> | 9.6.A0 | `LossOutput.token_count` (frozen dataclass, default-1 back-compat) | `fe30cbc` |
> | 9.6.A  | `TrainLoop._micro_step` + `_effective_step` + `accum_steps` + token-weighted grad div + device-side `finite_flag` (sync-free per-micro, 1 sync per effective step) | `ba0e374` |
> | 9.6.B1 | `BatchPlan` (frozen dataclass, effective_tokens/derive_accum_steps/build_batch_plan pure math) + `apply_batch_plan` 4-consumer lock-step + partial rollback (MemmapCorpus.set_batch_size, GrowthControllerImpl.bind_token_batch_fn) | `455664d`+`28e7530` |
> | 9.6.B2 | `target_tokens_per_step` resolution at script boundary (`args.batch_size * train_cfg.seq_len`) — config-DI rule | `3d8a0a6`+`864093e` |
> | 9.6.C  | `RunStateCheckpoint.batch_plan: BatchPlan \| None` + `GrowthControllerImpl.batch_plan_fn` post-commit hook at `_commits += 1` + save/restore round-trip via `scripts/grow.py` | `660348c`+`a764ae1` |
> | 9.6.Q  | **QA-fix-forward** (4 kritik bug): mimari kapı BatchPlan value-object factory + token closure tuple-unpack + grad nonfinite sentinel (-1.0) + full-batch equivalence gate | `c37d6a1` |
>
> **★ İLERLEME MATRİSİ (faz/durum) — gelecek ajan BURADAN okusun:**
>
> | Faz | İçerik | Durum |
> |---|---|---|
> | 0–7 | İskelet, core/config/data, model/axes, network, MSG, mutation/depth_add, integration | ✅ Bitti |
> | 7.5 | §A.7 5-bug sertleştirme | ✅ Bitti |
> | 8 | growth/snapshot (#1 round-trip, yapısal-silme rollback) | ✅ Bitti |
> | 9a | model/lego: LegoSpec/LegoBlock/LegoBlockImpl + 3 preset + dock function-preserving + #6/#1 | ✅ Bitti (35d1e65/7b10cfc/ecbde7c) |
> | 9b | DockingGate (Static/Plastic) + hyper_ports gerçek-ağ kenetlenme + gate_type/crystallize round-trip | ✅ Bitti (3cc2dac/e0d87bc/e0015b5) |
> | 9c | Lego exit-gate recurrence (lego içinde dönme; bounded gated, shared-weight) | ✅ Bitti (15a6dd6/4b5ede1/b4630a4) |
> | 9.5a | experiments/ab_harness: CRN + paired-CI + Verdict (A/B karşılaştırma makinesi) | ✅ Bitti (be04d83/ad92ff6/a289e32/0f4f2ac) |
> | 9.5b | ölü arama-yığını cerrahi silme (tournament/triage/probe/sampling/... + ölü operatörler) | ✅ Bitti (..f72d6e8) |
> | 9.6 | **batch-accum system** (LossOutput.token_count, TrainLoop._effective_step, BatchPlan, apply_batch_plan 4-tüketicili kompozisyon, RunStateCheckpoint.batch_plan) | ✅ Bitti + QA-fix (233441b..c37d6a1) |
> | 10 | growth/ uzun-ufuklu motor + LR-siz optimizer (core/interfaces/growth.py + freeze/saturation/controller BURADA kurulur) | 🔜 SIRADAKİ |
> | 10.a | Phase C production wiring (scripts/grow.py + build_graph batch_plan_fn closure → live-model re-probe + apply_batch_plan side-effect; post-commit dynamic re-probe) | ✅ Bitti + QA-fix-forward (`dbdbc41` → `184fe33` + `79f96a5`) |
> | 11 | orchestration/wiring (build_graph) + state_machine + resume | ✅ Bitti (2026-07-02; kabul "e2e büyüme + resume" test-kanıtlı: byte-exact resume + kesinti-anı tur-sınırı checkpoint (F11-1) + WARM gerçek-akış (F11-2); docs/plans/2026-07-02-faz11-12-serving-plan.md §1) |
> | 12 | serving/ UI | ⏳ Bekliyor |
> | 13 ‹defer› | D-Adapt×NorMuon, arketip-selektör, SFT/RL, vb. | ⏳ Ertelendi |
>
> **AÇIK TEKNİK NOTLAR (dış audit 2026-06-27, koddan doğrulandı):**
> - **Function-preserving nüansı:** Lego dock'ta byte-exact, `MaskedBlock(mask=0)` YÖNLENDİRMESİNDEN gelir — gate/iç-stack kimliğinden DEĞİL. Faz 10 motoru "mask açılınca hâlâ function-preserving" diye VARSAYMAMALI; mask>0'da Lego gerçek katkı yapar (kanıt: 9a test B).
> - **Mamba d_state=1:** Mevcut `MambaAttention` SSM durumu kanal-başına 1 boyut (gerçek Mamba 16). Stabilite bug'ları (dt/A_log) düzeltilmiş ama kapasite kısıtlı. KARAR (kullanıcı 2026-06-27): **9c SONRASI ayrı kalite turunda** gerçek d_state'e yükseltilecek.
> - **Ağırlık paylaşımı:** embed↔lm_head tying yapılıyor (9c-öncesi temizlik); eski atıl `head_weight` kaldırıldı.
> - **LR planla çakışma:** Revizyon A "LR-siz optimizer" diyor ama train.py/loop.py hâlâ LRSchedule taşıyor (Revizyon-A öncesi). **Faz 10'da** LR-siz optimizer'a geçilince çözülecek.
> - **import-linter:** sözleşme GEÇERLİ (2 kept, 0 broken); ajan sandbox'ında binary yoksa test skip olur, ana ortamda koşar.
> - **ÖLÜ ARAMA YIĞINI → SİLİNDİ (Faz 9.5b, 2026-06-27).** Terk edilen arama motoru fiziksel olarak kaldırıldı: `evolution/{tournament,triage,sampling,probe,arena_log,meta_predictor,apoptosis,selection/}` + arama-mutasyon operatörleri (width_grow/micro/atom_swap/topology/duplicate/depth_remove/depth_explorer) + ölü `Scorer/WinnerGate/TrialProbe` ABC'leri + ilgili MutationKind enum değerleri + ölü `WidthRemapTransfer`. Karşılaştırma araç-kiti (paired-CI/CRN) `experiments/ab_harness/`'e migrate edildi (9.5a). **KEEPER yerleşimi (Faz-10-öncesi sertleştirme, 2026-06-27):** `watchdog.py` + `lineage.py` artık `growth/` altında (§A.2 evi; GrowthController DI; katman-bekçisi tuzağı çözüldü — growth→growth lateral). `evolution/`'da YALNIZ `detector/{plateau,extrapolation}.py` kaldı (SaturationDetector adayı; tüketici belirsiz, Faz-10'da karar). `mutation/integration/{asymmetric_optim,frozen_warmup}.py` KALDI (Faz-10 LR-siz rework'üne ait). `depth_add` + `MutationKind.DEPTH_ADD` + `CopyMomentumTransfer` KALDI (aktif). Taşınan dosyaların "tournament"-çağı İÇERİĞİ Faz-10'da Lego-paradigmasına rework edilecek (dosya taşındı ≠ içerik onaylandı). Gelecek audit: detector/ kalanını "ölü" sanma — Faz-10 adayı.
> - **Faz-10 ÖN-UÇUŞ sertleştirme (2026-06-27, bağımsız audit sonrası):** (1) island→optimizer seam ARTIK TEST EDİLDİ — `tests/integration/training/test_island_seam.py`: Lego dock → sadece-island optimizer → K adım → base BYTE-IDENTICAL (donmuş, PRIMARY) + base grad≠0 (loss-yolunda, sahte-geçemez) + island değişti + loss düştü. Bu, Faz-10 freeze-mekanizmasının yük-taşıyıcı doğrulaması. (2) katman-bekçileri: import-linter KASITLI olarak PLAN KATMAN'dan daha sıkı (lateral importları yasaklar; DIP/ABC zaten engelliyor) — çelişki değil, not düşüldü. (3) BEKLEYEN Faz-10 tasarımı: `core/interfaces/trainer.py` minimal GrowthController + eski "tournament" stub'ları → §A.1 yeni `core/interfaces/growth.py` ile SUPERSEDE et (kopyalama), Lego/saturation diline çevir. (4) İLKELER (gömülecek): "sonsuza-dondur" varsayılanı YOK + periyodik unfreeze_all+consolidate canlı; 9.5 A/B sonuçları GEÇİCİ (kampanya-ölçeğinde doğrula, gömme). Bkz [[project_independent_audit_faz10_prep_2026_06_27]].
> - **run_segment LR-clobber (loop.py ~198):** her segment başında tüm param_group lr'ı base_lr'a ezilir → LR-tabanlı integration'ların (asymmetric/frozen_warmup) high_lr_mult'unu öldürür. Aktif Lego integration mask_ramp (mask-tabanlı, LR'a bağlı değil) olduğu için ŞU AN kırılmıyor. **Faz 10'da** LR-siz optimizer'a geçişte bu satır + LR-tabanlı integration birlikte elden geçirilecek.
> **Amaç:** EvolutionAI projesinin mevcut `mind/` kodunu arşive alıp, kanıtlanmış
> fikir/özellikleri **gözle okuyarak** referans alıp (kod taşınmadan), interface-first / SOLID bir mimaride
> **sıfırdan** yeniden kurmak. Önce sadece arayüz + base class iskeleti; sonra
> basitten karmaşığa, **her adım eski koda karşı doğrulanarak**, parça parça taşıma.
>
> **İsimlendirme (karar):** Proje adı **EvolutionAI**. Yeni temiz
> paket `evolutionai/`; arşivlenen eski paket `_archive/mind/` yalnız **gözle okunan
> ölü referans** — yeni projenin hiçbir dosyası ondan import ETMEZ (§5.0 değişmez kuralı).
>
> **Bu plan tek başına tüm bitmiş projeyi tarif eder.** Aşağıdaki dizin ağacı,
> recursive `ls` çekildiğinde görülecek son halin tamamıdır.
>
> **PLANIN KAPSAMI (kullanıcı vurgusu):** Planın ASIL işi — net, standart, kaliteli
> **SÖZLEŞMELER** (ABC/base) + tam dizin yapısı + **kim-hangisini-kullanır** haritası
> (§3.8) + taşıma sırası. Kusursuz base = stabilite + temiz kodu yapısal ZORLAMA.
> Kod-İÇİ optimizasyonlar (VRAM eşiği, compile cadence, empty_cache zamanı,
> momentum-transfer mekaniği) **planda SPEC'LENMEZ** — yalnız "evi" (dosya/faz)
> belirtilir, gerçek değer o fazda kodda kararlaşır. Aksi halde plan asla bitmez.

---

## ★ REVİZYON A — Lego / Donmuş-Büyüme Paradigması (2026-06-26)

> **Bu revizyon planın ARKA YARISINI (büyüme/seçim) yeniden tanımlar.** Faz 0-7 omurga
> (core, config, data, model/axes, network, MSG, mutation/depth_add, integration) geçerli
> AMA §A.7'deki 5 doğrulanmış bug ile birlikte. §3.1-3.9, §5, §7, §9 + web-first /
> manuel-turnuva-yok / UI-knob-yok kuralları AYNEN korunur. §A.3 eski §6 Faz 8+ tablosunu DEĞİŞTİRİR.

### Paradigma kararı (kullanıcı, kesin)
1. **Donmuş-base + Lego progressive stacking = ANA paradigma** (donanım-zorunlu: 16GB'de 1B dense
   imkânsız → "frozen vs dense" yarışı YOK). Forward TÜM model; backward sadece en üst aktif Lego adası.
2. **Büyüme yalnız pretrain'de**; SFT/RL'den önce geometri kilitlenir.
3. **Önce küçük dense modeli SONUNA kadar yak** (mutasyon kapalı, ~50-60B token) → gerçek doyma → sonra büyü.
4. **Canlı ARAMA (turnuva/triage/sampling/paired-CI seçimi) DÜŞER** (proje kanıtı: sinyal-güdümlü seçim
   ters-öngörücü). Karşılaştırma araç-kiti (CRN+paired-CI) SİLİNMEZ → `experiments/ab_harness/`'e taşınır.
5. **MoE ‹defer› (VRAM), reddedilmedi.** Bağlayıcı kısıt her yerde VRAM/compute.
6. **"Evolution" dürüstçe korunur:** (a) veriye-şekillenen bağlantılar (epigenetik docking, GRADYANLA
   öğrenir — arama değil), (b) veri-güdümlü büyüme zamanlaması (gerçek-doyma). Arketip-seçimi A/B-kapılı.

### Korunan vs Düşen
- **YAPILDI + kullanılır (§A.7 düzeltmeleriyle):** core, config, data, model/axes+block+MSG+record,
  mutation/depth_add+function_preserving, integration/* (frozen_warmup=donmuş-üst-eğit primitifi),
  training/loop+evaluator+grad_guard+losses+checkpoint+optimizer+schedule, snapshot.
- **DÜŞER → `experiments/ab_harness/`:** tournament·triage·sampling·selection·apoptosis·probe(arama).
- **signals/:** aday-seçim (`candidates.py`) DÜŞER; per-blok stat (`collector`,`diagnostics`) YAŞAR → SaturationDetector.

### §A.1 Yeni sözleşmeler (core/interfaces — §3 hassasiyetinde)
```python
# core/interfaces/lego.py  ‹new›
@dataclass(frozen=True)
class LegoSpec:                      # bir Lego TİPİNİN tipli tarifi
    name: str                        # "A_seq" | "B_ctx" | "C_hybrid"
    layers: tuple[KuarkConfig, ...]  # ÇOK-katmanlı: her iç katmanın 5-eksen config'i
    hyper_ports: tuple[int, ...]     # donmuş gövdede hangi katman çıktılarından beslenir
    exit_gate: bool                  # parça-içi recurrence (memnun olana kadar içinde dön)

class LegoBlock(nn.Module, ABC):     # tek DOCK EDİLMİŞ Lego = N iç katman + docking + exit-gate
    spec: LegoSpec
    inner: nn.ModuleList
    docking: "DockingGate"
    @abstractmethod
    def forward(self, x: Tensor, base_taps: Sequence[Tensor]) -> Tensor: ...  # base_taps=donmuş gövdeden HAM
    @abstractmethod
    def insert_is_function_preserving(self) -> bool: ...   # dock anı çıktı=base byte-exact (#2)
    @property
    @abstractmethod
    def trainable_island(self) -> Iterator[nn.Parameter]: ...  # üst-eğitim adası = backward sınırı

class DockingGate(nn.Module, ABC):   # epigenetik kenetlenme — PLASTİK hyper kapıları
    plastic: bool                    # True: yüksek-LR öğrenir; crystallize sonrası kilitli
    @abstractmethod
    def forward(self, base_taps: Sequence[Tensor]) -> Tensor: ...  # init'te identity/zero
    @abstractmethod
    def crystallize(self) -> None: ...   # kapıları KOŞULLU kilitle (plato=LR'a karşı)
    # statik-varyant: plastic hiç açılmaz → A/B kolu

# core/interfaces/growth.py  ‹new›  (eski selection/probe/tournament ABC'leri YERİNE)
class FreezeController(ABC):
    @abstractmethod
    def freeze_below(self, net: Network, boundary_idx: int) -> None: ...
    @abstractmethod
    def unfreeze_all(self, net: Network) -> None: ...
    @abstractmethod
    def active_island(self, net: Network) -> Iterator[nn.Parameter]: ...

class SaturationDetector(ABC):       # "GERÇEK doyma" — plato=LR'a saldırır; OTO-LR-farkında (§A.6 D3)
    @abstractmethod
    def is_saturated(self, history: list[ProgressSnapshot],
                     block_stats: "BlockConvergenceStats", opt_lr_state: object) -> FireDecision: ...

class ConsolidationSampler(Corpus, ABC):   # tüm-rounddan %1-2 karma; Corpus'u gerçekler
    @abstractmethod
    def mixed_batch(self, batch_size: int, rng) -> tuple[ndarray, ndarray]: ...

class GrowthController(ABC):         # uzun-ufuklu MOTOR (sade)
    @abstractmethod
    def run(self, *, stop_flag: Callable[[], bool] | None = None) -> None: ...
    @abstractmethod
    def commit(self, net: Network, lego: LegoBlock) -> None: ...      # §A.6 D1: crystallize + mask çöz
    @abstractmethod
    def rollback(self, net: Network, snapshot: "Snapshot") -> None: ...  # §A.6 D1: snapshot-restore (zombi YOK)
    # DÖNGÜ: [yak] → is_saturated → dock(function-preserving) → docking plastik-warmup →
    #   add_param_group(yeni ada, GERÇEK nn.Parameter — §A.7 B2) + OptimizerStateTransfer (§A.7 B3) →
    #   freeze_below → adayı eğit (TrainLoop SÜRER) → periyodik unfreeze_all+cilala → watchdog → tekrar.
    # Düğmeler (freeze-modu/docking/arketip) Faz 9.5 A/B'sinden GELİR.
```
> `BlockConvergenceStats`→`core/types/stats.py`; `LegoSpec`→`core/types/`; presetler→`config/growth.py`.
> **DI (§3.8-B delta):** `GrowthController` ← TrainLoop·SaturationDetector·FreezeController·
> IntegrationStrategy·ConsolidationSampler·Watchdog·StateStore·**OptimizerFactory**·Evaluator·CheckpointStore·lineage;
> `SaturationDetector` ← signals collector+diagnostics; hepsi `wiring.py`'de kurulur.

### §A.2 Dizin ağacı eklemeleri (§2'ye delta)
`core/interfaces/{lego,growth}.py` ‹new›; `model/lego/{spec,block,docking}.py` ‹new›;
`growth/{freeze_controller,saturation_detector,growth_controller,watchdog,lineage,snapshot}.py`
‹new, eski evolution/ arama-yığını yerine›; `data/consolidation.py` ‹new›;
`training/optimizer/dadapt.py` ‹new›; `experiments/ab_harness/` ‹new, düşen arama araç-kiti›.

### §A.3 Revize Faz Tablosu (eski §6 Faz 8+'ı DEĞİŞTİRİR)
| Faz | İçerik | Kabul |
|---|---|---|
| **7.5** | **§A.7 5-bug sertleştirme** (priors·placebo·state_transfer·çift-cross·skip) | her bug için kırmızı→yeşil regresyon testi; **gerçek-akış** entegrasyon testi (yeni param DEĞİŞİR) |
| **8** | `growth/snapshot.py` bitir | snapshot round-trip (#1) |
| **9** | `model/lego/` 2-3 LegoSpec + yapısal hyper (priors GERÇEK) + DockingGate (plastik+statik) + exit-gate | forward doğru; dock-anı function-preserving (#2); **Lego+docking için #6 round-trip + #1 snapshot GEÇER** |
| **9.5** | **DÜĞME A/B** (`experiments/ab_harness/`, CRN+paired-CI): freeze-forever↔periyodik-toparla × plastik↔statik (+ ops. arketip) | kazanan düğmeler VERİYLE seçilir |
| **10** | `growth/` uzun-ufuklu motor (9.5 kazananlarıyla); LR-siz optimizer (§A.6 D3) | stack ilerledikçe val düşer (sürekli sağlık-gate); toparlama kayıpsız; rollback çalışır |
| **11** | `orchestration/wiring`+state_machine(yak→büyü→toparla)+run_state resume | e2e büyüme + resume |
| **12** | `serving/` (UI: yığın/toparlama/lineage) | UI buton akışı + path-traversal guard |
| **13** ‹defer› | D-Adapt×NorMuon füzyon · arketip ekstrapolasyon-selektör · SFT/RL · Lite · verimli-MoE · SOTA axes | her biri A/B |

**Sıralama:** 7.5 sertleştir → 8 snapshot → 9 parçalar → 9.5 ucuz A/B → 10 pahalı motor (kazanan düğmelerle).
**Faz 10 freeze-knob/docking-varyantı 9.5 sonucuyla BELİRLENİR, önceden kodlanmaz.**

### §A.4 Yeni riskler (§8'e ek)
Lego+docking #6/#1 kırılması (Faz 9 kabulü zorunlu) · plato=LR İKİ yerde (saturation + docking.crystallize) ·
donmuş-base tavanı ölçekle KÖTÜLEŞİR (33M düğmesi 1B'de yaşamayabilir → sürekli val-gate hakem, kilitle-unut DEĞİL) ·
gerçek doğrulama = çok-günlük yak+stack kampanyası ("Faz 10 yeşil" ≠ "paradigma kanıtlandı") ·
donmuş base tek-yönlü kapı (önce yak) · MoE ‹defer›(VRAM).

### §A.5 Değişmeyen omurga
§3.1-3.9 · §3.8 kullanım haritası · §3.9 mekanik zorlama · §5 doğrulama (yalnız yeni-kod; `_archive` import/çalıştırma YOK) ·
§7 disiplin · §9 kararlar — AYNEN. Bu revizyon yalnız büyüme/seçim paradigmasını değiştirir.

### §A.6 Plan-denetimi düzeltmeleri (3. inceleme + LR-siz karar)
- **D1 commit↔rollback ayrı:** tekil `absorb` yerine `commit`(crystallize+mask-çöz) ve `rollback`(snapshot-restore
  =yapısal silme, ZOMBİ YOK; optim §3.5 ile fresh). Eski §3.3 `absorb` yalnız düşen search içindi.
- **D2 rollback STACK:** Lego-sınırı + toparlama-sınırı snapshot'larından stack; watchdog penceresi gecikmeli
  (50-100 adım) zehirlenmeyi yakalayacak kadar uzun; rollback hedefi en yakın TEMİZ sınır.
- **D3 LR-SİZ optimizer = DEFAULT (kullanıcı):** manuel `LRSchedule` KALDIRILIR (skyladder yalnız seq-len ramp);
  D-Adaptation/Prodigy/schedule-free LR'ı otomatik yönetir. **NorMuon×LR-siz füzyon=HEDEF ama kanıtsız**
  (Muon büyüklüğü ZATEN normalize → çift-kontrol riski) → **fallback ZORUNLU: aktif-ada schedule-free AdamW**
  (plan füzyona kilitlenmez). SaturationDetector optimizer iç efektif-LR/D fazını okur (D-warmup'ta tetiklemez).
- **D4 yapısal-silme optim temizliği:** §3.5'in teyidi — rollback/depth_remove'da optim `optim_factory.build(net)` ile
  fresh; elle param-group budama YOK → shape-mismatch imkânsız.
- **D5 FastAPI thread-safety:** `commands.py` modele ASLA doğrudan dokunmaz; atomik flag/kuyruk yazar,
  `TrainLoop.run_segment` step-sınırında `stop_flag` ile okur (§3.7) → CUDA segfault imkânsız.

### §A.7 Faz 0-7 kod-sertleştirme (5 doğrulanmış bug — Lego'dan ÖNCE, Faz 7.5)
> Hepsi ampirik/grep ile doğrulandı (2026-06-26). Faz 6/7 testleri yeşildi ama sahte/post-dock-optimizer
> kullandığı için bu bug'ları gizledi → gerçek-akış testleri zorunlu.
1. **B1 Ölü prior (network.py):** `forward`/`forward_up_to_layer` cross+blok'a daima boş `()` geçiyor →
   single_skip/multi_skip/**hyper TAMAMEN ÖLÜ** (Lego'da yapısal!). DÜZELTME: katman çıktılarını `priors`
   listesinde topla, sonraki katmanlara geçir. TEST: cross='single_skip'/'hyper' ile prior gerçekten kullanılıyor (none ile DEĞİL).
2. **B2 Placebo entegrasyon (en kritik):** dock'ta yeni param optimizer'a EKLENMİYOR → eğitilmiyor (ampirik 0/6
   değişti). asymmetric_optim çift-bug: `p.data` (Parameter değil→grad None) + `param_groups.append` (add_param_group
   baypas). DÜZELTME: dock'ta `optimizer.add_param_group({"params": list(new nn.Parameter), ...})` VEYA OptimizerFactory
   yeniden-kur. TEST: gerçek-akış (optimizer dock'tan ÖNCE) + integrate sonrası yeni param DEĞİŞİR.
3. **B3 OptimizerStateTransfer öksüz:** `transfer()` hiç çağrılmıyor. DÜZELTME: dock'ta (apply sonrası) uygun transfer
   çağır (taze Lego→ZeroWarmup default). TEST: dock sonrası yeni param optim-state mevcut+sonlu.
4. **B4 Çift cross:** cross_connections (network) + Block.cross ikisi de çalışıyor → katman başına 2× cross.
   DÜZELTME: tek kanala indir (Lego'da hyper-docking ana kanal). TEST: cross tek yerde, çıktı doğru.
5. **B5 Koşulsuz skip:** `test_step_loop_ownership` koşulsuz `pytest.skip` → hiç koşmuyor. DÜZELTME: GrowthController/
   integration'ın TrainLoop'u SÜRDÜĞÜNÜ (step-loop'u yeniden YAZMADIĞINI) gerçekten denetleyen aktif teste çevir.

---

## 0. Neden Yeniden Kuruluş, Neyi Çözüyor

Mevcut acı (kullanıcı teşhisi, codebase ölçümüyle doğrulandı):

- **God-object'ler:** `engine.py` 1979 satır, `tournament.py` 1162, `orchestrator.py`
  1154, `config.py` 1183. Tek dosyada onlarca sorumluluk → izole test imkânsız,
  agent değişiklik yapınca yan-etki kaçıyor.
- **İkinci çorba oluşuyor:** `growth_loop.train_segment` artık 20 parametreli tek
  fonksiyon. Temiz başlamadığı için aynı yığılma tekrar başladı.
- **Stringly-typed eylem:** mutasyonlar `"depth_add:3"` gibi string'le yönlendiriliyor
  (`dispatcher.apply` / `absorb`), tip güvenliği yok.
- **Kırılgan kaçışlar:** `architecture.infer_block_shape`, `registry.build`'in
  `inspect.signature` ile kwarg-filtrelemesi, `absorb()`'ın derin yapısal dallanması.
- **Gizli kuplaj:** mantığın derininde `from mind.config import MODEL` (örn. `block.py`).

Çözüm felsefesi: **sözleşme (interface) önce, gerçeklemeyi sonra.** Her alt-sistem
bir ABC arkasında; bağımlılıklar constructor'dan enjekte; her şey sahte (fake)
nesnelerle izole test edilebilir.

### Bu mimari agent hatasını NASIL engeller (kullanıcı asıl motivasyonu)

1. **Tipli sözleşmeler:** string yerine `MutationDescriptor` value-object; yanlış
   alan = anında hata, çalışma-zamanında değil.
2. **Bağımlılık enjeksiyonu + tek composition-root** (`orchestration/wiring.py`):
   "config nereden okunuyor" sorusu tek yerde; mantık modülleri global state görmez.
3. **Property testleri:** her parça KENDİ spec'ine göre test edilir
   (`tests/properties/`; eski kod yok). Agent bir şeyi bozarsa test kırmızı yanar.
4. **Dar arayüzler:** her ABC küçük; agent bir gerçeklemeyi değiştirirken
   sözleşmeyi göremez halde bırakamaz (abstractmethod zorlar).
5. **NaN-izolasyon kalkanı** (`training/grad_guard.py`): bozuk mutasyonun zehirli
   gradyanı ana modele sızamaz (referans-rapor §4.2).
6. **Byte-exact snapshot kontratı:** function-preserving + snapshot round-trip
   testi; "kötü mutasyon base'i bozdu" sınıfı hatalar yapısal olarak imkânsız.

---

## 1. Mimari Katmanlar (Bağımlılık Kuralı)

Bağımlılık **yalnız aşağı** akar. Üst katman alt katmanın **arayüzünü** bilir,
gerçeklemesini değil. (Kesin model: katı dikey katmanlama DEĞİL,
**ports-and-adapters / DIP** — "soyutlamaya bağımlılık". Bu yüzden bir Katman-2
bileşeni bir Katman-3 *sözleşmesine* bağlanabilir, örn. `IntegrationStrategy →
TrainLoop(ABC)`; bağ somut sınıfa değil, `core`'daki ABC'ye olduğu sürece kural ihlal değildir.)

```
  Katman 5  serving/          (FastAPI + UI — sadece orchestration'a konuşur)
  Katman 4  orchestration/    (growth_trainer = composition root, state machine)
  Katman 3  evolution/  training/   (turnuva, probe, seçim · döngü, optimizer)
  Katman 2  model/  mutation/  data/  signals/   (mutable ağ, operatörler, korpus)
  Katman 1  config/  runtime/  telemetry/        (config, env, log)
  Katman 0  core/             (interfaces + types — yalnız torch + stdlib, evolutionai-içi import YOK)
```

Kural: `core/` hiçbir **evolutionai-içi** modülü import etmez. İçeriği iki tipte:
`core/types/` saf dataclass/enum (torch'suz); `core/interfaces/` çoğu
`nn.Module`-tabanlı ABC (forward sözleşmesi için torch gerekir — "torch'suz saf
sözleşme" iddiası DEĞİL, "evolutionai-içi bağımsız sözleşme"). `model/`,
`evolution/` vs. yalnız `core/`'un arayüzlerini ve kendi alt-katmanlarını import
eder. **`from evolutionai.config import X` çağrısı iş-mantığı modüllerinin içinde
YASAK** — config constructor'dan enjekte edilir.

---

## 2. TAM Dizin Ağacı (bitmiş projenin son hali)

> **⚠️ DRIFT UYARISI (M8, 2026-06-28).** Aşağıdaki ağaç Faz 9.5b-ÖNCESİ vizyonu
> gösterir; canlı dizin yapısı artık farklı. Güncel gerçeği §A.2 deltası ve
> yukarıdaki 9.5b/Faz-10-prep notları (bu §1 sonu) belirler. Bu ağaçta listelenen
> ama ARTIK VAR OLMAYAN / TAŞINMIŞ dosyalar:
> - **SİLİNDİ (Faz 9.5b — ölü arama yığını):** `evolution/{tournament.py, triage.py,
>   sampling.py, probe.py, arena_log.py, meta_predictor.py, apoptosis.py, selection/}`,
>   `orchestration/growth_trainer.py` + `run_state.py`, `core/interfaces` içindeki
>   `probe.py`/`tournament`/`selection` ABC'leri. Karşılaştırma araç-kiti (paired-CI/CRN)
>   `experiments/ab_harness/`'e taşındı.
> - **‹impl› DEĞİL — stub/aday:** `catalog.py` ‹impl› olarak listelenmiş ama gerçek
>   bir dispatcher değil; `evolution/detector/{plateau,extrapolation}.py` Faz-10
>   SaturationDetector ADAYI (tüketici belirsiz), "bitti impl" değil.
> - **TAŞINDI → `growth/`:** `watchdog.py`, `lineage.py` (artık `growth/` altında).
> - **KALDI (aktif):** `depth_add`, `mutation/integration/{asymmetric_optim,frozen_warmup}.py`.
>
> Ağaç bir sonraki PLAN revizyonunda canlı yapıya göre yeniden yazılacak; o güne
> kadar bu uyarı otorite kaynağıdır (ağacın kendisi tarihsel referanstır).

Etiketler: `‹ABC›` soyut arayüz · `‹base›` ortak-mantık taban sınıf ·
`‹impl›` somut gerçekleme · `‹port›` eski mantık **temiz yeniden-yazılır** (davranış
aynı, kod KOPYALANMAZ/import edilmez) · `‹new›` fikir-dosyalarından yeni · `‹defer›` sonraki faz (SOTA).

```
evolutionai/
├── pyproject.toml
├── README.md
├── .env.example
├── CLAUDE.md                          # yeni projenin çalışma bağlamı
│
├── evolutionai/
│   ├── __init__.py
│   │
│   ├── core/                          # KATMAN 0 — saf sözleşmeler
│   │   ├── __init__.py
│   │   ├── interfaces/
│   │   │   ├── __init__.py
│   │   │   ├── model.py               # ‹ABC› Network, BlockLike
│   │   │   ├── axes.py                # ‹ABC› PositionEncoding, AttentionAxis, FFNAxis, NormStrategy, CrossConnection
│   │   │   ├── mutation.py            # ‹ABC› MutationOperator, MutationHandle, InitStrategy
│   │   │   ├── integration.py         # ‹ABC› IntegrationStrategy        ★ YENİ FİKİR
│   │   │   ├── probe.py               # ‹ABC› Probe
│   │   │   ├── detector.py            # ‹ABC› PlateauDetector
│   │   │   ├── proxy.py               # ‹defer› ZeroCostProxy — Faz 13 (statik proxy bu projede NO-GO; apoptoz-BI hariç)
│   │   │   ├── selection.py           # ‹ABC› Scorer, WinnerGate
│   │   │   ├── snapshot.py            # ‹ABC› StateStore
│   │   │   ├── corpus.py              # ‹ABC› Corpus
│   │   │   ├── tokenizer.py           # ‹ABC› Tokenizer (encode/decode — dış sistem portu)
│   │   │   ├── optimizer.py           # ‹ABC› OptimizerFactory
│   │   │   ├── schedule.py            # ‹ABC› LRSchedule
│   │   │   ├── checkpoint.py          # ‹ABC› CheckpointStore
│   │   │   ├── evaluator.py           # ‹ABC› Evaluator
│   │   │   ├── grad_guard.py          # ‹ABC› GradGuard
│   │   │   ├── watchdog.py            # ‹ABC› Watchdog
│   │   │   ├── telemetry.py           # ‹ABC› TelemetrySink, ProgressSink
│   │   │   └── trainer.py             # ‹ABC› TrainLoop, GrowthController
│   │   ├── types/
│   │   │   ├── __init__.py
│   │   │   ├── kuark.py               # KuarkConfig, AxisKind (enum'lar — string yerine)
│   │   │   ├── descriptors.py         # MutationDescriptor, TransitionRewire (tipli; "depth_add:3" yerine)
│   │   │   ├── records.py             # ArchitectureRecord, ProbeResult, IntegrationReport, Verdict, FireDecision, SignalSnapshot
│   │   │   ├── stats.py               # PairedStats, ScoreVector, MaterialGains
│   │   │   └── progress.py            # ProgressSnapshot, Bests
│   │   └── errors.py                  # tüm domain exception'ları tek yerde
│   │
│   ├── config/                        # KATMAN 1 — config.py'yi domain'lere böl
│   │   ├── __init__.py
│   │   ├── model.py                   # ModelConfig
│   │   ├── train.py                   # TrainPreset + ANLAMLI preset'ler: cold/warm/dev ('smoke/full/V1' YASAK §3.9)
│   │   ├── growth.py                  # GrowthConfig (base boyutları)
│   │   ├── selection.py               # SelectionConfig (turnuva eşikleri)
│   │   ├── triage.py                  # TriageConfig
│   │   ├── signals.py                 # SignalsConfig
│   │   ├── watchdog.py                # WatchdogConfig
│   │   ├── data.py                    # DataPrepPreset
│   │   ├── runtime.py                 # RuntimeConfig, Paths
│   │   └── presets.py                 # isim→config çözümü (UI sadece isim yollar)
│   │
│   ├── runtime/                       # KATMAN 1
│   │   ├── __init__.py
│   │   ├── env.py                     # ‹port› .env yükle + configure_torch_runtime
│   │   ├── precision.py               # ‹port› amp dtype TEK kaynak (bf16/fp16/fp32)
│   │   ├── memory.py                  # ‹new› VRAM: max_split_size_mb + empty_cache POLİTİKASI + aktif VRAM limitörü + apoptoz GC
│   │   ├── compile.py                 # ‹new› torch.compile politikası (blok-bazlı; mutasyonda sadece değişen blok recompile)
│   │   └── device.py
│   │
│   ├── telemetry/                     # KATMAN 1
│   │   ├── __init__.py
│   │   ├── progress.py                # ‹impl› ProgressSink (status strip verisi)
│   │   ├── profiler.py                # ‹new› CUDA-Event probation profili (referans-rapor §4.1)
│   │   └── trackio_sink.py            # ‹port›
│   │
│   ├── model/                         # KATMAN 2 — mutable ağ
│   │   ├── __init__.py
│   │   ├── registry.py                # ‹base› AxisRegistry (decorator; AÇIK signature contract, inspect-hack YOK)
│   │   ├── builder.py                 # ‹impl› ModelBuilder (base.py'nin yerine; hibrit spec)
│   │   ├── network.py                 # ‹impl› MindNetwork (eski MindModel)
│   │   ├── block.py                   # ‹impl› Block (5 ekseni kompoze eder; config ENJEKTE, import etmez)
│   │   ├── primitives.py              # ‹port› RMSNorm, FactorizedEmbedding
│   │   ├── record.py                  # ‹impl› ArchitectureRecord capture/rebuild (infer_block_shape temizlenmiş)
│   │   ├── axes/
│   │   │   ├── __init__.py
│   │   │   ├── position/
│   │   │   │   ├── base.py            # ‹base› BasePosition — PositionEncoding ABC'yi extend eder (paylaşılan logic)
│   │   │   │   ├── rope.py            # ‹impl›
│   │   │   │   ├── nope.py            # ‹impl›
│   │   │   │   ├── kerple.py          # ‹impl›
│   │   │   │   ├── latent.py          # ‹impl›
│   │   │   │   ├── cope.py            # ‹defer› Contextual Position Encoding
│   │   │   │   └── path.py            # ‹defer› PaTH / GRAPE
│   │   │   ├── attention/
│   │   │   │   ├── base.py            # ‹base› BaseAttention — AttentionAxis ABC'yi extend (paylaşılan qkv/proj/qk_norm/SDPA-dispatch)
│   │   │   │   ├── softmax.py         # ‹impl›
│   │   │   │   ├── relu2.py           # ‹impl›
│   │   │   │   ├── differential.py    # ‹impl›
│   │   │   │   ├── sigmoid.py         # ‹impl›
│   │   │   │   ├── sparse.py          # ‹impl›
│   │   │   │   ├── mamba.py           # ‹impl› (dt_proj/A_log init düzeltilmiş hali)
│   │   │   │   ├── mamba2.py          # ‹defer› SSD (sabit-durum, mutasyon-güvenli)
│   │   │   │   └── mla.py             # ‹defer› Multi-head Latent Attention
│   │   │   ├── ffn/
│   │   │   │   ├── base.py            # ‹base› BaseFFN — FFNAxis ABC'yi extend (paylaşılan proj yardımcıları)
│   │   │   │   ├── swiglu.py geglu.py vanilla.py relu2_ffn.py   # ‹impl›
│   │   │   ├── norm/
│   │   │   │   ├── base.py            # ‹base› BaseNorm — NormStrategy ABC'yi extend (attn+ffn sarma iskeleti)
│   │   │   │   ├── pre_rms.py post_rms.py sandwich.py deep.py   # ‹impl›
│   │   │   └── cross/
│   │   │       ├── base.py            # ‹base› BaseCross — CrossConnection ABC'yi extend (centered-gate, init=identity)
│   │   │       ├── none.py single_skip.py multi_skip.py hyper.py  # ‹impl› (init'te identity)
│   │   │       └── router.py          # ‹defer› DIALS dinamik katman-atlama
│   │   └── wrappers/
│   │       ├── __init__.py
│   │       ├── base.py                # ‹base› MaskWrapper (mask buffer + set_mask/step_mask; aşağıdakilerin ortak tabanı)
│   │       ├── masked_block.py        # ‹impl,port› MaskedBlock(MaskWrapper) — mask=0 → base byte-exact, forward(x)
│   │       ├── masked_cross.py        # ‹impl,port› MaskedCross(MaskWrapper) — forward(x, prior)
│   │       └── identity_block.py      # ‹impl,port› IdentityBlock(MaskWrapper) — depth_explorer identity sarmalı
│   │
│   ├── mutation/                      # KATMAN 2 — operatörler
│   │   ├── __init__.py
│   │   ├── base.py                    # ‹base› Mutation ABC + MutationHandle
│   │   ├── catalog.py                 # ‹impl› yasal mutasyonları say (dispatcher.enumerate yerine)
│   │   ├── operators/
│   │   │   ├── __init__.py
│   │   │   ├── atom_swap.py micro.py duplicate.py              # ‹impl›
│   │   │   ├── depth_add.py depth_remove.py width_grow.py      # ‹impl›
│   │   │   ├── topology.py depth_explorer.py                   # ‹impl›
│   │   ├── init/
│   │   │   ├── __init__.py
│   │   │   ├── function_preserving.py # ‹new› zero-init / Net2Net / SPARKLING RMS-tutarlılık
│   │   │   └── symmetry_break.py      # ‹new› küçük gürültü (width 1e-6, depth/dup 1e-3)
│   │   └── integration/               # ★ YENİ FİKİR — entegrasyon stratejileri (swappable)
│   │       ├── __init__.py
│   │       ├── mask_ramp.py           # ‹port› MSG mask 0→1 (mevcut davranış, baseline)
│   │       ├── frozen_warmup.py       # ‹new› base DONDUR + yüksek-LR + loss-tetikli dinamik çıkış
│   │       └── asymmetric_optim.py    # ‹new› zero-init + add_param_group lr-ramp(0→), eski momentum KORUNUR
│   │
│   ├── data/                          # KATMAN 2
│   │   ├── __init__.py
│   │   ├── corpus.py                  # ‹impl› MemmapCorpus (MADV_RANDOM)
│   │   ├── buckets.py                 # ‹port› V0-general + opt-in bucket'lar
│   │   ├── prefetch.py                # ‹impl› BatchPrefetcher (engine'den ayrıldı)
│   │   ├── index.py                   # ‹port› round-based data_index
│   │   └── tokenizer.py               # ‹impl› multrenizer sarmalı (tokenizer/v2 paylaşımlı; Tokenizer ABC'yi gerçekler)
│   │
│   ├── signals/                       # KATMAN 2
│   │   ├── __init__.py
│   │   ├── collector.py               # ‹port› forward-hook collector (_enabled toggle)
│   │   ├── candidates.py              # ‹port› topology hedef-seçimi (SignalSnapshot ÜRETİR; tip core/types'ta — katman-ihlali çözülür)
│   │   ├── diagnostics.py             # ‹port› 6-metrik run_diagnostics (telemetri)
│   │   └── proxies.py                 # ‹defer› SynFlow/SNIP/BI — Faz 13 (statik proxy NO-GO; apoptoz-BI hariç)
│   │
│   ├── training/                      # KATMAN 3 — döngü
│   │   ├── __init__.py
│   │   ├── loop.py                    # ‹impl› TrainLoop (engine.train() + growth_loop decompose)
│   │   ├── evaluator.py               # ‹impl› CRN-deterministik val eval
│   │   ├── grad_guard.py              # ‹new› NaN-izolasyon backward hook + güvenli clip
│   │   ├── losses.py                  # ‹port› fused_linear_ce, z-loss, MTP-aux
│   │   ├── checkpoint.py              # ‹port› atomic write→fsync→rename + rebuild
│   │   ├── optimizer/
│   │   │   ├── __init__.py
│   │   │   ├── factory.py             # ‹impl› OptimizerFactory (new/old param-group split)
│   │   │   ├── state_transfer.py      # ‹impl› OptimizerStateTransfer (depth_add/dup/width momentum taşı/sıfırla)
│   │   │   ├── normuon.py             # ‹port› NorMuon (NS-batch'li)
│   │   │   └── adamw.py               # ‹port› AdamW grup ayrımı
│   │   └── schedule/
│   │       ├── __init__.py
│   │       ├── wsd.py                 # ‹port› warmup-stable-decay / linear
│   │       └── skyladder.py           # ‹port› seq-len ramp + resync
│   │
│   ├── evolution/                     # KATMAN 3 — arama/seçim
│   │   ├── __init__.py
│   │   ├── snapshot.py                # ‹port› byte-exact freeze/restore (model+optim+scaler+RNG)
│   │   ├── probe.py                   # ‹impl› aday deneme-eğitimi koşucusu
│   │   ├── tournament.py              # ‹impl› bir turnuva orchestrasyonu (orchestrator+tournament SADELEŞTİRİLMİŞ)
│   │   ├── triage.py                  # ‹impl› iki-aşama ön eleme
│   │   ├── sampling.py                # ‹impl› aday seçimi (slot tahsisi)
│   │   ├── apoptosis.py               # ‹new› probation + BI/proxy eşiği → buda + temiz GC
│   │   ├── watchdog.py                # ‹port› post-commit val izleme + rollback
│   │   ├── lineage.py                 # ‹port› lineage_log (commit/parent/backfill)
│   │   ├── arena_log.py               # ‹port›
│   │   ├── selection/
│   │   │   ├── __init__.py
│   │   │   ├── scorer.py              # ‹impl› composite skor (ağırlıklı 7 metrik)
│   │   │   ├── paired_ci.py           # ‹port› CRN paired bootstrap CI + BCa + permütasyon
│   │   │   └── gates.py               # ‹impl› material/paired/pareto kapıları
│   │   ├── detector/
│   │   │   ├── __init__.py
│   │   │   ├── plateau.py             # ‹impl› EMA slope plato
│   │   │   └── extrapolation.py       # ‹new› kısa-probe eğri-fit + asimptot (selektör araştırması)
│   │   └── meta_predictor.py          # ‹defer› ConvNP survival predictor
│   │
│   ├── orchestration/                 # KATMAN 4 — her şeyi bağlayan üst kat
│   │   ├── __init__.py
│   │   ├── growth_trainer.py          # ‹impl› GrowthController (detector→turnuva→entegrasyon→watchdog)
│   │   ├── state_machine.py           # ‹port› EngineSMState (STEADY/EVALUATING/COMMITTED/...)
│   │   ├── run_state.py               # ‹new› RunStateCheckpoint (turnuva+triage+kalan bütçe+SM → kayıpsız resume)
│   │   └── wiring.py                  # ‹impl› COMPOSITION ROOT — DI: config→nesneler tek yerde
│   │
│   ├── inference/                     # KATMAN 4 — üretim/generation
│   │   ├── __init__.py
│   │   ├── generate.py                # ‹port› sampling: top-k / nucleus / no-repeat-ngram
│   │   └── chat.py                    # ‹port› sohbet sarmalı
│   │
│   └── serving/                       # KATMAN 5 — web
│       ├── __init__.py
│       ├── app.py                     # ‹port› FastAPI factory
│       ├── tasks.py                   # ‹impl› TaskManager (_TASKS global → enkapsüle nesne)
│       ├── commands.py                # ‹impl› thread-safe komut köprüsü (pause/stop/rollback → GrowthController; MANUEL turnuva YOK)
│       ├── broadcaster.py             # ‹impl› ws + progress yayını
│       ├── routes/
│       │   ├── __init__.py
│       │   ├── train.py verify.py data.py arena.py lineage.py signals.py inference.py tokenizer.py
│       └── static/
│           ├── index.html  app.js  style.css
│
├── tests/
│   ├── conftest.py
│   ├── unit/                          # saf mantık, GPU yok, <1s (her ABC'nin fake'i)
│   ├── integration/                   # çok-modül, GPU opsiyonel, <10s
│   ├── properties/                    # ★ değişmez/property testleri (intrinsic; eski kod YOK)
│   ├── e2e/                           # gerçek eğitim koşusu, GPU, <60s  (eski "smoke" — ad değişti §3.9)
│   └── architecture/                  # ‹new› import/katman kuralı testleri (test_layering.py) — §3.9
│
├── experiments/                       # ‹new› A/B & validation — paket DIŞI; §3.9
│   └── <konu>/<YYYY-MM-DD>-<ad>/       # kod + çıktı + findings.md; KALICI (asla _archive'a gitmez); kazanan FİKİR→impl'e fork, klasör burada kalır
│
├── scripts/
│   ├── serve.py  verify_v0.py  prepare_data.py  verify_tokenizer.py  profile.py
│
├── pyproject.toml  [tool.importlinter] # ‹new› katman + experiments↛main + concrete-yalnız-wiring kontratları
│
└── _archive/                          # eski mind/ kodu — bkz. Açık Karar #2
    └── (mevcut tüm mind/, scripts/, docs/ ... taşınır — yalnız GÖZLE REFERANS, import YOK)
```

---

## 3. Çekirdek Arayüzler (sözleşme imzaları)

İskele fazında yazılacak en kritik ABC'ler. Gövdeler `...` / `raise
NotImplementedError`; imza + docstring + tip tam.

### 3.1 Model eksenleri — `core/interfaces/axes.py`

```python
class AttentionAxis(nn.Module, ABC):
    def __init__(self, dim: int, n_heads: int, head_dim: int, *, qk_norm: bool = False): ...
    @abstractmethod
    def forward(self, x: Tensor, position: "PositionEncoding") -> Tensor: ...
    @property
    @abstractmethod
    def is_fast_path(self) -> bool:  # SDPA hızlı-yol mu (perf/maliyet tahmini için)
        ...

class FFNAxis(nn.Module, ABC):
    def __init__(self, dim: int, hidden_dim: int): ...
    @abstractmethod
    def forward(self, x: Tensor) -> Tensor: ...

class NormStrategy(nn.Module, ABC):       # attn+ffn'i norm-yerleşimiyle sarar
    @abstractmethod
    def forward(self, x: Tensor, position: "PositionEncoding") -> Tensor: ...

class CrossConnection(nn.Module, ABC):
    kuark_kind: str
    @abstractmethod
    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor: ...  # init'te identity ZORUNLU
```

### 3.2 Mutable ağ — `core/interfaces/model.py`

**Gerçeklik notu (objektif-analiz):** Eski `MindModel.forward` her adımda
`transitions[i]` + `cross_connections[i]` geziyor; `transitions` makinesi
**karışık-per-katman-dim**'i köprülemek için var ve 11 modül ona dokunuyor —
ABC bunu görmezse hiçbir gerçekleme `MindModel`'in yerine geçemez. Bu yüzden
yük-taşıyan üyeler ABC'ye BİRİNCİ-SINIF girer:

```python
class Network(nn.Module, ABC):
    blocks: nn.ModuleList            # ana blok dizisi
    cross_connections: nn.ModuleList # her bloktan ÖNCE çalışan cross-layer (init'te identity)
    transitions: nn.ModuleList       # KARIŞIK-DIM köprüsü (per-katman dim farkı için lineer geçiş)
    final_transition: nn.Module      # son blok → final_norm köprüsü

    @abstractmethod
    def forward(self, tokens: Tensor, targets: Tensor | None = None,
                return_hidden: bool = False) -> Tensor: ...
    # targets=None → logits; targets → fused-CE loss (logit materialize ETMEDEN);
    # return_hidden=True → final_norm sonrası hidden (MTP-aux head için).
    # FACTORIZED-EMB dallı (rank>0 → x@proj → embed) ve TIED-EMB yollarını DA karşılar.
    @abstractmethod
    def forward_up_to_layer(self, tokens: Tensor, up_to_idx: int) -> Tensor: ...
    # local_predictive / attribution için kısmi forward — ESKİDE VAR, atlanamaz.
    @abstractmethod
    def step_ramp(self, ramp_steps: int) -> None: ...           # aktif MSG wrapper'ları ilerlet
    @abstractmethod
    def realign_transitions(self) -> None: ...                  # mutasyon sonrası transitions hizala
    @abstractmethod
    def architecture_record(self) -> "ArchitectureRecord": ...
    @property
    @abstractmethod
    def num_params(self) -> int: ...
```

### 3.3 Mutasyon — `core/interfaces/mutation.py` (string'i öldürür)

**Karar (advisor):** operatör DURUMSUZ (stateless), descriptor AYRI value-object.
"Operatör ailesi + bağlı örnek" karışımı yapılmaz (çorbanın başladığı yer tam burası).
`MutationOperator` descriptor üretir/uygular; durum descriptor + handle'da yaşar.

```python
@dataclass(frozen=True)
class MutationDescriptor:          # "depth_add:3" stringi YERİNE — tipli, durum BURADA
    kind: MutationKind             # enum
    target_idx: int | None
    params: Mapping[str, int | str]

class InitStrategy(ABC):           # yeni gen ağırlık başlatma (function-preserving ailesi)
    @abstractmethod
    def init(self, new_module: nn.Module, *, context: "InitContext") -> None: ...

@dataclass
class MutationHandle:               # apply→absorb arası taşınan DURUM (objektif-analiz)
    wrapped: nn.Module             # MaskedBlock / MaskedCross / Sequential(T_in,blok,T_out)
    target_idx: int
    # absorb'un YAPISAL CERRAHİ talimatları — eski dispatcher.absorb'un dallanması
    # burada VERİ olarak taşınır (gizli if/elif yerine):
    op: MutationKind               # depth_add/depth_remove/dup/width/topology/atom/micro
    transition_rewire: "TransitionRewire | None" = None   # mixed-dim: T_in/T_out yerleşimi
    removes_slot: bool = False     # depth_remove: blocks+transitions+cross'tan sil
    needs_optim_transfer: bool = False   # depth_add/dup/width → OptimizerStateTransfer çağır

class MutationOperator(ABC):       # DURUMSUZ — descriptor alır/üretir, durum tutmaz
    kind: MutationKind
    @abstractmethod
    def enumerate(self, net: Network) -> list[MutationDescriptor]: ...
    @abstractmethod
    def apply(self, net: Network, desc: MutationDescriptor,
              init: InitStrategy) -> MutationHandle: ...     # function-preserving
    @abstractmethod
    def absorb(self, net: Network, handle: MutationHandle) -> None: ...  # commit
    # absorb SÖZLEŞMESİ (eski dispatcher.absorb'tan, gizlenmeden): handle.op'a göre —
    #   depth_add(mixed-dim): Sequential→T_in/blok/T_out ayrıştır, transitions+final_transition bağla;
    #   depth_remove: slot'u blocks+transitions+cross'tan sil; dup: DepthAdd'e indirge;
    #   topology: cross_connections[idx] değiştir; HER absorb sonrası realign_transitions().
    #   DeepNorm norm_kind'de depth-değişimi → guard (mutation ÖNCESİ raise, model temiz kalsın).
    @abstractmethod
    def cost_estimate(self, net: Network, desc: MutationDescriptor) -> float: ...
```

`InitStrategy` gerçeklemeleri `mutation/init/`'te: `function_preserving.py`
(zero-init/Net2Net/SPARKLING-RMS) + `symmetry_break.py`. `TransitionRewire`
value-object'i `core/types/descriptors.py`'de.

### 3.4 ★ Entegrasyon stratejisi — `core/interfaces/integration.py` (SENİN FİKRİN)

Mutasyonun "ham/aptallık evresini" base'e zarar vermeden geçirme. **Swappable** —
mevcut MSG, senin dondur-warmup'ın, ve referans-raporun asimetrik-optimizer'ı aynı
sözleşmeyi gerçekler. A/B ile karşılaştırılır, kazanan bake edilir.

```python
@dataclass
class IntegrationReport:
    steps_used: int
    final_loss: float
    converged: bool          # L_current <= L_base*(1+eps) sağlandı mı
    reason: str

class IntegrationStrategy(ABC):
    @abstractmethod
    def integrate(self, net: Network, handle: MutationHandle,
                  optimizer: Optimizer, trainer: "TrainLoop",
                  baseline_loss: float, *, max_steps: int) -> IntegrationReport: ...
```

**Katman kuralı notu (advisor):** `integration/` Katman 2'de ama parametrede
Katman 3'ün `TrainLoop`'unu alır. Bu YALNIZCA `core/interfaces`'teki soyut
`TrainLoop` sözleşmesine bağlandığı (somut sınıfa ASLA), yani saf DI olduğu için
meşru — yukarı-bağımlılık değil, arayüze-bağımlılık. Somut `training.loop.TrainLoop`
import etmek YASAK; bağ her zaman `core` üzerinden.

Üç gerçekleme (`mutation/integration/`):
- **`mask_ramp.py`** — MSG mask 0→1 (mevcut davranış, baseline).
- **`frozen_warmup.py`** — base `requires_grad=False` dondur, yeni katmanı
  yüksek-LR (2-3×) ile eğit, `L_current ≤ L_base·(1+ε)` veya plato'da DİNAMİK çık,
  sonra çöz + normal LR. (Senin doküman.)
- **`asymmetric_optim.py`** — zero-init (function-preserving, loss sıçraması YOK)
  + `optimizer.add_param_group(lr=0)` ile yeni param'ları lr-ramp; eski momentum
  korunur (SPARKLING / referans-rapor §1.3). Donduma YOK.

### 3.5 Probe / Snapshot / Detector / Gate

```python
class Probe(ABC):
    @abstractmethod
    def run(self, net, descriptor, *, steps, snapshot, integration) -> ProbeResult: ...

class StateStore(ABC):              # snapshot.py gerçekler
    @abstractmethod
    def capture(self, net, optim, scaler=None) -> "Snapshot": ...
    @abstractmethod
    def restore(self, net, optim, snap, scaler=None, *,
                optim_factory: "OptimizerFactory", load_optim: bool = True) -> None: ...
    # SÖZLEŞME (eski snapshot.restore'dan, objektif-analiz): mimari-rebuild olursa
    # optim PARAMETRELERİ değişir → restore, optim_factory.build(net) ile optim'i YENİDEN
    # KURAR, sonra momentum'u yükler. load_optim=False + rebuilt = TUTARSIZ → raise.
    # Bu yüzden optim_factory ZORUNLU parametre — temiz arayüz entanglement'ı saklamaz.

class PlateauDetector(ABC):
    @abstractmethod
    def decide(self, history: list[ProgressSnapshot]) -> FireDecision: ...

class WinnerGate(ABC):
    @abstractmethod
    def decide(self, candidate_stats: PairedStats, no_op_stats: PairedStats) -> Verdict: ...
```

### 3.6 Korpus / Optimizer / Schedule / GradGuard / Checkpoint

```python
class Corpus(ABC):
    seq_len: int
    @abstractmethod
    def random_batch(self, batch_size: int, rng) -> tuple[ndarray, ndarray]: ...
    @abstractmethod
    def set_seq_len(self, n: int) -> None: ...

class OptimizerFactory(ABC):
    @abstractmethod
    def build(self, net: Network, lr: float, *, new_params: set | None = None) -> Optimizer: ...
    # new_params != None → asimetrik gruplar (frozen_warmup / asymmetric_optim için)

class OptimizerStateTransfer(ABC):  # ★ eleştiri 1.2 — depth_add/dup/width momentum/varyans
    @abstractmethod
    def transfer(self, optim: Optimizer, net: Network, handle: MutationHandle) -> None: ...
    # strateji: kopyala-momentum (dup, eski katman m/v→yeni) | sıfır-warmup (depth_add) |
    # width-remap (genişlik: eski nöron m/v korunur, yeni nöron 0). Patlama önler.

class LRSchedule(ABC):
    @abstractmethod
    def lr_at(self, step: int) -> float: ...
    @abstractmethod
    def group_scale(self, group_tag: str, step: int) -> float: ...  # ★ eleştiri 2 — ÇOKLU-GRUP
    # 'old'→1.0 (stabil); 'new'→0→1 ramp (asymmetric_optim/frozen_warmup). Tek-grup → her ikisi 1.0.

class GradGuard(ABC):               # NaN-izolasyon kalkanı (referans-rapor §4.2)
    @abstractmethod
    def attach(self, module: nn.Module) -> None: ...   # backward: register_full_backward_hook + nan_to_num
    @abstractmethod
    def check_forward(self, x: Tensor) -> bool: ...    # ★ eleştiri 2 — FORWARD NaN/Inf → aday apoptoz
    @abstractmethod
    def clip(self, params, max_norm: float) -> float: ...  # NaN-güvenli clip

class CheckpointStore(ABC):
    @abstractmethod
    def save(self, path, net, optim, scaler, step, extra) -> Path: ...   # atomic
    @abstractmethod
    def load(self, path, net, optim=None, scaler=None) -> dict: ...      # rebuild→load
```

### 3.7 Üst kat — `core/interfaces/trainer.py`

```python
class TrainLoop(ABC):
    @abstractmethod
    def run_segment(self, *, steps: int, on_progress, on_val, stop_flag) -> SegmentResult: ...

class GrowthController(ABC):         # growth_trainer gerçekler
    @abstractmethod
    def run(self) -> None: ...       # eğit → plato → turnuva → entegre → watchdog → tekrar
```

**★ ADIM-DÖNGÜSÜ SAHİPLİĞİ (advisor — en kritik sınır):** Per-step eğitim döngüsünün
TEK sahibi `TrainLoop`'tur. `Probe` ve `IntegrationStrategy` adım-döngüsünü YENİDEN
YAZMAZ — bir `TrainLoop`'u *sürer/yapılandırır* (kaç adım, hangi LR/mask, hangi corpus).
Bu cümle sözleşmede durmazsa Faz 7-8'de üç ayrı step-loop oluşur = kaçtığımız çorbanın ta kendisi.

---

## 3.8 Sözleşme Kataloğu + Kullanım Haritası (proje haritası — kim neyi kullanır)

> **Bu bölüm projenin TAM kapsamıdır.** Geliştirmeye başlamadan her ihtiyacın yeri
> belli; yeni parça gerekirse ÖNCE buraya eklenir (sözleşme + yeri + kim kullanır),
> SONRA kodlanır. "Sonradan karmaşa olarak ekleme" yasak.

**Yapısal kural (kullanıcı vurgusu — temiz kodu ZORLAR):**
1. **3 katman:** **ABC** (sözleşme, `core/interfaces/`) → opsiyonel **base** (paylaşılan
   somut logic, `*/base.py`) → **impl** (somut). Her aile bu üçlüyle nettir.
2. **Tüm concrete'ler YALNIZ `orchestration/wiring.py`'de** (composition root) kurulur
   + enjekte edilir. Başka hiçbir modül concrete instantiate ETMEZ — sadece ABC tipini
   constructor'dan alır. Bağımlılık hep aşağı + arayüze.
3. **ABC ne zaman? (kriter — over-engineering'i önler):** bir bileşen **değiştirilebilir
   politika** ise ABC alır (Corpus, Probe, Detector, Gate, IntegrationStrategy, LRSchedule…
   = farklı strateji/A-B mümkün). **Tek-gerçeklemeli saf-kompozisyon orkestratörleri** ABC
   ALMAZ, düz concrete kalır (`Tournament`, `Triage`, `Sampling`, `state_machine`,
   `wiring` = sadece sözleşmeleri birleştirir, takas edilmez). Her şeyi ABC'lemek = gereksiz
   şişme; kriter bu.

### A. Sözleşme → Base → Gerçekleyen kataloğu

| Sözleşme (ABC) — `core dosyası` | Soyutladığı | Base (paylaşılan logic) | Gerçekleyen impl'ler |
|---|---|---|---|
| `PositionEncoding` — axes.py | konum kodlama/bias | `BasePosition` (axes/position/base.py) | rope·nope·kerple·latent · cope·path ‹defer› |
| `AttentionAxis` — axes.py | dikkat fwd + is_fast_path | `BaseAttention` (axes/attention/base.py) | softmax·relu2·differential·sigmoid·sparse·mamba · mamba2·mla ‹defer› |
| `FFNAxis` — axes.py | ffn forward | `BaseFFN` | swiglu·geglu·vanilla·relu2_ffn |
| `NormStrategy` — axes.py | norm-yerleşim sarma | `BaseNorm` | pre_rms·post_rms·sandwich·deep |
| `CrossConnection` — axes.py | cross-layer (init=identity) | `BaseCross` | none·single_skip·multi_skip·hyper · router ‹defer› |
| `Network` — model.py | mutable ağ (blocks/transitions/cross/forward) | — | `MindNetwork` (model/network.py) |
| `MutationOperator` — mutation.py | enumerate/apply/absorb | `mutation/base.py` (ortak parse/enumerate) | atom_swap·micro·duplicate·depth_add·depth_remove·width_grow·topology·depth_explorer |
| `InitStrategy` — mutation.py | yeni-gen ağırlık init | — | function_preserving·symmetry_break |
| `IntegrationStrategy` — integration.py | ham-evre entegrasyonu | — | mask_ramp **(kanıtlı/DEFAULT)** · frozen_warmup (exp) · asymmetric_optim (exp) |
| `Probe` — probe.py | aday deneme-eğitimi | — | evolution/probe.py |
| `PlateauDetector` — detector.py | plato/ateşleme kararı | — | plateau · extrapolation ‹defer› |
| `Scorer` — selection.py | composite skor | — | evolution/selection/scorer.py |
| `WinnerGate` — selection.py | kazanan kapısı | — | evolution/selection/gates.py |
| `StateStore` — snapshot.py | byte-exact freeze/restore | — | evolution/snapshot.py |
| `Watchdog` — watchdog.py | post-commit izleme/rollback | — | evolution/watchdog.py |
| `ZeroCostProxy` ‹defer› — proxy.py | sıfır-maliyet skor | — | proxies.py ‹defer› |
| `Corpus` — corpus.py | random_batch/seq_len | — | MemmapCorpus (+ Prefetcher data/prefetch.py) |
| `OptimizerFactory` — optimizer.py | optim kur (new/old grup) | — | optimizer/factory.py (AdamW·NorMuon kurar) |
| `OptimizerStateTransfer` — optimizer.py | mutasyon-sonrası m·v | — | optimizer/state_transfer.py |
| `LRSchedule` — schedule.py | lr_at + group_scale | — | wsd·skyladder |
| `Evaluator` — evaluator.py | CRN val loss | — | training/evaluator.py |
| `GradGuard` — grad_guard.py | NaN izolasyon (fwd+bwd) | — | training/grad_guard.py |
| `CheckpointStore` — checkpoint.py | atomic save/load+rebuild | — | training/checkpoint.py |
| `TrainLoop` — trainer.py | per-step segment | — | training/loop.py |
| `TelemetrySink·ProgressSink` — telemetry.py | log/progress yayını | — | telemetry/progress.py·trackio_sink.py |
| `Tokenizer` — tokenizer.py | encode/decode (DIŞ sistem portu) | — | data/tokenizer.py (multrenizer sarmalı) |
| `GrowthController` — trainer.py | üst büyüme döngüsü | — | orchestration/growth_trainer.py |

ABC-olmayan base'ler (yardımcı, paylaşılan logic): `AxisRegistry` (model/registry.py,
kind→constructor), `Block` (model/block.py, 5-eksen kompozisyon), `MaskWrapper`
(wrappers/base.py). Value-object'ler (`core/types/`): `MutationDescriptor`·`MutationHandle`·
`TransitionRewire`·`SignalSnapshot`·`ArchitectureRecord`·`ProbeResult`·`Verdict`·
`RunState` (turnuva+triage+bütçe+SM; `CheckpointStore` üzerinden diske yazılır).

### B. Kullanım haritası — kim hangi sözleşmeyi enjekte alır (DI grafiği)

| Bileşen (impl) | Constructor'dan enjekte aldığı sözleşmeler |
|---|---|
| `Block` | PositionEncoding · AttentionAxis · FFNAxis · NormStrategy |
| `MindNetwork` | Block[] · CrossConnection[] · (primitives: RMSNorm/FactorizedEmbedding) |
| `MutationOperator` (her) | InitStrategy · `Network` üzerinde çalışır → `MutationHandle` üretir |
| `IntegrationStrategy` | Network · MutationHandle · Optimizer · **TrainLoop (ABC)** · Evaluator |
| `Probe` | Corpus · Evaluator · IntegrationStrategy · StateStore · OptimizerFactory · OptimizerStateTransfer · GradGuard |
| `Triage` | MutationOperator-kataloğu · Probe (kısa) · Sampling |
| `Tournament` | Probe · Triage · Sampling · Scorer · WinnerGate · StateStore · OptimizerStateTransfer · lineage · arena_log |
| `Watchdog` | Evaluator · StateStore · CheckpointStore |
| `TrainLoop` | Network · Corpus(+Prefetcher) · OptimizerFactory · LRSchedule · Evaluator · GradGuard · CheckpointStore · TelemetrySink |
| `GrowthController` | TrainLoop · PlateauDetector · Tournament · Watchdog · CheckpointStore · RunState · state_machine |
| **`wiring.py` (COMPOSITION ROOT)** | `config/*` okur → YUKARIDAKİ TÜM concrete'leri kurar + enjekte eder (TEK yer) |
| `serving` (app/routes) | TaskManager · commands (→ GrowthController köprüsü) |
| `inference` | Network · CheckpointStore · tokenizer |

---

## 3.9 Mekanik Zorlama + İsimlendirme + Deney Hattı (kuralı KOD kırar, söz değil)

> Eski projede KANITLANMIŞ iki hastalık: (1) deneysel kod asıl koda sızdı
> (`growth_trainer` ↔ `scratch/growth_evo` kuplajı → CLAUDE.md'ye sonradan "inline
> yasak" kuralı konuldu = ihlal yaşandı); (2) isim çorbası
> (`smoke/full/full_cold/full_warm/V0-V3/inline`). Bunlar SÖZEL kuralla çözülmez —
> **import-linter + lint + test ile mekanik** zorlanır. Bu, "agent hata yapamasın"
> hedefinin yapısal omurgası.

### A. Deney hattı — asıl koddan TAM izole (sızıntının panzehiri)
- Tüm A/B / validation / hızlı-deneme kodu **`experiments/`** kök-dizininde
  (paket `evolutionai/`'nin **DIŞINDA**), her deney KENDİ klasöründe:
  `experiments/<konu>/<YYYY-MM-DD>-<ad>/`. Eski `scratch/`'in temiz/standart hali.
- **Her deney klasörü kendine-yeter ve KALICI durur:** deney kodu + çıktılar (JSON/PNG)
  + **`findings.md`** (akademik çıkarım / karar gerekçesi — ileride bakmak için). Bu
  klasörler **ASLA `_archive/`'a taşınmaz** — `_archive/` YALNIZ eski projenindir; yeni
  yazılan deney oraya gidip karmaşa yaratmaz. Yeni deney = yeni `experiments/` klasörü, hepsi yerinde kalır.
- **TEK YÖN (mekanik):** `experiments/` → `evolutionai/`'yi import EDEBİLİR;
  `evolutionai/` → `experiments/`'i **ASLA**. import-linter kırar.
- **Kazanınca:** fikir ana pakete `impl` olarak yazılır (gerçekten yeni eksense bilinçli
  ABC eklemesi). Deney klasörü + `findings.md` **`experiments/`'te KALIR** — o kararın
  denetlenebilir kaydı (GEP/lineage ruhu). Asıl paket HİÇ kirlenmez.
- **§3.8 "sonradan karmaşa ekleme yasak" ÇÖZÜMÜ:** o kural ANA paketi yönetir;
  `experiments/` serbest-bölge; kataloğa giriş tek yol = bilinçli "promote", kazara değil.

### B. İsimlendirme politikası — tek kelime, tek anlam
- **★ DİL: kod tabanı TAMAMEN İNGİLİZCE.** Tüm kod, yorum, docstring, dosya/dizin/değişken
  isimleri, log/hata mesajları, `findings.md` ve commit mesajları İngilizce — **TR/EN karışımı
  YASAK** (eski projenin Türkçe-yorum kirliliğinin panzehiri). Türkçe YALNIZ **veri** olarak
  geçebilir (örn. tokenizer/eval test-girdisi string'i — model zaten Türkçe). İSTİSNA: **bu
  PLAN dosyası Türkçe kalır** (kullanıcı okusun diye), kod tabanına dokunmaz. naming-lint
  kod/yorum/isimde Türkçe-kelime nöbeti tutar (string-veri hariç).
- **YASAK kelimeler (kod/isim/dosya):** `inline`, preset-olarak `smoke`, `full`,
  `full_cold`, `full_warm`, `V0/V1/V2/V3`, `final`, `new/v2` türevleri.
  (İstisna: alakasız önceden-var İngilizce terim, örn. CSS `inline-block`.)
- **Config preset'leri ANLAMLI + YALNIZ `config/train.py`'de:** `cold` (round-0
  sıfırdan), `warm` (devam/resume), `dev` (minik sanity). "preset" kelimesi yalnız config tarafında.
- **Test kategorileri SABİT sözlük + yalnız `tests/`'te:** `unit` · `integration` ·
  `properties` · `e2e` (gerçek eğitim koşusu — eski "smoke" buydu, adı **e2e** oldu).
  pytest marker'ları aynen bunlar; **"smoke" marker'ı YOK.**
- Sonuç: "smoke"un config/dizin/marker üçlü-çakışması YOK; "full_cold/V1/inline" çorbası yapısal İMKÂNSIZ.

### C. Tek hat, tek kök — mekanik
- **Tek `TrainLoop`, tek composition-root:** concrete'ler YALNIZ `wiring.py`'de
  instantiate edilir; **ikinci eğitim hattı YOK** (CLAUDE.md "inline yasak"ın mekanik kardeşi).
- **Zorlama katmanı (pre-commit + CI):** `import-linter` kontratları
  (`evolutionai ↛ experiments`; concrete'leri yalnız `wiring`+`tests` import eder;
  katman yönü) + naming-lint (yasak kelimeler) + `tests/architecture/test_layering.py`.
  Kuralı kod kıramaz; linter/test kırar.

---

## 4. Fikir-Dosyası Yöntemlerinin Haritası

| Fikir (doküman) | Nerede yaşar | Faz |
|---|---|---|
| Dinamik dondur-warmup (senin) | `mutation/integration/frozen_warmup.py` | 7 |
| FPI / zero-init / SPARKLING RMS | `mutation/init/function_preserving.py` | 6 |
| Asimetrik optimizer reset + lr-ramp | `mutation/integration/asymmetric_optim.py` + `OptimizerFactory.new_params` | 7 |
| Zero-cost proxy (SynFlow/SNIP/BI) | `signals/proxies.py` (`ZeroCostProxy`) | 9 |
| Apoptoz (probation + BI eşiği + GC) | `evolution/apoptosis.py` + `runtime/memory.py` | 10 |
| Meta-predictor (ConvNP survival) | `evolution/meta_predictor.py` | ‹defer› 13 |
| Mamba-2 / SSD, MLA | `model/axes/attention/mamba2.py`, `mla.py` | ‹defer› 13 |
| CoPE / PaTH pozisyon | `model/axes/position/cope.py`, `path.py` | ‹defer› 13 |
| DIALS dinamik katman-atlama | `model/axes/cross/router.py` | ‹defer› 13 |
| Gradient checkpointing (√n bellek) | `model/network.py` flag + `runtime/memory.py` | 5 |
| NaN-izolasyon backward hook | `training/grad_guard.py` | 4 |
| CUDA-Event probation profili | `telemetry/profiler.py` | 4 |
| VRAM (max_split_size_mb, GC) | `runtime/memory.py` | 0/10 |
| Kısa-probe ekstrapolasyon-selektör | `evolution/detector/extrapolation.py` | 9 |

**UYARI (advisor + bu projenin kendi deneyleri):** Bazı fikir-dosyası teknikleri
bu projede ZATEN test edilip NO-GO oldu — mimaride **slot**'u olması iyi ama
"kanıtlanmış" gibi gömülmemeli, `telemetry_only`/`‹defer›` kalmalı:
- Statik zero-cost proxy / effective-rank: "bake-off'ta en kötü" (selektör araştırması).
- "Plato aslında LR artefaktı" (width-growth NO-GO @ 33M) → detector tek başına LR
  confound'una açık; `extrapolation.py` bunu hesaba katmalı.
- Genişlik-büyümesi @ küçük ölçek kazandırmadı; depth_add/dup daha güçlü operatör.
Bunlar mimariyi yeniden-açma sebebi DEĞİL; sadece ölü-dalları diri sanmama notu.

---

## 5. Doğrulama — Yeni Kodun KENDİ Testleri (eski kod ÇALIŞTIRILMAZ)

> **★ DEĞİŞMEZ KURAL (kullanıcı):** Eski proje (`_archive/`) **çalıştırılmaz, import
> edilmez, çıktısına/sonucuna BAKILMAZ.** Yalnız **gözle okunur** — fikir ve özellik
> almak için. Doğrulama %100 yeni kodun KENDİ testleriyle + gerçek eğitim koşusuyla
> yapılır. "Eski koda karşı parity / golden fixture / eski kodu bir kez koştur" diye
> bir şey YOK — önceki taslakta vardı, ÇÖPE atıldı (eski çorbaya bağ kuruyordu).

Yeni koddan **emin olma** yolu, üçü de kendi içinde (eski koda referans SIFIR):

1. **Property/invariant testleri** (saf, hızlı) — aşağıdaki değişmezler yeni kodun
   kendi davranışı üzerinde doğrulanır.
2. **Sözleşme testleri** — her ABC'nin fake'i + impl'i kontrata uyuyor mu.
3. **Gerçek e2e eğitim** — yeni döngü N adım koşar, **val loss düşüyor mu / model
   öğreniyor mu**. Asıl "koddan emin olma" budur: yeni kodu çalıştır, sonuca bak.

**Hayalet-bug avı YOK:** eski-kod karşılaştırması olmadığı için "1e-6 eski koddan
saptı" diye bir şey yoktur. Ölçüt kendi spec'i — doğru şekil · determinizm ·
sonluluk · doğru round-trip · öğrenme.

### Doğrulanacak değişmezler (hepsi intrinsic — yeni kod kendi içinde test eder)

1. **Snapshot round-trip** — capture → (mutasyon) → restore sonrası model state, capture-anıyla bit-aynı.
2. **Function-preserving init** — mask=0 / zero-init'te sarmalı blok çıktısı = base blok çıktısı (aynı girdi).
3. **CRN determinizm** — aynı seed → birebir aynı batch dizisi (paired-CI temeli).
4. **NaN-izolasyon** — enjekte edilen NaN gradyan ana ağırlığa sızmaz; ağırlıklar sonlu kalır.
5. **Atomic checkpoint** — yazma ortasında çökme simülasyonu → loader asla yarım dosya görmez.
6. **Architecture record round-trip** — capture → rebuild → state_dict strict yüklenir.
7. **Optimizer state transfer** — depth/width mutasyonu sonrası ilk optim step sonlu+stabil, şekiller uyumlu.
8. **Mamba init** — dt_proj.bias + A_log init'li (default DEĞİL); ölü-katman yok.
9. **MADV_RANDOM** — memmap erişim-ipucu hatasız uygulanır; batch'ler geçerli.
10. **bf16 ⇒ scaler kapalı** — manuel step yolu doğru, GradScaler yok, NaN dalı korunur.
11. **Forward sağlamlığı** — doğru şekil, aynı-seed determinizm, sonlu çıktı; elle-doğrulanabilir minik vaka.
12. **Eğitim sağlığı (e2e)** — N adımda val loss düşer (model öğrenir); pause/resume kayıpsız.

> **CI:** #12 + e2e eğitim GPU-ağır → `@pytest.mark.e2e`, local/manuel, minimum adım.
> #1–#11 saf/hızlı → her commit'te.

---

## 6. Aşamalı Migrasyon Planı (basitten karmaşığa, her adım test)

Kural: **bir faz, kabul kriteri yeşil olmadan kapanmaz.** Her faz önce o katmanın
ABC/base iskeletini, sonra somut gerçeklemesini, sonra **kendi property/unit testini**
içerir. Kabul = yeni kodu çalıştır, geçti mi bak (eski kod yok).

> **★ Faz 8+ GÜNCELLENDİ → otorite §A.3 (Lego revizyonu).** Faz 0-7 aşağıda aynen geçerli
> (§A.7'deki 5 bug-düzeltmesiyle = Faz 7.5). Faz 8-13 §A.3 ile değişti. Aşağıdaki eski 8-13
> satırları TARİHSEL referanstır.

| Faz | İçerik | Bağımlılık | Kabul kriteri (yeni-kod testi — eski kod YOK) |
|---|---|---|---|
| **0** | İskele: repo, paket, `core/` (tüm ABC+types), `config/` bölünmüş, `runtime/`, test harness, `experiments/` kökü, **import-linter + naming-lint + `tests/architecture/` (§3.9)**, CI/pre-commit | — | `pytest` koşar (boş gövdeler), `ls -R` = bu ağaç; mypy temiz; **import-linter kontratları yeşil** (experiments↛main, concrete-yalnız-wiring, yasak-kelime) |
| **1** | `data/` (Corpus + MemmapCorpus + prefetch + buckets + index + tokenizer) | 0 | İndeksleme/seq_len sınırı doğru; aynı-seed determinizm; madvise hatasız (#3,#9) |
| **2** | `model/axes/` 5 eksen ABC + temel impl (rope/softmax/swiglu/pre_rms/none + tüm mevcut) + registry | 0 | Her eksen izole forward sonlu+doğru-şekil; registry tüm kind'leri kurar |
| **3** | `model/` network + block + builder + record + primitives + wrappers | 2 | Forward sağlamlığı (#11); architecture record→rebuild→strict-load (#6) |
| **4** | `training/` optimizer + schedule + evaluator + grad_guard + losses + checkpoint + precision | 3 | optim step sonlu+stabil; atomic ckpt (#5); NaN-guard (#4); CRN eval (#3); bf16-scaler (#10) |
| **5** | `training/loop.py` TrainLoop + telemetry/progress | 4 | **e2e eğitim: val loss düşer (model öğrenir, #12)**; pause/resume; bests survive |
| **6** | `mutation/` base + operators + init (function-preserving + symmetry-break) + wrappers | 3 | apply→restore byte-exact (#1); function-preserving (#2); enumerate doğru yasal-küme |
| **7** | `mutation/integration/` üç strateji (mask_ramp + frozen_warmup + asymmetric_optim) | 6,4 | Her strateji izole: base bozulmaz; frozen-warmup dinamik-çıkış doğru tetiklenir |
| **8** | `evolution/snapshot.py` + `probe.py` | 4,6 | Snapshot round-trip (#1); probe CRN determinizm (#3) |
| **9** | `evolution/selection/` + `detector/` | 8 | Sentetik istatistikle gate kararı doğru (eşik-üstü kazanır/altı reddedilir); paired-CI matematik testi |
| **10** | `evolution/tournament.py` + `triage.py` + `sampling.py` + `watchdog.py` + `lineage.py` + `apoptosis.py` | 9 | Uçtan-uca tek turnuva; watchdog rollback; apoptoz GC temiz |
| **11** | `orchestration/` growth_trainer + state_machine + wiring (composition root) | 10,5 | Tam büyüme koşusu (plato→turnuva→entegre→tekrar) e2e; RunState resume |
| **12** | `serving/` FastAPI + routes + static + tasks + inference | 11 | UI buton akışı; aktif-run çözümü + path-traversal guard |
| **13** | ‹defer› SOTA: mamba2, mla, cope/path, router(DIALS), meta_predictor, extrapolation, proxies | 12 | Her biri ayrı A/B; default-kapalı, flag'li |

İskele (Faz 0) **yalnız** `core/` (interface+type), `config/` ve boş gövdeli
modül stub'larını içerir — kullanıcının dediği gibi "sadece interface ve base
class". Gerçek mantık Faz 1'den itibaren parça parça gelir.

---

## 7. Çalışma Disiplini (her faz için)

1. Önce o fazın **ABC + type**'ı yaz (sözleşme).
2. **Property/unit testi** yaz (yeni kodun KENDİ davranışına göre — §5.0; eski kod yok).
3. Somut **impl**'i sözleşmeye göre yaz. `_archive/` yalnız **gözle okunur** (mantığı
   anlamak için); kod oradan **import edilmez, kopyala-yapıştır da edilmez** — temiz
   yeniden-yazılır. Tek bir `from _archive...` / `from mind...` satırı = kural ihlali.
4. Test yeşil → faz kapanır. Kırmızıysa impl düzeltilir, sözleşme değil.
5. Her faz sonunda kısa not: ne yazıldı, hangi test geçti.
6. **Deneme/A-B?** → `experiments/<konu>/<tarih>-<ad>/`'te yaz (kod + `findings.md`;
   asıl pakete DOKUNMA, §3.9-A). Kanıtlanırsa FİKRİ ABC'ye `impl` olarak promote et;
   **deney klasörü `experiments/`'te KALIR** (karar/audit kaydı), `_archive/`'a TAŞINMAZ.
7. **Mekanik zorlama her zaman açık:** import-linter + naming-lint + `tests/architecture/`
   pre-commit'te koşar (§3.9). Faz 0'da kurulur; sonraki her commit'te bu kapı yeşil olmalı —
   `experiments→main` sızıntısı, yasak-kelime, `wiring` dışı concrete instantiation = kırmızı.
8. **İzin:** her faz başlamadan kullanıcı onayı (mevcut çalışma kuralı).

---

## 8. Bilinen Riskler — yalnız "evi belli" işaretçiler

**Bu plan bunları SPEC'LEMEZ** (kullanıcı kuralı: kod-içi optimizasyonlar planda
asla bitmez). Sadece her riskin bir **evi** (dosya) + **fazı** olduğunu kayda
geçirir; gerçek politika/eşik o fazda KODDA kararlaşır. Amaç: hiçbiri "sonradan
karmaşa" olarak ortaya çıkmasın — yeri baştan ayrılmış olsun.

| Risk | Evi (dosya) | Faz | Sözleşme bağı |
|---|---|---|---|
| `torch.compile` × dinamik mimari (recompile) | `runtime/compile.py` | 5/13 | blok-bazlı compile, probe'da eager |
| Optimizer state transfer (depth/dup/width m·v) | `optimizer/state_transfer.py` | 6/10 | `OptimizerStateTransfer` (§3.6) |
| Kayıpsız resume (turnuva+bütçe+SM) | `orchestration/run_state.py` | 11 | `RunStateCheckpoint` |
| Prefetch × VRAM (fragmantasyon/OOM) | `runtime/memory.py` | 1/10 | empty_cache politikası + VRAM limitörü |
| Forward NaN-guard (aktivasyon) | `training/grad_guard.py` | 4 | `GradGuard.check_forward` (§3.6) |
| UI → döngü thread-safety | `serving/commands.py` | 12 | pause/stop/rollback köprüsü |

**Tek sert kural (proje ilkesi):** "manuel mutasyon tetikleme" EKLENMEZ — turnuva
plato'da OTOMATİK ateşlenir, UI pasif arena (`feedback_no_manual_tournament_trigger`).

---

## 9. Açık Kararlar — ÇÖZÜLDÜ (kullanıcı + dış değerlendirme)

1. **Proje/paket adı → ÇÖZÜLDÜ.** Proje **EvolutionAI**. Yeni paket
   `evolutionai/`, arşiv `_archive/mind/`. (Kullanıcı kararı.)
2. **Yeni dizin konumu → ÇÖZÜLDÜ:** repo-İÇİ `_archive/` — yalnız **gözle-referans**.
   Ondan SIFIR import (§5.0). Konum önemsiz; sadece eski kodu okuyup bakmak için durur.
3. **Tokenizer / data → ÇÖZÜLDÜ:** Tokenizer (`tokenizer/v2/`) DOĞRUDAN yeni projedeki
   uygun konuma TAŞINIR (arşivden değil; `data/tokenizer.py` + `Tokenizer` ABC ile gerçeklenir).
   Büyük veri (`data/tokenized/*.bin`, 10B token) KOPYALANMAZ — symlink/`Paths` mutlak yol ile paylaşılır.
4. **Faz 0 kapsamı → ÇÖZÜLDÜ:** TÜM ağacın boş-stub'ı kurulur (`core/`+`config/` tam,
   diğer modüller boş-gövde) → `ls -R` ilk günden tam mimariyi gösterir, mypy/pytest
   stub üzerinden çalışır.
5. **Arayüz detay seviyesi → ÇÖZÜLDÜ:** §3'teki ~13 kritik imza bu plan için yeterli;
   her arayüzün TAM imzası Faz 0'ın (iskele) ilk kod adımında üretilir, planı şişirmez.

> Bu 5 karar dış değerlendirmenin önerileriyle kapandı; yine de Faz 0'a fiilen
> başlamadan kullanıcının "git" onayı beklenir (mevcut çalışma kuralı).

---

## 10. Sonraki Adım

Bu plan onaylanınca **Faz 0 iskeleti** kurulur: `core/interfaces/*` (tüm ABC'ler),
`core/types/*`, `config/*` (bölünmüş), ve tüm ağacın boş-gövdeli stub'ları —
çalışan `pytest` + temiz `mypy` ile. Tek satır iş-mantığı yok; sadece sözleşme.
