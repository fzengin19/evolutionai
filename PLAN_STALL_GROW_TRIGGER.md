# PLAN — Stall&Grow tetiği: "öğrenme yavaşladı + gradiyen canlı → Lego tak"

> Durum: **rev2 — dış eleştiri entegre edildi** (eleştiren ajansın kimliği
> metinden belirlenemez; maddeler 1-4 + küçüklerin tamamı kabul edildi,
> kullanıcı 22 Ağu'da tam revizyonu onayladı). Kod yazımı bu planın
> uygulanmasıyla başlar; **resume-v9 ayrı onay kutusudur** (§9).
> Kapsam: `experiments` şeridi (arm C kampanyası + Kosu A sürücüsü). Ana
> paket (`evolutionai/`) **hiç değişmiyor** — §5.0 ve §3.9 dokunulmaz.

---

## 0. Kullanıcı yasası (tek cümlelik kural)

Sistem her ölçüm aralığında **iki değere** bakar: **val loss iyileşme hızı**
ve **gradiyen sağlığı (grad RMS / CV)**.

- Öğrenme hızı belli **oranın** altına düşmüş **ve** gradiyen hâlâ canlıysa
  → model kapasitesini tüketti demektir → **sonraki Lego'yu tak (GROW)**.
- Öğrenme durmuş **ve** gradiyen de ölü/gürültülüyse → koşu kırık demektir
  → **HOLD**.
- Öğrenme devam ediyorsa → **bekle, eğitmeye devam**.
- Karar **son K ölçüme** bakarak verilir (K = 3): tek kötü ölçüm karar
  verdirmez — **HOLD ve GROW aynı ısrar disiplinine tabidir** (rev2).

---

## 1. Bugünkü durum (neden değişiklik gerekiyor)

v9 kampanyasının (scale 0.5) kanıtladıkları:

1. **Mevcut composite tetik gerçek platoda asla ateşlenemiyor.**
   `relative_slowdown_detector.py:456-465` `current <= 0` iken kesin red
   ediyor; `composite_loss_grad_trigger.py` son satırı
   `return fired and inner_fired`. Gerçek platoda ateşleme yapısal olarak
   imkânsız → sonsuz spin teşhisi kodda okunuyor, uydurma değil.
2. **Sonuç:** loss 4.588x'te düz plato + gradiyen canlı (grad_cv≈0.44,
   2 blok canlı) durumda sistem ne büyüyor ne duruyor.
3. **HOLD yarısı çalışıyor** (çalışma ağacındaki commit'lenmemiş fix):
   loss-only stall + sağlıksız gradiyen → HOLD. Temeli doğru; rev2 ile
   K-disiplinine bağlanıyor (§4).
4. v9 bugüne **1 Lego** taktı (tur 58); 2. takılma Path B crash'i yüzünden
   hiç gerçekleşmedi. Crash HEAD'de fix'li (`70db608`, `93d28be`) ama gerçek
   GPU'da hiç sınamadı.

**Offline replay (artefakt + deterministik test ile sabitlendi):**
yeni kural v9'un kendi round_log'u üzerinde oynatıldı
(`replay_stall_grow_trigger.py`; artefakt:
`runs/kosu_a_full_feature_scale05_v9/results/stall_grow_replay.json`,
fixture: `code/fixtures/v9_segment2_round_log.json`). Segment-2 diliminde
2. Lego **tur 306**'da takılırdı — eski kural 571'de ancak drop
+0.000012 ile zar zor ateşleyebildi, gerçek platoda hiç. Tüm-log
oynatımı (base fazı dâhil, segmentler sıfırdan): ateşlemeler 13 / 150 /
543. Kaba el simülasyonundaki "305" rakamı yerine bu artefakt
esastır; tur 306 fixture testiyle pinlidir (rev2).

---

## 2. Karar kuralı (tam tanım — rev2)

Her değerlendirme turunda (tur başına 1 ölçüm):

- `current_drop` = son `SMOOTHING=4` val-loss düşüşünün ortalaması
  (mevcut hesap, aynen)
- `reference` = segment referansı — **onaylı peak** (aşağıda §2.3)
- `grad_rms` = canlı blokların per-block grad RMS ortalaması (mevcut closure)
- `grad_cv`, `grad_live_blocks` (mevcut closure'lar)

### 2.1 Bayraklar (her tur)

```
stall   = reference > 0 ve (current_drop / reference) < STALL_RATIO
          (current_drop <= 0 RED DEĞİL, en güçlü stall kanıtıdır)

grad_canlılık_tabanı = max(1e-12, GRAD_RMS_REL_FLOOR_RATIO × segment_grad_rms_zirvesi)
grad_ok  = (grad_rms ölçülebilir ve finite) ve grad_rms >= grad_canlılık_tabanı
           ve grad_cv < GRAD_CV_MAX ve grad_live_blocks >= 1
```

Not (rev2, eleştiri madde 2): mutlak `1e-8` taban **kaldırıldı** — ölçülen
bant 5e-4..1.3e-3'in 3-4 mertebesi altında olduğu için fiilen no-op'tu.
Canlılık artık **göreli**: segmentin kendi grad-RMS zirvesinin %1'i
(sf_normuon RMS'i segment içinde düşürmediğinden sahte-"ölü" riski düşük;
gerçekten 100× çöken gradiyen ölü okunur → HOLD yolu — istenen semantik).
`grad_cv` bloklar-arası dengesizlik ölçüsüdür, canlılık değil; bu yüzden
taban ile cv AYRI koşullar.

### 2.2 Kayan pencere ve karar (son K=3 ölçüm)

Son 3 gözlemin `(stall, grad_ok)` sınıfları deque'de tutulur. Karar:

| Son 3 ölçüm | Anlamı | KARAR |
|---|---|---|
| 3× (stall ✓, grad_ok ✓) + guard'lar geçildi | kapasite doydu, gradiyen canlı | **GROW** |
| 3× (stall ✓, grad_ok ✗) | öğrenme durdu, gradiyen de ölü | **HOLD kanıtı** (`hold_streak>=STALL_K`) |
| karışık (1 veya 2 adet grad_ok) | gradiyen kanıtı eşik etrafında salınıyor | **bekle** (`gradient_evidence_mixed`) — yıkıcı hiçbir eylem yok |
| stall ✗ (en az bir) | hâlâ öğreniyor | bekle (`still_improving`) |

**Simetri (rev2, eleştiri madde 1):** HOLD da K=3 ardışık ister;
`nonpositive_streak>=2`'nin tek başına HOLD vurması **kaldırılır**.
`_growth_health_failed`, iç dedektörün streak'ini değil tetiğin yaydığı
`hold_streak`'ı okur. Tur-bazında matris tutarlıydı ama pencere-bazında
yarış vardı (grad_cv 0.44↔0.55 salınımında HOLD, GROW 3'e ulaşamadan
vurabilirdi); simetrik K yarışı kapatır. Bilinen davranış: hızlı
salınımda sistem bekler — güvenli tarafta, tur başına ~13 sn maliyeti
var, erken yıkım maliyeti yok. `grad=None` (ölçülemez) → `grad_ok ✗`
sayılır; 3 üst üste stall+None → HOLD (eski "None'da anında tut" yerine
tutarlı K disiplini; belgeleniyor).

### 2.3 Onaylı peak / referans (rev2, eleştiri madde 3)

Tek şanslı pencere referansı kalıcı şişirip `ratio<0.10`'u anlamsızca
kolaylaştırmasın diye:

- Segment açılışı: `reference` = **açılış ortalaması** (ilk SMOOTHING
  drop'un ortalaması — zaten tek-pencere değil, spike'a doğal dirençli);
  `confirmed=True`.
- Segment içi yükseltme: `current > reference` iken aday `pending`'e
  yazılır; **ardışık `REFERENCE_CONFIRM_WINDOWS=2` pencere** üst üste
  görürse referans olur (`confirmed=True`). Tek seferlik spike onay
  alamaz (sonraki pencereler normal seviyeye döner, pending sıfırlanır).
- `latest`'e denetlenebilirlik alanları: `reference_set_at_round`,
  `windows_since_reference`, `reference_confirmed`.
- Ateşleme ek koşulu: `reference_confirmed == True`.

### 2.4 Guard'lar

- `MIN_WINDOWS_IN_SEGMENT = 4`: segment açılmadan ateşleme yok.
- `NO_REF_GRACE_WINDOWS = 20`: onaylı pozitif referans 20 ölçüm boyunca
  hiç oluşmazsa stall sayılır (ölü Lego üstüne kapasite). **Rev2
  kırmızı-bayrak:** grace yoluyla ateşleme ayrı reason_code
  (`no_reference_grace_fire`) + event kaydına `grace_fired=true`
  bayrağı taşır; ilk grace-ateşlemesi insan gözünde işaretlenmek ZORUNDA
  (§7 izleme maddesi). Regression gate + rollback tek savunma DEĞİL,
  son savunma olarak belgelendi.
- `note_growth_event` her commit'te: deque, iki streak, grad-RMS zirvesi,
  pending/reference, **grace sayacı** sıfırlanır (hepsi segment-scoped;
  grace sıfırlanması testle pinlenir — rev2).

### 2.5 Sabitler (kampanya modülünde, spec'e GİRMEZ — fingerprint
değişmez, v9 resume'u temiz kalır)

| Sabit | Değer | Gerekçe |
|---|---|---|
| `STALL_K` | 3 | kullanıcının "son 3 ölçüm"ü; GROW ve HOLD ortak |
| `STALL_RATIO` | 0.10 | replay (artefakt): segment-2'de tur 306'da ateşler; "iyileşme zirveye göre 10 kat yavaşladı" |
| `GRAD_RMS_REL_FLOOR_RATIO` | 0.01 | göreli canlılık tabanı (mutlak no-op sabiti kaldırıldı) |
| `GRAD_CV_MAX` | 0.5 | mevcut `DEFAULT_GRAD_CV_MAX` — tek kaynak |
| `MIN_WINDOWS_IN_SEGMENT` | 4 | 2×SMOOTHING ile uyumlu minimum kanıt |
| `NO_REF_GRACE_WINDOWS` | 20 | gate açılışı ~23 tur; sonrası 20 ölçüm cömert |
| `REFERENCE_CONFIRM_WINDOWS` | 2 | tek-pencere spike'a karşı (rev2) |

---

## 3. Kod değişikliği (nereye, ne)

### 3.1 YENİ dosyalar
`experiments/growth_tournament/2026-07-30-live-tournament/code/stall_grow_trigger.py`

- `StallGrowTrigger(SaturationDetector)` — **ABC türetmesi açık**
  (composite ile aynı tutarlılık; rev2). Duck-type değil.
- İç `RelativeSlowdownDetector`'ı sarmalar; drop muhasebesi, closure'lar
  içeridekiyle AYNI. Karar cümlesi §2.1–2.4.
- `latest` şeması mevcut round_log alanlarını korur + yenileri:
  `hold_streak`, `grow_streak`, `grad_rms`, `grad_rms_floor_effective`,
  `reference_set_at_round`, `windows_since_reference`,
  `reference_confirmed`, `grace_armed`.
- `natural`, `last_trigger`, `note_growth_event`, `should_grow` yüzeyi
  RoundLogger ile uyumlu.

`experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/replay_stall_grow_trigger.py`

- round_log.jsonl yolunu alır, kuralı oynatır, ateşleme turunu JSON
  basar. Çıktı artefaktı ilgili run'ın `results/` altına yazılır
  (`stall_grow_replay.json`).

### 3.2 DEĞİŞEN bağlantılar
- `run_full_feature_campaign.py`: `_wrap_natural()` artık
  `StallGrowTrigger` kurar; `grad_rms_fn` closure'sı aynen taşınır.
  `COMPOSITE_*` sabitleri legacy notuyla durur (silinmez).
- `run_kosu_a.py` (tournament kodu, çekirdek değil):
  - `_growth_health_failed()` → tetiğin `latest["hold_streak"] >= STALL_K`
    alanını okur (eski `nonpositive_streak>=2` kuralı emekli).
  - durum çıktısına `admission_policy` alanı ("stall_grow_k3_r10_v1")
    — rejim değişikliği run kimliğine yazılır (rev2; v9 böylece
    tek-politikalı A/B kolu olmaktan çıkar, findings'te "v9 = mekanizma
    koşusu" olarak sabitlenir).
- `round_logger.py`: `_REASON_CODE_TABLE`'a yeni ön-ekler:
  `gradient_evidence_mixed`, `warming_up`, `no_reference_yet`,
  `no_reference_grace_fire`.

### 3.3 DOKUNULMAYANLAR
- Çalışma ağacındaki mevcut HOLD fix'inin TESTİ güncellenir (kural
  K-simetrik oluyor) ama fix'in ruhu korunur: sağlıklı gradiyen + plato
  asla HOLD değildir.
- `RelativeSlowdownDetector` çekirdeği, turnuva, rollback, Path B
  fix'leri — değişmez. `evolutionai/` — sıfır dokunuş.

---

## 4. Sıralama/yarış kanıtı (rev2)

Eski korku: HOLD(2) < GROW(3) → HOLD önce vurur. Rev2 ile:

- HOLD: 3 üst üste `(stall ∧ ¬grad_ok)`; GROW: 3 üst üste
  `(stall ∧ grad_ok)`; karışık pencere → ikisi de sıfırlanmaz, karar
  çıkmaz (`gradient_evidence_mixed`), koşu eğitir.
- grad_cv eşiğin etrafında salınsa bile HOLD'un GROW'dan önce vurma
  yolu kapalı: her iki karar da aynı pencere uzunluğu ve AYRIk kanıt
  sınıfları ister (3×sağlıklı ≠ 3×sağlıksız; ortada kalan → bekleme).
- Test bu senaryoyu pinner: 8 stall penceresi boyunca grad_cv
  0.44/0.55 alterne → ne HOLD ne GROW, reason `gradient_evidence_mixed`.

---

## 5. Test planı (test ÖNCE)

1. **Unit — `test_stall_grow_trigger.py`:**
   - oran 0.10 altına 1 ve 2 ölçüm → bekle; 3. → fire.
   - `current_drop < 0` iken fire EDER (eski red davranışının tersi —
     ana regresyon testi).
   - fire blokları: grad_cv ≥ 0.5; göreli taban altı grad_rms
     (segment zirvesinin %1'i altı); live_blocks=0.
   - **yarış/salınım testi** (§4): alterne cv → mixed, HOLD yok, GROW yok.
   - **HOLD yolu:** 3 üst üste stall+sağlıksız → `hold_streak=3`.
   - **referans onayı:** tek spike pending'de kalır, referans olamaz;
     2 ardışık onaylanır; açılış ortalaması confirmed doğar.
   - **grace:** 20 ölçüm referanssız → grace-fire, ayrı reason_code;
     `note_growth_event` sonrası grace sayacı sıfır.
   - göreli taban: segment grad-RMS zirvesi değişince efektif taban
     güncellenir.
   - `latest` şema alanları mevcut round_log kolonlarıyla birebir.
2. **Deterministik replay testi (rev2):** v9 round_log'undan kırpılmış
   fixture (seg-2 dilimi) + `replay_stall_grow_trigger.py` import'u →
   fire turi fixture içinde sabit indeks. "Kanıt, test değil" statüsünden
   çıkıp kalıcı regresyon olur. Artefakt:
   `runs/kosu_a_full_feature_scale05_v9/results/stall_grow_replay.json`.
3. **Wiring/driver testleri:**
   - `_wrap_natural` `StallGrowTrigger` döner; RoundLogger satırları yeni
     reason_code'ları taşır.
   - `_growth_health_failed` zinciri: `RoundLogger → trigger.natural.latest`
     üzerinden doğru `hold_streak`'i bulur (eleştirinin istediği test).
   - durum çıktısında `admission_policy="stall_grow_k3_r10_v1"`.
   - eski HOLD-fix testi K-simetrik kuralla güncellenir.
4. **Regresyon:** `test_run_kosu_a.py`, `test_campaign_launcher.py`,
   `test_on_degraded_callback.py`, `test_random_legos_robustness.py` yeşil.
5. **GPU doğrulama (resume sonrası):** (a) plato sürerse stall×3 → 2. Lego
   turnuvası (Path B fix'inin ilk gerçek GPU sınavı) ya da (b) loss
   iniyorsa `still_improving`. İlk 3 ateşleme adayının turnuva kaydı tek
   tek okunur; grace-fire görülürse kırmızı bayrak.

---

## 6. Commit sırası (atomik, farklı dizin = farklı commit)

1. `fix: HOLD must consult gradient health, not loss alone`
   — çalışma ağacı fix'i + güncel test (K-simetrik şema için zemin).
2. `feat: StallGrowTrigger — K=3 symmetric stall admission with
   confirmed-reference and relative gradient floor`
   — yeni modül + unit testler + replay aracı + fixture testi.
3. `wiring: arm C campaign uses StallGrowTrigger; admission_policy in
   run status`
   — `_wrap_natural`, `_growth_health_failed`, reason-code ön-ekleri,
   wiring testleri.
4. (koşu sonrası) v9 sonuç notu + findings sabitlemesi:
   "v9 = mekanizma koşusu".

İngilizce düz mesaj stili, Sisyphus footer; push yok.

---

## 7. Yürütme protokolü (commit'ler onaylıysa)

1. Commit 1–3 + tüm testler yeşil.
2. **[ONAY KUTUSU] v9 resume** (yeni run-dir DEĞİL — 634 tur + takılı
   Lego korunur; `admission_policy` alanı rejim değişikliğini kaydeder).
3. İzleme: ilk stall×3 anı, turnuva başlangıcı, 2. Lego commit'i,
   `grad_cv`/`grad_rms`/efektif taban sağlığı; **grace-fire var mı?**
4. 2. Lego commit'lenirse 3. Lego aynı kuralla otomatik gelir —
   "tak tak tak" döngüsü.

---

## 8. Riskler / açık noktalar (rev2)

- **Erken doyma yanılsaması:** STALL_RATIO=0.10 göreli yavaşlamayı
  erken görebilir. Kullanıcı yasası bunu bilerek seçiyor; kaliteyi
  turnuva + regression gate (0.002 margin, rollback) korur.
- **Karışık kanıt beklemesi:** cv salınımında sistem büyümez de
  durmaz da — belgelenmiş güvenli bekleme; tur başına ~13 sn.
- **Grace ile yığılma:** kırmızı-bayrak + ayrı reason_code +
  insan-izleme maddesiyle azaltıldı; rollback son savunma.
- **Gürültü sahte-ateşleme:** deterministik evaluator + K=3 + min-pencere
  + onaylı referans ile dört katman.
- v9'un 1. Lego turnuvası "budget_expired" ile kısmi kademeden
  commit'lenmişti — mevcut davranış, dokunulmadı; tekrarlarsa ayrı konu.

---

## 9. Onay

- [x] Kural matrisi (§2) — onaylandı, rev2 düzeltmeleriyle (22 Ağu)
- [x] Sabitler (§2.5) — onaylandı, rev2 düzeltmeleriyle (22 Ağu)
- [ ] Resume-v9 (yeni run değil) — **bekliyor**

Sonraki adım: commit 1–3 (kod + testler). Resume ancak son kutu
onayıyla.
