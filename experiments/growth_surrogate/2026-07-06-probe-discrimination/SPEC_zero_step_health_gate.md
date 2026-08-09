# SPEC — sıfır/eksik-adımlı probe'u sağlık kapısında sert eleme

**Tarih:** 2026-08-09
**Statü:** Faz 1 (bkz. `docs/plans/2026-08-04-ilk-buyuyen-model-kosusu-kurtarma-plani.md`) —
G5 bulgu **D**'nin düzeltmesi. Düzeltme sırası: B (yapıldı, `[HOTFIX
2026-08-03]`, `evolutionai/growth/growth_controller.py:404-434`) → **D (bu
SPEC)** → A (VRAM 1,8×, ayrı SPEC) → E/F/G.
**Kaynak kanıt:**
`experiments/growth_tournament/2026-07-30-live-tournament/findings_2026-08-03_g5_first_run.md`
bölüm D + `runs/kosu-a-2026-08-04-frozen-base/` adli kaydı (kapılar
`~0.0001`-`~0.0012` seviyesinde takılı kaldı, sağlık kapısı bunu hiç
yakalamadı).

---

## 0. Bu ne DEĞİL

- `evolutionai/`'a dokunmuyor.
- Yeni bir `BROKEN_FLAGS` üyesi eklemiyor. Mevcut `dead_gradient` bayrağının
  **zaten** "adaya hiç gradyan ulaşmadı" anlamına geldiği doğrulandı
  (docstring, satır ~278-282); zaten `HARD_BROKEN_FLAGS` içinde. Yeni isim
  gerektirmiyor, `campaign_schema.py`'deki `TargetSpec` sabit listesini
  (`"broken.dead_gradient"`, satır 149) bozmuyor.
- **Geriye dönük yeniden işleme YOK.** `experiments/growth_surrogate/**/results/*.jsonl`
  içindeki daha önce yazılmış satırların `broken.*` bayrakları
  DEĞİŞMEZ (o dosyalar zaten hesaplanmış, statik). Bu düzeltme yalnız
  **bundan sonra çalışacak** `objective_broken()` çağrılarını etkiler. Bu
  CLAUDE.md'deki `rho` ölçümlerini (`outcome_blind_audit` vb.) geriye dönük
  bozmaz.
- `analyze_dataset.py`'ye dokunmuyor (tüketici, üretici değil).

## 1. Kanıt

G5 koşusunda (`runs/g5`, 2026-08-03) büyüme fazının 0. turunda OOM oldu,
`steps_run=0`. 50 adayın 50'si de böyle sıfır-adımlı prob'du. Sağlık kapısı
hepsini "temiz" saydı (`hard_broken: 0, quarantined: 0`) çünkü:

```python
# metrics.py:276-286 (mevcut)
raw_isl = tel.get("island_grad_rms_series")
isl = _finite(raw_isl)
if raw_isl:   # <-- BURASI: sıfır adımda raw_isl == [] (falsy) -> blok atlanır
    if _has_nonfinite(raw_isl):
        pass
    elif not isl or median(isl) <= thr.dead_grad_floor:
        flags["dead_gradient"] = True
```

`elif not isl` satırı zaten "boş seri = ölü" diyor — ama dış `if raw_isl:`
kapısı `raw_isl == []` durumunda bu satıra hiç ulaşılmasını engelliyor. Yani
mantık doğru yazılmış, sadece yanlış bir dış kapı arkasında.

Ayrı bir kanıt daha: `runs/kosu-a-2026-08-04-frozen-base/` koşusunda gate
değerleri `~0.0001`-`~0.0012` (terminal `1.0`'ın çok altında) kalmasına
rağmen aynı sağlık kapısı bunları eleyemedi — bu SPEC'in kapsamadığı ayrı
bir eksiklik olan gate-terminal kontrolü (`docs/plans/2026-08-04-...md`
§4'ün konusu, Faz 2), ama semptomu aynı ailede: **kapı, eksik/yetersiz
eğitimi "temiz" olarak etiketliyor.**

## 2. Gerekli değişiklik

`experiments/growth_surrogate/2026-07-06-probe-discrimination/code/metrics.py`,
`objective_broken()` içinde, iki bağımsız katman:

**2a. Doğrudan kontrol (birincil, en güvenilir sinyal).** `tel["steps"]`
(istenen adım, `live_probe.py:373`) ile `tel["steps_run"]`/`tel["steps_completed"]`
(gerçekleşen, aynı dosya satır 411) zaten dolduruluyor. İkisi de mevcutsa ve
`steps_run < steps` ise `dead_gradient = True`. Bu, gradyan serisinin
kendisinde bir hata olsa bile (örn. kısmi doldurulmuş ama yanıltıcı bir
seri) probu tek başına eler.

**2b. Var olan dış kapı hatasını düzelt (ikincil, savunma katmanı).**
`if raw_isl:` dış kapısını kaldır / `not raw_isl` durumunu da
`elif not isl` dalına düşecek şekilde yeniden yaz — yani boş seri artık
atlanmıyor, "ölü" olarak değerlendiriliyor. `_has_nonfinite(raw_isl)`
istisnası (patlamış gradyan = diverge, ölüm değil) korunmalı; bu istisna
zaten yalnız `raw_isl` doluyken anlamlı, boş listede `_has_nonfinite([])`
zaten `False` döner, yani davranış değişmez.

**Neden ikisi birden:** 2a doğrudan ve okunması en kolay sinyal ama
`tel["steps"]` alanı yalnız `live_probe.py` üretiminde var — `metrics.py`'nin
diğer ~15 çağıranı (`accept_*.py`, `post_integration_runner.py`, vb.)
bu alanı her zaman doldurmayabilir. `tel.get("steps")` `None` dönerse 2a
sessizce atlanır (mevcut `row.get(field, default)` toleransı geleneğiyle
tutarlı), 2b her koşulda çalışır ve tek başına da G5'teki vakayı yakalar.

## 3. Testler (yeni, `test_metrics.py` — bu dosya şu an YOK, oluşturulacak)

- `test_zero_steps_run_flags_dead_gradient`: `steps=50, steps_run=0,
  island_grad_rms_series=[]` → `dead_gradient=True`, `hard_broken=True`.
- `test_partial_steps_run_flags_dead_gradient`: `steps=50, steps_run=12`
  (12/50 tamamlanmış) → `dead_gradient=True`.
- `test_missing_steps_field_falls_back_to_series_check`: `tel`'de `steps`
  yok, `island_grad_rms_series=[]` → yine `dead_gradient=True` (2b tek
  başına yakalıyor).
- `test_exploded_gradient_not_misread_as_dead` (regresyon): `steps=50,
  steps_run=50, island_grad_rms_series=[nan, nan, ...]` (patlamış, ölü
  değil) → `dead_gradient=False` (mevcut `_has_nonfinite` istisnası korunmalı).
- `test_healthy_full_probe_unaffected` (regresyon): `steps=50,
  steps_run=50`, sağlıklı seri → `dead_gradient=False`, önceki davranışla
  birebir aynı.
- Mevcut tüm `accept_*.py` kabul scriptleri değişmeden yeşil kalmalı
  (regresyon taraması — hiçbiri `steps`/`steps_run` alanlarını
  `objective_broken`'ı kırıcı biçimde doldurmuyor mu, kontrol edilmeli).

## 4. Kabul

- Yukarıdaki testler yeşil.
- G5'in kayıtlı sıfır-adımlı 50 adaylık verisi (`runs/g5/.../tournament_event_0000.jsonl`)
  yeniden `objective_broken()`'dan geçirilirse (offline replay, dosya
  değiştirilmez) artık 50/50 `hard_broken=True` vermeli.
- `experiments/growth_surrogate/` içindeki mevcut test/accept süiti
  (`pytest experiments/growth_surrogate/2026-07-06-probe-discrimination/code/
  -q -m "not gpu"`) kırmızıya düşmemeli.
