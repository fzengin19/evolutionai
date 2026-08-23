# PLAN_SCALE1_DATA_LINE.md — kapsamli inceleme raporu

> Tarih: 2026-08-23. Sadece ANALIZ; hicbir kod/plan dosyasi degistirilmedi.
> Kanit tabani: calisan kodun kendisi + `runs/kosu_a_full_feature_scale05_v10`
> kosusunun CANLI artefaktlari (879 tur, 6 commit, 300 aday satiri, 300
> full_features satiri). Not: o kosu su an HALA CALISIYOR (event 6 dosyasi
> 19:08'de acilmis ve bos) — hicbir seyine dokunulmadi.
>
> Ozet hukum: **plan mimari olarak dogru yerde duruyor, ama uzerine kurulacagi
> "kanitlanmis makine"nin olctugum gercek durumu, planin varsaydigi durum
> DEGIL.** Su an hattan cikan 112 tahminci-uygun ozellikten yalnizca **28
> tanesi gercekten degisiyor**; 38'i her satirda NULL, 46'si sabit. Ustelik
> seri zinciri (yani bu hattin butun varlik sebebi) satirlara HIC yazilmiyor.
> Plan bu haliyle uygulanirsa, eski paralel-ada veri setinin yerine gecen
> degil, ondan daha dar bir veri seti toplariz.

---

## 0. Kullanicinin yeni istegi plana nasil oturuyor

Istenen: *"10 kere model buyuduktesonra duracak, o modeli ve verisini
kaydedecek, sonra 2. tura gececek"*.

Planda bunun **hicbir karsiligi yok**. Plan §6.4 acikca "sonsuz TEK zincir"
diyor ve §9'da tek-zincir korelasyonunu (n_eff < satir sayisi) "ertelenmis
risk" olarak isaretliyor. Kullanicinin istedigi cok-turlu tasarim tam olarak
o riskin cozumu; yani istek plani zayiflatmiyor, **planin kendi en buyuk
kabul edilmis zafiyetini kapatiyor**. Ama bu, plana eklenmesi gereken yeni
bir katman: §8'e yeni bir faz, §5'e yeni bir anahtar, §11'e yeni kararlar.
Detay: bkz. **Bolum 4**.

---

## 1. Once rakamlar: "36 ham veri -> ~100 ozellik" hatti gercekte ne uretiyor

Kayit defteri (`feature_registry.py`, `growth_predictor_features_4`):

| olcut | sayi |
|---|---|
| kayitli benzersiz alan adi | **136** |
| tahminci-uygun (predictor_eligible) benzersiz | **112** |
| depolama-only ham seri | 10 |
| kimlik/secim (bilerek disarida) | 6 |
| `origin=measured` benzersiz | 21 |
| `origin=derived` benzersiz | 61 |
| `origin=metadata` benzersiz | 54 |

Yani "~100 ozellik" hedefi kagit uzerinde var (112). Ama **canli kosuda**
(300 `full_features` satiri, 6 turnuva):

| durum | eligible alan sayisi |
|---|---|
| 300/300 satirda **NULL** | **38** |
| tek bir degere sahip (**sabit**, varyans 0) | **46** |
| adaydan adaya gercekten **degisen** | **28** |

Bir tahminci icin kullanilabilir sinyal **28 alan**. Geri kalan 84'un 38'i
hic olculmuyor, 46'si ise "event boyunca sabit" (bunlarin cogu `base_context.*`
ve bir sonraki bolumde gorulecegi gibi zaten YANLIS sabit).

Kanit: `runs/kosu_a_full_feature_scale05_v10/results/tournament_event_*.jsonl`,
`row_kind == "full_features"` satirlari uzerinde tam sayim yapildi.

---

## 2. KRITIK bulgular (hat baslamadan cozulmezse veri deger kaybeder)

### K1 — Seri zincir durumu satirlara HIC yazilmiyor (en agir bulgu)

`base_context.*` ailesi (112 eligible alanin **40'i**) kosunun basindaki
degerlerde **DONMUS**. 6 commit boyunca degismedi:

| alan | 6 event boyunca deger | gercek |
|---|---|---|
| `base_context.base_param_count` | 2.215.498 (hep ayni) | ag 1 bloktan 7 bloga cikti |
| `base_context.resolved_arch.n_layers` | **1** (hep ayni) | event 5'te 6 lego dokulmustu |
| `base_context.base_step` | **0** (hep ayni) | 879. turda bile 0 |
| `base_context.base_tokens` | spec sabiti | tuketilen token degil |

Kok neden (uc ayri kusur):
- `run_full_feature_campaign.py:687` — `base_param_count`,
  `driver.base_spec.expected_param_count`'tan okunuyor; `base_spec` commit
  sonrasi guncellenmiyor.
- `run_full_feature_campaign.py:696-720` — `live_step` icin denenen tum
  yedekler bosa dusuyor (son care `round_log.jsonl`'da `step` anahtari
  ariyor; o dosyada boyle bir alan yok, `round_index_global` var).
- `base_tokens` zaten `spec.base_tokens_target` yani bir KONFIG sabiti.

Sonuc: bir aday satirina bakip **"bu aday zincirin 1. adiminda mi 6.
adiminda mi olculdu"** sorusu cevaplanamiyor. Bu hattin eski paralel-ada
hattindan tek farki buydu. Planin §4.2'deki `context_snapshot.py` bunu
EVENT satirinda cozer ama **aday satirindaki 40 alan hala cop kalir** —
plan bu 40 alani duzeltecegini hicbir yerde soylemiyor.

### K2 — `scale=0.5` run_ctx saglayicisinda SABIT KODLU

`run_full_feature_campaign.py:652,655` — `resolve_scale(0.5)` ve
`scale_path_id(0.5)`; `:751` — `_safe_get(spec, "base_scale", 0.5)`.
Bu makine scale_1 hatti icin oldugu gibi kullanilirsa `scale_path_id`,
`validation_status` ve `base_context.scale` yanlis olur. Plan §4.1
"kampanyanin kurdugu gibi kur" diyor; oyle kurulursa scale_1 verisi
kendini scale_0.5 sanar.

### K3 — 38 alanin NULL olma sebepleri (ve hangileri UCUZ duzeltilir)

| aile | NULL alan | kok neden | duzeltme maliyeti |
|---|---|---|---|
| `gate_summary.*` (7) + `probe.gate_value_series` | prob sadece TEK skaler gate degeri okuyor (`live_probe.py:370`), seri tutmuyor | **upstream** (probe) |
| `optimizer_distance_summary.*` (8) + `xz_rel_dist_series`, `optimizer_lr_series` | prob bu serileri hic uretmiyor | **upstream** (probe) |
| `layer_grad_summary.*` (5) + `island_layer_grad_rms_series` | prob ada uzerinde tek toplu `_grad_rms` hesapliyor, katman bazli degil | **upstream** (probe) |
| maliyet-normalize 6 alan (`*_per_mparam`, `_per_second`, `_per_gb_vram`, `_per_optimizer_mb`) | `metrics._cost_normalized` **`tel["cost"]`**'u okuyor; tarif ise maliyeti `candidate_ctx["cost"]` ile veriyor (`tournament_recipe.py:847`). `tel`'de `cost` anahtari hic yok | **UCUZ — deney seridinde 1 satir** |
| `candidate_genome.lego_param_frac` | `full_feature_row.py:288` kisa anahtar `bc.get("base_param_count")` ariyor; saglayici sozlugu **noktali** anahtarla kuruyor (`"base_context.base_param_count"`, `run_full_feature_campaign.py:752`) | **UCUZ — 1 satir** |
| `base_context.saturation_summary.value` | saglayici `trigger.natural.latest()["ratio"]` bekliyor; StallGrowTrigger farkli sekil veriyor. Oysa `ratio` her turda `round_log.jsonl`'da mevcut | **UCUZ** |
| `anchor_observation.*` (4) | 6 commit'e ragmen hicbir event'te pre/post cifti uretilmemis | arastirilmali |
| `cost.step_time`, `optimizer_state_bytes`, `flops_per_token`, `tokens_to_target_improvement` | hic olculmuyor (step_time bilerek, dokumante) | orta |
| `selection_context.*` (6) | bilerek NULL (Faz-3 kapisi) | tasarim |

**Onemli:** maliyet-normalize 6 alan ve `lego_param_frac` = CLAUDE.md'nin
kompozit skorundaki (`z(per_mparam) + ...`) ana terimlerdir. Bugun hepsi
NULL. Yani plan bu haliyle koşarsa, projenin kendi kayitli secim
metriklerinin bir kismi **olculemez** kalir. Bu ikisi upstream'e dokunmadan
duzelir; §4.3'un "4 kalici NULL aile" listesi bu yuzden EKSIK ve fazla
iyimser (gercekte 9 grup NULL, 3'u ucuz).

### K4 — `cost.peak_vram` aday bazli DEGIL, event bazli; ustelik birimi yanlis

`tournament_recipe._measure_cost()` (`:470-494`) her aday icin cagriliyor
ama okudugu sey `torch.cuda.max_memory_allocated()` — event basinda bir kez
sifirlanan (`:595`) KURESEL tepe. Kanit: event 0'daki 50 satirin hepsinde
ayni deger, 1.698.171.392, ve bu deger event ozetinin `peak_vram_bytes`
alanina esit. Yani aday-basi bir maliyet ozelligi gibi duran alan aslinda
event sabiti. Ayrica kayit defteri birimi "gigabytes" diyor, deger BYTE;
`loss_improvement_per_gb_vram` acildiginda 1e9 kat sapar.

### K5 — Merdiven planin anlattigi yerde daralmiyor; N400 basamagi HIC KOSMADI

`tournament_recipe.py:665` ve `:759` okundugunda semantik su:
`rung_plan[i] = (rung i'den SONRA tutulacak sayi, rung i'deki adim sayisi)`
ve `rung_plan[0][0]` ayni zamanda baslangic kohortunun boyu. Varsayilan
`((50,50),(10,125),(3,400))` bu yuzden sunu yapar:

```
50 aday @ 50 adim  -> 50 tut -> 50 aday @ 125 adim -> 10 tut -> 10 aday @ 400 adim
```

Planin §1'de "kanitlandi" dedigi `(50@N50) -> (10@N125) -> (3@N400)` **degil**.
Olculen `rungs_actually_run` degerleri:

| event | kosan | degraded | sure |
|---|---|---|---|
| 0 | [50, 43, **0**] | True (butce) | 1802 s |
| 1 | [50, 1, 1] | False | 857 s |
| 2 | [50, 29, **0**] | True | 1831 s |
| 3 | [50, 23, **0**] | True | 1835 s |
| 4 | [50, 29, **0**] | True | 1822 s |
| 5 | [50, 23, **0**] | True | 1805 s |

- **6 event'in 5'inde N400 basamagi hic calismadi.** Calisan tek event
  (1) sadece 49 aday sert-kirildigi icin oraya ulasti.
- Kazanan, 5 event'te **kismen problanmis** bir N125 basamagindan secildi.
- Maliyet: hedeflenen 4.950 aday-adimi yerine **12.750 aday-adimi** (2,6x).

Bu, planin "butce biraz dar, 5400 s'e cikaralim" (§11-Q3) tesihisini
gecersiz kilar: 5400 s bile yetmez. Gercek secenekler Bolum 5'te.

Iyi haber: bu semantik veri acisindan **daha zengin** — 10 degil 50 aday
N125 etiketi aliyor. Yani duzeltme "merdiveni kis" degil, "butceyi gercege
gore ver" olmali.

### K6 — degraded, istisna degil KURAL (6/6 event `degraded=True` veya butce asimi)

Plan §9 bunu "risk" satirinda tutuyor. Olcum: event'lerin %83'u butce
asimiyla degraded. Izleme alarmi "trailing 5 event'te degraded > %50"
(§7.4) bugunku davranista **ilk gunden calar**.

---

## 3. YUKSEK oncelikli bulgular

### K7 — Aday tohumu zincire bagli degil; turlar birbirinin kopyasi olur

`run_kosu_a.py:3547`: `candidate_seed = spec.tournament_candidate_seed + event_index`.
Ayni spec ile baslatilan 2. tur, 1. turun event 0'indaki **AYNI 50 adayi**
uretir. Cok-turlu tasarimda `tournament_candidate_seed` tur indeksine
bagli olmak ZORUNDA (or. `chain_index * 10_000`).

Ayrica tek kosu icinde bile tekrar var: 300 satirda **253 benzersiz** mimari,
38 isim birden fazla kez cikmis (~%16 tekrar). Bu illa kotu degil (ayni genom,
farkli zincir durumu = baglam etkisini olcer) ama **etkin ornek sayisi satir
sayisindan dusuk**; raporlarken durust olunmali.

### K8 — Sonsuz tek zincir yerine "10 buyume = 1 tur" mimarisi (kullanici istegi)

Eklenmesi gerekenler:

1. **`chain_index`** her satirin (candidates / events / late_labels) birinci
   sinif anahtari olmali; ledger'da `(chain_index, event_uid, candidate_idx)`
   uclusu birincil anahtar.
2. **Durma kriteri semantigi:** `growth_events=10` calisir AMA
   `run_kosu_a.py:3998` **event log GIRDISINI** sayar, commit'i degil. Bir
   rollback olursa 10 event ≠ 10 lego. Kullanici "10 kere buyusun" dediyse
   commit sayisi esas alinmali; aksi halde bazi turlar 9 lego ile biter.
3. **Tur sonu arsivi:** son `run_state`, `event_log`, `round_log`, ledger
   dilimi ve bir `chain_summary` satiri (kac lego, son val_loss, toplam
   token, toplam sure, rollback var mi) tek bir dizine muhurlenmeli
   (sha256 ile).
4. **Her turun tabani nereden geliyor?** Iki secenek, karar gerekiyor:
   - (A) **Tek taban, tum turlarda paylasilan** — tabani bir kez egit,
     `base_closing.pt`'yi her tur dizinine kopyala. Turlar arasi
     karsilastirma gecerli olur (ayni baslangic), taban maliyeti 1x.
     **Onerilen.**
   - (B) Her tur kendi tabanini bastan egitir — turlar tam bagimsiz olur
     ama taban maliyeti 10x ve zincirler arasi fark tabandan mi buyumeden
     mi geldigi ayirt edilemez.
   Not: taban fazi **resume edilemez** (K9); (A) bu riski de 1'e indirir.
5. **Veri (korpus) politikasi:** her tur ayni token dilimini mi gorsun
   (eslesmis karsilastirma, CRN mantigi) yoksa farkli dilim mi (bagimsiz
   ornek)? 19,98B token / ~1,64M token-per-tur = ~12.200 tur/gecis, yani
   10 zincir x ~1.500 tur = 15.000 tur -> **tek gecis biter, ikinci gecise
   sarkar**. Bu bilincli secilmeli, kazara olmamali.
6. **Tur seviyesinde tohum matrisi:** aday tohumu (K7), CRN tohumu ve
   torch global tohumu ayri ayri tur indeksinden turetilmeli ve satira
   yazilmali.

### K9 — Taban fazi resume edilemez

`run_kosu_a_scale1_debug.py` dokumantasyonu acik: ilk commit oncesi bir
kill, taban fazini sifirdan baslatir. Q2'de onerilen ~178M token'lik taban
(scale_1'de ~109 tur, ~1,4 sa) her tur icin tekrar odenirse ve arada bir
kill olursa maliyet katlanir. K8-(A) bunu cozer.

### K10 — Depolama tahmini ~7 kat dusuk

Plan §7.1: "≤450 MB/gun". Olculen: v10, 879 turda (5,8 sa) `debug_ckpt_round_interval=10`
ile **93 adet** `run_state` yazdi = **2,3 GB**, ve hicbiri silinmedi (rotasyon yok).
scale_1'de dosya ~75-90 MB, tur ~45 s varsayimiyla, interval 50'de:
gunde ~1.900 tur -> ~38 periyodik ckpt x 85 MB ≈ **3,2 GB/gun** + buyume-siniri
ckpt'leri. 10 turluk bir kampanya kolayca **50-100 GB** eder (198 GB bos).
Bir **saklama politikasi** (son K periyodik + tum buyume-siniri) plana
girmeli; su an yok.

### K11 — Ledger `experiments/**/results/` altinda GIT'E girer

`.gitignore` yalniz `runs/` ve `experiments/**/results/*.npz` disliyor.
Planin §2.1'deki `results/store/` surekli buyuyen JSONL'lerle **commit
edilir**. Bu depoda daha once "oversized artifact" temizligi yapilmis
(9525cff). Ya ignore kurali eklenmeli ya da store depo disina alinmali
(Q5 bu yuzden onemsiz degil, kritik).

### K12 — CLAUDE.md'nin zorunlu tuttugu `analyze_dataset.py` bu veriyi OKUYAMAZ

- Script `results/scale_1/dataset.jsonl` bekliyor ve satirlarda **duz bir
  `features` sozlugu** + `cohort` + `generation` + `generator_metadata`
  ariyor (`analyze_dataset.py:23,47-60`).
- Yeni satirlar ise **noktali** anahtarlar (`features.late_slope`) ve
  `row_kind` kullaniyor. Sema uyusmuyor.
- Ustelik: `dataset.jsonl` **bu makinede artik hicbir yerde yok** (tum
  `/home` tarandi). Tarihsel scale_1 / scale_5 / scale_10 veri setleri
  agactan dusmus durumda.

Iki sonuc: (1) yeni hat "eski setin temiz ikamesi" degil, **elimizdeki tek
set** olacak — bu, plan §1'in cercevesini degistirir; (2) plan
`analyze_dataset.py`'den **hic bahsetmiyor**; CLAUDE.md ise "once onu
calistir, eksik varsa ONA ekle" diyor. Plana bir adaptor (veya scriptin
genisletilmesi) maddesi girmeli.

---

## 4. ORTA seviye bulgular

### K13 — `opt_xz_rel_dist` uretimde henuz gorulmemis
Kampanyanin shadow kapanisi bu metrigi hesapliyor
(`run_full_feature_campaign.py:1123`) ama v10'un `round_log` shadow
sozlugunde YOK (sadece `block_param_counts`, `grad_rms_per_block`,
`residual_proj_norms`). Metrik bugun (492aa54) eklendi. Planin §6.3
varsayimi dogrulanmadan hat baslatilmamali — Faz C kontrol listesine gir.

### K14 — Isimlendirme kapisi iddialari (C2/C3) yanlis
`scripts/check_naming.py:22-33` — **`experiments/` taranmiyor**. Yani C2'nin
"lint tum taranan dosyalara uygulanir" gerekcesi yeni hat icin gecersiz;
kural el ile korunmali. Ayrica agac su an zaten **kirmizi**: 751 dosyada
5.344 ihlal. §8 Faz-B'nin "naming lint temiz" kapisi bu haliyle
gecilemez — **sadece yeni dosyalar** kapsaminda tanimlanmali.
(Kucuk ironi: `PLAN_SCALE1_DATA_LINE.md`'nin kendisi 3 ihlal veriyor —
satir 23 `inline`, satir 31 `_v1`, satir 52 `final`.)

### K15 — "Sifir upstream duzenleme" (C1) ile K3'un ucuz duzeltmeleri celisiyor
K3'teki uc ucuz duzeltme `full_feature_row.py` ve
`run_full_feature_campaign.py` icinde. Plan §2.3 bu iki dosyayi da
DOKUNULMAZ listesine koyuyor. O zaman tek yol: bu iki dosyayi yeni dizine
**kopyalayip kopyayi duzeltmek**. Plan bunu acikca yazmali; yazmazsa hat
38 NULL alani miras alir. (Bu, CLAUDE.md'nin "mevcut altyapiyi genislet,
paralel mekanizma icat etme" kuralina da uygun: kopyala + duzelt, sifirdan
yazma.)

### K16 — Etiket ufku durustce yazilmali
`raw_drops_per_rung` bir PROB-ANI etiketi. Gercek dagitim degeri sadece
`late_labels` ile geliyor ve tur basina **10 gec etiket** vs **500 aday
satiri** olacak. "Ne eklemeli" sorusunun etkin n'i aday sayisi degil,
**event sayisi**dir. Plan §9'daki "effective-n honestly" ifadesi bir
sayiyla somutlanmali.

### K17 — Buyume kadansi scale_1'de bilinmiyor; tur uzunlugunu O belirliyor
v10 (scale 0.5): 7 ates / 879 tur; segment uzunluklari 109 / 125 / 159 /
199 / 149 / 124 tur — **artiyor**. scale_1'de segmentler daha uzun olursa
"10 buyume" cok daha uzun surer. Faz D en az **2 dogal ates** olcmeden tur
uzunlugu takvime baglanmamali.

### K18 — `run_status.json` guvenilmez (izleme icin kullanilamaz)
Su an canli kosuda dosya `{"phase":"base","round":0,"event_records":0,
"state":"running"}` diyor; oysa `event_log.jsonl`'da 6 girdi, `round_log`'da
879 satir var. §7.4 izlemesi bu dosyaya dayanamaz; `round_log.jsonl` +
`event_log.jsonl` son satirlari esas alinmali.

---

## 5. Maliyet modeli (planin §10'undaki bosluklari olculen sayilarla doldurdum)

Olculen birim maliyet (scale 0.5, v10):
- Butcesiz event 1: 857 s / (50x50 + 1x125 + 1x400 = 3.025 aday-adimi) = **0,283 s/aday-adimi**
- Butceli event 0: 1.802 s / 7.875 aday-adimi = **0,229 s/aday-adimi**
- Tur suresi (50 adim + val): segmentlere gore ortalama **18-29 s**

scale_1 icin olcek carpani (taban 2,2M -> 8,9M; sekans ayni) muhafazakar
**2,5x** alinirsa:

| kalem | scale_1 tahmini |
|---|---|
| tur suresi | ~45-70 s |
| event (mevcut merdiven semantigi, 12.750 aday-adimi) | **~2,2-2,7 sa** |
| event (planin sandigi merdiven, 4.950 aday-adimi) | ~0,9-1,0 sa |
| taban fazi (Q2-b, 178M token ≈ 109 tur) | ~1,4-2,1 sa |
| bir segment (~150 tur, K17'ye gore artabilir) | ~2-3 sa |
| **1 tur = 10 buyume** | **~45-55 sa (≈ 2 gun)** |
| 1 turun urettigi aday satiri | 500 |
| 1 turun urettigi gec etiket | 10 |
| 10 tur (5.000 satir) | **~3 hafta kesintisiz** |

Bu, **Q3 kararinin gercek cercevesi**: `tournament_budget_seconds` 1800 s
degil, ~10.000 s olmali (yoksa N400 asla kosmaz), ya da havuz 50'den 30'a
cekilmeli. Iki secenegi de somut yaziyorum:

- **Secenek 1 (etiket zengin, pahali):** havuz 50, merdiven aynen, butce
  ~10.800 s. Event basina 50 x N125 + 10 x N400 etiketi. Event ~2,5 sa.
- **Secenek 2 (yapilandirma ile ucuzlatma, upstream'e dokunmadan):**
  `tournament_rung_plan = ((50,50),(10,50),(3,125),(1,400))` -> problanan
  sayilar 50/50/10/3, toplam 7.450 aday-adimi (%42 tasarruf), N400
  gercekten kosar. Bedeli: ikinci basamak 50 adimi tekrarlar (bosa 2.500
  aday-adimi) ama N125'i 50 yerine 10 adaya daraltir — yani **etiket
  zenginligini feda eder**.
- **Secenek 3:** havuz 50 -> 32; merdiven ayni; butce ~7.000 s.

Tavsiyem: **Secenek 1**. Bu hattin urunu ETIKET; 50 adayin N125 etiketi,
CLAUDE.md'nin "scale_1'de ilk eleme 125 adima cekilmeli" olcumune de birebir
uyuyor.

---

## 6. Planin dogrulanmis / duzeltilmesi gereken iddialari

| plan iddiasi | durum |
|---|---|
| §3 scale_1 = 8.896.146 param, dim192/7 katman | **DOGRU** (`scale_profile.py:107-115`) |
| §6.4 korpus 19,98B token, ~12.180 tur/gecis | **DOGRU** (data.bin 39,96 GB uint16; 12.197 tur) |
| §1 "turnuva merdiveni calisiyor: 50->10->3" | **YANLIS** — bkz. K5, N400 hic kosmadi |
| §1 "durability calisiyor, 0 rollback" | **DOGRU** (event_log 6/6 committed) |
| §1 "telemetri yuzeyi olculdu" | kismen — shadow'da `opt_xz_rel_dist` yok (K13) |
| §4.3 "4 kalici NULL aile" | **EKSIK** — gercekte 9 grup; 3'u ucuz duzeltilir (K3) |
| §7.1 "≤450 MB/gun" | **~7x dusuk** (K10) |
| §11-Q3 "1800 -> 5400 s yeter" | **yetmez** (K5 + Bolum 5) |
| §0-C2/C3 "naming lint enforce eder" | **YANLIS** — experiments/ taranmiyor (K14) |
| §0-C1 "sifir upstream duzenleme mumkun" | teknik olarak evet, ama K15'teki kopyala-duzelt maddesi yazilmali |
| §2.3 `runs/**` dokunulmaz + §2.1 `runs/scale1_line/` | ic celiski (yeni alt dizin acikca istisna yazilmali) |
| §5 ledger `results/store/` | git'e girer (K11) |
| CLAUDE.md zorunlu `analyze_dataset.py` | planda **hic gecmiyor** (K12) |

---

## 7. Onerilen revize faz plani (delta olarak)

**Faz A (plan dondurma) — eklenecek maddeler**
- §6.4 "sonsuz tek zincir" -> "**N tur x 10 buyume**" olarak yeniden yazilsin;
  `chain_index` sema anahtari olsun.
- §2.3'e "kopyala-ve-duzelt" istisnasi (K15) acikca eklensin.
- §11'e yeni kararlar: taban paylasimi (K8-4), korpus politikasi (K8-5),
  "10 buyume = 10 commit mi 10 event mi" (K8-2).

**Faz B (kod) — plan §4.2'ye eklenecek dosyalar**
- `run_context.py` — **canli** zincir baglami (commit sonrasi guncellenen
  param sayisi, blok sayisi, tuketilen token, gercek adim, `chain_index`,
  `segment_index`); K1 + K2'yi cozer, `scale` parametrik olur.
- `feature_row.py` — `full_feature_row.py`'nin duzeltilmis kopyasi:
  noktali/kisa anahtar hatasi (K3), `tel | {"cost": ...}` gecisi (K3),
  `saturation.ratio`'yu round_log'dan okuma (K3).
- `retention_probe.py` — `anchor_observation` neden hic dolmadiginin
  cozumu (K3).
- `ledger.py`'ye ek: `chains.jsonl` (tur ozeti) ve
  `analysis_adapter.py` (`analyze_dataset.py`'nin bekledigi duz sema —
  ya da tercihen o scripte yeni bir okuyucu eklenmesi, CLAUDE.md kurali).
- Saklama politikasi (K10) ve store'un git disina alinmasi (K11).

**Faz C (kuru kosu) — kontrol listesine eklenecek assert'ler**
- Bir event sonrasi: `base_context.base_param_count` event 0 ile event 1
  arasinda **DEGISMIS** olmali (K1 regresyon testi).
- `candidate_genome.lego_param_frac` NULL olmamali ve (0,1) araliginda olmali.
- `features.loss_improvement_per_mparam` NULL olmamali.
- `rungs_actually_run[-1] > 0` — yani N400 basamagi gercekten kosmus olmali.
- `round_log` shadow sozlugunde `opt_xz_rel_dist` bulunmali (K13).
- Iki farkli `chain_index` ile ilk event'in aday isimleri **farkli** olmali (K7).

**Faz D (soak)** — planin istedigi olcumlere ek: **event basina gercek
aday-adimi maliyeti** ve **2 dogal ates arasi segment uzunlugu** (K17), ki
tur suresi takvime baglanabilsin.

---

## 8. Karar bekleyen sorular (planin Q1-Q5'ine ek)

| # | soru | onerim |
|---|---|---|
| Q6 | "10 buyume" = 10 commit mi, 10 event mi (rollback olursa)? | **10 commit** |
| Q7 | Turlar tabani paylassin mi? | **Evet, tek taban kopyalanir** (K8-A) |
| Q8 | Turlar ayni korpus dilimini mi gorsun? | **Farkli dilim** (bagimsiz ornek); ama ilk 2 tur ayni dilimle kosup tekrarlanabilirlik olculsun |
| Q9 | Turnuva butcesi / merdiven: Secenek 1 mi 2 mi 3 mu? | **Secenek 1** (butce ~10.800 s, havuz 50) |
| Q10 | 38 NULL alandan ucuz olan 3'u duzeltilsin mi (kopyala-duzelt)? | **Evet** — aksi halde kompozit skor olculemez |
| Q11 | Prob serileri (gate / xz / katman-grad) icin upstream cerrahi (§9.3) hat baslamadan mi, sonra mi? | **Sonra** — ledger ham `tel`'i sakladigi icin geri doldurma mumkun; ama karar YAZILI olsun |
| Q12 | Kac tur hedefleniyor? | ~2 gun/tur oldugu icin once **2 tur** kos, sonra karar ver |

---

## 9. Tek cumlelik sonuc

Plan iskelet olarak saglam ve dogru seride duruyor; ama **(a)** kullanicinin
"10 buyume = 1 tur" mimarisi planda hic yok, **(b)** hattin bugun urettigi
112 ozellikten sadece 28'i degisiyor ve zincir durumu hic kaydedilmiyor,
**(c)** merdivenin son basamagi uretimde hic kosmuyor — bu ucu Faz B/C'den
once plana yazilmadan hat baslatilirsa, toplanan veri istenen tahminciyi
egitmeye yetmez.
