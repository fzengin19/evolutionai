# rev3 ucuncu inceleme — kapsamli

> Tarih: 2026-08-23, 22:55. Girdi: `PLAN_SCALE1_DATA_LINE.md` **rev3** (457 satir).
> Yontem: rev3'un YENI mekanizmalari (`base_variant`, `tour_watcher`,
> prune-post-seal, cost enrichment) canli kodda tek tek dogrulandi; ayrica
> K1/K3'un kok nedeni bu kez SONUNA KADAR izlendi. Sadece analiz.
>
> **Hukum:** Y1-Y8'in tamami dogru ve dogrulanabilir sekilde kapatilmis; rev3
> operasyonel olarak saglam. Ancak bu turda **K1/K3'un gercek kok nedenini**
> buldum ve rev3'un onerdigi duzeltme onu **tek basina cozmuyor** (Z1 —
> kritik). Ayrica hattin varlik sebebi olan zincir-baglami ozelliklerinin
> tahminci matrisine **giremeyecegi** ortaya cikti (Z2). Bunlarla birlikte
> 4 orta, 4 dusuk seviye acik nokta var.

---

## A. rev3'te kapali sayilan maddeler (yeniden dogrulandi)

| madde | rev3 cozumu | dogrulama sonucu |
|---|---|---|
| Y1 tasima resume'u kirar | prune **yalnizca muhur sonrasi**; "muhurlenen tur asla resume edilmez" cumlesi §6.1'e konmus | dogru; manifest kurallariyla uyumlu |
| Y2 paylasilan taban x korpus penceresi | `base_variant.py`: agirliklar byte-ayni, `extra.sampler_state` yeniden yazilir | mekanizma gercek — `get/set_sampler_state` (`corpus.py:204-222`) tam olarak (base_seed, epoch, cursor) uclusunu aliyor (ama bkz. **Z6**) |
| Y3 maliyet zenginlestirme | `trainable_param_count` + turetilmis `step_time` + `peak_vram`; 6'nin 5'i dolar, `per_optimizer_mb` durustce NULL | `_cost_normalized` payda anahtarlariyla birebir tutuyor |
| Y4 gecis aritmetigi | "7. turdan sonra ikinci gecise girilir" acikca yazilmis | **hesap dogru**: 78,05M pencere / 10,24M pencere-per-tur = **7,6 tur/gecis** |
| Y5 fantom knob | Q4 geri cekilmis, §3'e "set edilmiyor" notu | dogru |
| Y6 durdurma sayaci | `tour_watcher.py` commit sayip sentinel'e dokunuyor | mekanik dogru: `stop_flag` tur dongusunun basinda okunuyor, devam eden turnuva tamamlanir (ama bkz. **Z8**) |
| Y7 erken cikis | `stop_reason` semasi + acik `max_rounds_cap` + "kismi tur gecerli veri" | dogru |
| Y8 VRAM | Q13 olarak bilincli karara baglanmis (batch dondurulmus) | dogru |

---

## B. YENI BULGULAR

### Z1 — KRITIK: K1/K3'un gercek kok nedeni baska; rev3'un duzeltmesi tek basina yetmez

Ilk raporda "base_context donmus, cunku `base_spec` commit sonrasi
guncellenmiyor" demistim. Bu **eksik** bir teshisti. Zinciri sonuna kadar
izledim:

1. `run_ctx`, tarif nesnesinin **kurucusunda** cozuluyor:
   `run_ctx=self._run_ctx_provider(int(event_index))` (`run_kosu_a.py:3565`),
   ve tarif onu bir **deger** olarak sakliyor (`tournament_recipe.py:293`,
   kullanim `:849`).
2. Tarif nesnesi kosu boyunca **BIR KEZ** yaratiliyor:
   `recipe = self._make_live_recipe_for_event(0)` (`run_kosu_a.py:2822`),
   oturum kurulurken — yani **hicbir egitim yapilmadan once** — ve
   `growth_controller._recipe`'ye takiliyor. Controller her olayda ayni
   nesnenin `.next()`'ini cagiriyor.
3. Sonuc: **taze bir kosuda TUM olaylar event 0'in run_ctx'ini kullanir.**

Bu tek kok neden dort ayri NULL/donuk aileyi ayni anda aciklıyor:
- `base_context.*` (40 alan) → kurulus anindaki degerler
  (`base_step=0`, `n_layers=1`, `base_param_count=2.215.498`);
- `anchor_observation.*` → kurulus aninda **tek segment** var, fonksiyon
  `None` donuyor (fonksiyonun kendisi DOGRU: v10 verisinde elle kosturdum,
  7 segment icin `pre=4,9032 / post=4,9046` uretiyor — yani bug fonksiyonda
  degil, **cagrildigi anda**);
- `saturation_summary.value` → kurulus aninda tetikleyicinin gozlemi yok;
- `fixed_base_val_loss.value` → kurulus aninda taban telemetrisi henuz yok
  ("base telemetry has no closing_loss record" — 300 satirin hepsinde ayni
  metin).

Resume yolu (`run_kosu_a.py:4704`) tarifi `n_done` ile bir kez yeniden
kuruyor → baglam bir kez tazeleniyor, sonra **yine donuyor**.

**rev3 icin sonuc:** §4.2'deki `run_context.py` "her commit'ten sonra
tazelenen canli baglam" olarak tarif edilmis. Modul dogru veriyi
uretebilir ama **kimse onu olay basina cagirmayacak**; tarif nesnesi hala
tek sefer kuruluyor ve `KosuADriver` §4.1'de "oldugu gibi import" listesinde.
Yani rev3 aynen uygulanirsa **K1 aynen devam eder.**

**Duzeltme (zero-edit, iki secenek — biri secilmeli ve plana yazilmali):**
- (a) **Tembel run_ctx:** tarife bir sozluk yerine, aramalari cagri aninda
  cozen bir `Mapping` alt sinifi verilir (`__getitem__`/`get` → canli
  saglayici). Tarif kodu degismez; `self._run_ctx` artik bir goruntudur.
  **Onerilen** — tek dosya, tek sinif.
- (b) **Kopyalanan satir kurucusu saglayiciyi kendi cagirir:** `feature_row.py`
  bizim kopyamiz oldugu icin, kendisine gecirilen donmus `run_ctx`'i
  **yok sayip** olay anindaki canli baglami kendi ceker.

**Ve Faz-B testi degismeli.** rev3'un kabul kriteri
*"run_context freshness regression (context MUST change between simulated
events)"* **modul seviyesinde** yazilmis; oyle bir test **gecer** ama boru
hattı yine donuk kalir. Test **SATIR seviyesinde**, tarif uzerinden
surulmeli: iki ardisik olayin `full_features` satirlarinda
`base_context.base_param_count` / `base_step` / `resolved_arch.n_layers`
**farkli** olmali.

### Z2 — YUKSEK: zincir-baglami ozellikleri tahminci matrisine GIREMEZ

`feature_registry.allowed_flat_key()` katı bir **allowlist**: bir anahtar
ancak kayitli TAM yaprak adiyla (ya da iki liste alani icin dar indeks
kalibiyla) kabul ediliyor; **kayitli olmayan yeni bir skaler varsayilan
olarak REDDEDILIYOR** (modulun kendi dokumantasyonunun altini cizdigi
tasarim karari).

rev3'un `run_context.py` / `context_snapshot.py` ile urettigi alanlarin
(`chain_index`, `committed_legos`, `segment_index`, canli `param_count`,
`tokens_consumed`, `residual_proj_norms`, `opt_xz_rel_dist`) **hicbiri**
kayitli degil. Ve `feature_registry.py` §2.3'te **dokunulmaz** listede.

Yani: hattin toplamak icin kuruldugu ozellikler, downstream tahminci
matrisi bu kapiyi kullandigi anda **sessizce disarida kalir**. rev3 bunu
hicbir yerde ele almiyor.

**Duzeltme:** copy-and-fix setine **ikinci dosya** olarak kayit defterinin
kendisi eklenmeli (yeni ailelerle genisletilmis bir kopya) ve satirlara
YENI bir `feature_registry_id` damgalanmali. Dikkat: C3 yol/sembol
isimlendirmesinde surum-eki yasakliyor; id bir string sabiti ama yine de
sayisal ek yerine tanimlayici bir ad secilmeli (or.
`growth_predictor_features_chain_context`). Ayrica yeni alanlarin
`predictor_eligible` / `earliest_available_stage` degerleri bilincle
verilmeli: `chain_index` bir **kimlik** alanidir, tahminciye verilirse
zinciri ezberler → `eligible=False` olmali; `committed_legos`,
`param_count`, `segment_index`, `tokens_consumed` ise gercek baglam
ozellikleridir → `eligible=True`, asama `PROPOSAL`.

### Z3 — ORTA: §6.4 kendi icinde celisiyor (sert durus vs %30 alarmi)

§6.4 ayni paragrafta iki farkli politika soyluyor:
- `integrity.py` **RAISE** eder, sart listesinde `rungs_actually_run[-1] > 0`
  (yani N400 gercekten kosmus olmali) da var;
- ve "degraded/budget_expired bayrakla kaydedilir, **trailing 5 olayin
  %30'unu asarsa alarm**".

Ikisi bir arada tutarsiz: merdiven bir kez kirpilirsa kosu **olur**, o
yuzden %30 alarmi **hicbir zaman calamaz** (ondan once kosu olmus olur).
Ayrica tek bir yavas kohort butun turu oldurur.

**Duzeltme:** sert durus **yalnizca yapisal bozulmada** olsun
(`candidates_probed==0`, ozet satiri yok, `fallback!=None`, attempt
damgalari tutarsiz). Kirpilmis son basamak → **bayrakli degraded**, %30
alarmina yem. Boylece hem gurultulu durus kalkar hem alarm anlam kazanir.

### Z4 — ORTA: ledger'da yeniden-kosu (retry) tekillestirme kurali yok

§5 birincil anahtari `(chain_index, event_uid, candidate_idx)` diye
tanimliyor ama akislar **append-only**. Turnuva ortasinda bir kill sonrasi
resume ayni olayi **yeniden kosar** (§7.2 bunu kabul ediyor) ve recorder
append modunda `attempt_started` damgasiyla ikinci bir satir seti yazar.
Ledger'a bu iki set de akar → **ayni anahtardan iki satir**.

**Duzeltme:** anahtara `attempt_index` eklensin; okuyucu kurali yazili
olsun ("ayni anahtarda son attempt gecerlidir"); `integrity.py` cok-attempt'li
olaylari **raporlasin** (gizlemesin). Bu, K6/§7.2'nin "yarim kohort gorunur
kalsin" ilkesinin ledger tarafindaki karsiligi.

### Z5 — ORTA: `runs/scale1_line/` tek dizin, taze-kosu muhafizina takilir

§2.1 `runs/scale1_line/` icin "**CURRENT tour**'un ham artefaktlari" diyor
(rev2'de `tour_<k>/` alt dizinleri vardi, rev3'te bu kaybolmus).
Kampanya launcher'inin taze-kosu muhafizi, dizinde `round_log.jsonl`,
`event_log.jsonl`, `checkpoints`, `checkpoint_manifest.json`,
`base_closing.pt`, `run_state.pt`, `run_status.json`, `telemetry.jsonl`
veya `results` varsa **FileExistsError** atiyor. Yani 2. tur ya reddedilir
ya da 1. turun artefaktlarini silmek gerekir.

**Duzeltme:** her tur kendi taze dizinini alsin: `runs/scale1_line/tour_<k>/`;
`runs/scale1_line_archive/tour_<k>/` muhurlu kopya. (rev2 dogru yazmisti.)

### Z6 — ORTA: `base_variant` icin iki teknik sart plana yazilmali

`set_sampler_state` (`corpus.py:212-222`) sirasiyla: `base_seed`'i alir,
`_build_epoch(epoch)` ile **permutasyonu ve tiling offset'ini yeniden
kurar**, sonra `0 <= cursor <= n_windows` dogrular; disinda
**`CorpusError` atar**.

Bunun iki sonucu var, ikisi de §6.2'de yazili degil:
1. **Wrap zorunlu.** Rewrite, gercek `n_windows` degerini (seq 256'da
   ≈ **78,05M**) hesaplayip `cursor` tasmasini `epoch+1`'e cevirmeli;
   yoksa 8. turda kosu daha basvururken `CorpusError` ile olur.
2. **base_seed mi cursor mu?** Ikisi ayni sey degil: `base_seed`'i
   degistirmek **tum permutasyonu** degistirir (turlar farkli sirada ayni
   tokenlari gorur); `cursor`'i ilerletmek **ayni permutasyonda farkli
   bolge** verir. Plan birini **secmeli**. Oneri: **base_seed sabit,
   cursor ilerlet** — "bolge" kelimesi o zaman gercekten dogru olur ve
   7,6 tur/gecis aritmetigi birebir tutar.

### Z7 — DUSUK (ama etiket yanlis): "tur 1-2 reproducibility pair" degil

§6.6 tur 1 ve 2'ye **ayni korpus uclusunu** veriyor, ama §6.5 onlara
**farkli aday tohumu** veriyor (`10000*chain_index`). Yani bu bir
tekrarlanabilirlik (determinism) testi degil, **ayni veri / farkli cekilis**
stokastik replikasi. Ikisi de degerli ama farkli sorulari olcuyor:

- **Gercek replika** (tum tohumlar ayni) → motor determinizmini dogrular;
  Faz-D icin cok degerli, cunku byte-ayni tekrar edilemiyorsa hicbir A/B
  guvenilir degildir.
- **Ayni veri / farkli tohum** → zincir sonucunun cekilis kaynakli
  yayilimini olcer.

**Oneri:** tur 2 = **gercek replika**; tur 3 = ayni veri, farkli tohum.
Adlandirma da duzeltilsin.

### Z8 — DUSUK: `tour_watcher`'in durusu operator durusundan ayirt edilemiyor

Watcher, sentinel'e dokunarak duruyor; surucunun ureteceği durum
`stopped_by_operator` olur — insan durdurmasiyla **ayni**. `chains.jsonl`
semasi `target_reached` ile `operator`'u ayri degerler olarak listeliyor
ama bu ayrimi yapacak bir kanit yok.

**Duzeltme:** watcher sentinel'e dokunurken yanina kendi isaretini yazsin
(or. `tour_watcher_stop.json`: hedef, ulasilan commit sayisi, zaman
damgasi); muhurleme adimi `stop_reason`'i once bu isarete bakarak
belirlesin, yoksa `operator` yazsin.

### Z9 — DUSUK (olgu duzeltmesi): recorder env'i "import oncesi" olmak zorunda degil

§4.1 "`recorder.py` env-gated append modu, onu okuyan **import'tan ONCE**
programatik olarak set edilir" diyor. Gercekte env `TournamentRecorder`'in
`__post_init__`'inde, yani **recorder nesnesi kurulurken** (olay basina)
okunuyor (`recorder.py:120-127`). Ilk turnuva olayindan once herhangi bir
an yeterli. Bu, tasarimdan kirilgan bir **import-sirasi kisitini** kaldirir;
plandaki ifade duzeltilmeli (yanlis bir ceremony'yi kural haline getirmesin).

---

## C. Dogrulanan ve dokunulmasi gerekmeyen noktalar

- §6.7 aritmetigi: 78,05M pencere / (1.600 tur x 6.400 pencere) = **7,6
  tur/gecis** → rev3'un "yaklasik 7. turdan sonra ikinci gecis" ifadesi
  **dogru**.
- §6.3 butcesi: 2500 + 43x125 + 10x400 = 11.875 aday-adimi; x0,57-0,71 s
  = 6.800-8.400 s; 10.800 s marjli. **Tutarli.**
- §7.1 depolama: tur ici tepe ~6,5 GB, muhurlu tur ~1 GB, 10 tur ~10 GB.
  **Tutarli.**
- `tour_watcher`'in "devam eden turnuva tamamlanir" iddiasi: `stop_flag`
  tur dongusunun basinda okunuyor, turnuva bir tur iterasyonunun **icinde**
  kosuyor → iddia **dogru**.
- Prob korpusu ayri handle kullandigi icin turnuva egitim akisini
  tuketmiyor — rev3 bunu §4.1'de dogru not etmis.

---

## D. Faz-A oncesi kapanmasi gereken liste

| # | madde | sinif | is |
|---|---|---|---|
| 1 | **Z1** | kritik | run_ctx **tembel** hale getirilsin (ya da kopyalanan satir kurucusu canli baglami kendi ceksin); Faz-B testi **satir seviyesine** tasinsin |
| 2 | **Z2** | yuksek | kayit defteri de kopyalanip zincir-baglami alanlariyla genisletilsin; yeni `feature_registry_id`; `chain_index` **ineligible** (kimlik), baglam alanlari eligible |
| 3 | **Z3** | orta | §6.4: sert durus yalniz yapisal bozulmada; kirpilmis merdiven = bayrakli degraded |
| 4 | **Z4** | orta | ledger anahtarina `attempt_index`; "son attempt gecerli" okuyucu kurali; cok-attempt raporlamasi |
| 5 | **Z5** | orta | `runs/scale1_line/tour_<k>/` (tek dizin taze-kosu muhafizina takilir) |
| 6 | **Z6** | orta | `base_variant`: `n_windows` hesabi + epoch wrap; "base_seed sabit, cursor ilerlet" secimi yazilsin |
| 7 | **Z7** | dusuk | tur 2 = gercek replika (determinizm testi); adlandirma duzeltilsin |
| 8 | **Z8** | dusuk | watcher kendi durus isaretini yazsin ki `target_reached` ≠ `operator` ayrimi kanitlansin |
| 9 | **Z9** | dusuk | §4.1'deki "import oncesi env" ifadesi duzeltilsin |

**Sonuc:** rev3, rev2'nin butun aciklarini kapatmis ve operasyonel olarak
hazir gorunuyor. Kalan tek **gercek engel Z1**: duzeltilmezse hat kurulur,
kosar, veri toplar — ve topladigi verinin zincir baglami yine event 0'da
donmus olur, yani projenin bu hatti kurma amaci bosa cikar. Z2 ise ayni
amaci downstream'de bir kez daha tehdit ediyor. Bu ikisi kapanirsa plan
Faz-B'ye girmeye hazir.
