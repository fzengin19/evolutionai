# rev2 ikinci inceleme — "plan temiz mi, eksik nokta var mi"

> Tarih: 2026-08-23, 22:30. Girdi: `PLAN_SCALE1_DATA_LINE.md` **rev2**
> (431 satir). Yontem: rev2'nin YENI eklediği her mekanizma canli kodda
> yeniden dogrulandi (6 yeni kontrol). Sadece analiz; hicbir dosya
> degistirilmedi.
>
> **Kisa cevap:** rev1 incelemesindeki 18 bulgunun tamami dogru sekilde
> icsellestirilmis; rev2 belirgin sekilde temiz. Ancak rev2'nin KENDI yeni
> onerilerinden **2 tanesi calismaz** (biri resume'u kirar, biri iki karari
> birbirine dusurur), 1 tanesi eksik yazilmis, 4 tanesi ise tanimsiz birakilmis
> nokta. Faz-B'ye girmeden once bu 7 madde kapanmali.

---

## A. rev2'de DOGRULANAN ve artik kapali sayilabilecek maddeler

| madde | rev2'nin cozumu | dogrulama |
|---|---|---|
| K1/K2 zincir baglami donmus + scale sabit kodlu | `run_context.py` (canli baglam, parametrik scale) | tasarim dogru; Faz-C assert'i de konmus |
| K3/K15 ucuz NULL'lar + C1 celiskisi | §4.3 "copy-and-fix", tek dosya kopyalaniyor | dogru yaklasim (ama bkz. **Y3**) |
| K5 merdiven semantigi | §1 tablosu + Appendix B `(keep-AFTER-rung, steps-AT-rung)` | kodla birebir uyusuyor (`tournament_recipe.py:87,666,759`) |
| K8 cok-turlu mimari | C7 + §6.1 + `chains.jsonl` + §6.5 tohum turetme | istegi tam karsiliyor |
| K10 depolama | 3.2 GB/gun + saklama politikasi | rakam dogru (ama politika calismaz, bkz. **Y1**) |
| K11 ledger git'e girer | store `runs/scale1_line_store/` altina alindi | `.gitignore:69` `runs/` — **dogrulandi**, temiz cozum |
| K12 analiz semasi | `analysis_adapter.py` | dogru |
| K14 lint | "manuel + yalniz yeni dosyalar" | dogru duzeltme |
| K16 effective-n | §5'te acikca yazilmis | dogru |
| K18 `run_status.json` bayat | izleme `round_log`+`event_log` kuyruguna alindi | dogru |
| §2.3 `runs/**` ic celiskisi | "mevcut icerik degismez, yeni alt agaclar bizim" | cozulmus |
| Q6 "10 buyume" | 10 COMMIT | dogru secim (ama mekanizma yok, bkz. **Y6**) |

Ek olarak **kontrol ettim ve SORUN YOK**: prob korpusu egitim akisini bozmuyor.
`build_probe_corpus` turnuvaya ayri bir `MemmapCorpus` handle'i veriyor
(`run_kosu_a.py:394-416`), cunku `SharedCRNSource.from_corpus`
`corpus.random_batch` cagiriyor ve `ShuffledSinglePassCorpus`'ta bu cagri
imleci ILERLETIYOR. Bu tuzak zaten kapatilmis; plana ek bir is dusmuyor.

---

## B. YENI BULGULAR (rev2'nin kendi onerilerinde)

### Y1 — KRITIK: §7.1'in "tasi, silme" saklama politikasi resume'u KIRAR

rev2 §7.1 ve §9 risk tablosu diyor ki: periyodik checkpoint'ler silinmez,
`runs/scale1_line_archive/<tour>/periodic_prune/` altina **TASINIR**, cunku
"dangling path resume'u bozar".

Kod bunu desteklemiyor. `load_run_state` (`run_kosu_a.py:1320-1400) her
manifest girdisi icin sirayla sunlari zorluyor:
- hash zinciri (`previous_entry_hash` + `entry_hash`) tutarli olmali,
- yol **run_dir'e gore relatif** olmali ve `run_dir` disina cikmamali
  (`"payload path escapes run_dir"`),
- dosya **var olmali** (`"missing or non-file payload"`),
- ve dosyanin **sha256'si** kayitli degerle esitlenmeli.

Yani **tasimak, silmekle birebir ayni sonucu verir** — ustelik hedef dizin
run_dir disinda oldugu icin ikinci kurali da ihlal eder. Bu politika
uygulanirsa tur ortasinda bir kill'den sonra resume `WiringError` ile olur.

**Duzeltme (basit ve zaten butceye uyuyor):** budama tur ICINDE hic
yapilmasin; yalnizca **tur muhurlendikten SONRA** yapilsin (muhurlenen tur
zaten resume edilmeyecek — bunu §6.1'e acikca yazmak gerekir). Rakamlar
buna izin veriyor: tur ici tepe ≈ 2 gun x 3.2 GB ≈ **6.5 GB/tur**; muhurden
sonra sadece buyume-siniri ckpt'leri kalirsa tur basina ~1 GB. 10 tur ≈
10 GB + calisan turun 6.5 GB'i. 198 GB'da rahat.

### Y2 — KRITIK: Q7 (paylasilan taban) ile Q8 (tur basina farkli korpus dilimi) birbirini iptal ediyor

rev2 §6.2 tum turlara AYNI `base_closing.pt`'yi kopyalatiyor (dogru karar,
K9'u cozuyor). rev2 §6.6 ise turlarin FARKLI token dilimleri gormesini
istiyor, ve "korpusta seek seam yoksa tur basina farkli shuffle seed'e
duseriz" diyor. Ikisi de olmuyor:

- Taban checkpoint'i `extra.sampler_state` tasiyor ve growth fazi onu
  **geri yukluyor** (`run_kosu_a.py:3461-3476`). Yani ayni tabani alan her
  tur, korpus akisinda **ayni (base_seed, epoch, cursor) uclusundan**
  baslar.
- Geri yukleme opsiyonel de degil: korpus `set_sampler_state` kabul
  etmezse kod `RuntimeError` atiyor. Yani "seed'i degistirip gecistirmek"
  mumkun degil — restore, konstruktorde verilen `seed`'i **ezer**.
- Ayrica akis seed'i `base_spec.torch_seed`'ten geliyor
  (`run_kosu_a.py:381-386`), yani cift gorevli: hem korpus permutasyonu
  hem global torch tohumu.

**Duzeltme (zero-edit, temiz):** her tur icin `base_closing.pt`'nin bir
KOPYASI uretilsin ve o kopyanin `extra.sampler_state` icindeki
(base_seed, epoch, cursor) uclusu tur indeksine gore yeniden yazilsin
(or. cursor += k * tur_basina_pencere, ya da base_seed = f(k)). Agirliklar
byte-ayni kalir (tabanin paylasimi bozulmaz), yalnizca veri pozisyonu
degisir. Tur 1-2'nin ayni dilimi gormesi de ayni mekanizmayla saglanir
(uclu aynen birakilir). Bu, §6.6'daki "Faz-B'de arastirilacak" belirsizligini
tamamen kaldirir ve yerine somut bir is kalemi koyar.

### Y3 — YUKSEK: §4.3 yama-2 eksik; `per_mparam` yine NULL kalir

rev2 §4.3 patch 2 "`tel["cost"] = candidate_ctx["cost"]` enjekte et, alti
maliyet-normalize alan turetilsin" diyor. Ama `metrics._cost_normalized`
paydalari SU anahtarlardan okuyor:
`cost["trainable_param_count"]`, `cost["step_time"]`, `cost["peak_vram"]`,
`cost["optimizer_state_bytes"]`.

Recipe'in `_measure_cost()` ciktisinda ise SADECE su var:
`step_time=None`, `peak_reserved_memory_bytes`, `peak_vram`.

Yani yama aynen uygulanirsa 6 alandan **yalnizca `per_gb_vram`** dolar;
projenin kompozit skorunun ana terimi olan **`loss_improvement_per_mparam`
NULL kalmaya devam eder** — yani K3'un cozdugu sanilan sey cozulmemis olur.

**Duzeltme:** kopyada cost sozlugu ayrica su ikisiyle zenginlestirilmeli:
- `trainable_param_count` — aday metadata'sinda **zaten var** (satirin
  `cost.trainable_param_count` alani oradan doluyor), sadece metrics'in
  gordugu sozluge de konmali. Bu tek basina `per_mparam`,
  `late_slope_per_mparam`, `improvement_acceleration_per_mparam` ucunu acar.
- `step_time` — rung duvar saati / adim sayisi olarak **turetilebilir**
  (ucuz, upstream'e dokunmaz) → `per_second` acilir.
- `optimizer_state_bytes` olculmuyor → `per_optimizer_mb` NULL kalir; plan
  bunu "6'sinin 5'i" diye durustce yazmali. Su anki metin dordunun de
  turetilecegini soyluyor; ikisi turetilemez.

### Y4 — ORTA: §6.7'nin korpus aritmetigi tutmuyor

§6.7: *"10 tur x ~1.600 tur-adimi tek gecise sigar (~12.197 tur/gecis)"*.
10 x 1.600 = **16.000 > 12.197**. Sigmaz. Ikinci gecise sarkar (epoch 1;
tiling offset degistigi icin veri birebir tekrar degil — zararsiz, ama
"tek gecis, tekrarsiz" iddiasi duser). Ayrica **Y2 cozulmezse** zaten tum
turlar ayni pozisyondan basladigi icin "dilim" kavraminin karsiligi yok.
Ya tur hedefi ~7 ile sinirlanmali, ya da "10+ turda ikinci gecise gecilir"
acikca yazilmali.

### Y5 — ORTA: Q4 fantom bir karar; uretimde hicbir sey yapmiyor

rev2 Q4: *"olaylar arasi 2.5 h taban bosluğunu koru, Faz-D'den sonra
gozden gecir."* Kod: `growth_interval_seconds` **yalnizca**
`self.spec.base_scale is None` dalinda kullaniliyor
(`run_kosu_a.py:2612-2620`) ve o dal, yorumun kendi ifadesiyle "isolated
CPU/TINY test seam only ... never reachable from the canonical
scale-resolved production spec". scale_1 spec'inde `base_scale=1.0`
oldugu icin bu knob **hic devreye girmez**. Q4 ya kaldirilmali ya da
"uretimde etkisiz — kadans tamamen stall&grow'a bagli" diye
duzeltilmeli. (Yan fayda: C5'in "sabit butce yok" iddiasi boylece daha da
gucleniyor.)

### Y6 — ORTA: "10 COMMIT'te dur" mekanizmasi tanimsiz

Q6 dogru semantigi seciyor (commit sayisi) ama §3 `growth_events =
<commit hedefi + emniyet payi>` diyor. Sorun: sürücünün durdurma kosulu
`self._event_log_size() >= spec.growth_events`
(`run_kosu_a.py:3998`) — yani **event-log girdisi** sayar, commit degil.
Paya yer birakirsan surucu 10. commit'te durmaz, 13. EVENT'te durur.

**Duzeltme (zero-edit):** tur donguusunun disinda bir gozcu
`event_log.jsonl`'i izlesin, 10. `outcome=="committed"` girdisini gorunce
STOP sentinel'ine dokunsun. Sentinel `stop_flag` icinde tur dongusunun
basinda okunuyor → devam eden bir turnuvayi **yarida kesmez**, temiz
sinirda durur. `growth_events` yine de ust sinir (or. 13) olarak kalsin.
§6.1 su an "graceful sentinel stop" diyor ama **kimin saydigini ve kimin
dokundugunu** yazmiyor; bu, Faz-B'de bir dosya (or. `tour_watcher.py`)
demek.

### Y7 — ORTA: "tur 10 commit'e ulasamazsa" senaryosu yok

Bir tur su dort yoldan biriyle erken bitebilir: `max_rounds_cap`
tukenmesi, `total_ceiling_seconds`, `_growth_health_failed()`, ya da
K17'nin olctugu segment uzamasi (109→199 tur; scale_1'de daha da uzayabilir).
rev2 §3'te `max_rounds_cap` hic set edilmiyor ve `chains.jsonl` semasinda
`stop_reason` yok.

**Duzeltme:** `chains.jsonl`'a zorunlu `committed_growths` + `stop_reason`
(`target_reached` / `round_ceiling` / `total_ceiling` / `health_hold` /
`operator`) alanlari; §3'e acik bir `max_rounds_cap` degeri; §8-D'ye
"kismi tur" kabul kriteri (kismi tur da gecerli veridir, atilmaz).

---

## C. Olgusal guncelleme (bir onceki raporumu duzeltiyor)

Ilk raporda "scale05 kampanyasi su an hala calisiyor" yazmistim. **Artik
calismiyor:** ilgili surec yok, `round_log.jsonl`'a son yazim 19:08
(3,5 saat once), `results/tournament_event_0006.jsonl` **0 bayt**,
`event_log.jsonl` 6 girdide duruyor. GPU bos (RTX 5060 Ti, 16.311 MiB'nin
1.210 MiB'i kullanimda, %0 kullanim).

Iki sonucu var:
1. Yeni hat icin **donanim serbest** — planlama buna gore yapilabilir.
2. Elimizde §7.2'nin tarif ettigi "turnuva ortasinda olum" vakasinin
   **canli bir ornegi** duruyor (yarim kohort + bos event dosyasi). Faz-C'nin
   kill/resume tatbikati sentetik uretmek yerine bu dizini kopyalayip
   birebir kullanabilir. Bunu §8-C'ye eklemek bedava bir kazanc.

---

## D. Kucuk / opsiyonel notlar

- **Y8 (dusuk) — VRAM basligi yok.** 16 GB kartta scale-0.5 tepe ~2,0 GB
  idi. Faz-C sadece "en buyuk aday probu sigiyor mu" diye soruyor; projenin
  "VRAM'i doldur" kurali acisindan "yeterince doluyor mu" sorusu hic
  sorulmuyor. Batch'i buyutmek spec fingerprint'ini ve token/round
  matematigini degistirecegi icin bu **bilincli bir karar** olmali (Q13
  olarak eklenebilir), sessizce gecilmemeli.
- **Y9 (dusuk) — Appendix A'daki "140 keys"** dogru (136 kayit + 3 damga +
  `row_kind`); dokunulmasina gerek yok.
- **Y10 (dusuk) — §6.3'un butce hesabi tutarli.** 2500 + 43x125 + 10x400 =
  11.875 aday-adimi; olculen 0,229-0,283 s/aday-adimi x 2,5 = 0,57-0,71 s
  → 6.800-8.400 s. 10.800 s butce %28-60 pay birakiyor. Rakam saglam.

---

## E. Faz-A oncesi kapanmasi gereken kisa liste

| # | madde | is |
|---|---|---|
| 1 | **Y1** | §7.1 + §9: budama tur ICINDE degil, **muhur sonrasi**; "muhurlenen tur resume edilmez" cumlesi §6.1'e |
| 2 | **Y2** | §6.2 + §6.6: tur basina `base_closing.pt` kopyasinda `extra.sampler_state` yeniden yazilir; §6.6'daki belirsizlik silinir |
| 3 | **Y3** | §4.3 patch 2 genisletilir (`trainable_param_count` + turetilmis `step_time`); `per_optimizer_mb`'nin NULL kalacagi yazilir |
| 4 | **Y6** | §6.1'e `tour_watcher` (commit sayaci + sentinel) eklenir; §4.2 tablosuna dosya olarak girer |
| 5 | **Y7** | `chains.jsonl`'a `committed_growths` + `stop_reason`; §3'e `max_rounds_cap`; §8-D'ye kismi-tur kabulu |
| 6 | **Y4** | §6.7 aritmetigi duzeltilir (ya 7 tur/gecis, ya "ikinci gecise sarkar") |
| 7 | **Y5** | Q4 kaldirilir ya da "uretimde etkisiz" diye duzeltilir |
| 8 | ops | §8-C'ye: kill/resume tatbikatinda mevcut yarim-kohort dizininin kopyasi kullanilir |
| 9 | ops | Q13 olarak VRAM doldurma karari acikca sorulur |

**Hukum:** rev2, rev1'e kiyasla ciddi bir sicrama ve dogru sorulari
soruyor. Yukaridaki 7 madde (ozellikle Y1, Y2, Y3) kapatilirsa plan Faz-B'ye
girmeye hazir; kapatilmazsa Faz-C'de uc ayri yerde (resume, korpus
bagimsizligi, kompozit skor) yeniden durulacak.
