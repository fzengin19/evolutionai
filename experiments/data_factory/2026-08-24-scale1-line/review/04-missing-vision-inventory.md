# rev3 PLANI TEMELDEN EKSIK — kayip vizyonun envanteri

> Tarih: 2026-08-23. Bu dosya bir inceleme degil, bir **DUZELTME BRIEFI**.
> rev3, eski hattin **secim (turnuva) mekanizmasini** kopyalamis ama
> **veri toplama protokolunu** kaybetmis. Ikisi ayni sey degil.
>
> Kaynaklar (hepsi projede DURUYOR, silinmemis):
> - `docs/plans/2026-07-13-ladder2-data-protocol.md` (merdiven + kohort tasarimi)
> - `docs/plans/2026-07-09-multi-target-growth-predictor-roadmap.md` (cok-hedefli tahminci sozlesmesi)
> - `docs/plans/2026-07-15-n1000-predictor-confirmation-protocol.md`
> - `docs/plans/2026-07-17-final-growth-data-factory.md`
> - `docs/plans/2026-07-17-scale1-causal-data-contract-v1.md`
> - `experiments/growth_surrogate/2026-07-06-probe-discrimination/`:
>   `code/promotion_policy.py`, `code/autonomous_data_loop.py`,
>   `code/campaign_schema.py`, `code/continuation.py`, `code/anchor_suite.py`,
>   `code/post_integration_runner.py`, `rescue_policy_preregistration.md`,
>   `SPEC_ladder_ablation.md`, `paired_predictor_protocol.md`

---

## 0. Bir cumlede fark

- **rev3'un yaptigi:** "50 aday uret, ele, en iyisini bul, tak." → bu bir
  TURNUVA. Veri, turnuvanin yan urunu.
- **Istenen (eski tasarim):** "her buyume aninda bir VERI FABRIKASI cevir;
  turnuva o fabrikanin yalnizca BIR tabakasi." → veri ASIL urun, kazanan
  secimi yan urun.

rev3 aynen uygulanirsa: her olayda ~50 satir, hepsi ayni merdivenden,
kohort ayrimi yok, derin ufuk yok, cok-hedefli etiket yok. Bu veriyle
"loss'u tahmin eden" bir model bile zor egitilir; kullanicinin istedigi
"loss'tan ote metrikleri tahmin eden" model hic egitilemez.

---

## 0-HARD. SURE BUTCESI YOK — mutlak kural (kullanici, 2026-08-23)

**Hicbir yerde sure butcesi, saniye siniri, deadline veya zaman tavani
OLMAYACAK.** rev3'teki butun zaman siniri rakamlari (turnuva basina
"1800 s", "5400 s", "10.800 s"; "Option 1 / Option 2 / Option 3" butce
secenekleri; tur icin "total_ceiling_seconds") **model tarafindan
uydurulmustur** — kullanici bunlarin hicbirini istemedi.

Sonuclari:

1. `tournament_budget_seconds` **SET EDILMEZ**. Varsayilani zaten
   `float("inf")` (`tournament_recipe.TournamentConfig.budget_seconds`),
   yani sifir-duzenleme ile dogru davranis elde edilir: `deadline = None`
   olur, merdiven her basamagi **sonuna kadar** kosar.
2. `degraded` / `budget_expired` kavramlari boylece **kaynaginda yok
   olur**. Eski kosuda 6 olayin 6'sinin degraded olmasinin sebebi 30
   dakikalik uydurma butceydi. Butce olmayinca N400/N1000 basamaklari
   her olayda gercekten kosar. rev3'un "%30 degraded alarmi",
   "Option 1 marj hesabi", "budget expiry riski" satirlarinin hepsi
   **silinir**.
3. `total_ceiling_seconds` de bir zaman tavanidir → **kullanilmaz**.
   Bir tur, saat doldugu icin degil, **10 commit tamamlandigi icin**
   biter. Durdurma yetkisi yalnizca: (a) commit sayaci (tour_watcher),
   (b) operatorun STOP sentinel'i, (c) saglik HOLD'u, (d) veri/altyapi
   hatasi. Saat DEGIL.
4. `growth_interval_seconds` zaten uretim yolunda etkisiz ve set
   edilmiyordu — oyle kalir. Buyume kadansi tamamen stall&grow'a bagli
   (C5).
5. Ayni ilke ölçek genelinde: hicbir asama "su kadar saniye/token sonra
   kes" demez. Merdiven basamaklari **adim sayisiyla** tanimlidir
   (N50/N125/N400/N1000/N3000) — bu bir zaman butcesi degil, olcum
   ufkudur.

Bu kural, planin geri kalanindaki her rakamdan USTUNDUR. Bir yerde
saniye cinsinden bir sinir goruluyorsa, o satir yanlistir.

---

## 1. KAYIP #1 — Merdiven: 3 basamak degil, 4 + devam asamasi

Eski (`autonomous_data_loop.py:81`, `campaign_schema.ObservationStage`):

```
N50  -> N125 -> N400 -> N1000 -> (ayri devam asamasi) N3000
```

rev3: `N50 -> N125 -> N400`. **N1000 ve N3000 tamamen yok.**

N1000 "ekstrem-ufuk cipasi" (checkpoint'i sha256 ile saklaniyordu);
N3000 ise **dondurulmus, sonuc-kor bir kohort icin ayri bir devam
kosusu** (`continuation.py`). Bunlar "gereksiz derinlik" degil: kisa
ufkun uzun ufka transfer edip etmedigini olcen TEK kanit.

## 2. KAYIP #2 — Kohortlar: her basamakta 3 tabaka + 2 bagimsiz akis

Bu, kullanicinin ozellikle hatirladigi kisim. Eski tasarimda bir basamaga
kimin cikacagi TEK bir kurala (en iyiler) bagli DEGILDI
(`promotion_policy.py`, `campaign_schema.strata_counts`):

500 adaylik referans havuzda:

| basamak | toplam | tepe (top) | kor-rastgele (random) | **taban (bottom)** |
|---|---|---|---|---|
| N125 | 200 | 120 | 50 | **30** |
| N400 | 40 | 20 | 10 | **10** |
| N1000 | 3 | 1 | 1 | **1** |

Artı iki BAGIMSIZ akis:

- **`birth_random_audit` (8 aday):** jenerasyonun DOGUMUNDA, hicbir sonuc
  gorulmeden, seed'li uniform cekilisle secilir; N50/N125 siralamasindan
  **tamamen bagimsiz** olarak N400'e kadar kosar. Amaci: "secim kuralimiz
  bir sinifi bastiriyor mu?" sorusunu test etmek. Karantinaya duserse
  sessizce dusmez, **`birth_attrition` olarak deftere yazilir**.
- **`quarantine_rescue` (kota 30):** sok yiyip (gecici loss spike / gate
  soku) karantinaya dusenlerden seed'li uniform cekilis. Amaci:
  tahmincinin **"sok sonra toparlanma"** orneklerini gormesi. Dahil olma
  olasiligi (kota/havuz) her karara yazilir.
  Devam kriteri onceden kayitli: `joint_recovery_1` — dordu birden
  (sert bayrak yok + kayip fazlasi kapandi + dock degerine dondu +
  adimlarin ≥%90'inda sonlu gradyan). Asla yalniz kayba bakilmaz.

**`bottom_audit` neden var (kullanicinin vurguladigi nokta):** tahminci
sadece kazananlari gorurse "kotu bir aday derinlikte ne yapar" sorusunu
ASLA ogrenemez. Bu yuzden kompozit siralamanin **DIBINDEN** kasten aday
alinip N125/N400/N1000'e kadar goturuluyordu — "garantili basarisizlik
etiketi". Kanit: eski Gen-0'da derin etiketlerin **%77'si N50
kazananlarina** gitmisti; taban davranisi yalnizca 20 kor denetimden
biliniyordu. LADDER-2 tam olarak bunu duzeltmek icin yazildi.

**Uyari (CLAUDE.md'de kayitli):** bu kohortlar **analizde havuzlanmaz**.
`bottom_audit` yansiz degil, kasten dusmanca bir alt kumedir; yalniz
`outcome_blind_audit` (+ `birth_random_audit`) yansiz olcumdur. Uc kohortu
karistirmak rho'yu yapay olarak sifira ceker (2026-07-30 hatasi).

rev3'te bu tabakalarin **HICBIRI YOK**. rev3'te bir aday ya en iyi 10'a
girer ya da veri setinden dusen bir satir olur.

## 3. KAYIP #3 — Tahminci sozlesmesi: 1 hedef degil, 19-21 hedef / 4 grup

`campaign_schema.TARGET_SPECS` (21 kayitli hedef). Kullanicinin
"loss belli bir noktadan sonra ogrenmeyi anlamaya yetmiyor" dedigi sey
tam olarak burada karsilaniyordu:

**quality (6)** — N50 / N125 / N400 / N1000 loss improvement, N125 ve
N400 **late_slope** (kaybin son-egimi: "hala ogreniyor mu?"),
long-horizon validation improvement.

**retention (6)** — sabit **cipa (anchor)** takiminda N50/N125/N400 icin
`mean_loss_delta` ve `worst_loss_delta`: "bu yeni parca eski bilgiyi
bozuyor mu?" Pozitif delta = aday, donmus tabandan DAHA KOTU.

**stability (4)** — `max_loss_spike`, `time_to_recover_attached`
(sok kac adimda kapandi), `dead_gradient` (ikili), `diverge` (ikili).

**cost (3)** — `step_time`, `peak_vram`, `optimizer_state_bytes`.

Her hedefin iki damgasi var: `earliest_feature_stage` (bu hedefi tahmin
ederken en erken hangi asamanin verisi girdi olabilir) ve `label_stage`
(etiketin olculdugu asama). Sizinti mekanik olarak yasak: N20 icin
egitilen model N50 alani gorurse **dogrulama duser**.

rev3'te hedef kavrami **hic yok**. rev3 tek bir sey topluyor:
`raw_drops_per_rung` (ham kayip dusuşu). Kullanicinin istedigi
"grad_rms gibi metrikleri de tahmin etsin" ise eski listede bile YOK —
yani bu, eski tasarimin uzerine **yeni bir genisletme** (bkz. §8).

## 4. KAYIP #4 — Cipa (anchor) takimi: unutma olcumu

`anchor_suite.py`: taban checkpoint'inin kalici fixed-val akisindan
**ilk 8 batch** aliniyor (40'in 8'i — ucuz ama sabit). Taban kayiplari
snapshot basina BIR KEZ hesaplanip fingerprint'e karsi cache'leniyor;
aday her ulastigi ufukta (N50/N125/N400/N1000) ayni 8 batch'te
puanlaniyor.

Sozlesme (test edilmis): `loss_delta = candidate_loss - base_loss`;
POZITIF = aday tabandan kotu. `worst_loss_delta` en kotu tek cipa,
`improved_anchor_fraction` adayin iyilestirdigi cipa orani.

Kural: cipalar **YALNIZ izleme**; hicbir durdurma/secim karari onlara
bakmaz (konsey karari).

rev3'te bu ailenin karsiligi `anchor_observation.*` alanlari, ama gercek
cipa takimi yok — canli kosuda 4 alanin dordu de bos.

## 5. KAYIP #5 — Nedensel (causal) post-integration seridi

`post_integration_runner.py` + `causal_protocol.py` + `causal_splits.py`
+ `paired_outcome_contract.py`: **treatment vs control**. Treatment yeni
ada egitilir; control ayni guncelleme ve token penceresinde tabani
degismeden surdurur; ikisi de checkpoint-tanimli AYNI dogrulama
batch'lerini kullanir.

Bu, "lego takmak gercekten faydali miydi, yoksa model zaten mi
iyilesecekti" sorusunun TEK gecerli cevabi. Guvenlik-vetosu yiyen aday
cikartilmaz, **censored kayit** olarak kalir; altyapi hatasi (OOM/veri)
kampanyayi durdurur ki bilimsel basarisizlikla karistirilmasin.

rev3'te `late_labels.jsonl` var ama o sadece "sonraki segmentte val ne
kadar dustu" — **kontrol kolu yok**. CLAUDE.md'nin isaret ettigi
"buyutmeseydik ne olurdu" sorusu cevapsiz kaliyor.

## 6. KAYIP #6 — Secim baglami (yanlilik denetimi) her satirda

`campaign_schema._SELECTION_REQUIRED` — her satirda 17 alan:
`source`, `selection_policy_id`, `selection_reason`,
`selected_for_horizon`, `candidate_pool_size`, `eligible_pool_size`,
`source_quota`, `audit_quota`, **`selection_probability`**,
`probability_origin`, `predictor_bundle_id`, `predicted_rank`,
`prediction_uncertainty`, `confirmatory_cohort_member`,
**`excluded_from_fit`**, `decision_input_horizon`, `decision_id`.

Bunlar tahminciye GIRDI degil (kimlik alanlari, `eligible=False`);
**yanlilik denetimi** icin var: "bu satir veri setine hangi olasilikla
girdi, kim karar verdi, fit'e dahil mi?"

rev3 bu ailenin 6 alanini **bilerek NULL** birakiyor
("Faz-3 gated"). Ama cok-kohortlu bir hatta bunlar NULL olamaz —
kohortu ayirt eden tek sey onlar.

## 7. KAYIP #7 — Kucuk ama load-bearing detaylar

- **Cesitlilik kapagi:** bir tabakada ayni dikkat imzasindan en fazla
  **6 aday** (`DIVERSITY_MAX_PER_SIGNATURE`). Yoksa bir mimari ailesi
  butun derin etiketleri yer.
- **Ayri seed defteri:** generator / base-training / corpus-shuffle /
  probe-CRN / fold-assignment / permutation-null / bootstrap **ayri ayri**
  kaydedilir — tek paylasilan seed YASAK.
- **Terfi kurali ham drop, kompozit DEGIL:** egim-harmanli skor Gen-0
  replay'inde ham drop'tan KOTU cikti ve terk edildi; `late_slope`
  tahminci OZELLIGI olarak kaldi, terfi kurali olmadi.
- **Kota on-kayit (pre-register):** kotalar toplanacak veriye gore
  ayarlanmaz. "Esik ve sabitler toplanacak veriye gore ayarlanmayacak"
  — `rescue_policy_preregistration.md` ilk paragraf.
- **Ufuk-basina esik istatistigi:** her tier sonunda manifest'e
  `horizon_threshold_stats` (ufuk basina temiz/karantina dagilimi) yazilir.
- **N3000 devam kohortu 4 tabaka:** `finite_tail`, `top_finite`,
  `bottom_finite`, `random_finite`; her uyeye dahil olma olasiligi yazilir.
- **Dogrulama disiplini:** aday kimligine gore gruplu fold'lar; bloklu
  holdout (seed / mimari ailesi / jenerasyon / taban snapshot / olcek);
  permutasyon null'lari; tahminci ancak **nuisance-only ve loss-only**
  baseline'lari yenerse kabul edilir; skor "iliskilendirme"dir, asla
  "neden" degil.

## 8. YENI ISTEK — eski tasarimda da OLMAYAN genisletme

Kullanici: *"tahminci sadece loss dususunden ziyade ... grad_rms gibi
veya diger farkli metrikleri tahmin etmeli; loss belli bir noktadan
sonra ogrenmeyi anlamaya yetmiyor."*

Eski 21 hedefte gradyan tarafinda YALNIZ ikili bayrak var
(`dead_gradient`). Yani su hedefler **yeni eklenmeli**:

- `gradient_n125_island_grad_rms_median` (regresyon) — N50 verisinden
  N125'teki gradyan buyuklugunu tahmin et;
- `gradient_n400_grad_alive_ratio`, `gradient_n400_layer_grad_cv`
  (katman-arasi dengesizlik), `layer_grad_zero_layer_count`
  (hangi gen olu);
- `optimizer_n125_xz_rel_dist_median` / `slope` — optimizatorun gercekte
  ne kadar yol aldigi;
- `gate_n125_boundary_hit_fraction` — kapinin doyuma carpma orani;
- ve seri hatta ozel: **bir sonraki segmentin uzunlugu** (yani "bu lego
  modeli ne kadar sure daha ogrenir tutar") — seri zincirin en dogal
  hedefi, paralel hatta karsiligi yoktu.

NOT: bunlarin bir kismi bugun **olculemez** cunku prob bu serileri
uretmiyor (gate serisi, xz serisi, katman-bazli gradyan). rev3 bunu
"§9.3 ertelendi" diye isaretlemis. **Yeni cerceve bunu erteleyemez** —
kullanicinin hedef listesi tam da o serilere dayaniyor. Yani
`live_probe.py` cerrahisi ARTIK opsiyonel degil, **on kosul**.

## 9. Paralel -> Seri: tasarimin nasil tasinacagi

Eski hat **paralel-ada** idi: aday donmus tabana takilir, olculur,
SOKULUR; hicbir sey commit edilmez; jenerasyonlar bagimsizdir.
Yeni hat **seri**: adaylar canli, buyuyen zincir uzerinde olculur ve
kazanan GERCEKTEN takilir.

Tasima kurali su olmali:

> Her buyume olayinda LADDER-2'nin TAMAMI kosar (tabakalar + bagimsiz
> akislar + derin ufuklar). Kazanan secimi, bu merdivenin `top`
> tabakasinin ciktisidir — merdivenin AMACI degil.

Bu, iki fayda birden verir: (a) kazanan yine en iyi olculmus aday olur;
(b) veri seti taban/rastgele/dogum/kurtarma tabakalarini da icerir, yani
tahminci egitilebilir hale gelir. Ayrica seri hatta **yeni bir hedef**
dogar: ayni aday, zincirin farkli derinliklerinde farkli davranir —
"baglam" artik gercek bir degisken (paralel hatta sabitti).

## 10. Maliyet — TAHMIN, asla BUTCE degil

> Asagidaki rakamlar **yalnizca planlama tahminidir**. Hicbiri bir sinir,
> deadline veya kesme noktasi DEGILDIR. Bkz. §0-HARD: sure butcesi YOK.

Havuz 50, olcek 1, olculmus birim maliyet 0,57-0,71 s/aday-adimi ile:

| tasarim | aday-adimi/olay | ~sure/olay |
|---|---|---|
| rev3 (tabakasiz, N400'de biter) | ~11.900 | ~2,0-2,4 sa |
| LADDER-2 tasinmis (N1000 dahil, tabakali) | ~19.000-20.000 | ~3,2-3,9 sa |
| + N3000 devam (tur basina 1 kez, 3 aday) | +9.000 | +1,5-1,8 sa |

Yani dogru tasarim, yanlis tasarimdan **~1,6 kat** pahali. 10 commit'lik
bir tur ~2 gun yerine ~3 gun surer. Karsiliginda veri seti kullanilabilir
hale gelir. Havuz 50 yerine 100 secilirse tabakalar daha saglikli olur
(eski referans havuz 500'du) ama olay ~2 kat daha pahalilasir — bu bir
KARAR, sessizce 50'de birakilmamali.

---

## 11. Agent'a verilecek talimat (ozet)

1. rev3'un §6.3'undeki "turnuva" bolumunu **LADDER-2 veri protokolu** ile
   degistir: 4 basamak (N50/N125/N400/N1000) + N3000 devam asamasi.
2. Her basamaga terfi **tek kuralla** degil, **tabakalarla** olsun:
   top / outcome_blind_random / **bottom**, arti `birth_random_audit`
   ve `quarantine_rescue` bagimsiz akislari; `birth_attrition` defterlensin.
3. Kotalar havuz buyuklugune oranli ve **on-kayitli** olsun
   (`campaign_schema.strata_counts` formulunu kullan).
4. `selection_context`'in 17 alani her satirda DOLU olsun — kohortu ayirt
   eden tek sey bu (rev3'teki "bilerek NULL" karari geri alinmali).
5. `anchor_suite` (8 batch cipa takimi) her ufukta kossun — yalniz izleme.
6. Tahminci hedef katalogu satirlara damgalansin: eski 21 hedef +
   §8'deki gradyan/optimizator/kapi hedefleri + seri-hatta-ozel
   "sonraki segment uzunlugu".
7. §8 icin gerekli prob serileri (gate / xz / katman-bazli gradyan)
   **on kosul** olarak ele alinsin, §9.3'e ertelenmesin.
8. Kohortlarin analizde **havuzlanmayacagi** yazili kural olsun
   (yansiz olcum = yalniz outcome_blind + birth_random).
9. Nedensel serit (treatment/control) planin ufkunda kalsin; en azindan
   sema ve alan isimleri bugunden ayrilsin ki sonradan eklenebilsin.
10. Cesitlilik kapagi (imza basina max 6), ayri seed defteri, ham-drop
    terfi kurali ve `horizon_threshold_stats` aynen tasinsin.
11. **Sure butcesi iceren HER satiri sil** (§0-HARD): turnuva butcesi,
    tur zaman tavani, degraded/budget_expired mekanigi, "Option 1/2/3"
    butce secenekleri, %30 degraded alarmi. `budget_seconds` varsayilan
    `inf` birakilir; merdiven her zaman sonuna kadar kosar.
