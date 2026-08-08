# Büyüme seçicisini kapatma planı (2026-07-30)

> ## 🔴 DURUM: REVİZYON 1 **REDDEDİLDİ** — bu plan uygulanmaz
>
> Onay denetimi: konsey `20260730-092258-council-936` (33 tur).
> Karar: **REJECT.** Bekleyen: olgu-denetimi `20260730-092327-1582227-de9120`
> (scout, koşuyor) — plandaki her sayının diskte kaynağı var mı.
>
> **Reddin özü:** *"Revision 1 **records** prior critiques but does not
> **operationalize** them: ordering, comparator equivalence, label validity,
> A0, stopping rules, and pilot validity remain unresolved."*
> Yani eleştiriler metne geçirildi, operatif plan değişmedi.
>
> Aşağıdaki §1-§9 **arşiv kaydıdır**, yürürlükte değildir. Yürürlükte olan
> tek şey §-1'deki direktiflerdir.

---

## §-1. YÜRÜRLÜKTEKİ DİREKTİFLER (konsey 936)

Bunlar akılda tutulacak şeyler değil; adım atmadan önce **buradan okunur**.

### D1 — Yarım pilot karantinada, yeniden başlatılmaz

> *The 7/24 pilot cannot support confirmation after changed labels,
> comparators, and protocol; its results must be **quarantined** and not
> restarted automatically.*

Pilot başladıktan sonra etiket, karşılaştırıcı ve protokol değişti. Yarım
koşuyu sürdürmek geçersiz bir tasarımın verisini büyütmek olur.
`results/island_4arm_2seed.jsonl` (7/24 genom) **karantina**; yeni bir
protokol onaylanmadan ne devam ettirilir ne de sonuç olarak alıntılanır.

### D2 — Üç iz AYRI yönetilir

> *Growth-strategy validation and selector/tournament validation must be
> governed **separately**. Closing one does not automatically close the
> others.*

| iz | soru |
|---|---|
| **BÜYÜME** | Büyütmek, aynı bütçeyle sıfırdan/genişleterek eğitmeyi geçiyor mu? |
| **SEÇİCİ** | Adaylar arasında ayırt edebiliyor muyuz? |
| **TURNUVA** | Canlı, olay-başına 50-aday turnuvası uygulanabilir mi? |

Mevcut plan üçünü tek kapıda karıştırıyordu. Biri düşerse diğerleri
otomatik düşmez.

### D3 — G3 bir deney değil, niyet beyanıydı

Eksik olanlar, hepsi protokole yazılmadan koşu yok:
sabit **birincil kol** · **estimand** (neyin tahmini) · **pratik
anlamlılık marjı** · **CI + tekrar kuralı** · **çokluluk düzeltmesi** ·
**uygulanabilir durdurma kaydı**.

### D4 — "Durdurma" tanımı sert olmalı

> *"Halt" must explicitly prevent restart, cancel queued GPU work, and
> quarantine outputs.*

"Başarısızsa durur" yetmez; durdurma yeniden-başlatmayı engellemeli,
kuyruktaki GPU işini iptal etmeli, çıktıları karantinaya almalı.

### D5 — REBUILD:93 bağlayıcı sayılamaz (KULLANICI KARARI BEKLİYOR)

> *REBUILD:93's authority/changeability is **unverified**; contradiction
> requires **user-authorized reconciliation** before relying on it as a
> final prohibition.*

`PLAN_EVOLUTIONAI_REBUILD.md:93` canlı turnuvayı düşürüyor. Ben bunu
bağlayıcı saydım — konsey "yetkisi doğrulanmamış" diyor. **Kullanıcı
yetkilendirmeden ne bağlayıcı sayılır ne de görmezden gelinir.**
Revizyon 2'nin temeli bu karara bağlı.

### D6 — İki aşırı genelleme geri alındı

- Verim tabanının çökmesi **yalnız o özelliği** çürütür; ham-drop
  sıralamasını veya seçicinin tamamını değil.
- `bottom_audit` yanlı olduğu için havuzlanmış ham-drop oynaklığı
  **kapatma kanıtı olarak kullanılamaz**.
- Ve tersi de yasak: *"do **not** claim that all selector development is
  permanently disproven."* Reddedilen şey plandır, seçici fikri değil.

### D7 — Revizyon 2'nin onaylanabilirlik koşulu

1. Kullanıcı yetkili **REBUILD uzlaştırması** (D5)
2. Turnuva / seçici / büyüme izlerinin **açık ayrımı** (D2)
3. **Bağımsız denetimden geçmiş, bütçe-tavanlı** protokol: geçerli
   dağıtım estimand'ı, onarılmış karşılaştırıcılar, sağlıklı etiketler,
   **otomatik durdurma kriterleri** (D3, D4)

### D9 — Olgu denetimi (scout `20260730-092327-1582227-de9120`, VERDICT: FAIL)

Her iddia **kendim doğrulandı**; scout'un kendisi de 4 sert iddiasının
2'sinde yanılmış. Karara bağlanmış hali:

**DOĞRULANDI — düzeltilecek:**

- **"Koşu dışarıdan öldü" iddiam DAYANAKSIZ.** `island.log` hata
  içermiyor (son satır yalnız semafor sızıntısı uyarısı), 56 hücrenin
  52'si `completed`, 4'ü usulünce sansürlü (`widen_match_infeasible`,
  2 genom × 2 tohum). Ölüm sebebi hakkında **hiçbir kanıt yok**; bir
  çıkarımı olgu gibi yazmışım. Plandan çıkarılacak.
- **Pareto kapısı "hiç koşulmadı" değil, DAHA KÖTÜ.**
  `growth_paradigm/2026-06-29-pareto/results/pareto_verdict.json`:
  `tiny_mode=true`, **`verdict=FAIL`**, *"insufficient val events to
  compute endpoint val_loss; grow events=3, baseline events=55"*.
  Yani tiny modda koşulmuş ve **yetersiz olay yüzünden başarısız**.
- **rho +0,741 / +0,839'un saklı artefaktı YOK.** Bu sayılar yalnız
  `analyze_dataset.py` §7 stdout'unda ve CLAUDE.md'de yaşıyor. Script'in
  `--json` seçeneği var ve kullanılmamış. **Her alıntılanan sayının
  diskte artefaktı olmalı**; aksi halde yeniden üretilemez.
- **Kompozit → ham drop geçişi 4 değil 15 çağrı yeri.**
  `autonomous_data_loop.py:111,138,219` · `promotion_policy.py:154,179,
  207,248,268,305` · `accept_ladder2.py:70,93` ·
  `accept_autonomous_loop.py:75` · `accept_phase_b_observations.py:378-418` ·
  `analyze_dataset.py:321,347,425` · `train_tabular_predictor.py:415,425`.
  Kabul testleri kompozit semantiğine **yapısal olarak bağlı**, yeniden
  yazılmaları gerekir. Benim "dört yer" tahminim ciddi biçimde eksikti.
- B1/B2/B3 blokörleri doğrulandı (boş `efficiency-floor` dizinleri;
  ablasyonda `protocol.md`/`findings.md` yok; tahminci kodu işaretsiz;
  `predictor_dataset.json` 36 örnek).

**SCOUT YANILDI — plan doğruydu:**

- *"%80,5 diskte yok"* → **yanlış**. `ablation.jsonl` 471 satırda tam
  olarak **%80,5** pozitif veriyor. Scout, birincil artefakt yerine
  **bayat HTML raporuna** (%79, 171 aday zamanından) bakmış.
  → Eylem: HTML güncellenmeli, plan doğru.
- *"19 checkpoint kaynağı yok"* → **yanlış**.
  `runs/base/scale_5/checkpoints/*.pt` = tam **19**. Scout yanlış dizine
  (`experiments/.../n1000_checkpoints/`, prob checkpoint'leri) bakmış.
- *"Satır numaraları bir kayık"* → **yanlış**.
  `PLAN_EVOLUTIONAI_REBUILD.md:93` = "Canlı ARAMA … DÜŞER",
  `:92` = doyma önkoşulu. Plandaki atıflar doğru.

**Ders:** denetim raporu da doğrulanmadan alınmaz. Bugün konsey + scout
gerçek hatalar buldu, ama scout'un 4 sert iddiasının 2'si hatalıydı ve
doğrulamasaydım planı yanlış yöne düzeltecektim.

### D8 — Süreç kuralı

Plan/SPEC tek başıma yazılıp teslim edilmez. Yazılır → commit edilir →
**council + scout** bağımsız denetime gider → iddialar tek tek doğrulanır
→ **revizyon da yeniden onaya gider**. Direktifler akılda değil, bu
dosyada tutulur.

---

## (ARŞİV) Revizyon 1 — reddedildi, kayıt için saklanıyor

Amaç: **otonom büyümeyi gerçek eğitimde açabilmek için kapatılması gereken
soruların tamamı**, her biri için yöntem, veri, maliyet ve sahip.

Revizyon 1, ilk sürümün konsey `20260730-081319-council-304` (54 tur) ve
bağımsız depo denetimi `20260730-081337-1166411-3cf45b` ile eleştirilmesi
sonucu yazıldı. **İlk sürümün sırası yanlıştı** (§1'de düzeltildi) ve
**dayandığı üç artefakt eksikti** (§4'te blokör olarak listelendi).

Diğer kaynaklar: konsey `20260729-224129-council-214`,
`20260729-080708-council-308`, `20260729-002103-council-723`.

---

## 0. Bugün nerede duruyoruz

**Karara bağlanmış olan:** seçim, küresel bir tahminciyle değil
**turnuvayla** yapılacak — her büyüme anında ~50 aday, aynı base, aynı
veri, birbirine karşı sıralama, merdivenle eleme (50 → 10 → 3).

**Çalıştığı ölçülen:** merdiven sıralaması. `outcome_blind_audit`
kohortunda N50→N125 ham drop rho'su scale_5'te **+0,741 / +0,839**;
scale_1'de **+0,22 … +0,69** (zayıf ve oynak). N125→N400 daha iyi.

**Kırık olduğu ölçülen:** eşli A/B etiketi. Kontrol kolu
(`continued_base`) **kendiliğinden kötüleşiyor** (3,8671 → 3,8773), bu
yüzden 471 adayın 471'i "kazandı". Parametre saymak (+0,829) 56 özellikli
xgboost'u (+0,676) geçiyor.

**Denendi ve işe yaramadı:** verim tabanı. τ ∈ {0…90}, hiçbiri τ=0'ı
geçmedi; N50'de verim derinlikten bağımsız, τ=0 ile τ=90 **birebir aynı
10 adayı** seçiyor.

---

## 1. ⚠️ SIRA DÜZELTİLDİ: önce "değer mi ediyor", sonra "hangisi"

İlk sürüm G1'i (top-1 vs rastgele) başa koymuştu. Konsey bunu reddetti:

> *Proceed to G1/G2 **only if legos beat widening and maintenance** under
> the declared deployment envelope.*
> *(Claude-R12/R13: "run the cheapest decision-flipping test first,
> especially balanced widening versus lego, with failure meaning immediate
> shutdown.")*

Gerekçe kesin: **lego, aynı parayla düz genişletmeyi ve sağlıklı bakımı
geçmiyorsa, legoları ne kadar iyi sıraladığımızın hiçbir önemi yok.**
Seçicinin değeri, seçilen şeyin değerine bağlı.

Yeni sıra: **G0 → G3 → (G1, G2) → G4 → G5.**

---

## 2. KAPI

### G0 — Paradigma önkoşulu: büyüme, sıfırdan-büyüğü geçiyor mu? **(HİÇ KOŞULMADI)**

`experiments/growth_paradigm/2026-06-29-pareto/protocol.md:242` açıkça
diyor: *"This PR delivers ONLY the Stage-0 harness + this protocol.md.
Stage-1 (stability check), **Stage-2 (paradigm gate)**, Stage-3 …are
follow-on tasks."* Ve *"Calling 'Faz 10 done' on a green engine without
the baselined Pareto win"* kapsam dışı ilan edilmiş.

**Bütün kapı bunu varsayıyor ama ölçülmedi.** Büyüterek elde edilen model,
aynı bütçeyle sıfırdan eğitilmiş büyük modeli geçmiyorsa G1-G5'in tamamı
anlamsız.

**Sahip:** ai-team build + kullanıcı tetikler. **Bağımlılık:** yok.
**Not:** pahalı; G3 ile paralel koşabilir ama G5'ten önce kapanmalı.

### G3 — Lego, düz genişletmeyi VE **sağlıklı bakımı** geçiyor mu? *(ilk sıraya alındı)*

**Durum: 7/24 genom, koşu dışarıdan öldü** (`.done` yok, log'da hata yok).
Devam edilebilir.

**⚠️ İlk sürümdeki kritik eksik — konsey JUDGE 1:**
> *The degraded `continued_base` does not establish growth's causal
> benefit; a **healthy maintenance comparator** is required.*

Mevcut `continued_base` kolu kötüleşiyor. Ona karşı kazanmak bir şey
kanıtlamıyor — bugün zaten 471/471 "kazandı" ve bunun sebebi buydu.
**Yeni kol eklenmeli: kötüleşmeyen bir bakım politikası** (uygun LR
takvimi, optimizatör yeniden-başlatması olmadan). Bu eklenmeden G3'ün
sonucu okunamaz.

**⚠️ Eşdeğerlik yetersiz — konsey JUDGE 3:**
> *G3 must be **exposure-, optimizer-, trainable-fraction-, and
> budget-equivalent** before ordering decisions.*

Bugün `widen_match` yalnız **parametre** eşliyor. Ve koşan veride
şüpheli işaret var: `widen_match`'in harman maskesi diğer kollardan **10
kat az** açılıyor (0,0007 vs 0,0063–0,0076) ve duvar saati **yarısı**
(255 s vs 515 s). Bu, eşit-parametrenin eşit-fırsat olmadığının somut
kanıtı olabilir. **Sonuç okunmadan önce teşhis edilmeli.**

**Kollar (revize):** `zero_port` · `incumbent` · `widen_match` ·
`continued_base` (eski, referans) · **`healthy_maintenance` (YENİ)**.
Ada rejimi bitince `joint`.

### G1 — Top-1 rastgeleyi geçiyor mu? *(G3'ten sonra)*

Konsey 214 JUDGE 10'un "önce bunu koş" dediği test. Bütün rho ölçümleri
"sıralama ne kadar doğru" diyor; bu "seçim ne kadar değerli" diyor.

**Yöntem:** N50 top-1 vs `outcome_blind_audit`'ten rastgele aday; N400
CE'de, eşit maliyette; **kazananın laneti düzeltmesi** + aile-bazlı
ön-tekilleştirme.

**⚠️ Konsey JUDGE 2 — düzeltme tek başına yetmez:**
> *Re-evaluate N400-selected finalists on **fresh data order/seed**;
> winner's-curse correction alone is insufficient.*
Yani finalistler **yeni tohum/veri sırasıyla yeniden koşulmalı**. Bu,
"mevcut veriyle dakikalar" iddiasını bozar: G1 artık küçük ama **gerçek
bir GPU koşusu** içerir.

**⚠️ Veri yeniden-kullanım riski (konsey konsensüsü):** G1 aynı kampanya
verisini kullanıyor ve orada **uyarlanabilir seçim sızıntısı, paylaşılan
base bağımlılığı** var. Kontrol: değerlendirme yalnız `outcome_blind_audit`
(bkz. §5 P1) + taze-tohum tekrarı.

### G2 — Ölçekten bağımsız sıralama var mı? *(G3'ten sonra, G1 ile paralel)*

Veri `scale_1` + `scale_5` + `scale_10`'da **tam da bunun için** toplandı;
gerçek eğitimde bu ölçeklerde büyütmeyeceğiz. **Hiç ölçülmedi.**

**Yöntem:** 33+ prob metriğinin tamamı, jenerasyon içinde z-skorlanmış
(mutlak büyüklükten arındırma), bir ölçekte eğit → **diğerinde** test
(s5→s1, s1→s5, s1+s5→s10). Değerlendirme yalnız `outcome_blind_audit`.

**Veri:** mevcut. **Maliyet: dakikalar.**

### G4 — 400 adımlık sıralama milyar token'a taşınıyor mu?

Konsensüs: *N50/N125 rank validity does not license N400-to-billion-token
extrapolation.* Ucuz sınır: `scale_5`'in 19 olgunluk checkpoint'inde aynı
sondayı koş, sıralamanın bozulma hızını ölç.

**⚠️ Konsey JUDGE 6 ekliyor:** aynı finalistler için **hem bağımsız prob
sıralaması hem eşit-bütçeli ortak-eğitim sıralaması** doğrulanmalı —
ikisinin aynı sırayı vermesi garanti değil.

### G5 — Çok-olaylı politika: onlarca büyüme boyunca ne birikiyor?

Turnuva politikası vs planlı yoğun genişletme vs hiç büyümeme vs rastgele.
Teşhis: **yörünge-korelasyonu etkin çeşitlilik** (görünür entropi yetmez).

**⚠️ Konsey JUDGE 5 ekliyor — planda hiç yoktu:**
> *Measure **inter-event option value**, reachable architectures,
> optimizer capacity, and checkpoint/precision degradation.*
Yani bir büyüme seçimi **gelecekteki büyüme kapasitesini tüketebilir**.
Bugünkü en iyi seçim, yarın ulaşılabilir mimari kümesini daraltıyorsa
uzun vadede kaybettirir. Bu, tek-olay metriklerinin göremeyeceği bir
arıza.

---

## 3. Kapının parçası olmayan açıklar

**A0 — Üretici tavanı *(YENİ, konsey JUDGE 4)*.**
> *The fixed candidate pool may impose a **generator ceiling**, so
> selector quality cannot be separated from pool quality.*
50 aday hep aynı dar aileden geliyorsa, mükemmel seçici bile kötü bir
havuzdan iyi bir şey çıkaramaz. **Mevcut havuz vs mekanizma-çeşitli havuz,
aynı seçici ve aynı rastgele politika altında** karşılaştırılmalı. Planın
ilk sürümünde bu soru hiç yoktu.

**A1 — Verim hedefin neresinde? (AÇIK, kullanıcının asıl isteği).** Verim
bir *sıralama düzeltmesi* olarak işlemiyor (ölçüldü). Bütçe kısıtı /
kabul eşiği / Pareto seçimi olarak nerede duracağı belirsiz. Mevcut
etikette 471 adayın yalnız **2'si** Pareto sınırındaydı — gerçek ödünleşme
yoktu. G3'ün `widen_match` kolu gelince yeniden ölçülmeli.

**A2 — İlk eleme basamağı ölçeğe göre.** 9M'de 50 adım zayıf, 125 daha
iyi; 28,7M'de 50 yeterli. Kural: hedef ölçekte ölç, varsayma. G2 transfer
verirse ucuzlar.

**A3 — Kimse geçemezse.** Konsey: körlemesine büyütme; varsayılan
**koru/atla**. Yerel arızada sınırlı genişletme, genel arızada atla.
Motora bağlanmalı.

**A4 — Keşif payı.** Hem çeşitlilik için hem **sonraki turların
kalibrasyonu** için gerekli (kalibrasyon seçilmiş kazananlarla değil,
sonuçtan-kör örneklerle yapılır).

**A5 — Gerçek maliyet muhasebesi.** `cost.flops_per_token` kampanya
verisinde **null**; pilotta FLOP analitik ama gradyan-checkpoint'li
kollarda yeniden-hesap terimi yok (bayrak kaydedildi). Token eşitlemek
yetmez: FLOP + optimizatör işi + bellek/bant + duvar saati.

**A6 — Bağlantı tasarımı.** Kapı medyan %7,2 (en kötü %34) bütçe yiyor,
kesince kayıp CE'nin %0,0030'u, tavan %0,4-1,7. Ucuz varyantlar konsey
tarafından **donduruldu**: G3'ün ortak-kazanç kuralı geçilmeden açılmaz.

**A7 — Derin yığın / temsil çökmesi.** 256 katman, 30k adım: katılım
oranı **0,187 sabit**, ardışık kosinüs **0,9998**. Ölçüm var, **findings.md
yok**.

---

## 4. 🔴 BLOKÖRLER — planın kendi kanıt zinciri eksik

Bağımsız denetim, planın **alıntıladığı üç şeyin depoda olmadığını**
buldu. Bunlar kapanmadan plan kendi kaynaklarını gösteremiyor:

| # | eksik | kanıt | eylem |
|---|---|---|---|
| B1 | `growth_selection/2026-07-29-efficiency-floor/` — `code/` ve `results/` **BOŞ** | ana depoda 0 dosya; artefaktlar yalnız ai-team worktree'sinde, merge edilmedi | worktree'den merge et + `findings.md` yaz |
| B2 | `port_routing/2026-07-29-connection-ablation/` — **`protocol.md` YOK, `findings.md` YOK** | yalnız `code/` + `results/`; plan A6 sayılarını alıntılıyor | ön-kayıt geriye dönük yazılamaz → **sonradan-yazılmış** olarak açıkça etiketle + findings.md |
| B3 | Bayat `predictor_dataset.json` (36 örnek, diskte 471) + `train_paired_xgboost.py`, `feature_registry.py`, `paired_predictor_protocol.md` hâlâ işaretsiz | plan §5 bu yolu terk ediyor ama kod "canlı" görünüyor | `SUPERSEDED` notu ekle |

**B2 bir süreç ihlali:** ablasyonu ön-kayıt yazmadan koştum, CLAUDE.md'nin
deney klasörü kuralına aykırı. Sayılar geçerli ama **ön-kayıtlı değil** ve
öyle sunulmamalı.

---

## 5. 🔴 ÇELİŞKİLER — ana planla uzlaştırılmalı

**C1 — `PLAN_EVOLUTIONAI_REBUILD.md:93` turnuvayı AÇIKÇA DÜŞÜRÜYOR:**

> *"**Canlı ARAMA (turnuva/triage/sampling/paired-CI seçimi) DÜŞER**
> (proje kanıtı: sinyal-güdümlü seçim ters-öngörücü). Karşılaştırma
> araç-kiti (CRN+paired-CI) SİLİNMEZ → `experiments/ab_harness/`'e taşınır."*

Bu plan turnuvayı **geri getiriyor** ve gerekçesi ana planın gerekçesiyle
doğrudan çelişiyor. İkisinden biri yanlış:
- ya "sinyal-güdümlü seçim ters-öngörücü" bulgusu bugünkü ölçümlerle
  (scale_5'te rho +0,74/+0,84) geçersiz kalmıştır,
- ya da bugünkü rho'lar hâlâ ters-öngörücü bir rejimi ölçüyordur.

**G1 tam olarak bu çelişkiyi çözecek testtir** (top-1 rastgeleyi geçiyor
mu). Ana plan güncellenmeden turnuva yolu resmî sayılamaz. Bu bir
uzlaştırma notu olarak `PLAN_EVOLUTIONAI_REBUILD.md`'ye yazılmalı.

**C2 — `REBUILD.md:92`: "önce küçük dense modeli SONUNA kadar yak
(mutasyon kapalı, ~50-60B token) → gerçek doyma → sonra büyü."** Bu
plan doyma önkoşulundan hiç bahsetmiyor. Turnuva ne zaman tetiklenecek?

**C3 — `docs/plans/2026-07-09-multi-target-growth-predictor-roadmap.md`
hâlâ "current-pause" durumunda** ve xgboost yolunu tarif ediyor. Bu plan
onu terk ediyor. Resmî olarak kapatılmalı.

**C4 — Kod geçişi bedava değil.** "Sıralama ham drop ile" kararının
canlı hatta karşılığı **yok**:
- `autonomous_data_loop.py:112` — `composite_scores` docstring'i birebir
  şöyle: *"Cost-normalized composite per candidate_id (**raw loss is NEVER
  the signal**)"*. Karar hattın tasarım niyetiyle doğrudan çelişiyor.
- `autonomous_data_loop.py:219` — `composite_fn=composite_scores` terfi
  planına geçiriliyor; ham-drop yolu mevcut değil.
- `accept_ladder2.py:93` — *"B bottom stratum == composite tail"* iddiası
  ham-drop kuralında **geçersiz** olur; test göçü gerekiyor.
- `promotion_policy.py` composite'i tüketiyor.

Planın ilk sürümünde bu geçişin maliyeti hiç yoktu.

---

## 6. Süreç açıkları

| # | açık | durum |
|---|---|---|
| P1 | `bottom_audit` yansız sanılıp havuzlandı → rho yapay sıfır | düzeltildi, CLAUDE.md kuralı |
| P2 | Tek ölçekten genelleme | düzeltildi, kural |
| P3 | Hazır `analyze_dataset.py` varken scratchpad script'i | kural var, **ihlal tekrarlandı** |
| P4 | Son konuşulana kilitlenip ana resmi kaybetme | tekrarlanıyor |
| P5 | Pilot dışarıdan öldü (7/24), `.done` yok | devam ettirilecek |
| P6 | Bayat `predictor_dataset.json` | B3 |
| P7 | Disk %95 dolu (75G runs, 40G data, 35G _archive) | kullanıcı kararı |
| P8 | 2 bloklu ai-team işi, ölü kayıt | temizlenecek |
| P9 | **Plan tek başıma yazıldı, denetim sonradan geldi** | bundan sonra plan yazımı = yazım + denetim birlikte |

---

## 7. Sıra

```
BLOKÖRLER ÖNCE (ucuz, ben):
  B1 efficiency-floor artefaktlarini merge et + findings.md
  B2 ablasyon: findings.md + "sonradan yazildi" etiketi
  B3 predictor kodunu SUPERSEDED isaretle
  A7 derin yigin findings.md
  C1/C2/C3 uzlastirma notu -> PLAN_EVOLUTIONAI_REBUILD.md

PARALEL (GPU):
  G3 pilot devam (7/24 -> 24/24) + YENI healthy_maintenance kolu
     + widen_match esdegerlik teshisi (maske 10x dusuk, wall yarisi)
  G0 paradigma kapisi (buyume vs sifirdan-buyuk) -- hic kosulmadi

G3 SONUC VERINCE:
  lego widening+maintenance'i GECEMEZSE -> secici calismasi DURUR (konsey:
      "failure meaning immediate shutdown"); A6/G1/G2 anlamsiz
  GECERSE -> G1 (top-1 vs rastgele, TAZE TOHUM tekrariyla) + G2 (olcek
      transferi) paralel; A2 kurali yazilir

G1 CELISKIYI COZER:
  pozitif -> REBUILD.md:93 guncellenir, turnuva resmi yol olur
  negatif -> ana plan hakliydi, turnuva dusuruldugu yerde kalir

SONRA:
  G4 uzun ufuk (+ prob-siralamasi vs ortak-egitim-siralamasi)
  G5 cok-olayli politika (+ olaylar-arasi opsiyon degeri)
  A0 uretici tavani
  -> A3/A4 motora baglanir -> SINIRLI KANARYA (sert durdurma kuraliyla)
```

---

## 8. Kapının yakalayamayacağı arıza (konsey uyarısı)

> *Passing G1–G5 can still consume future growth capacity or cause delayed
> operational/optimization failure.*

G1-G5'in hepsi geçse bile şunlar açık kalır: **olaylar-arası opsiyon
değeri** (bugünkü seçim yarınki mimari uzayını daraltabilir), optimizatör
kapasitesinin tükenmesi, checkpoint/hassasiyet bozulması. Bu yüzden kapı
geçilse bile konseyin şartı değişmiyor: **yalnız sınırlı kanarya, sert
sıralı durdurma kuralıyla.** Kısıtsız otonom büyüme yok.

---

## 9. Kapsam dışı (bilinçli)

- Küresel tahminci (xgboost) eğitimi — turnuva onu gereksiz kılıyor,
  eşli A/B etiketi kırık. Veri saklanır, silinmez.
- Ucuz bağlantı varyantları — A6, G3'e bağlı.
- Yeni mimari ekseni havuza almak — KDA/AttnRes kayıtlı, havuz dışı.
