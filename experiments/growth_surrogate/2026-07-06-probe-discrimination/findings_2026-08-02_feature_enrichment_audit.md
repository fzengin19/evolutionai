# 2026-08-02 — Özellik zenginleştirme önerisinin denetimi

**Soru:** ham prob verisine 11 yeni türetilmiş özellik eklemek, aday
sıralamasını iyileştirir mi? Ve mevcut veriyi 50.000 satıra kadar
büyütmeye devam etmeli miyiz?

**Kısa cevap:** 11 özelliğin 9'u ya zaten var, ya tanımsız, ya da
kullanılamaz. 2'si gerçekten yeni. Tek sınırlı bir ölçüm hak ediyor;
program hâline getirmeyi hiçbir kanıt desteklemiyor. 50.000 hedefi
yanlış büyüklüğü ölçüyor.

Kaynaklar: `ai council 20260802-150823-council-562` (3 tur + hakem),
`ai agent scout 20260802-150832` (çıkarıcı envanteri, PASS),
`ai agent scout 20260802-152514` (etiket döngüsellik denetimi).
Sayısal ölçümler koordinatör tarafından doğrudan alındı.

---

## 1. Veri gerçekte ne kadar (ölçüldü)

| dosya | satır | prob GPU süresi |
|---|---|---|
| `results/scale_1/dataset.jsonl` | 7.819 | 84,1 sa |
| `results/scale_5/dataset.jsonl` | 1.850 | 49,7 sa |
| **canlı toplam** | **9.669** | **133,8 sa** |
| + 3 arşiv kampanyası | 4.540 | — |

GPU süresi `probe.cost.step_time × steps_completed` toplamıdır; kurulum,
değerlendirme, checkpoint yazımı **hariç**, yani gerçek maliyetin
**ALT SINIRI**.

Telemetri bütünlüğü: `island_layer_grad_rms_series`, `xz_rel_dist_series`
ve `gate_value_series` her iki dosyada da **%100** mevcut, hepsi şema
sürüm 7. Eksik-alan/null politikası bu veri için gereksiz.

⚠️ **scale_10 bu iş için kullanılamaz:** `results/autonomous_growth_
dataset.jsonl` (455 satır) eski şema — katman-bazlı gradyan telemetrisi
yok ve geriye dönük üretilemez. Yani ölçekler-arası transfer sorusunda
elde **iki** nokta var, üç değil.

Aday derinliği (blok içi katman sayısı):

| derinlik | scale_1 | scale_5 |
|---|---|---|
| 1 | 1.923 | 484 |
| 2 | 1.931 | 454 |
| 3 | 1.933 | 403 |
| 4 | 2.032 | 509 |

Adayların ~%25'i tek katmanlı, ~%49'u en fazla iki katmanlı.

---

## 2. Önerilen 11 özelliğin triyajı

**Zaten var (4):**

| önerilen | mevcut alan |
|---|---|
| `loss_drop_per_param` | `features.loss_improvement_per_mparam` |
| `loss_drop_per_second` | `features.loss_improvement_per_second` |
| `early_late_gradient_ratio` | `features.gradient_summary.early_slope`/`late_slope` |
| `gradient_imbalance` | `features.layer_grad_summary.cv` |

⚠️ Hakemin haklı itirazı: son ikisi için "yakın kopya" iddiası formül
karşılaştırmasıyla kanıtlanmadı. Birim/pencere/payda farklıysa aynı
değildirler. Atmadan önce alan düzeyinde eşitlik gösterilmeli.

**🔴 `loss_drop_per_param` YAPISAL olarak kullanılamaz — sadece kopya
değil.** Kayıtlı kampanyada terfi kararını veren bileşik şudur
(`autonomous_data_loop.py:119-125`):

    z(loss_improvement_per_mparam) + 0.5·z(improvement_acceleration)
      + 0.3·island_grad_alive_ratio − 0.5·z(max_loss_spike_pct)

Yani `loss_improvement_per_mparam`, **hangi satırların uzun ufukta var
olduğunu belirleyen mekanizmanın kendisi**. Denetim kohortunda bile onu
tahminci olarak değerlendirmek, veri kümesinin şeklini belirleyen
büyüklüğü değerlendirmek demektir. Korelasyonla değil, **inşa gereği**
elenir.

*(Not: bu kayıtlı KAMPANYA'nın kuralı. Canlı turnuva `rank_by_raw_drop`
kullanıyor — üretimde böyle bir sorun yok. Ama veriyi okuyan herkes,
yanlı kohortun yanlılığının "ham düşüş" değil "bileşik" şeklinde
olduğunu bilmek zorunda.)*

**Derinlikte tanımsız (3):** `input/middle/output_gradient_share` tek
katmanda dejenere (aynı katman hem giriş hem çıkış), iki katmanda "orta"
yok — satırların ~%49'u. `gradient_share_entropy` tek katmanda tanım
gereği 0, `gradient_center_of_mass` tek nokta.

Konseyin ortak uyarısı: bu özellikler **derinliğin daha iyi bir
tahmincisi** olabilir, gradyan yapısının değil. Proje bu tuzağa bir kez
düştü ([[project_predictor_target_is_size_proxy_2026_07_29]]).

**Gerçekten yeni (2):** `loss_drop_per_xz` ve `gate_change_per_xz`.
Sebebi: `xz_rel_dist` (optimizatörün kat ettiği göreli mesafe),
boyut-tabanlı **olmayan** tek normalleştirici, ve ham düşüşün gerçek
zaafını hedefliyor — *devasa bir optimizatör adımıyla satın alınmış ucuz
düşüş*.

**Listede olmayan asıl eksik:** `candidate_genome.depth` `features`
bloğunda **hiç yok**. Dürüst temel "ham düşüş" değil, **"ham düşüş +
derinlik"**. Muhtemelen derinliği eklemek, o 7 gradyan özelliğinin
vermeye çalıştığı şeyi zaten veriyor.

---

## 3. Etiket döngüselliği — hüküm nüanslı

Konseyin hakemi bunu bloklayıcı kapı ilan etmişti: *etiket adayın kendi
skorundan türüyorsa tüm çalışma iptal.*

**Döngüsel olan:** "terfi etti mi" ikili etiketi. `ranked_promotion` ve
`bottom_audit` satırlarına giriş, adayın **kendi** önceki satırından
hesaplanan bileşikle karar veriliyor (`promotion_policy.py:206-219`).

**Döngüsel OLMAYAN:** N125/N400/N1000 ham düşüş **değerleri**. Her biri
**taze yüklenmiş base üzerinde yeniden koşturulmuş bir prob**
(`phase1_gonogo.py:146-175`, "Fresh base per dock (independence)").
Önceki satırdan kopyalanmıyor.

**⇒ Geçerli ölçüm:** N50 özellikleri → N125 ham düşüşü, **yalnız**
`selection_context.selection_reason ∈ {outcome_blind_audit,
birth_random_audit}` satırlarında. O satırlara giriş tohumlanmış
**tekdüze rastgele çekiliş** (`selection_probability: 0.1`,
`probability_origin: m_over_eligible_pool`), adayın kendi skorundan
bağımsız.

⚠️ **Nitelemesi şart:** çekiliş **sağlık kapısını geçmiş** satırlar
arasından tekdüze (`promotion_policy.py:183-184`), tüm adaylar arasından
değil. Bu bir kusur DEĞİL — üretim de yalnız sağlıklı adayları sıralıyor,
yani kohort tam olarak iyileştirmeye çalıştığımız kararla eşleşiyor. Ama
"yansız" kelimesi niteliksiz bırakılırsa bir sonraki okuyan fazla iddia
eder.

🔴 **Alan adı düzeltmesi:** kohort `selection_context.selection_reason`
alanında; `selection_context.source` **değil** (o üreteç kökenini
tutuyor: `least_seen` / `random`). `source == "outcome_blind_audit"`
sorgusu **sıfır** satır döndürür. Koordinatör bu hatayı bir kez yaptı,
denetim yakaladı.

Kohort sayıları (`selection_reason`):

| kohort | scale_1 | scale_5 |
|---|---|---|
| `initial_generation` | 5.273 | 1.340 |
| `ranked_promotion` | 1.410 | 282 |
| **`outcome_blind_audit`** | **610** | **122** |
| `bottom_audit` | 410 | 82 |
| `birth_random_audit` | 116 | 24 |

Hem N50 hem N125 satırı olan yansız aday: **scale_1 = 500, scale_5 = 100**.

**Şampiyon etiketi hiçbir yerde kayıtlı değil** — ne satırlarda ne
manifestlerde. Elde olan bağımsız hedef, uzun ufuktaki taze ham düşüş.

---

## 4. 🔴 Asıl kısıt: güç, hacim değil

500 ve 100, **jenerasyonlar boyunca havuzlanmış** sayılar: scale_1 = 10
jenerasyon × ~50, scale_5 = **2** jenerasyon × ~50. Her jenerasyon
**farklı bir base checkpoint'i**. Havuzlamak 10 ayrı rho'yu karıştırır ve
`CLAUDE.md`'nin kendi tablosu scale_1 obb rho'sunun +0,277 … +0,694
arasında salındığını gösteriyor.

**⇒ Ölçüm jenerasyon-İÇİ yapılmalı:** her model için jenerasyon başına
rho hesapla, sonra **eşli farkları** karşılaştır. scale_1'de **10 eşli
fark** (gerçek ama mütevazı bir test), scale_5'te **2** (yalnız yön
okuması, hüküm değil).

Havuzlanmış-rho betiği ile jenerasyon-eşli betik **farklı kodlardır**;
SPEC çıkmadan bu sabitlenmeli, yoksa yanlışı yazarız.

Uzun ufukta yansız satır çok kıt — 10 jenerasyon boyunca birikimi:

| ufuk | scale_1 | scale_5 |
|---|---|---|
| N125 | 500 | 100 |
| N400 | **100** | **20** |
| N1000 | **10** | **2** |

Denetim kotası verinin en pahalı olduğu yerde daralıyor: N125'te %10,
N400'de %5, N1000'de %2.

---

## 5. Çıkarıcı envanteri (scout PASS)

- **Tek çıkarıcı:** `metrics.all_features(tel, broken=None)`
  (`metrics.py:593-608`). `layer_grad_summary` (`:540-573`) ve
  `gate_summary` (`:576-590`) aynı dosyada saf yardımcılar.
- ✅ **Çevrimdışı yeniden koşabilir** — telemetri sözlüğünün saf,
  belirlenimci fonksiyonu; kabul testi iki kez çağırıp eşitliği
  karşılaştırıyor (`accept_phase_b_observations.py:200-214`).
  **Geri-doldurma GPU İSTEMEZ.** Kullanıcının tasarımı çalışır.
- ⚠️ Registry sürümü **elle iki yerde**: `feature_registry.py:24` ve
  döngüsel import'tan kaçınmak için sabit kodlanmış literal
  `campaign_schema.py:435`; ikisini eşit tutan bir kabul testi var
  (`accept_ladder2.py:147-159`). Otomatik artırıcı yok.
- ⚠️ Yeni özellik anahtarları satır doğrulamasını **kırmaz**
  (`enrich_row` sözlüğü kopyalıyor), ama tahminci matrisinden
  **varsayılan-red** ile dışlanır (`feature_registry.allowed_flat_key`).
  Yani yeni özellik kayda geçmeden kullanılamaz.
- ❌ Depoda **geri-doldurma/göç betiği yok**; `adapt_legacy_row`
  salt-okunur.

**⇒ Ölçüm registry'ye HİÇ dokunmadan koşabilir:** iki xz özelliğini
analiz betiğinde bellekte hesapla. Registry artırma + geri-doldurma
**yalnız ölçüm geçerse**.

---

## 6. "50.000 satıra kadar toplamaya devam edeyim mi?" — HAYIR

Üç sebep:

1. **Maliyet.** 9.669 satır 133,8 GPU-saati (alt sınır). 50.000'e aynı
   karışımla çıkmak ≈ 5,2× ≈ **~690 GPU-saati ≈ 29 gün kesintisiz** —
   Koşu A'nın ihtiyaç duyduğu tek kartta.
2. **Yanlış şeyi büyütür.** Satırların ~%80'i `ranked_promotion` /
   `bottom_audit` — yanlı kohortlar. 5× büyütmek N400 yansız satırı
   100 → ~520 yapar; hâlâ küçük.
3. **Darboğaz kota tasarımı.** Aynı GPU saatini N400/N1000 denetim
   kotasını yükseltmeye harcamak, uzun ufuklu yansız satırı kat kat
   ucuza alır.

**Bunun yerine değerli olan üç iş** (hiçbiri 50.000 gerektirmiyor):
(a) uzun ufukta denetim kotasını yükselt; (b) scale_10'a **güncel
telemetriyle** bir jenerasyon — ölçekler-arası transfer için üçüncü
nokta; (c) geriye dönük üretilemeyen telemetriyi (update/weight oranı,
aktivasyon) kayıt hattına ekle, ki bundan sonraki her satır taşısın.

---

## 7. Önerilen tek sınırlı ölçüm (öldürme koşuluyla)

Mevcut `code/analyze_dataset.py`'ye **eklenir** (yeni betik yazılmaz,
[[project_scale_sizes_and_analyze_script]]).

- **Kohort:** yalnız `selection_reason ∈ {outcome_blind_audit,
  birth_random_audit}`. `bottom_audit` ve `ranked_promotion` HARİÇ.
- **Etiket:** N125 ham düşüşü (taze prob).
- **Karşılaştırılan modeller:** `ham` · `ham + derinlik` ·
  `ham + derinlik + loss_drop_per_xz + gate_change_per_xz`.
- **`loss_drop_per_param` dahil EDİLMEZ** (§2, inşa gereği).
- **İstatistik:** jenerasyon başına rho, sonra **eşli farklar** —
  scale_1'de 10 çift (hüküm), scale_5'te 2 çift (yalnız yön).
- **Transfer:** scale_1'de kur, scale_5'te test et.
- **Registry'ye dokunulmaz**, geri-doldurma yapılmaz.
- 🔴 **ÖLDÜRME KOŞULU:** scale_1'in eşli farklarında `ham + derinlik`'i
  geçmezse, 11 özellik hattı **kapanır**. Yineleme yok.

Konseyin üç üyesinin de beklenen değer tahmini: **DÜŞÜK**. İki denetim
raporunda bunu yükselten hiçbir şey çıkmadı.

---

## 8. Bu çalışmaya girmeyen, kaydedilen fikirler

- **`anchor_observation`** — her iki dosyada %100 mevcut ve bağımsız
  ölçülmüş (8 sabit çapa penceresi), ama çapalar belirli bir base
  checkpoint'ine bağlı, yani **jenerasyonlar arası karşılaştırılamaz** —
  ve ölçüm tam da o eksende koşuyor. Ayrı bir gelecek hedefi olarak
  kaydedildi.
- **Koşullu politika sorusu** — "hangi model durumu hangi LEGO tipini
  çağırır?" Veri destekliyor (`candidate_genome.layers[]` her katmanın
  dikkat/FFN/norm tipini taşıyor) ve 9.669 satırda hiç sorulmadı. Bu bir
  sıralama sorusu değil; ayrı bir araştırma yönü.
- Konseyin önerdiği, listede olmayan diğer adaylar: kapı-ağırlıklı
  gradyan (`gate_value_series × island_grad_rms_series`),
  `crn_delta_series` gecikme-1 otokorelasyonu (salınım), göreli düşüş
  (`crn_delta_series / crn_base_loss_series`).

---

## 9. ODAK ile ilişkisi

Bu ölçüm **GPU istemiyor** ve tek bir betik eklemesi, yani Koşu A ile
kart için yarışmıyor. Ama ODAK'ın "tam bir adım" kuralıyla yarışıyor.

**ŞU ANKİ ADIM G5 olarak kalır.** Bu, öldürme koşulu önceden yazılmış,
sınırlı **tek** bir ölçümdür — bir program değil.

---

# EK (aynı gün, akşam) — ÖLÇÜM SONUCU: mekanik hüküm GEÇTİ, ama BENİMSEME kararı HAYIR

Ölçüm koştu (`ai build 20260802-160244-build-997513`). Sonuçlar
koordinatör tarafından **bağımsız olarak yeniden üretildi** — rapora
güvenilmedi, ridge sıfırdan kuruldu ve aynı sayılar çıktı.

## 1. scale_1 içinde: büyük ve tutarlı kazanç (BEKLENTİNİN TERSİ)

Dışarıda-bırakılmış jenerasyon rho'su, yansız kohort, N50 → N125:

| model | rho |
|---|---|
| A — ham düşüş | +0,372 |
| B — ham + derinlik | +0,431 |
| C — + iki xz oranı | **+0,780** |

`rho_C − rho_B` = **+0,346**, bootstrap %95 CI **[+0,256, +0,404]**,
10 jenerasyonun 9'unda pozitif. SPEC'in öldürme koşulu mekanik olarak
**GEÇTİ**.

Aşırı uyum değil: aynı jenerasyona uydurulmuş rho 0,754, dışarıda
bırakılmış 0,780.

## 2. Kazancı hangi özellik yapıyor — ayrıştırıldı

| model | rho |
|---|---|
| `drop` | +0,372 |
| `drop + drop_per_xz` | +0,371 (**sıfır katkı**) |
| `drop + gate_per_xz` | **+0,640** |
| `drop + derinlik + gate_per_xz` | +0,660 |
| dördü | +0,780 |

Özellikler arası Spearman: `drop_per_xz` ↔ `drop` = **+0,920** (neredeyse
aynı şey), `gate_per_xz` ↔ `drop` = **+0,275** (gerçekten tamamlayıcı).

⇒ **İş yapan özellik `gate_change_per_xz`.** `drop_per_xz` tek başına
hiçbir şey eklemiyor; tam modeldeki katkısı bir **bastırıcı değişken**
etkisi (drop ile 0,92 korele, artık varyansı bilgi taşıyor) — "yeni
sinyal" değil, etkileşim.

Yön: kapı değişimi / optimizatör mesafesi **DÜŞÜK** olan aday, uzun
ufukta **DAHA İYİ**. Yani kapısı zorla açılan blok kötü. Bu,
[[project_integration_bottleneck_2026_07_28]] ile birebir örtüşüyor
("optimizatör zorlanan kapıyı geri itiyor") ve `gate_value_series`'in
blok harman maskesi olduğu bilgisiyle mekanik olarak anlamlı.

## 3. 🔴 AMA ÖLÇEKLER ARASI ÇÖKÜYOR — benimseme kararını bu belirler

scale_1'de kur → scale_5'te test et:

| model | scale_5 gen 0 | scale_5 gen 1 |
|---|---|---|
| A — ham | +0,686 | +0,822 |
| B — ham + derinlik | **+0,809** | **+0,863** |
| C — + iki xz | **+0,446** | **+0,287** |

Ve scale_5'in **kendi içinde** (kendi verisiyle kurulunca)
`rho_C − rho_B` = +0,004 ve −0,045 — yani **hiç kazanç yok**.

⇒ İki xz özelliği scale_1'e **özgü**. Ölçek değişince kazanç sıfırlanıyor
ve transfer edildiğinde **aktif olarak zarar veriyor** (0,86 → 0,29).
Bu, bir rejime uydurulmuş özelliğin klasik imzası.

Projenin asıl açık sorusu tam olarak buydu ("ölçekten BAĞIMSIZ sıralama")
ve cevap net: **bu özellikler taşınmıyor.**

## 4. 🔴 ÖLDÜRME KOŞULUM YANLIŞ TASARLANMIŞTI — kendi hatam

SPEC §8 hükmü **yalnız scale_1'in eşli farkına** bağlamış, ölçekler-arası
sonucu "yalnız yön, hüküm taşıyamaz" diye kenara koymuştu. Gerekçe n=2
idi ve istatistiksel olarak savunulabilirdi.

Ama buradaki fark marjinal değil: **0,86 → 0,29**. n=2'de bile bu
gürültü olamaz. Yani mekanik hüküm "GEÇTİ" diyor, veri "BENİMSEME" diyor.

**Ders:** öldürme koşulu, ölçümün kendisinin cevaplamak için tasarlandığı
soruyu (ölçekten bağımsızlık) kapsamalıydı. Mekanik bir eşiği tek bir
ölçeğe bağlamak, o eşiği asıl sorunun dışına düşürdü. Hüküm cümlesini
sayıya değil, **karara** bağlamak gerekirdi.

## 5. KARARLAR

**(a) İki xz özelliği BENİMSENMİYOR.** Registry artırımı ve
geri-doldurma **YAPILMAYACAK**. Sebep hükmün kendisi değil, ölçekler
arası çöküş.

**(b) `candidate_genome.depth` özellik bloğuna GİRMELİ.** Tek başına
küçük ama tutarlı: scale_1 içinde +0,061, ve **transfer ediyor** —
scale_5'te ham düşüşü 0,686 → 0,809 ve 0,822 → 0,863 yükseltiyor. Ucuz,
zaten kayıtlı, ve şu an `features` bloğunda hiç yok. Bu, ölçümün
gerçek kazanımı.

**(c) `gate_change_per_xz` bir MEKANİK İZ olarak kaydediliyor**, sıralama
özelliği olarak değil. Ölçek-içinde güçlü ve tamamlayıcı; kapı
dinamiğinin uzun-ufuk başarısını öngördüğünü söylüyor. Entegrasyon
darlığı çalışmasına bağlanacak bir bulgu, turnuva sıralayıcısına
konacak bir sayı değil.

**(d) 11 özellik hattı KAPANDI.** Yineleme yok.

## 6. Açık bırakılanlar (dürüstçe)

- scale_5'in kendi içindeki hüküm **KARARSIZ** kalır: 2 jenerasyon,
  güven aralığı hesaplanamaz. C-B'nin orada sıfır çıkması "kesin sıfır"
  değil, "ölçülemedi"dir. Ama transfer sonucu ayrı ve daha güçlü bir
  kanıt.
- Bu ölçüm **küresel rho** ölçtü; üretimin gerçek kararı 50 adayın
  ilk 10'unu kesmek. Konsey bunu (top-k tutma) söylemişti, SPEC'e
  koymadım. `depth`'in benimsenmesi bundan etkilenmez (zaten ucuz ve
  transfer ediyor), ama "kimin elendiği değişir mi" sorusu ölçülmedi.
- Hattın test denetçisi test takımını **yetersiz** buldu (8 bloklayıcı
  boşluk). Yukarıdaki sayılara güveniyorum çünkü **kendim bağımsız
  yeniden ürettim**; ama hattın kendi test kalitesi henüz yeşil değil.

---

# 🔴 DÜZELTME (aynı gün) — karar (b) YANLIŞTI: `depth` zaten matriste

Yukarıdaki **karar (b)** şöyle diyordu: *"`candidate_genome.depth`
özellik bloğuna GİRMELİ ... şu an `features` bloğunda hiç yok."*
**Bu, bir eylem maddesi olarak yanlıştı.** Dış inceleme itiraz etti,
doğrudan kontrol edildi ve itiraz haklı çıktı.

## Kanıt (salt-okunur, doğrudan çalıştırıldı)

- `feature_registry.py:73` — `_rec("candidate_genome.depth", "genome",
  _S.PROPOSAL, "metadata", eligible=True, units="layers")`.
  Yani **zaten tahminci-uygun**.
- `feature_registry.py:306` — `genome__depth` → `candidate_genome.depth`
  düzleştirme eşlemesi tanımlı.
- `accept_phase_b_observations.py:564` — bir kabul testi
  `FR.allowed_flat_key("genome__depth")`'i **zaten pinliyor**.
- Gerçek matris kuruldu (`predictor_dataset.build_examples`, scale_1,
  `AFTER_N50` → `quality_n125_loss_improvement`, tüm kohortlar):
  **2.046 örnek, 124 özellik sütunu**, ve `genome__depth` **var**,
  değerleri `{1: 412, 2: 515, 3: 549, 4: 570}`. **Tekrar (duplicate)
  yok** — "depth" içeren tek sütun o.

⇒ Tahminci hattına `depth` eklemek diye bir iş **yok**. Registry
artırımı yok, geri-doldurma yok, kod değişikliği yok.

## Hatanın kaynağı

"`features` bloğunda yok" gözlemi **doğru** (depth `candidate_genome.*`
altında yaşıyor). Ama tahminci matrisi `features` bloğundan değil
**registry'den** kuruluyor. Yanlış kabı doğru sanıp eksiklik ilan ettim.

## Ölçüm sonucundan geriye ne kalıyor

Ölçümün depth hakkında söylediği şey geçerli, ama **eksik bir özellik
bulgusu değil, mevcut bir özelliğin DEĞERİ hakkında bir bulgu**:

- scale_1 içinde depth eklemek ham düşüşü +0,372 → +0,431 yapıyor
  (**+0,061**, küçük).
- Ölçekler arası **taşınıyor**: scale_5'te 0,686 → 0,809 ve
  0,822 → 0,863. Bu, iki xz özelliğinin tam tersi davranış.

## Geriye kalan GERÇEK açık soru — ama şimdi eylem değil

**Canlı turnuva** `rank_by_raw_drop` ile sıralıyor: tek sayı, depth yok.
Yani depth vekil-tahminci hattında var, **canlı sıralayıcıda yok**.
"Canlı sıralayıcı depth'i kullanmalı mı?" ayrı bir sorudur.

Şimdi eyleme geçilmiyor, iki sebeple:
1. Ölçülen jenerasyon-içi kazanç **+0,061** — küçük.
2. Bu ölçüm **küresel rho** ölçtü. Üretimin kararı 50 adayın ilk 10'unu
   kesmek. Konseyin uyarısı burada bağlayıcı: küresel rho'yu yükselten
   bir özellik **kimin elendiğini hiç değiştirmeyebilir**. Top-k tutma
   ölçülmedi.

⇒ Kaydedildi, eylem yok. Ölçülmeden üretim sıralayıcısına dokunulmaz.

## Kararların düzeltilmiş hâli

- **(a) DEĞİŞMEDİ** — iki xz özelliği benimsenmiyor; registry artırımı ve
  geri-doldurma yapılmayacak. Sebep: ölçekler arası çöküş (0,86 → 0,29).
- **(b) İPTAL** — `depth` eklenmeyecek, çünkü **zaten var**. Yerine
  kaydedilen: depth ölçekler arası taşınan tek sinyal; canlı
  sıralayıcıya girip girmeyeceği top-k ölçümüne bağlı, o ölçüm yapılmadı.
- **(c) DEĞİŞMEDİ** — `gate_change_per_xz` yalnız mekanik/araştırma
  bulgusu.
- **(d) DEĞİŞMEDİ** — 11 özellik hattı kapandı.

## Süreç notu

Hattın test denetçisi test kapsamını yetersiz buldu (8 bloklayıcı).
**Bu, bilimsel bir başarısızlık değildir** — ölçüm sayıları koordinatör
tarafından bağımsız yeniden üretildi ve doğrulandı. Denetim kırmızısı
yalnız *test kapsamı* hakkındadır; öyle raporlanır, sonucun kendisine
gölge düşürmez. Denetim bitmeden hiçbir şey merge edilmez.

---

# KAPANIŞ (2026-08-03) — hat bloklandı, kod MERGE EDİLMİYOR, sonuç DEĞİŞMEDİ

## Hattın sonu

`20260802-160244-build-997513` **`blocked`** oldu (`review`, 2 tur).
Toplam: 1 spec-critic FAIL, 5 tur test denetimi (sonunda PASS), 3 tur
acımasız inceleme (hepsi FAIL).

## 🔴 Kök neden — koordinatör süreç hatası

**Hat baştan sona REDDEDİLMİŞ ilk taslak SPEC'i okudu.**

`spec-critic` ilk taslağa FAIL verdi (7 bulgu). Ben depo kopyasını
düzelttim ve commit ettim (`502426b`), sonra `ai build go` dedim. Ama
`ai build go` **snapshot'tan** devam ediyor
(`~/.ai-team/runs/<id>/spec.md`), depo dosyasını yeniden okumuyor.
Doğrulandı: snapshot'ta düzeltme metinlerinden **0 tane** var; hâlâ
çelişkili "rank-transformed within generation, then standardised using
training-fold statistics only" ifadesi duruyor.

TEST PLAN'ı doğrudan snapshot'a yazdığım için **o** geçti — test denetimi
o yüzden PASS'e döndü. Ama düzeltilmiş gövde hiç ulaşmadı.

Sonuç: ekip, eleştirmenin zaten "bozuk" dediği metne göre kod yazdı;
inceleyen de kodun o bozuk metne uymadığını bulup durdu. "Hareketli
hedef" suçlaması yalnız denetçinin değil, benimdi.

**Ders:** `ai build go` spec snapshot'ını yenilemiyor. Revizyon
`~/.ai-team/runs/<id>/spec.md`'ye YAZILMALI; depo kopyasını düzeltmek
yetmiyor.

## 🔴 İkinci sonuç: benimseme kararı KODA GÖMÜLDÜ

Son inceleme haklı çıktı, doğrulandı (`code/ladder_ablation.py`):

    1106:  "status": "NOT_ADOPTED",
    1339:  "ADOPTION DECISION: NOT_ADOPTED — cross-scale model C is
           below model B"

Karar hesaplanan transfer sayılarından **türetilmiyor**, sabit yazılmış.
Alet, C'nin gerçekten taşıdığı bir veriyle koşulsa bile "NOT_ADOPTED"
derdi.

Sebebi yine bende: TEST PLAN'a *"çalışmanın HÜKMÜ ZATEN VERİLDİ ve
OLUMSUZ"* yazdım; uygulayıcı bunu bir **gereksinim** olarak okuyup koda
gömdü. Bir SPEC'e sonucu yazmak, uygulayıcıya onu sabitlemesini
söylemektir.

## KARAR: kod merge EDİLMİYOR

Merge'ün tek gerekçesi "alet ileride (top-k sorusu için) yeniden
kullanılabilir olsun" idi. Sonucu sabit kodlanmış bir alet **yeniden
kullanılamaz**. Gerekçe düştü.

Ayrıca kodun geri kalanı da reddedilmiş bir spec'e göre yazıldı; hangi
inceleme bulgusunun gerçek kusur, hangisinin bozuk spec'e uyumsuzluk
olduğunu ucuza ayırmak mümkün değil.

Yeniden koşmak (doğru SPEC ile) bir çok saatlik döngü daha demek —
hükmü olumsuz olan bir alet için orantısız. ODAK adımı G5.

## ⭐ SONUÇ DEĞİŞMEDİ — iki kez bağımsız doğrulandı

Ölçümün sayıları hattın koduna bağlı DEĞİL. Koordinatör ridge'i sıfırdan
kurup ikisini de yeniden üretti:

**Ölçek içi (scale_1, dışarıda-bırakılmış jenerasyon):**
A +0,372 · B +0,431 · C +0,780 — hattın raporuyla aynı.

**Ölçekler arası (scale_1'de kur → scale_5'te test):**

| model | hat | bağımsız |
|---|---|---|
| A ham | +0,686 / +0,822 | **+0,686 / +0,822** |
| B ham+derinlik | +0,809 / +0,863 | **+0,811 / +0,863** |
| C +iki xz | +0,446 / +0,287 | **+0,513 / +0,318** |

C'deki küçük fark uygulama detayından (eski spec'in dönüşümü). Çöküş her
iki kurulumda da aynı ve aynı yönde.

⇒ **Kararların hiçbiri değişmiyor:** (a) iki xz özelliği benimsenmiyor;
(b) iptal — `depth` zaten matriste; (c) `gate_change_per_xz` yalnız
mekanik iz; (d) 11 özellik hattı kapalı.

## Geriye kalan tek açık soru (eylem yok)

**Top-k tutma:** küresel rho'yu yükselten bir özellik, 50 adayın ilk
10'unu keserken **kimin elendiğini** değiştirir mi? Konsey söylemişti,
SPEC'e koymadım, ölçülmedi. Sorulursa yeni ve DÜZGÜN bir SPEC ile
sorulacak — bu aletle değil.
