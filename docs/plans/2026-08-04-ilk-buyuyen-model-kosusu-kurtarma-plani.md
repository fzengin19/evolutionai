# İlk Büyüyen Model Koşusu — Kapsam Kilidi ve Kurtarma Planı

**Durum:** Revizyon 3; Faz 0 anchor'ı Scale 4 Lego-composed canonical yol olarak
kilitli, Faz 1 operasyonel güvenlik düzeltmesi uygulanıyor. Yeni uzun eğitim
koşusu, Faz 0–6 kabul kapıları geçmeden başlatılmaz.

Revizyon 3 notu: Scale 3 ifadesi yazım hatası kabul edilmiştir; bu planın ilk
canary'si Scale 4'tür. Scale 4/6 aynı growth state machine'i kullanır. Üretim
yolunda round logger artık gerçek driver'a bağlı ve strict durable yazma
modundadır; `run_status.json` ile `checkpoint_manifest.json` üretilir. Bunlar
henüz tek başına koşu-readiness kanıtı değildir: raw evaluator replay, tam
semantic checkpoint türleri ve kapsamlı QA kapıları Faz 3–6'da tamamlanacaktır.

**Amaç:** Tahminci eğitmek değil, modelin eğitim sırasında kontrollü biçimde
büyüdüğü gerçek uçtan uca motoru ilk kez temiz bir protokolle doğrulamak.

**Kapsam sahibi:** `evolutionai` ana mimarisi + büyüme deney hattı.

**Kanıt tabanı:**

- `docs/plans/2026-07-30-urun-kosusu-plani.md`
- `PLAN_EVOLUTIONAI_REBUILD.md` — donmuş taban + Lego progressive stacking paradigması
- `experiments/growth_tournament/2026-07-30-live-tournament/RUN_SPEC.md`
- `runs/kosu-a-2026-08-04-frozen-base/`
- 2026-08-04 AI konsey incelemeleri

Bu belge, ilk temiz koşunun çalışma sözleşmesidir. Eski `RUN_SPEC` içindeki
canlı turnuva ve zamanla zorunlu büyüme kuralları bu koşu için geçerli değildir;
turnuva daha sonra ayrı bir deney olarak ele alınır.

## 0. Revizyon 1 — ana yol ve kanıt katmanları

Plan dört katmana ayrılmıştır; böylece ilk mekanik kanıt için gereken iş ile
sonraki araştırma kanıtı birbirine karışmaz:

1. **Kapsam ve anchor:** canonical base topology, Lego sırası, trainability arm,
   veri/seed ve hangi dosyanın geçerli run spec olduğu kilitlenir.
2. **Mekanik güvenlik:** gate kapalıyken no-growth, gate terminale ulaştığında
   admission sırası, HOLD ve checkpoint/telemetry gerçek akışta kanıtlanır.
3. **İlk uçtan uca koşu:** aynı kilitli protokolle base + en az iki ardışık
   büyüme döngüsü çalıştırılır.
4. **Araştırma kanıtı:** capability suite, LM head/embedding ablation'ı ve canlı
   tournament/predictor deneyleri ayrı kollar olarak yürütülür.

Capability veya ablation sonuçları ilk mekanik dry-run'ın önkoşulu değildir;
ancak sistemin "kanıtlandı" ilan edilmesinin önkoşuludur. Hiçbir katman sonraki
katmanın kapsamını koşu sırasında değiştiremez.

Faz 0'ın zorunlu çıktısı, aşağıdaki alanları tek bir canonical anchor kaydında
kilitlemektir: base topology ve parametre hedefi, ilk iki Lego'nun kesin spec'i,
curated sıra, `FROZEN-H1` trainability, optimizer handoff, corpus/validation
kimliği, seed, token/eval bütçesi, checkpoint başlangıç konumu ve geçerli spec
dosyası. Bu kayıt oluşmadan implementation başlamaz.

### Base bileşimi ve scale invariant'i

Plain/dense Genesis base canonical başlangıç değildir. Base, büyüme sırasında
dock edilen birimle aynı Lego bileşiminden oluşur:

- başlangıçta en az iki `base_lego_specs` bulunur;
- başlangıç katmanlarının tamamı bu Lego container'larına aittir;
- başlangıç Lego'ları da aynı mask, hyper-port, optimizer ve checkpoint
  semantiğini kullanır;
- büyüme, bu bileşime yeni Lego eklemekten ibarettir.

Scale bir ürün politikası değil, aynı sistemin kapasite/throughput parametresidir.
Scale 4 hızlı canary, scale 6 daha uzun ve daha anlamlı kapasite koşusu olarak
ölçülebilir; fakat growth state machine, gate kabulü, saturation mantığı,
trainability ve telemetry scale'den bağımsız kalır. Scale 6 gerçek build count,
autofit VRAM, effective batch/LR ve büyüme envelope'u açısından geçmezse scale
4'e dönülür. Plain base'e dönüş hiçbir koşulda seçenek değildir. Scale değişince
ana mantık değişiyorsa bu sistem hatasıdır ve koşu durur.

## 1. Kapsam kilidi

### 1.1 Tek amaç

Sıfırdan belirlenmiş bir taban modeli eğitmek, bir Lego eklemek, eklenen
Lego'nun gerçekten açıldığını ve eğitildiğini gözlemek, ancak bundan sonra
doyma ölçümünü çalıştırmak ve yalnızca tüm kabul koşulları sağlanırsa bir sonraki
Lego'yu eklemek.

### 1.2 Bu koşunun dışında kalanlar

- Predictor eğitimi ve predictor veri toplama.
- Canlı tournament/selector ile Lego seçimi.
- Rastgele aday havuzundan değişken derinlikli Lego seçimi.
- Zaman dolduğu için büyüme.
- LM head/embedding politikasını ana koşu sırasında değiştirmek.
- Eski koşunun checkpoint'inden doğrulanmamış biçimde devam etmek.

İlk temiz koşuda Lego seçimi deterministik ve önceden kayıtlı küratörlü sıradan
gelecek. Canlı turnuva ve predictor, bu motorun doğrulanmasından sonra ayrı
karşılaştırmalı deneylerdir.

## 2. Durdurulan koşunun sınıflandırması

`runs/kosu-a-2026-08-04-frozen-base/` silinmeyecek veya üzerine yazılmayacak;
adli kanıt olarak korunacak.

### Kanıtlanmış

- Koşu başında kod ve daha sonra commit edilen frozen-head kodu aynı değildi.
- Dört büyüme olayı commit edildi.
- Olay 1, loss hâlâ iyileşirken backstop ile büyüdü (`ratio=1.351...`).
- Olay 2 ve 3, negatif `current_drop` değerlerine rağmen büyüdü.
- Sonraki bazı Lego kapıları yaklaşık `0.000486`, `0.00121` ve `0.0001`
  seviyelerinde kaldı.
- `gate_delta=1e-4`, adayın başlangıç kimlik/perturbasyon probe'udur; kapının
  eğitim sonunda açıldığının kanıtı değildir.
- Kalıcı tur bazlı `round_log.jsonl`, tied-tensor topolojisi ve tam dedektör
  input stream'i bu koşuda yoktur.

### Kanıtlanmamış

- Temsil çökmesinin tek başına kök neden olduğu.
- LM head/embedding'i açmanın bu bozulmayı düzelteceği.
- Her aday probe sonucunun canlı eğitim davranışını öngördüğü.
- Eski koşunun tam byte-level gate-zero veya optimizer/RNG replay'inin mümkün
  olduğu.

Bu nedenle eski koşu ne başarı koşusu ne de yeni koşunun başlangıç checkpoint'i
olarak kullanılacaktır. Eski artefakt yalnızca kayıtlı scalar verdict alanları
üzerinden sınırlı bir consistency replay'e izin verir. Raw evaluator girdileri,
gate-zero null'u ve tied-tensor topolojisi eksik olduğu için tam production
evaluator replay'i bu koşu için `UNPROVEN` raporlanır; geçmiş veri uydurulmaz.

## 3. Büyüme durum makinesi

Yeni Lego eklemek için tek yetkili yol `core/state_machine.py` içindeki açık bir
`HOLD`/admission akışıdır. Başka bir callback, backstop veya zamanlayıcı doğrudan
Lego ekleyemez.

```text
BASELINE
  -> LEGO_DOCKED_GATE_CLOSED
  -> NEWEST_LEGO_TRAINING
  -> GATE_OPEN_CHECK
       -> not ready: NEWEST_LEGO_TRAINING
       -> ready: SATURATION_ELIGIBLE
            -> not saturated: NEWEST_LEGO_TRAINING
            -> saturated: ADMIT_NEXT_LEGO
                 -> LEGO_DOCKED_GATE_CLOSED
  -> HOLD_DIAGNOSTIC (telemetry/lineage/health belirsizliği)
```

Zorunlu sıra:

1. Yeni Lego dock edilir ve kapısı kapalı başlar.
2. Yalnız yeni Lego'nun izin verilen trainable adası eğitilir.
3. Yeni Lego'nun tüm kapıları terminal olarak açılır.
4. Kapı-açılma kararı onaylandıktan sonra saturation ölçümü yapılabilir.
5. Saturation geçerli ve tüm mekanik sağlık kontrolleri sağlamsa bir sonraki
   Lego dock edilir.

Kapı açılmadan saturation değerlendirmesi yapılmaz. Kapı açılmadan büyüme
olayı commit edilemez. Ölçüm veya lineage eksikse sistem büyümeyi bekletir ve
`HOLD_DIAGNOSTIC` üretir.

## 4. Kapı açılma kabulü

Mevcut MSG sözleşmesinde `mask=0` base dalı, `mask=1` yeni dalın tamamı demektir
(`evolutionai/model/wrappers/base.py`). Bu koşunun invariant'ı:

> Eklenen Lego'ya ait bütün block/cross gate'leri, gate implementasyonunun
> terminal açık değeri olan `1.0` seviyesine ulaşmadan Lego doymuş sayılamaz ve
> sonraki Lego eklenemez.

Operasyonel `gate_open` kararı şu alanların tamamını ister:

- Eklenen Lego'nun bütün gate'lerinde `gate_effective_value() == 1.0`;
- Değerin terminal açık seviyede ilan edilmiş bir doğrulama penceresi boyunca
  korunması;
- Gate parametrelerinin finite olması ve optimizer tarafından gerçekten step
  alması;
- Yeni Lego adasının canlı gradient'inin gözlenmesi ve parametre hareketi;
- Tied tensor/parameter-id topolojisinin checkpoint ve round log ile eşleşmesi;
- Gate açılma sırasında base dalının yanlışlıkla değişmediğinin identity/
  frozen-island kontrolüyle doğrulanması.

`gate_delta`, loss düşüşü veya aday probe başarısı tek başına `gate_open`
değildir. Ayrıca `gate_open` ile `newest_lego_ready` birbirinden ayrılır:

- `gate_open`: bütün gate'ler terminal `1.0` değerinde ve stabil;
- `newest_lego_ready`: gate-open durumuna ek olarak paired live-vs-gate-zero
  evaluator yeni Lego'nun etkisini önceden belirlenmiş confidence prosedürüyle
  ayırt ediyor; gradient/optimizer hareketi ve identity-replace null testi
  geçiyor.

Saturation yalnızca `newest_lego_ready=true` iken değerlendirilebilir. Gate
terminal değere ulaşmıyorsa veya paired etki istatistiksel olarak ayırt
edilemiyorsa sistem eğitimde kalır veya `HOLD_DIAGNOSTIC` olur; zaman aşımı bunu
büyümeye çeviremez.

Terminal stabilite penceresi ile paired-effect kalibrasyon pencereleri admission
pencerelerinden ayrı tutulur. Gerçek production path üzerindeki kontrol
ölçümlerinden covariance/variance, hedeflenen yanlış-kabul/yanlış-ret oranı,
confidence interval prosedürü ve sequential alpha-spending yöntemi hesaplanıp
koşu başlamadan protokole kilitlenir. Frozen-base ölçümünden körlemesine taşınan
bir eşik kabul edilmez; numeric window/K sonradan seçilemez.

## 5. Saturation ve loss dedektörü

Saturation yalnızca §4 `gate_open=true` sonrasında çalışır.

- Minimum evaluation sayısı ve segment başlangıcı önceden kilitlenir.
- Referans ve güncel loss drop değerleri ayrı ayrı kaydedilir.
- `current_drop <= 0` saturation değildir; bu durumda büyüme reddedilir ve
  sağlık/diagnostic yolu çalışır.
- Referans drop pozitif değilse oran hesaplanamaz ve büyüme reddedilir.
- Smoothing, minimum pencere, covariance estimator, confidence interval ve
  sequential alpha-spending kuralı önceden kaydedilir.
- Sadece `ratio <= 0.3` gibi tek oranlı bir kural kabul kriteri olamaz.
- Gradient dengesi, canlı ada sayısı ve optimizer step bilgisi ayrı koşullardır;
  tek canlı blokta `grad_cv=0` değerinin yapay olarak iyi görünmesi engellenir.
- `NaturalOrBackstopTrigger` benzeri zamanla zorunlu büyüme yolu kaldırılır.
  Süre sınırı yalnızca eğitimi bekletme, diagnostic checkpoint veya güvenli stop
  üretir; asla Lego eklemez.

Dedektörün kararı şu zincirden geçer:

```text
Detector -> Verdict -> VerdictSequence -> TrainLoop/verdict_sink
```

Verdict dizisi boşluk, geriye dönüş veya olay sırası bozulmasını tespit etmek
üzere `prev_checksum + current_payload` SHA-256 zinciri taşır.

## 6. Trainability politikası

İlk temiz koşunun ana arm'ı `FROZEN-H1` olarak önceden kaydedilir:

- inherited base blokları frozen;
- inherited embedding, final norm ve LM head frozen;
- yalnız en yeni Lego'nun izin verilen island'ı trainable;
- aday probe ve canlı koşu aynı trainability politikası ve aynı optimizer
  handoff semantiğini kullanır.

Bu seçim, önceki scale ölçümleriyle canlı koşunun aynı soruyu sormasını sağlar.
LM head/embedding'i açma sorusu kapatılmış değildir; ancak ana koşuya sessizce
karıştırılmaz. Ayrı, checkpoint'i doğrulanmış offline ablation arm'ı olarak
`FROZEN-H1` ile eşleştirilir. Capability regression olmadan ve aynı veri,
seed, optimizer soyuyla karşılaştırılmadan politika değiştirilemez.

## 7. Checkpoint, lineage ve replay

Her önemli sınırda atomic checkpoint alınır:

- run başlangıcı;
- her yeni Lego dock edilmeden hemen önce;
- gate-open confirmation sonrası;
- saturation verdict öncesi;
- büyüme commit sonrası;
- HOLD/stop anı.

`checkpoint_manifest.json` her checkpoint için şunları kaydeder:

- git SHA ve çalışma kodu manifesti;
- komut, config, dataset/tokenizer kimliği;
- model architecture ve parametre-id/tied-tensor topolojisi;
- optimizer state ve param-group üyeleri;
- Python/PyTorch/CUDA/GPU runtime kimliği;
- torch/Python/CUDA/RNG state'leri;
- gate/mask değerleri ve trainable parameter ID'leri;
- önceki checkpoint SHA'sı ve mevcut payload SHA-256'sı.

Checkpoint aralığı ve beklenen dosya listesi ayrıca bağımsız olarak doğrulanır;
yalnız checksum zincirine güvenilmez. Eksik checkpoint, beklenmeyen dosya veya
manifest hash uyuşmazlığı doğrudan `HOLD_DIAGNOSTIC` sebebidir.

Mevcut koşuda eksik olan tam gate/topology girdileri gelecekteki koşuda
`round_log.jsonl` içine zorunlu alan yapılır. Eski koşunun eksikliği geriye dönük
uydurma replay ile kapatılmaz.

## 8. Gözlemlenebilirlik sözleşmesi

Her dedektör çağrısı bir satır `round_log.jsonl` yazacak ve flush edecektir.
Minimum alanlar:

- run/git/config/checkpoint kimliği;
- global round, segment, state ve newest Lego ID;
- val loss, reference/current drop, smoothing pencereleri;
- varyans, confidence interval, örnek sayısı ve reason code;
- `gate_open`, bütün gate maskeleri ve terminal-stability sonucu;
- `newest_lego_ready`, paired live-vs-gate-zero effect, null sonucu ve CI;
- gate delta ile gate-open ölçümünün ayrı alanları;
- raw evaluator input fingerprint'i ve production detector output'u;
- block gradient RMS, canlı ada sayısı, optimizer step ve param movement;
- trainable/frozen parameter ID listeleri;
- tied-to/param-id topolojisi;
- detector verdict, trigger source, admission result;
- önceki verdict checksum, mevcut checksum ve checkpoint SHA.

Bekleme veya reddetme halinde aynı alanlarla `hold_diagnostic.json` üretilir.
Kullanıcı her turda “neden bekliyor?” sorusunun tek dosyadan cevabını
alabilmelidir.

## 9. Test ve kabul invariant'ları

### Birim ve property testleri

- Gate terminal değilken saturation kararı hiçbir zaman `true` olamaz.
- Gate terminal değilken add-Lego yolu çağrılamaz.
- `current_drop <= 0` büyüme üretemez.
- Non-positive reference oran üretmez.
- Backstop/time-limit hiçbir koşulda growth verdict üretemez.
- `HOLD` tek add-Lego yolu olarak kalır; doğrudan callback/yan yol yasaktır.
- Verdict checksum zincirindeki gap veya değişiklik reddedilir.
- Mask `0` identity, mask `1` full-new semantics test edilir.
- Gate değerleri, optimizer state ve tied-tensor ID'leri checkpoint round-trip'te
  korunur.

### Gerçek akış testleri

- Gerçek production detector ile scalar shadow replay: kayıtlı olay 1–3'ün
  mevcut verdict alanlarıyla tutarlılığı.
- Kayıtlı artefakt eksikse test sonucu `UNPROVEN` olur; geçmiş veri uydurulmaz.
- Yeni gerçek koşuda raw evaluator input -> production detector -> verdict
  replay'i deterministic olur; bu kayıt yoksa koşu başarı koşusu sayılamaz.
- No-growth kontrolü: gate kapalıyken uzun gerçek-path pencere boyunca yeni Lego
  eklenmediği doğrulanır.
- Gate-open kontrolü: gate terminale ulaşmadan saturation/admission reddedilir;
  terminale ulaştıktan sonra sıradaki karar yolu çalışır.
- ± kontrolleri: yalnızca önceden tanımlı farklılıkları olan, izole edilmiş
  trainability/optimizer kolları.
- Candidate/live parity: aynı spec, aynı validation yolu ve aynı trainability.

Capability regression için kayıtlı görev listesi en az şu beş ölçümü içerir:
`PPL-project-heldout`, `PPL-WikiText-103`, `PPL-LAMBADA`, `fewshot-A` ve
`fewshot-B`. Corpus/tokenizer uyumsuzsa alternatif görev koşudan önce isim,
metrik ve veri kimliğiyle kaydedilir; sessizce çıkarılamaz. Her görev için
non-inferiority marjı, paired-delta ve çoklu görev aggregation kuralı koşudan
önce yazılır; modelin yalnız loss'u düşürmesi yeterli kabul sayılmaz.

## 10. Uygulama sırası

### Faz 0 — Kapsam ve kanıt kilidi

Bu planı ve ilk temiz koşunun base topology/checkpoint anchor'ını onayla.
Eski `RUN_SPEC` ile yeni plan arasındaki çelişkileri listele; hiçbir kod
değiştirmeden mevcut koşuyu manifestle. Architecture/state/registry okumasını
ve gerçek add-Lego ownership'ini bu fazın hard gate'i yap.

**Kabul:** Tek canonical objective, tek base topology, tek trainability arm,
predictor/turnuva non-goal olarak yazılı; canonical anchor kaydı mevcut;
eski `RUN_SPEC` açıkça superseded/ayrı deney olarak işaretli; base'in plain/dense
olmadığı ve seçilen scale'in yalnızca kapasite parametresi olduğu kanıtlı.

### Faz 1 — Read-only forensic doğrulama

Production detector raw/scalar replay'ini, process/git SHA doğrulamasını,
validation path bütünlüğünü, checkpoint/optimizer/RNG soyunu ve probe
çalışmasını incele. Mevcut koşunun raw input kaydı olmadığı için onun full
replay'ini `UNPROVEN` olarak raporla; yeni koşu için raw record üretmeden
ilerleme.

**Kabul:** Eski koşunun hangi soruları cevaplayabildiği ve cevaplayamadığı
dosyalanmış; eski checkpoint yeni koşuya bağlanmıyor; yeni production detector
raw replay'inin gerekli alanları listelenmiş.

### Faz 2 — Sözleşme ve durum makinesi

ABC/type → test → implement sırasıyla `GateReadiness`, `VerdictSequence`,
`HOLD` admission ve `verdict_sink` portlarını tanımla. Concrete wiring yalnız
composition root'ta yapılır.

**Kabul:** Gate kapalıyken ve ölçüm belirsizken gerçek akışta yeni Lego yolu
imkânsız; architecture/layering testleri yeşil.

### Faz 3 — Telemetry ve checkpoint lineage

`round_log.jsonl`, `hold_diagnostic.json`, `checkpoint_manifest.json`, tied
tensor/parameter IDs, mask/gate trajectory, raw evaluator input/output ve
checksum zincirini gerçek path'e bağla. Identity-replace gate-zero müdahalesi
residual/tied-tensor semantiği altında gerçek bir null olarak byte/field düzeyinde
doğrulanır.

**Kabul:** Eğitim kesildiğinde son round'un nedenini ve devam için gereken tüm
state'i dosyadan okuyabiliyoruz; logger hatası büyüme kararını değiştirmiyor;
raw evaluator kayıtları production detector ile deterministic replay ediliyor.

### Faz 4 — Detector ve gate kabulü

Non-positive drop düzeltmesi, backstop'un growth yolundan çıkarılması, minimum
pencere/variance/CI protokolünün kilitlenmesi ve terminal gate semantics'i
uygulanır. Bu fazda hiçbir gerçek uzun koşu başlatılmaz.

**Kabul:** Tüm birim/property/gerçek-akış admission testleri yeşil; zorunlu
backstop veya negatif-drop growth pattern'i kodda yok.

### Faz 5 — Candidate/live parity ve offline kollar

`FROZEN-H1` aday/canlı eşleşmesi kurulur. Head/embedding unfreeze yalnız izole
offline ablation olarak hazırlanır. Capability suite ve non-inferiority marjları
önceden kilitlenir.

**Kabul:** Ana koşunun sonucu head/unfreeze veya candidate/live farkıyla
karıştırılamıyor.

### Faz 6 — Kapsamlı QA ve dry run

Beş yönlü QA, architecture/lint/test, no-growth control ve küçük gerçek-path
dry run yapılır. Bug çıkarsa düzeltme sonrası zorunlu bir tam QA turu daha
çalıştırılır; final turu sıfır kritik bug olmadan kapanmaz.

**Kabul:** Kullanıcıya gösterilecek run-readiness raporu ve kesin komut hazır;
capability suite'in eksik olması ilk mekanik dry-run'ı engellemez, ancak sonraki
kanıt/başarı ilanını engeller.

### Faz 7 — İlk temiz büyüyen model koşusu

Ön kayıtlı base + küratörlü Lego sırası ile koşu başlatılır. İlk hedef tam
uzunluk değil, iki ardışık büyüme döngüsünü şu sırayla kanıtlamaktır:

```text
base -> Lego A dock -> A gate=1.0 -> saturation decision -> Lego B dock
     -> B gate=1.0 -> second saturation decision
```

No-growth/hold koşulunda sistem bekler veya güvenli biçimde durur; “iki saat
doldu, ekle” davranışı yoktur.

### Faz 8 — Araştırma kolları

İlk temiz koşu tamamlandıktan sonra aynı checkpoint lineage ve validation
kimliğiyle capability suite, `LM head/embedding` offline ablation'ı ve canlı
tournament/predictor kolları ayrı deneyler olarak yürütülür. Bu kollar ana
koşunun admission kararını geriye dönük değiştiremez.

## 11. Koşuyu durdurma ve başarı ölçütü

Derhal `HOLD_DIAGNOSTIC` veya güvenli stop:

- herhangi bir yeni gate terminal açık değilse;
- `newest_lego_ready` paired-effect/null/CI koşulunu geçmiyorsa;
- `current_drop <= 0` veya validation yolu belirsizse;
- gradient/optimizer movement yoksa;
- finite/VRAM/identity/frozen-base kontrolü bozulursa;
- checkpoint lineage veya checksum zinciri eksikse;
- candidate/live parity bozulursa;
- capability regression marjı aşılırsa;
- round log veya checkpoint manifest yazılamazsa.
- raw evaluator input/output deterministic replay edilemiyorsa.

Sistem ancak şu koşullarda “ilk uçtan uca büyüme doğrulandı” sayılır:

1. Canonical base ve kod/config/seed/lineage manifesti eksiksizdir.
2. En az iki ardışık büyüme döngüsünde her yeni Lego terminal `gate=1.0` olmadan
   saturation kabul edilmemiştir.
3. Hiçbir büyüme zaman backstop'u veya negatif loss drop ile yapılmamıştır.
4. Her refusal, hold ve commit kararı round log'dan yeniden açıklanabilir.
5. Checkpoint'ten resume ve verdict replay testleri geçmiştir.
6. Base/frozen island bütünlüğü korunmuş, yeni Lego gerçekten gradient ve
   optimizer movement göstermiştir.
7. Önceden kilitlenen capability suite'te kabul marjı aşan regresyon yoktur.

Bu kriterler sağlanmadan sonuç “çalışıyor” değil, yalnızca “çalıştırıldı” olarak
raporlanır.

## 12. Kullanıcı onayı gereken tek karar

Uygulamaya geçmeden önce yalnız şu kapsam kararı onaylanmalıdır:

> İlk canonical koşu: küratörlü Lego sırası + `FROZEN-H1` + predictor/live
> tournament yok + terminal gate açılmadan saturation ve sonraki Lego yok +
> zaman aşımı yalnız hold/stop.

Bu onaydan sonra her faz ayrı kabul kapısıyla yürütülür; kapsam tekrar koşu
sırasında değiştirilemez.
