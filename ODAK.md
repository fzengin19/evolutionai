# ODAK

> Tek sayfa. Uzarsa işe yaramaz. Her turda **ŞU ANKİ ADIM** güncellenir,
> **HEDEF** asla değişmez.

---

## HEDEF (değişmez)

**Turnuva seçicili otonom büyüme sistemini kur; sıfırdan bir modeli lego
lego büyüterek koş; koşarken veri topla ve sistemin nerede tuttuğunu,
nerede kırıldığını gör.**

Kaynak: kullanıcı, 2026-07-30 — *"elimizdeki tüm veriyle kurabileceğimiz
en otonom sistemi kuralım ve onunla sıfırdan bir model kurup eğitip
1. lego 2. lego diye büyütelim, bunu yaparken veri toplayalım ve
sistemin potansiyelini ve zayıflıklarını net görelim."*

**Seçici hedefin PARÇASIDIR, önkoşulu değil.** "Önce seçicinin geçerli
olduğunu kanıtla" dayatması üç hafta kaybettirdi; turnuva adayları
birbirine karşı sıraladığı için o kanıta ihtiyaç duymaz. Kullan, ne
olduğunu kaydet.

---

## ŞU ANKİ ADIM (tam bir tane)

**G5 — kısa ölçüm koşusu. Ön-uçuşun son maddesi.**
*(Güncellendi 2026-08-02. Önceki adım "giriş noktası: SPEC yaz → `ai
build`" idi; giriş noktası yazıldı, ön-uçuş denetimi 8 boşluk buldu,
7'si kapandı. Kalan tek madde G5.)*

Giriş noktası hazır: `experiments/growth_tournament/
2026-07-30-live-tournament/code/run_kosu_a.py`, tek girdi `--run-dir`.
Ön-uçuş planı: aynı klasörde `PREFLIGHT_PLAN.md`.

G5, gerçek koşu tetiklenmeden önce **ölçülmesi şart olan beş sayı**:
*(4 ve 5, 2026-08-03'te bağımsız denetimle eklendi — scout
`20260803-003530`. Denetimin manşeti "106k tok/s YANLIŞ" idi;
doğrulandı ve **çürütüldü** — o rakam compile AÇIK rejimden, karşı
konulan 50.037 ise compile KAPALI P2'den; 50.037 × 2,34 ≈ 117k, yani
çelişki yok. Ölçülmemiş demek doğrusu. Ayrıntı: `PREFLIGHT_PLAN.md`.)*

1. **Gerçek tok/s.** `train_steps_per_round=50` ve
   `max_rounds_cap=20.000` sabitleri **~106k tok/s** varsayımından
   türetildi; o rakam başka bir yapılandırmadan geliyor, burada
   ölçülmedi. Ölçülmeden bu iki sabit "bekleyen".
2. **Doğal tetik bu rejimde hiç ateşliyor mu?** Bugünkü akış testlerinin
   hepsi **yedek tetikle** koşuyor (2 katmanlı CPU ağı doğal doyma
   eğrisi geliştirmiyor). Doğal yol uçtan uca **hiç görülmedi**. Bu
   kritik: doğal yol ölüyse her olay zamana bağlı yedek tetikten gelir —
   yani ölçülmüş isim taşıyan **sabit takvim**, kullanıcının açıkça
   yasakladığı şey.
3. **Büyüme fazının tur-arası düşüş ve oynaklık dağılımı.** Eşik 33M
   aralıklı base eğrisinden okundu; üretimde bakış sıklığı **1,64M** —
   20× ince. Oranın *anlamı* taşınıyor (pencere genişliği sadeleşiyor),
   ama ateşleme zamanı ve dalgalanmaya dayanıklılık taşınmıyor:
   ateşleme civarında beklenen tur düşüşü ~0,0013, doğrulama
   çözünürlüğü ±0,0005 — yalnız 2,6×. Eşik **ancak bu veriyle**
   ayarlanır.

4. **Bir turnuva olayı duvar saatinde ne kadar sürüyor?** Merdiven olay
   başına 4.950 adım, bütçe 30 dk sert tavan. Aşılırsa kod çökmüyor,
   `degraded=True` yazıp kırpıyor — yani sessiz değil. Ama her olayda
   kırpılırsa seçim fiilen ilk basamağa iner. Aday probu donmuş base'i
   `no_grad` altında koşuyor, o yüzden hızı base eğitiminin hızı
   DEĞİLDİR: tahmin edilemez, ölçülür.
5. **`micro_batch=128` yedi büyüme olayı boyunca ayakta kalıyor mu?**
   🔴 Burada **geri düşüş yok** — autofit emekli, 128 sabit bir ölçülmüş
   dolum noktası. Yetmezse koşu yavaşlamaz, **OOM ile çöker**. Ve 128
   *10 katmanlı base'te* ölçüldü; 17 bloklu büyümüş modelde hiç
   ölçülmedi.

### BİTTİ SAYILIR (adım başlamadan yazıldı; 2026-08-03'te 5 sayıya genişletildi)

- Beş sayı da **ölçülmüş** olarak yazılı; hiçbiri tahminden gelmiyor.
- Doğal tetiğin ateşleyip ateşlemediği net: ateşliyorsa telemetride
  `natural` etiketli en az bir olay var; ateşlemiyorsa sebebi ölçümle
  gösterilmiş ve eşik/`smoothing` buna göre ayarlanmış.
- "24 saatlik tavana çarpmadan kaç büyüme olayı yetişir?" sorusunun
  cevabı bir sayı (tahmin aralığı değil).
- Turnuva merdiveninin kırpılıp kırpılmadığı kayıtta görünüyor
  (olay başına `degraded` bayrağı + kaç basamak tamamlandı).
- Her büyüme olayından sonraki tepe VRAM yazılı; 128'in 7 olay boyunca
  yettiği ya da **hangi olayda** yetmediği ölçülmüş.
- Ölçüm koşusunun kendi çıktısı diske yazılmış; iddialar doğrulanmış;
  **gerçek Koşu A'yı başlatma kararı kullanıcıya taşınmış.**

### G5'ten SONRA, Koşu A'dan ÖNCE (engel — ama G5'in engeli değil)

`RUN_SPEC.md` §4.2 **bayat**: G4 öncesi tasarımı anlatıyor ve *"yedi
olayın da `backstop` etiketli olduğu koşu GEÇERLİ bir Koşu A
sonucudur"* diyor. Bu, yukarıdaki 2. maddede **kaçınmak istediğimiz
kusurun ta kendisi**. İki metin aynı çıktıya zıt hüküm veriyor.
Hangisinin haklı olduğunu G5'in 2. sorusu söyleyecek — **önce ölç,
sonra uzlaştır.** Şimdi uzlaştırmak spekülasyon olur.

### Tamamlanan adımlar

- ✅ Turnuva merkezli plan yazıldı (`fb2659a`) — eski ürün-koşusu planının
  yerine; beş revizyonluk yama taşınmadı.
- ✅ Envanter (scout `20260730-184155-984989-82f442`, PASS): 4 parça hazır,
  6 parça yazılacak.
- ✅ **Turnuva seçicisi yazıldı, doğrulandı, ana hatta alındı (`fea681c`,
  2026-07-31).** 43/43 GPU'da; mutasyon kanıtı alındı; motor diff'i yalnız
  `LegoRecipe` ABC'si. Bulunan gerçek hata: prob sonrası geri yüklemede
  RNG kurulumdan önce yükleniyordu → aday kalitesine değil **SIRASINA**
  göre sıralanırdı. Düzeltildi.
- ✅ **Koşu A giriş noktası yazıldı ve ÜRETİM ÖN-UÇUŞUNDAN geçirildi
  (2026-08-01/02).** Denetim, "çalışıyor" görünen sürücüde 8 boşluk
  buldu; **7'si kapandı**, hepsi mutasyonla doğrulandı. Kayıt:
  `experiments/growth_tournament/2026-07-30-live-tournament/PREFLIGHT_PLAN.md`
  - **G3+G7** (`f34f605`) — üretim artık dondurulmuş perf/batch planını
    kullanıyor (`perf_fast`, `compile_model` üretimde de kapalıydı).
  - **G2** (`524c9db`) — büyüme fazı base'in optimizatörüyle
    (`sf_normuon`) devam ediyor; öncesinde `AdamW`'ye düşüyordu → ckpt
    yüklemesi kırıktı.
  - **G1** (`9b7bbbf`) — büyüme ve turnuva **rastgele gürültü** üzerinde
    koşuyordu; artık gerçek `data.bin` / `dev.bin`.
  - **G6** — ölü ayar alanları silindi (30 alan tarandı, tam 3'ü ölü).
  - **G8** (`bfecd43`) — 🔴 *plandan çıkmayan, en ağır kusur.* Doğrulama
    sinyali **gürültüydü**: değerlendirici her çağrıda 4 rastgele
    pencere çekiyordu, σ=0,2321; gerçek bir değişimin eşli yayılımı
    0,0083 — **62×**. Geri-alma kapısı iki BAĞIMSIZ çekilişi
    karşılaştırıyordu (σ_fark=0,328), yani işlev-koruyan bir dok bile
    **~½ olasılıkla geri alınırdı**: "hangi lego kaldı" — koşunun ana
    çıktısı — yazı-tura olacaktı. Düzeltme: base'in sabit sınav akışı
    (aynı 320 pencere) checkpoint'ten devralınıyor. *(Turnuva
    sıralaması etkilenmiyordu; o prob kaybıyla sıralıyor.)*
  - **G4** (`925f26e` + `89ee766`) — olaylar arası model **1 adım**
    eğitiliyordu. Artık göreli-yavaşlama tetiği + gradyan denge şartı +
    olay başına referans sıfırlama (yalnız commit'te) + yedek tetik.
  - **Kayıt düzeltmesi** (`29d3cf6`) — G4'ün eşik gerekçesi yanlış
    büyüklüğü tabloluyordu (tek-değerlendirmelik oran, oysa kod
    *yumuşatılmış* oran hesaplıyor). Düzeltildi; eşiğe **dokunulmadı**,
    soru G5'e devredildi.
  - Daha önce aynı hatta: büyüme oturumu **eğitilen base'i kurmuyordu**
    (`1b20d95`), replay **commit edilmiş legoyu geri alıyordu**
    (`f77576b`). İkisi de ölçüldü + düzeltildi.
  - Motorda toplam **üç dikiş**: `build_graph(recipe=…, net=…,
    evaluator=…)` — üçü de varsayılan `None`, davranış korunur.
  - Testler: takım **107/107**, GPU dahil, `~/.venvs/evolutionai-mamba`.

## KURALLAR (odak kırılmasın diye)

1. **Bulgular saklanmaz — kullanıcı her şeyi görür.** Ama fark şurada:
   bulgu **durum** olarak anlatılır (kısa, bir-iki satır, PARK'a da
   yazılır), **yol ayrımı** olarak değil. Adımın ortasında yeni iş
   önerilmez ve kullanıcıdan **adım dışı karar istenmez**.
   *(Düzeltildi 2026-07-30: ilk hâli "yalnız adımın sonucu ve engel
   raporlanır" diyordu. Kullanıcı haklı olarak itiraz etti — anlatılmazsa
   göremez, o zaman iş tek başıma yapılmış olur. Odağı kıran şey anlatmak
   değil, her bulguyu "bunu da yapalım mı?" diye önüne koymaktı: mamba1'i
   anlatmak doğruydu, "çıkaralım mı?" diye sormak yanlıştı.)*
2. Bir bulgu ancak **şu anki adım onsuz bitemiyorsa** engeldir.
3. Adım başlamadan "bitti sayılır" yazılır; yazılmamışsa adım başlamaz.
4. Konsey/scout yalnız **şu anki adıma** dair çağrılır.
5. Kullanıcı **"PARK"** yazarsa: konu listeye gider, adıma dönülür.
6. Kod Claude tarafından yazılmaz — `ai` takımına gider
   ([[feedback_delegate_code_to_ai_team]]).

---

## PARK (sırası gelince, şimdi değil)

Hepsi 2026-07-30'da ölçüldü/bulundu. Hiçbiri şu anki adımı durdurmuyor.

| # | konu | not |
|---|---|---|
| P-1 | `cold`/`dev` legoları eski `mamba`+`rope` kullanıyor; base `mamba2`+`nope`'a geçmiş | her cold lego hızı %20-52 biçiyor; turnuva bunu kendi eleyebilir |
| P-2 | `micro_batch` spec sürüklenmesi: yorum 112 diyor, kod 128 | `1cadfcd`'de bir eval commit'inde kaymış |
| P-3 | `min_tokens_before_freeze = 8B` devralınamaz | scale_5 toplam 2,1B'de bitti |
| P-4 | Ürün giriş noktası yok | `train_base.py` büyütmüyor, `grow.py` 19 bayraklı araştırma aracı |
| P-5 | P-KONTROL: kapıların ateşlediği kanıtlanmadı | bilerek bozuk olay enjekte edip kırmızı görmek |
| P-6 | 4-tipli döngü / `make_exit_gate` / `BlockSpec` şeması | 2026-07-20 kararları, hiç yazılmadı |
| P-7 | G0 paradigma kapısı | `pareto_verdict.json` tiny_mode + FAIL (ölçülemedi) |
| P-8 | `REBUILD.md:93` uzlaştırması | kullanıcı kararı bekliyor |
| P-9 | Verim tabanı sonuç testi | güçsüz, kararsız — "kaybetti" değil |
| P-10 | Disk %71, `_archive` 35G | acil değil |
| P-11 | `check_naming` ana hatta **kırmızı** (1524 ihlal / 440 dosya) | sebep: Türkçe `docs/plans` metinleri; kapı Türkçe karakteri ihlal sayıyor. Yeni turnuva kodundan **0** ihlal. Kapı mı gevşeyecek, planlar mı İngilizce olacak — karar lazım |
| P-12 | Turnuva deneyinde `protocol.md` ve `findings.md` yok | `SPEC.md` protokol yerine geçiyor; `findings.md` koşudan sonra yazılacak |
| P-13 | `experiments/README.md` dizinine turnuva satırı eklenmedi | dosyada kullanıcının commit'lenmemiş değişikliği var, karıştırmamak için dokunulmadı |
| **P-14** | **Turnuva legosunun boyutu ÖNGÖRÜLEMİYOR — kullanıcı PARK dedi (2026-08-01)** | Preset merdiveni (`grown_param_ladder.json`) sabit **2 iç katmanlı** legolarla ölçüldü; turnuva **değişken derinlik** üretiyor (gözlenen kazanan: 4 katman, 16.630.266 param, merdivenin öngördüğü 6.231.681'in 2,7 katı). Dolayısıyla "7 lego → 83,2M" hedefi ve "7 lego 16 GB'a sığar" ölçümü turnuva koşusu için GEÇERSİZ. Üç ölçüm işi harcandı, kapanmadı. **Kullanıcı hatırlattı: projede zaten sayısal `scale` sistemi var** (`resolve_scale`, [[project_scale_system_5m_pilot_2026_07_07]]) — boyutlandırmayı elle merdiven ölçerek değil onun üstünden düşünmek gerek. Koşuyu BLOKLAMIYOR: nihai boyutu koşunun kendisi söyleyecek. |

### Şu anki adımı DURDURAN (engel)

**Şu an bilinen bir engel YOK.** Ön-uçuşun 8 maddesinden 7'si kapandı
(yukarı bak); kalanı G5'in kendisi, yani adımın işi — engel değil.

Eski engel kayıtları `PREFLIGHT_PLAN.md`'ye ve yukarıdaki "Tamamlanan
adımlar" listesine taşındı; burada tekrar edilmiyor. İki dayanıklı not
kaldı, çünkü ikisi de gelecekte yanlış teşhise yol açar:

- ⚠️ **R7 boş VRAM ister.** Üretim boyutunda base kurduğu için makinede
  başka yük varken düşebiliyor. **R7 kırmızıysa önce GPU'nun boş
  olduğunu doğrula**, koda bakma.
- ⚠️ **`train_base` füzyonlu mamba-2 çekirdeği olmadan başlamıyor**
  (rc=5); o çekirdek yalnız `~/.venvs/evolutionai-mamba`'da. Testler
  dışarıda **atlıyor** — yeşil görmek "geçti" demek değil.

### Doğal tetik: hâlâ AÇIK soru (engel değil, G5'in 2. sorusu)

Üretim doyma kuralı gerçek koşuda **0/65** ateşlemişti; yerine göreli
yavaşlama kuralı yazıldı ve yedek tetik konuldu, yani koşu artık **sıfır
büyüme olayı üretemez**. Ama doğal yolun kendisi uçtan uca **hiç
koşmadı**: bütün akış testleri yedek tetikle geçiyor. Ateşlemiyorsa her
olay zamana bağlı yedekten gelir — ölçülmüş isim taşıyan sabit takvim.
Bunu G5 ölçecek.

---

## KULLANILABİLİR ÖLÇÜMLER (yeni plana girdi)

Hedeften bağımsız, doğrulanmış:

- Doğum mekanizması **sağlam** (P1 geçti): kapı=0'da bit-bit, sapma
  kapıyla doğrusal, kapı ve lego gradyan alıyor.
- 10 katman = 38,4M · 7 lego sonrası **83,2M** (24 katman).
  ⚠️ **P-14: bu iki satır turnuva koşusu için GEÇERSİZ** — sabit 2
  katmanlı legolarla ölçüldü, turnuva değişken derinlik üretiyor.
- 7 lego 16 GB'a **sığıyor**; hız 50.037 → 10.157 tok/s. ⚠️ aynı P-14
  uyarısı; ayrıca 10.157 tok/s, G5'in ölçeceği `train_steps_per_round`
  türetimindeki ~106k varsayımıyla **çelişiyor** (biri büyümüş modelin
  hızı, diğeri base'inki — G5 ikisini de netleştirecek).
- Büyüme motoru **enjekte edilebilir seçici kabul ediyor**
  (`growth_controller.py:187,245,445`) — motor değişmiyor.
