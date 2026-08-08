# LADDER-2: Growth-Surrogate Veri Toplama Protokolü (v2 — konsey-revizyonlu)

**Tarih:** 2026-07-13 · **Durum:** v2 — konsey (20260713-124645-konsey-380) +
Gen-0 replay doğrulaması işlendi; kullanıcı onayıyla DONDURULUR
**Kapsam:** `experiments/growth_surrogate/2026-07-06-probe-discrimination` veri
fabrikasının merdiven + kohort + terfi politikasının yeniden tasarımı ve veri
toplamanın temiz dosyayla sıfırdan başlatılması.
**Ekler:** kanıt paketi `2026-07-13-ladder2-evidence-pack.md`; konsey tutanağı
`~/.ai-team/runs/20260713-124645-konsey-380/council.md`

---

## 0) Karar özeti (v2)

1. Mevcut karışık veri (Gen-0 + yarım Gen-1) ARŞİVLENİR (silinmez). Yeni
   tahminci YALNIZ yeni protokol verisiyle eğitilir; **Gen-1 verisi ne
   tahminci eğitiminde ne N125-iddialarının doğrulanmasında kullanılır**
   (konsey konsensüsü).
2. Yeni merdiven: **N50(500) → N125(200; 120 tepe + 50 kör-rastgele +
   30 taban) → N400(40) → N1000(3, tabakalı + checkpoint)** + **doğumdan-
   rastgele bağımsız N400 denetim akışı** (aşağıda). N20 aşaması KALDIRILIR.
3. **N125 "geçici" (provisional) statüdedir:** kanıt kısmen kazanan-yanlı
   kohorttan; Gen-0 yansız denetim kohortunda replay doğrulaması yapıldı
   (rho(125→200)=+0.929, n=20) ama pilot jenerasyonda ileriye-dönük,
   ön-kayıtlı geçerlilik ölçümü zorunlu (§9).
4. Terfi kuralı: **ham N50 loss_drop** (son-pencere). Eğim-harmanlı skor
   Gen-0 replay'inde ham drop'tan KÖTÜ çıktı ve TERK EDİLDİ (§4).
   late_slope tahminci ÖZELLİĞİ olarak kalır, terfi kuralı olmaz.
5. Başarısızlık/yansızlık verisi birinci sınıf: sabit rastgele + taban
   kotaları + doğumdan-rastgele akış, pre-register, değiştirilemez.
6. LR rampasına ve eşiklere DOKUNULMAZ (§4). Anchor'lar YALNIZ izleme
   amaçlıdır; hiçbir durdurma kararına girdi olmaz (konsey).

## 1) Neden sıfırdan? (mevcut verinin kusur envanteri)

| kusur | boyut | etki |
|---|---|---|
| Gen-0 kırık-sigmoid satırları | 241 satır (%22) | P(karantina\|sigmoid): Gen-0 %100 vs Gen-1 %0 — tahminciye maksimum çelişki |
| Gen-0'da katman telemetrisi yok | 1077 satır (şema 5) | katman-kredisi özellikleri null |
| git_sha yazım-anı damgalama bug'ı | Gen-0'da 7 farklı sha | satırın kod-iddiası güvenilmez |
| Gen-1 eski merdivenle koşuyor | N20 israfı + tek-tabakalı terfi | derin etiketler kazanan-yanlı |
| İki jenerasyon iki farklı sigmoid geni | — | "sigmoid" one-hot'u iki ayrı şeyi işaret ediyor |

Batık maliyet ~1 gün; yeni protokolle 2-3 günde 5-7 jenerasyon (~2500-3500
aday) tek sözleşmeyle birikir. Eski veri metot-kanıtı olarak arşivde kalır.

## 2) Ampirik dayanaklar

Tam liste ve n'ler: kanıt paketi. Bu plana giren çekirdek bulgular:

- N20 loss_drop → N50 rho ≈ 0; Gen-1'de 500 N20 probu 0 eleme; N20-dock ile
  N50-dock gate_delta rho +0.97 → N20'ye özgü bilgi yok.
- Kesme simülasyonu (Gen-0 N200 serileri): adım-125'te rho→200 finali +0.97
  (seçili kohort, n=100). **Replay (yansız kör-denetim kohortu, n=20):
  adım-125 rho +0.929** — doyum yansız kohortta da tutuyor (küçük-n
  ihtiyatıyla; bu yüzden N125 "geçici").
- N400 akışları replay'i: seçili-terfi vs rastgele-denetim N400 dağılımları
  ayrışmıyor (medyan +3.66 vs +3.70; rho(125→400) +0.95 vs +0.93) —
  konseyin "maddi ayrışma varsa dur" tetikleyicisi ATEŞLENMEDİ.
- Terfi kuralı replay'i (n=86, N50→gerçek N200): ham drop rho +0.740 /
  ilk-20 yakalama 10; skor(β=0.5) 0.690/8; skor(β=1) 0.714/9. Harmanlı skor
  derinlik kompozisyonunu da değiştirmiyor → sığ-lego adaletini seçim
  formülü DEĞİL, rastgele/taban tabakaları ve derin denetim akışı sağlar.
- Kazanan-yanlılığı: Gen-0 derin etiketlerinin ~%77'si N50-kazananlarına
  gitti; taban davranışı yalnız 20 kör denetimden biliniyor.
- Sigmoid vakası: başarısızlık satırları kök-neden teşhisini sağladı
  (kırık gen %100 karantina → onarım → %0 + en iyi N50 medyanı).

## 3) Yeni merdiven ve kohortlar (v2)

Havuz: jenerasyon başına 500 benzersiz aday (8 eksen, GENERATOR_VERSION 2).

| aşama | kim | kompozisyon | amaç |
|---|---|---|---|
| **N50** | 500 | — | güvenlik (dock + 50-adım şok), erken özellikler, sıralama girdisi |
| **N125** | 200 | **120 tepe** (ham N50 drop) + **50 kör-rastgele** + **30 taban** (konsey: 120/50/30) | ana derin etiket, tam spektrum |
| **N400** | 40 | **20 tepe + 10 kör-rastgele + 10 taban** (N125 içinden) | uzun-ufuk kalibrasyonu |
| **N400 doğum-denetimi** | 8 | jenerasyon DOĞUMUNDA (hiçbir sonuç görülmeden) uniform seed'li seçim; karantina dahil sonuna kadar izlenir, N50/N125 sıralamasından BAĞIMSIZ N400'e koşar | seçim-kuralının sınıf-bastırmasını test eden bağımsız akış (konsey yargıç #4) |
| **N1000** | 3 | tabakalı: 1 tepe + 1 kör-rastgele + 1 taban; **final checkpoint sha256 ile kaydedilir** | ekstrem-ufuk çıpası + canlı artefakt |

- Karantina/kurtarma şeridi AYNEN korunur.
- **Doğum-defteri (ledger):** her jenerasyonda manifest'e seed'li üyelik +
  yıpranma (attrition) kaydı yazılır: doğum-denetim üyeleri, karantina
  düşüşleri, her aşamanın giren/çıkan listesi. Popülasyon-iddiaları YALNIZ
  bu yansız akışlardan; seçili etiketler "verimlilik verisi"dir (konsey).
- Kotalar pre-register; hiçbir optimizasyon oranları değiştiremez.

**Bütçe:** N50 25k + N125 25k + N400 16k + doğum-denetim ~4.4k (8 aday
N50/N125 zaten sayılıyorsa yalnız N400 farkı ~2.6k) + N1000 3k ≈ **~72k adım
(~10 saat/jenerasyon)**. Eski merdiven ~13 saatte 138 tepe-ağırlıklı derin
etiket üretiyordu; yenisi ~10 saatte **251 derin etiket** (200+40+8+3),
88'i garantili yansız/taban.

## 4) Terfi kuralı ve değişmeyenler (v2)

- **Tepe-terfi: ham `loss_drop_vs_base_last_window(N50)` sıralaması.**
  Gerekçe: replay'de test edilen üç kural içinde en iyisi (rho 0.740,
  yakalama 10/20); eğim-harmanı her β'da daha kötü ve derinlik-adaletini
  sağlamıyor → TERK. Geç-açan-çiçek riski tabakalarla (50 rastgele + taban
  + doğum-denetimi) ve tahminci fazında ele alınır. Tahminci devreye
  girince kuralın yerini alması ayrı ön-kayıtla yapılır.
- Katman-bazlı / derinlik×eksen "geçti-kaldı" iddiaları n<30'da YASAK;
  yalnız marjinal kestirimler + belirsizlik raporlanır (konsey).
- **LR rampası 200 adım AYNEN kalır** (kesme kazancı mevcut rampa altında
  ölçüldü; değişiklik = semantik kırılması + yeniden kalibrasyon).
- **Eşikler (threshold_calibration_v2_N50) AYNEN kalır** (aynı base, aynı
  N50 giriş aşaması; gate_delta dock-anı sinyali).
- Base, korpus, optimizer, batch planı, CRN düzeni değişmez.

## 5) Şema, telemetri, etiket kuralları

- Tüm satırlar şema-6 (katman-grad serisi zorunlu).
- **Gözlenen-etiket maskeleri (konsey yargıç #2):** tahminci eğitiminde her
  hedef yalnız o ufku GERÇEKTEN ölçmüş satırlardan öğrenilir; ufuk-başına
  açık maske + akış-etiketi (tepe/rastgele/taban/doğum) her örneğe eşlik
  eder. Seçili akışlar popülasyon-kestirimi için ağırlıklandırılamaz.
- zero_layer_count bilinen kusuru (geç-ateşleyen kapı ile ölü katman
  karışıyor): tahminci fazında kuyruk-pencereli varyant türetilir; toplama
  kodu değişmez.
- N1000: standart satır + `checkpoint_path` + sha256 manifest kaydı.
- **git_sha süreç-başı tek damga** (yazım-anı bug'ı kapanır).
- Anchor blokları toplanmaya devam eder ama YALNIZ izleme/sentinel;
  durdurma-kararı girdisi olamaz (konsey yargıç #6).

## 6) Operasyon sırası

1. Bu v2 plan kullanıcı onayıyla dondurulur.
2. Kod paketi yazılır + kabul testleri (§7) GREEN.
3. Koşan Gen-1 kullanıcı tarafından durdurulur.
4. `dataset.jsonl` + `manifest.json` → `archive_2026-07-13_pre_ladder2/`
   (taşıma; silme YASAK).
5. Yeni Gen-0 temiz dosyayla başlar (tetik: kullanıcı). İlk jenerasyon
   PİLOT ilan edilir (§9 ölçümleri zorunlu).
6. 2-3 gün toplama (~5-7 jenerasyon). Jenerasyon ortasında havuz/kod
   değişikliği YASAK.

## 7) Kabul kriterleri (kod paketi)

- (A) merdiven [50,125,400,1000] + kotalar {N125:120/50/30, N400:20/10/10,
  doğum-denetim:8, N1000:1/1/1} deterministik plan-üreticiden (aynı seed →
  aynı üyelik; resume-güvenli).
- (B) taban kotası skorun EN ALTINDAN; kör-rastgele outcome-blind; doğum-
  denetim üyeliği hiçbir sonuç görülmeden seed'le sabitlenir ve karantina
  dahil defterde izlenir.
- (C) doğum-denetim adayı N50'de karantinaya düşse bile akışı defterde
  "attrition" olarak kapanır (sessiz düşme YASAK).
- (D) N1000 satırı şema-6 + checkpoint sha256 doğrulaması.
- (E) git_sha süreç-başı damgalama (koşu-içi commit sızmaz; testli).
- (F) karantina/kurtarma davranışı bit-uyumlu (regresyon).
- (G) gözlenen-etiket maskesi + akış-etiketi her satırda; tahminci okuyucusu
  maskesiz örneği reddeder (testli).
- (H) mevcut accept suite GREEN.

## 8) Riskler ve panzehirler

| risk | panzehir |
|---|---|
| N125 %62-LR'da ölçer, tepe-LR davranışı kaçar | N400 + N1000 + doğum-denetim tam-LR bölgesini örnekler; replay rho(125→400)=0.93-0.95 ölçülü |
| ham-drop terfisi sığ legoları eler (geç açan çiçek) | 50 rastgele + 30 taban + 8 doğum-denetim her jenerasyonda yansız kontrast; tahminci fazında düzeltilir; formül-bazlı düzeltme replay'de İŞE YARAMADI ve alınmadı |
| taban/denetim kotaları compute yakar | ~%15 adım bütçesi — başarısızlık/yansızlık etiketinin fiyatı (kullanıcı ilkesi: veri kalitesi > hız) |
| yeni protokol bug'ı | pilot jenerasyon + §9 zorunlu rapor; sapma → dur-ve-incele |
| n küçükken rho-eşikli oto-durdurma yanlış tetikler | oto-durdurma YOK; ön-kayıtlı etkin-n/CI kriterleri (§9, konsey yargıç #5) |

## 9) Pilot doğrulama (ön-kayıtlı; oto-durdurma değil, raporlu karar)

Pilot jenerasyon bitince otomatik rapor; karar insan+konsey tarafından:

1. rho(N50-drop → N125) — nokta kestirimi + bootstrap %95 CI (n=200).
2. rho(N125 → N400) — CI ile (n=40); doğum-denetim akışında ayrıca (n=8;
   yalnız birikimli değerlendirilir, jenerasyonlar toplanınca etkin-n≥24
   olana dek tek başına karar girdisi OLMAZ).
3. Seçili vs doğum-rastgele N400 dağılım karşılaştırması (birikimli):
   maddi ayrışma → N125/terfi kuralı gözden geçirilir (konsey tavsiye
   tetikleyicisi).
4. Taban kohortunun N125 dağılımı tepe kohorttan ayrışıyor mu (ayrışmıyorsa
   taban kotası bilgi taşımıyor → boyut gözden geçirilir).
5. Karantina oranı, geç-ateşleyen oranı, N1000 kapı finali + anchor
   deltaları (yalnız izleme).

## 10) Konsey kararlarının işlenme özeti

| konsey maddesi | v2'de karşılığı |
|---|---|
| N125 kanıtı kazanan-yanlı, "geçici" say | §0.3 + replay yapıldı (audit rho 0.929) + §9 ileriye-dönük doğrulama |
| 120/50/30 (taban 30'da kalsın, rastgele 50'ye çıksın) | §3 aynen |
| β=0.5 ancak "kalibre edilmemiş geçici" olabilir | replay üçünü de test etti; ham drop hepsinden iyi → formül TERK (§4) |
| Gen-1 yeni tahminciyi eğitemez/doğrulayamaz | §0.1 |
| doğumdan-rastgele bağımsız N400 denetim akışı | §3 yeni akış + §7(B,C) |
| gözlenen-etiket maskeleri + ufuk-bazlı hedefler | §5 + §7(G) |
| defter: doğum→sonuç kapsama, attrition, seed | §3 doğum-defteri + §7(C) |
| rho oto-durdurma yerine etkin-n/CI | §9 |
| anchor'lar yalnız izleme | §0.6 + §5 |
| n=10'da tabaka-bazlı iddia yasak | §4 |
| "önce Gen-0 replay'i koş" (yargıç #7) | KOŞULDU: §2'deki üç replay sonucu; ayrışma tetikleyicisi ateşlenmedi |

## 11) Açık kalan tek soru

Konsey N1000 için ayrıca görüş bildirmedi (bütçesi önemsiz, izleme amaçlı).
Tabakalı 1+1+1 ile gidiyoruz; itiraz gelirse pilot sonrası revize edilir.
