# Lego-Base Ürün Koşusu — Tasarım Planı (Konsey 20260719-231422-council-985)

Kaynak: `/home/cachyos/.ai-team/runs/20260719-231422-council-985/council.md` (20 tur).
Uyarı: bağımsız yargıç (judge) o koşuda erişilemezdi — konsensüs çekişmeli test
edilmedi. Aşağıdaki iki AÇIK KARAR kullanıcı onayı ister.

## Hedef

Tek RTX 5060 Ti 16GB üzerinde İLK ürün ön-eğitimi: config'de açıkça Lego
listesi olarak tanımlanan base, başta tüm bloklar eğitimde; büyüme ekledikçe
yalnız SON N blok aktif, öncekiler donuk (mevcut N=1 ada mekanizmasının
genellemesi). Tahminciden BAĞIMSIZ (tahminci AR-GE'de kalır). Sonrasında SFT.

## Numaralı kararlar (konsensüs)

1. **Boyut/pencere:** ~30–40M parametre başlangıç; N=2 eğitilebilir pencere;
   büyüme adımı = 2 blok; split-forward VRAM'i doldurana kadar büyü.
2. **Config şeması:** base, `BlockSpec(kind, variant)` sıralı listesi olarak
   `BaseRunSpec`'e girer (yeni CLI bayrağı YOK). Katalog: `[attn, mamba2,
   gdn, ffn]` küratörlü döngüsü; rastgele veya saf-tekrar REDDEDİLDİ.
   `catalog_hash` base kurulumunda dondurulur, her commit'te assert edilir.
3. **Dondurma tetiği:** plato DEĞİL; büyüme-commit anında olay-tabanlı.
   İşlem sırası (transactional): append → kimlik-kapısı doğrulaması → commit
   → freeze → donan blokların sf_normuon durumunu DÜŞÜR (offload değil).
4. **Her zaman eğitilebilir küme:** `son-N ∪ {embed, final_norm, lm_head}`
   (tied embed). SFT'nin eğitilebilirlik kuralı AYRIDIR (base kuralını miras
   almaz).
5. **Doğum garantisi = YAPISAL:** `alpha == 0`, kapı-sonrası bitwise sıfır
   katkı, kapı-öncesi `isfinite`. Ayrı bir spec-dondurulmuş L2 tabanı sadece
   İPTAL kapısıdır; iki garanti asla aynı sayıyı paylaşmaz (doğumda L2
   ikamesi YASAK).
6. **Kapılar:** her blok kanonik `make_exit_gate(kind, dim)` fabrikasından;
   blok-yerel kapı spec düzeyinde yasak; import-linter kapsamı yalnız
   `exit_gate.py`.
7. **Geri alma:** diskteki `pre_growth_checkpoint`a rollback (ağırlıklar +
   optimizer + LR yaşı + scheduler + scaler + RNG + sampler imleci).
   Rollback asla blok çözdürmez (unfreeze yok).
8. **SFT yönü (KULLANICI KARARI — konseyin adapter-only önerisi REDDEDİLDİ):**
   Sıra net: sıfırdan base eğitimi → kapsamlı büyüme → sonra TÜM MODELE SFT.
   SFT'nin ayrıntısı base eğitimi bitince duruma göre kararlaştırılır; şimdiden
   kısıt konmaz. Teknik pinler geçerli kalır: sözlük genişletme yok, lm_head
   yeniden-init yok, `tokenizer_hash` mekanik pin.
9. **AR-GE izolasyonu:** tahminci + veri fabrikası `experiments/` altında
   kalır; `wiring.py`'a import edilmez; ürün hattı tahminciyi beklemez.

## Pilotlar (sabit sıra — hepsi geçmeden ürün koşusu başlamaz)

- **P0** Korpus kalitesi (yön-kilidini KAPILAR; paralel koşmaz).
- **P1** Katalogdaki HER blok için yapısal-bitwise doğum kimliği testi
  (`use_deterministic_algorithms` kullanmadan). Bir bloğun kapısı
  `make_exit_gate`i baypas ediyorsa: DUR, denetle, sonra devam.
- **P2** VRAM derinlik ölçümü + N=2 vs N=3 karşılaştırması.
- **P3** Hedef seq-len'de SFT bellek provası.
- **P4** Yeniden-başlatma testleri: (i) işlem ortasında kill;
  (ii) pencere ortasında kill + spec'ten türetilmiş bölümleme + donuk-blok
  optimizer durumunun boş olduğunun doğrulanması.

## Kapanan kararlar (kullanıcı, 2026-07-20 akşam)

- **Boyut/pencere:** Konsey değeri onaylandı — ~30-40M başlangıç, N=2 pencere.
  (80M/4-lego/N=4 alternatifi değerlendirildi, reddedildi.)
- **Lego seçimi (ilk koşu):** küratörlü döngü attention → mamba2 → gdn → ffn.
  Tahminci doğrulanınca "tahminci top-1 + çekimserse döngü"ye geçilir.
- **GPU paylaşımı:** ürün eğitimi öncelikli; veri fabrikası eğitim molalarında
  `--max-wall-time-hours` ile pencereli çalışır.

## Kapanan karar

- SFT yönü kullanıcı tarafından karara bağlandı (2026-07-20): tam modele SFT,
  zamanı gelince ayrıntılandırılır. Adapter-only önerisi reddedildi; P3 pilotu
  yalnızca hedef seq-len'de SFT bellek provası olarak kalır.

## Sonraki uygulama adımları

1. Bekleyen QA build'i (20260719-222634-build-37def0) bitince 11 dosyayı
   kullanıcı onayıyla commit et.
2. `BaseRunSpec`e BlockSpec listesi + N penceresi alanları (ABC+DI, concrete
   yalnız `wiring.py`); TrainLoop step-loop sahipliği değişmez.
3. P0–P4 pilotları `experiments/` altında ayrı klasörlerle.
4. Ürün koşusunu KULLANICI tetikler.
