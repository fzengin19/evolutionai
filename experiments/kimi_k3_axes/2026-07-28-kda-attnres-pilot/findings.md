# Bulgular -- KDA ve AttnRes küçük-ölçek pilotu (2026-07-28)

Koşu: 3000 adım × 3 tohum × 5 kol, dim256 / 6 blok / seq256 / batch16,
`data/data.bin` gerçek korpus, held-out `data/dev.bin` CE, AdamW.
Ham veri: `results/pilot_5arms_steps3000_seeds3.jsonl` (+ `.summary.json`).
Daha önceki 4 kollu koşu `results/pilot_4arms_*` altında -- bağımsız bir
tekrar olarak duruyor (aşağıda kullanılıyor).

**Bu bir GO/NO-GO değildir.** 3 tohum, 6 blok, kısa bağlam -- yön testi.

## Özet: ikisi de bu rejimde bir şey kazandırmıyor

Kontrol = `hybrid_gdn` (softmax/gdn dönüşümlü, cross yok). Negatif = daha iyi.

| Kol | tohum farkları | ortalama | %95 GA | işaret | param |
|---|---|---|---|---|---|
| `hybrid_kda` | +0.050, +0.018, −0.019 | +0.0163 | [−0.019, +0.050] | 1/3 | +%0,71 |
| `gdn_attnres` | −0.001, +0.001, −0.009 | −0.0029 | [−0.009, +0.001] | 2/3 | +%0,04 |
| `gdn_attnres_uniform` | −0.006, +0.014, −0.005 | +0.0009 | [−0.006, +0.014] | 2/3 | +%0,04 |
| `gdn_multiskip` | +0.019, +0.051, −0.003 | +0.0224 | [−0.003, +0.051] | 1/3 | +%5,7 |

Hiçbir kolun GA'sı sıfırı dışarıda bırakmıyor. Ön-kayıtlı karar kuralına göre
**hiçbiri havuza girmez.**

## Önceki iddiam yanlıştı -- kendi kontrolü çürüttü

4 kollu koşudan sonra şunu yazmıştım: *"Kaynaklara erişim tek başına
kazandırmıyor; ağırlığın girdiye bağlı olması kazandırıyor."* Dayanağı
`attn_res`'in `multi_skip`'i 3/3 tohumda yenmesiydi.

O karşılaştırma **confounded**'dı: iki kol arasında bir değil İKİ fark vardı.
`multi_skip` ham `prior`'ı, yani **kümülatif** ara durumları karıştırıyor;
`attn_res` ise **farkı alınmış ayrık** kaynakları. Fark, softmax'tan da
gelebilirdi, farklama işleminden de.

Bunu ayırmak için `gdn_attnres_uniform` eklendi: `AttnResCross`'un
sözde-sorgusu sıfırda **dondurulmuş** hâli. Aynı kaynaklar, aynı parametre
sayısı, aynı kod yolu -- kaldırılan tek şey girdiye bağlılık. Sonuç:

| Karşılaştırma | tohum farkları | ortalama | %95 GA | işaret |
|---|---|---|---|---|
| `attn_res` − `attn_res_uniform` | +0.005, −0.013, −0.003 | **−0.0037** | [−0.013, +0.005] | 2/3 |
| `attn_res` − `multi_skip` | −0.020, −0.050, −0.005 | −0.0252 | [−0.050, −0.005] | **3/3** |
| `attn_res_uniform` − `multi_skip` | −0.025, −0.038, −0.002 | **−0.0215** | [−0.038, −0.002] | **3/3** |

Okunuşu net: **girdiye bağlılığın katkısı ölçülemiyor** (−0.0037, GA sıfırı
kapsıyor, işaret tutarsız). Buna karşılık `multi_skip`'e karşı üstünlüğün
neredeyse tamamı **dondurulmuş** varyantta da var (−0.0215 vs −0.0252).
Yani o üstünlük softmax'tan değil, **kaynakların nasıl kurulduğundan**
(ayrık farklar vs iç içe ön-ekler) ve/veya parametreleşmeden geliyor.

Kimi'nin DenseFormer ablasyonunu bu ölçekte **tekrarlayamadık**. Onların
tablosu 194M-528M aktif parametre ve 16 katman; buradaki 6 bloklu, 3000
adımlık rejim o etkiyi göstermek için yeterli değil -- ya da etki burada yok.
İkisini bu veriyle ayıramayız.

## Tekrarlanabilirlik uyarısı

`attn_res` − kontrol farkı iki bağımsız koşuda:

- 4 kollu koşu: `[+0.0007, −0.0109, −0.0221]` → ortalama −0.0108
- 5 kollu koşu: `[−0.0011, +0.0011, −0.0086]` → ortalama −0.0029

Aynı tohumlar, aynı veri, aynı kod; fark yalnızca GPU'nun belirlenimci
olmaması. Etki tekrarda **3'te 1'ine düştü**. Bu, ilk koşunun p=0.075'ini
"neredeyse anlamlı" diye okumanın neden yanlış olacağının doğrudan kanıtı --
n=3'te bootstrap GA'sı fiilen farkların min-max aralığı, p değeri de bir
işaret testi.

## Maliyet (ayrıca ölçüldü, pilotun duvar sütununa güvenilmedi)

Cross modüllerinin izole maliyeti (aynı boyutlar, 5 kaynak, ileri+geri,
`code/cross_cost.py`):

| cross | ms/çağrı |
|---|---|
| `none` | 0.037 |
| `multi_skip` | 0.993 |
| `attn_res` | 5.912 |

6 bloklu yığında adım başına ≈ +18 ms tahmin; pilotta gözlenen +15 ms
(76 vs 61 ms/adım, ~%25). Yani **+%25 gerçek**, kol sırasından gelen kirlenme
değil. Makale eğitimde <%4 diyor; aradaki fark onların blok-AttnRes'i +
iki-fazlı zamanlaması + füzyon kernel'i. Bizim naif tam-AttnRes'imiz, hiçbir
kazanç göstermeden bu maliyeti ödüyor.

## Kısıtlar (ön-kayıtlıydı, koşu sonrası hâliyle)

- **Derinlik en zayıf nokta.** 6 blok, üstelik blok 0'da `prior` boş olduğu
  için **aktif AttnRes noktası 5**. Makalenin en sığ ablasyonu 16 katman ve
  etkinin derinlikle büyümesi bekleniyor. Buradaki null **bu derinlik**
  hakkındadır.
- **KDA kendi iddiasının olduğu yerde test edilmedi.** seq256, kısa bağlam.
  KDA'nın savı uzun bağlamda sonlu-durum belleğini daha iyi kullanmak.
- Tek LR, kollara göre ayarlanmadı; optimizatör AdamW (projenin
  `sf_normuon`'u değil); 3 tohum; kartta ~8,8 GB'lık başka bir süreç vardı,
  "VRAM'i doldur" kuralı bilerek uygulanmadı.

## Karar

| Eksen | Karar |
|---|---|
| `kda` | **Havuza girmez.** Kısa bağlamda sinyal yok. Tekrar bakılacaksa 32-64K hedef rejiminde. |
| `attn_res` | **Havuza girmez.** Girdiye bağlılığın katkısı bu ölçekte ölçülemedi ve maliyeti +%25. |

İkisi de kod tabanında kayıtlı, havuz-dışı ve test edilir durumda kalıyor.

## Sıradaki adım (öneri; karar kullanıcının)

1. **Önce sulanma teşhisi** --
   `docs/experiments/2026-07-28-kimi-k3-attnres-kda-inceleme.md`. Büyütülmüş
   yığında en yeni bloğun çıktı normu ‖h‖'ye göre küçülüyor mu? AttnRes'in
   düzeltmesi gereken hastalık bizde var mı, önce bunu bilelim. Yoksa
   AttnRes'i derinleştirerek kovalamanın anlamı yok.
2. Teşhis pozitifse: aynı iskelet **12-16 blokta**. Yeni tohum eklemek değil,
   derinliği artırmak doğru soru.
3. `multi_skip` tutarlı biçimde en kötü kol (3/3 tohumda hem `attn_res`'e hem
   `attn_res_uniform`'a kaybediyor). Olası sebep: iç içe geçmiş ön-ekleri
   karıştırmak -- her kaynak zaten öncekileri içerdiği için fazlalık taşıyor.

   **Ama bu ACİL DEĞİL, çünkü `multi_skip` fiilen kullanılmıyor.** Kontrol
   edildi: lego üreticisi `cross`'u örneklemiyor, sabit `"none"` yazıyor
   (`random_legos._gen_layer`, yorum: "layer-cross stays none; old-layer
   coupling is hyper_ports"). Kampanya sonuçlarında 143 kez `"cross": "none"`,
   başka hiçbir değer yok. Yani tahminci bugüne kadar hiçbir büyüme kararında
   `multi_skip` seçmedi; geçmişe dönük denetlenecek bir zarar yok.

   Gerçekten canlı olan tek cross ekseni **`hyper`**: Genesis base tarifinde
   derin %40'lık kuyrukta kullanılıyor (`genesis` preset, `i >= 0.6*n_layers`).
   Ve `hyper` bu tartışmadan etkilenmiyor -- FiLM tarzıdır, YALNIZCA
   `prior[-1]`'i okur, yani birden çok iç içe ön-eki karıştırma sorunu onda
   yok. Bu pilot `hyper`'ı hiç test etmedi.

   Sonuç: "`multi_skip`'i farkı alınmış kaynaklarla besle" fikri geçerli ama
   **kullanılmayan bir ekseni düzeltmek** demek. Yazılı ipucu olarak kalır.
