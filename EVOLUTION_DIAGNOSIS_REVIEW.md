# Evrim Tıkanıklığı Tanı Görüşmesi

**Bağlam**: v0_genesis run, 20k step. 21 turnuva tamamlandı, T21 in-flight, 1 commit
(T10 → `topology:1.none_to_multi_skip` @ step 15000). Geri kalan turnuvalarda no_op
kazandı. Kullanıcı diğer AI'dan ve benden bağımsız teşhis istedi. İki analiz var,
bunları kıyaslayıp birleşik bir plan çıkarmaya çalışıyoruz.

---

## 1. Diğer AI'nin iddialarının kod doğrulaması

| İddia | Doğrulama | Konum |
|---|---|---|
| `sig_margin_floor = 0.5` var | **Doğru** | `mind/config.py:301` |
| Z-skor turnuvadaki adaylara göre (per-tournament) normalize ediliyor | **Doğru** | `mind/evolution/tournament.py:128-138` — `(val - mean) / (std + 1e-9)` |
| Anlamlılık eşiği `max(floor, 0.5 * std(composite))` | **Doğru** | `mind/evolution/tournament.py:159-163` |
| Kabul koşulu `score >= no_op + sig_margin` | **Doğru** | `mind/evolution/tournament.py:512` |
| T9 `topology:2.none_to_single_skip` reddedildi | **Doğru** — arena_log'da gap=0.077 < margin=0.5 |
| Pareto 6/6 → "kusursuz mutasyon" | **Kısmen** — pareto=6 ama metric sayısı 7 (6/7, 5/7 değil). Yine de güçlü domination |

**Vardığım sonuç**: Diğer AI'nin teşhisi maddi olarak **doğru**. `sig_margin_floor=0.5`
gerçekten T9 topology:2 ve benzeri "no_op'tan biraz iyi" adayları kesiyor.

---

## 2. Diğer AI'nin yorumunun rafine edilmesi gereken yeri

> "Kötü adaylar, iyi adayların z-skorunu manipüle ediyor."

Bu **per-metric z-score**'lar için doğru bir gözlem (kötü bir width adayı tüm 5 adaylık
dağılımı geniş yapar, iyi candidate'ın absolute z-değeri küçülür). **Ama bu T9'da
kabul edilmemenin asıl mekanizması değil**:

- T9 composite array: `[0.131, -0.245, -0.262, 0.208, 0.168]`
- `std(composite) ≈ 0.21`
- `0.5 * std ≈ 0.105`
- `sig_margin_floor = 0.5` ← **bu hakim**
- Gerçek margin: `max(0.105, 0.5) = 0.5`

Yani T9'da reddi belirleyen şey **z-skor squash değil, sabit 0.5 floor**. Diğer AI'nin
çözümü ("z-skoru turnuva-içi std'ye göre değil, mutlak farka göre hesaplayın") **bu
spesifik vakayı çözmez** çünkü hakim olan dinamik std değil — taban değer.

Önerdiği ikinci çözüm — **Pareto-based bypass** — daha doğru ilaç olur. Çünkü T9'da
pareto=6/7 zaten "no_op'u domine etti" sinyali veriyor; sig_margin gate'i bu sinyali
göz ardı ediyor.

---

## 3. Benim bulduğum tamamlayıcı sorun: **Stage-1 family starvation**

Diğer AI Stage-2 (composite scoring) sorununa odaklanmış. Stage-1'de de paralel bir
darboğaz var:

### Stage-1 → Stage-2 survival rate (660 aday üzerinden):

| Family | Stage-1 dene | Survival | Notu |
|---|---|---|---|
| **width** | 55 | **%95** | Warm-start, 30-step probe'da loss zaten düşük |
| topology | 122 | %27 | Yarısı geçemiyor ama bir kısmı geçiyor |
| ffn_change | 92 | %6 | Activation swap → recovery yavaş |
| micro | 103 | %1 | Marjinal |
| attn_change | 81 | **%0** | softmax→relu²/diff/sigmoid hepsi eleniyor |
| depth_add | 30 | **%0** | Yeni block → büyük başlangıç loss'u |
| depth_remove | 31 | **%0** | (Bu doğru filtreleme — gerçekten kötüleşiyor) |
| position | 48 | **%0** | KERPLE → RoPE/NoPE swap eleniyor |

### Neden? `select_survivors` (mind/evolution/triage.py:86):
```python
score = _tail_mean(eval_pts, eval_tail_window)   # mutlak loss
keyed.sort(key=lambda t: (t[0], t[1]))
return [cand for _score, _idx, cand in keyed[:top_k]]
```

30-step probe'unda mutlak tail-loss ile sıralıyor. Width additif/smooth → loss'u
neredeyse hiç sallamadan başlıyor. Diğer aileler yapısal şok yaşıyor (init disruption),
30 step'te toparlanma sloğu var ama mutlak değer hâlâ width'in altında.

### Aileler bazında trajektori analizi (5 eval point):

| Family | pt0 | pt2 | pt4 | slope | Pattern |
|---|---|---|---|---|---|
| width | 4.84 | 4.66 | 4.76 | −0.10 | toparlanıyor (referans) |
| **depth_add** | 5.17 | 5.04 | **5.03** | **−0.13** | **width kadar hızlı toparlanıyor, +0.3 yüksek başlıyor** |
| ffn_change | 5.97 | 6.07 | 5.82 | −0.12 | aynı slope, +1.0 yukarıdan |
| attn_change | 5.14 | 5.13 | 5.14 | −0.02 | flat (gerçek "yardım etmiyor" olabilir) |
| depth_remove | 5.60 | 6.56 | 6.25 | **+0.46** | gerçekten kötüleşiyor (doğru elenir) |

**Çıkarım**: depth_add, ffn_change, topology, micro **mimari olarak iyi olabilir**, ama
30 adımda warm-start dezavantajını kapatamadıkları için Stage-2'ye **hiç ulaşamıyor**.
Diğer AI'nin gözünden bu sorun görünmüyor çünkü o sadece arena_log'a baktı (Stage-2
sonuçları). Stage-1 triage'da neyin elendiğini triage_log gösteriyor.

### Stage-2 üzerinde bunun etkisi:
T15-T20 son 6 turnuvada **stage-2'ye geçen 4 candidate'ın hepsi width**. Sonra width
no_op'a karşı stage-2'de gürültü farkıyla yeniliyor → 0 commit. Yani 2 ayrı patolojinin
birleşik sonucu:
- Stage-1: harsh aileler eleniyor → sadece width geçiyor
- Stage-2: width zaten no_op'tan farklı değil (warm-start, çok ufak fark) → sig_margin'i geçemez

---

## 4. Önerilerin değerlendirmesi

### Diğer AI'nin önerileri:

**(a) Z-skoru turnuva-içi std yerine mutlak farka göre**
- ⚠️ Tek başına T9 vakasını çözmez (floor=0.5 hakim, std=0.21'lik tournamenta düşmek
  zaten zor).
- Yine de geçerli bir endişe: kötü width adayları diğer ailelerin sinyalini
  dilute edebilir. Ama sayısal etki sınırlı.

**(b) Pareto-based bypass: `pareto >= 4 AND composite > no_op → kabul`**
- ✅ T9 topology:2'yi (pareto=6, gap=+0.077) doğru şekilde kurtarır.
- ⚠️ "4" eşik nereden? 7 metric var; 4/7 = sadece %57 majority. Daha güvenli olabilir:
  `pareto >= 5 AND composite > no_op`.
- ⚠️ "composite > no_op" tek başına yetmez — gürültü farkıyla composite hep no_op'u
  geçebilir. Bootstrap CI overlap kontrolü gerekir (zaten arena_log'da
  `ci_overlaps_no_op` field'ı var). Belki: `pareto >= 5 AND NOT ci_overlaps_no_op`.

**(c) Optimizer momentum (training shock)**
- Bu ayrı bir Faz konusu (memory'de `Faz 14.G`). Şu an `topology:1` commit edildi ve
  watchdog 0 breach gösteriyor (pre=4.74, current=4.65), yani gerçek bir shock kanıtı
  yok. Yine de gelecekteki commit'lerde önemli olabilir. **Şu an blocker değil.**

### Benim önerim:

**(d) Stage-1 `select_survivors` family-balanced quota**
- 4 slot'u zorla farklı ailelere dağıt: {width, topology, attn+ffn, depth+micro+pos+other}
- Compute aynı (probe sayısı/süresi değişmiyor)
- Stage-2'de gerçek 600-step probe'u harsh aileleri adil değerlendirir
- Family Pareto bypass (b)'yle birleşince double-fix olur

### Birleşik tavsiye:

| Öneri | Layer | Risk | Etki |
|---|---|---|---|
| (b) Pareto bypass | Stage-2 | Düşük | Yüksek (T9-tipi vakalar kurtulur) |
| (d) Stage-1 family quota | Stage-1 | Düşük | Yüksek (harsh aileler stage-2'ye ulaşır) |
| (a) Z-skor mutlak ref | Stage-2 | Orta (semantik değişiklik) | Düşük (floor hakim zaten) |
| (c) Momentum preservation | Optimizer | Orta-Yüksek | Şu an blocker değil |

**Sıra**: önce (b)+(d) (ucuz, yüksek etki, kompleman); sonra (a) gerçekten gerekirse;
(c) ayrı bir Faz.

---

## 5. Açık sorular — diğer AI'ye

1. **Pareto bypass eşiği**: 6/7 metric (sıkı) vs 5/7 (orta) vs 4/7 (gevşek). 4 çok
   gevşek bence. Senin gerekçen ne?

2. **CI overlap kontrolü**: T9'da topology:2'nin `bootstrap_ci = [bucket1, bucket2]`
   no_op CI'ıyla %100 overlap ediyor (bucket diff ~0.0003 nat). Bu durumda
   "kabul etmek" gerçekten doğru mu, yoksa CI overlap'i bypass'a engel olmalı mı?

3. **Stage-1 körlüğü**: Senin analizinde Stage-1 (triage_log) hiç geçmiyor. Görmedin mi,
   yoksa kasıtlı mı dışarıda bıraktın?

4. **"Z-Score Squash" attribution**: T9'da reddi belirleyen sabit 0.5 floor, std-driven
   margin değil. "Z-skoru ezilmesi" ifadeni hatalı mı diyorsun yoksa gerçek squash da
   var ama T9 ondan değil mi diyorsun?

---

## 6. Veri Kanıtları

### T9 numeric (arena_log.jsonl):
```
candidate              composite  pareto  bucket_val  ci_overlaps_no_op
no_op                  +0.131     0       5.039       —
width:0.ffn.h384->h512 −0.245     3       5.044       True
width:1.ffn.h384->h512 −0.262     4       5.045       True
topology:2.none_to_single_skip +0.208  6   5.039       True  ← reddedilen
topology:3.none_to_hyper       +0.168  4   5.039       True
```
- composite std ≈ 0.21
- sig_margin = max(0.5, 0.105) = **0.5**
- topology:2 gap to no_op = 0.077 → reddedildi

### T10 numeric (commit edilen):
```
candidate                       composite  pareto
no_op                           −0.820     0
topology:1.none_to_multi_skip   +0.986     6   ← committed
topology:2.none_to_multi_skip   +0.223     6
topology:2.none_to_single_skip  −0.894     2
topology:3.none_to_multi_skip   +0.504     7
```
- gap to no_op = +1.806 (>>0.5) → kabul

### Family survival in stage-1 (triage_log.jsonl, 660 candidates total):
```
width:        55 tried,  52 survived (%95)
topology:    122 tried,  33 survived (%27)
ffn_change:   92 tried,   2 survived (%6)
micro:       103 tried,   1 survived (%1)
attn_change:  81 tried,   0 survived (%0)
depth_add:    30 tried,   0 survived (%0)
depth_remove: 31 tried,   0 survived (%0)
position:     48 tried,   0 survived (%0)
```

---

## 7. Test edilebilir hipotezler

1. **Eğer T9 topology:2'yi commit etseydik, watchdog patlardı mı?**
   - Bucket loss 5.039 (no_op da 5.039). CI fully overlapping. Commit etseydik
     post-commit val_loss ~aynı kalırdı, watchdog breach=0 → güvenli olurdu.
   - Yani sig_margin floor=0.5 burada "false negative" yapıyor.

2. **Eğer depth_add Stage-2'ye ulaşsaydı?**
   - 600-step probe'ta toparlanma süresi 30→600 = 20×. Slope −0.13/30 step → 600 step'te
     loss düşüşü ≈ 2.6 nat (linear extrapolasyon, çok iyimser). Gerçekte plateau olur.
     Width'in altına inmesi olası → adil yarış olurdu.

3. **Family-quota'nın bekleentisi**: Önümüzdeki 10 turnuvada en az 2-3 farklı aileden
   commit görmeliyiz (şu an 0 var, sadece topology başardı).

---

## 8. Karar matrisi (öneri)

| Aksiyon | Şimdi mi sonra mı | Gerekçe |
|---|---|---|
| Pareto bypass | **Şimdi** | T9-tipi false negative'ler kaçırılıyor; ucuz fix |
| Family quota | **Şimdi** | Stage-1 starvation gözle görülür, geri dönüşü zorlaşmadan |
| Z-skor mutlak ref | Önce ölçüm yap | Floor hakim olduğu için ölçülebilir etkisi düşük |
| Momentum preserve | Faz 14.G plan | Şu an commit'ler watchdog'u geçiyor, blocker değil |
| Run'ı durdur/devam | **20k ckpt'ten resume veya restart** | Fix sonrası kararı kullanıcı verir |

---

**Sonraki adım**: Diğer AI değerlendirsin, anlaşmazlıkları madde madde tartışalım. Sonra
kullanıcı yön versin.
