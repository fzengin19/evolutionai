# Plan: Veri Regenerasyonu + UI İyileştirmeleri

**Tetikleyici**: Kullanıcı 3 isteği birlikte verdi:
A. Veri üretiminde 500M TR + 500M EN, baştan iki set oluştur
B. Arayüze train + val perplexity grafiği (Chart.js)
C. Evrim ağacı bug'larını düzelt

## 0. Mevcut durum tespiti (orientation)

### Veri
- `data/tokenized/tr_dev.bin` — 80 MB, **40M token** (Türkçe, uint16)
- `data/tokenized/en_dev.bin` — 20 MB, **10M token** (İngilizce, uint16)
- Pipeline: `scripts/prepare_data.py --tr-tokens N --en-tokens N`
- HF kaynaklar: `lumees/turkish-corpus-100b` + `HuggingFaceFW/fineweb_edu_100BT-shuffled`
- Tokenizer: `tokenizer/v2/tokenizer.json`, vocab=25591 (uint16'ya uygun)
- Disk: 270 GB boş, 1B token × 2B = ~2GB ihtiyaç → bol

### UI
- Frontend: `mind/server/static/{index.html, app.js, style.css}`
- Chart.js v4.4.6 zaten yüklü, **train + val loss** halihazırda çiziliyor (`chartLoss`)
- `applyHistoryToCharts` `/api/train/status` history field'ından besleniyor
- PPL şu an çizilmiyor

### Ağaç (mevcut bug'lar)
`mind/server/static/app.js:638-668` — `buildTreeModel`:
```javascript
let currentVertex = 'V0';
for (const tid of tids) {
  // tournament.parent_vertex_id = currentVertex  ← her STEADY için aynı parent
  if (winner) currentVertex = newId;  // SADECE winner'da güncelleniyor
  nextGen += 1;
}
```

Sonuç:
- **Bug A**: 21 turnuvanın 20'si STEADY → hepsinin `parent_vertex_id = "V0"` → `fanY = parent.y` aynı → tüm STEADY turnuva dalları aynı y'de üst üste biniyor
- **Bug B**: T11+'in parent'i hâlâ V0 değil, T10'un commit'i olan V10 — ama T11-T20 STEADY ise hepsi yine aynı parent.y'den fan'lanıyor. Görsel olarak "ortadan uzayan" dal = parent V0/V10'un trunk-x koordinatından dallar çıkıyor, kazanan dalın **devamı** olmuyor

`renderTreeSVG`'de `parent.x = TREE_TRUNK_X` sabit, dolayısıyla bir mutasyon "kazandığında bile" dal her zaman trunk_x'ten uzuyor. Kazanan dal trunk-uzantısı şeklinde çizilmiyor.

---

## A. Veri Regenerasyonu (500M + 500M)

### Komut
```bash
python scripts/prepare_data.py \
  --tr-tokens 500_000_000 \
  --en-tokens 500_000_000 \
  --tokenizer-dir tokenizer/v2 \
  --out-dir data/tokenized
```

### Süre tahmini
- 1M token/dakika tokenize hızı varsayarsak (HF streaming + filter + tokenize) → 1B token = ~17 saat
- Network bandwidth + HF rate-limit önemli; pratik olarak gece çalıştırma işi
- `prepare_data.py` mevcut atomic-rename ile yarıda kesilirse `tmp_*.bin` dosyaları siliniyor

### Eski/yeni dosya
- Aktif training run varsa: memmap inode'a tutulduğu için rename eski training'i bozmaz
- Yeni training başlangıcı: open() yeni dosyayı görür
- **Karar**: regenerasyon paralel başlatılabilir, training restart edildiğinde otomatik yeni veriyi yükler

### Endişeler
1. **Curriculum**: `mind/evolution/season.py:64-137` — 0-5k step %100 TR, 5k-30k %70 TR + %30 EN. 500M+500M ile bu oranlar yeterli kapsama mı?
   - 30k step × 64 batch × 256 seq_len = 491M token → 0-5k phase 82M token tüketir
   - Mevcut 40M TR yetersizdi (~%50 epoch içinde repeat görüyor). 500M ile rahatlık.
2. **Dev/val ayrımı**: Şu an `tr_dev.bin` HEM train HEM eval bucket'ı. **Sızıntı var**: training tokenlar eval bucket'tan random sample alıyor. Düzeltmek için:
   - **Opsiyon 1**: train + dev iki ayrı bin (örn `tr_train.bin`, `tr_dev.bin`). `prepare_data.py` last 5M tokeni dev olarak ayırabilir
   - **Opsiyon 2**: Mevcut tek-bin yapısını koru ama eval için son N tokeni reserve et (loader-side split)
   - **Tavsiye**: Opsiyon 1 — temiz, bucket eval gerçek "out-of-sample" olur. ~30 satır prepare_data.py değişikliği

### Aksiyon adımları
1. **A1**: `prepare_data.py`'a `--dev-tokens-per-lang 1_000_000` (1M dev hold-out) opsiyonu ekle. Son 1M token `*_dev.bin`'e, kalan ana akış `*_train.bin`'e yazılır
2. **A2**: `mind/data/buckets.py` ve `mind/evolution/season.py`'daki bucket adlarını `tr_train`/`tr_dev` ayrımına uyarla (train için `*_train.bin`, eval için `*_dev.bin`)
3. **A3**: Regenerasyon komutunu çalıştır (background, log file ile)
4. **A4**: Bittikten sonra mevcut 40M+10M eski binary'leri sil

---

## B. PPL Chart'ı

### Yaklaşım
**Tavsiye edilen**: mevcut `chart-loss` panelinin altına/yanına yeni bir `chart-ppl` ekle. Loss'u silme, çünkü hem ham loss hem PPL bilgilendirici (loss raw, PPL insan-okuyabilir).

### Aksiyon adımları
1. **B1**: `mind/server/static/index.html` — yeni canvas: `<canvas id="chart-ppl"></canvas>` (loss chart'ın hemen altında)
2. **B2**: `app.js:457-498` — `chartPPL` constructor ekle (loss chart aynısı ama y-axis logaritmik olsun, çünkü PPL early phase 10000+ later phase 100 — log ölçek olmazsa erken kısım grafiği ezer)
3. **B3**: `applyHistoryToCharts`'a PPL push ekle: `if (isNum(h.loss)) chartPPL.data.datasets[0].data.push({x: h.step, y: Math.exp(h.loss)})` (val için de aynısı). Cap 400 pts.
4. **B4**: Live tick için de aynı (`pushLiveCharts` veya `pushIfNew` çağrıları PPL chart için tekrarla)

### Tahmini değişiklik
- index.html: +5 satır
- app.js: +30 satır
- style.css: 0 (chart styling Chart.js inline)

---

## C. Evrim Ağacı Düzeltmeleri

### Tasarım kararı: tournament_id = row_y

Şu anki kafa karışıklığı: y-koordinatı **vertex.gen** üzerinden hesaplanıyor → vertex sayısı azsa (1 commit) tüm fan'lar aynı yerde. Düzeltme: y'yi **tournament_id**'ye bağla.

```
y(tournament tid) = TREE_TOP + (tid + 1) * TREE_GEN_HEIGHT
y(vertex v_k)     = y(last_tournament_committing_v_k)  // veya: trunk yerinden uzayıp committing y'ye iniyor
```

### Görsel hedef
```
y=0     V0 (root)                       ●
        ╱ │ ╲ ╲ ╲  ← T0: 5 cand, no winner → all branches die back
y=1     ╲ │ ╱ ╱ ╱  
        V0  (trunk continues from V0 since T0 was STEADY)
        ╱ │ ╲ ╲ ╲  ← T1: 5 cand, no winner
y=2     ╲ │ ╱ ╱ ╱
        V0
        ...
y=11    ╱ │ ╲ ╲ ╲  ← T10: 5 cand, WINNER is candidate 1
        │ ★ │ │ │
        V1  ← winner becomes new trunk vertex
        ╱ │ ╲ ╲ ╲  ← T11: branches now off V1
```

Yani trunk her STEADY turnuvada görsel olarak "devam" ediyor (aynı x), branches o turnuvanın y'sinde fanlanıp **trunk'a geri dönüyor** (steady = "fallback to parent").

Winner turnuvasında: kazanan dal trunk'a katılıyor (yeni vertex), diğer 4 dal "die back".

### Aksiyon adımları
1. **C1**: `buildTreeModel`'i yeniden yaz:
   - Her turnuva her zaman `row = tournament_id` alır (committed olsun olmasın)
   - `vertices` listesi: V0 + her commit için yeni vertex (`row = committing_tid`)
   - Tournament objesi: `{ id, row, parent_vertex_id, ... }` — parent her zaman **son committed vertex** (currentVertex'in mevcut çalışma şekli korunur)
2. **C2**: `renderTreeSVG`'da y koordinatı vertex.gen yerine row'dan hesaplansın:
   ```javascript
   const yOf = (row) => TREE_TOP + row * TREE_GEN_HEIGHT;
   ```
   Trunk: V0.y → V1.y → V2.y ... segments (her segment vertex.row * GEN_HEIGHT'ta)
   - Çoklu STEADY arasında trunk-segment dikey çizgi (uzayan trunk)
3. **C3**: Tournament fan'larında: `fanY = yOf(tournament.row)`, branches `parent.x`'ten (last committed vertex'in x'i) fan'lanır. STEADY turnuvalarda branch ucu `yOf(row)` seviyesinde — bir sonraki commit'e kadar trunk düz devam eder.
4. **C4**: Winner turnuvasında: kazanan branch trunk-styled (solid line). Vertex daire kazanan branch'in ucuna konulur. Bu vertex'in `x = parent.x` (trunk x değişmiyor — mutasyonun "where" bilgisi label'da, x'te değil). Bir sonraki turnuva bu yeni vertex'ten fan'lanır.
5. **C5**: Live tournament (`liveSnap.in_flight`): aynı yöntem, `row = liveTid` ile.

### Risk
- Zoom/pan viewBox koordinat sistemine bağımlı. Y'yi tournament_id'ye bağlamak baselineVB.h'yi değiştirir (totalGens yerine tournaments.length). Mevcut zoom kodu (line 809-915) bunu otomatik handle eder çünkü viewBox dinamik hesaplanıyor. **Test gerek**: zoom/pan kullanıcı interaksiyonu kırılmasın.

### Tahmini değişiklik
- app.js: ~80 satır yeniden yazım (`buildTreeModel` + `renderTreeSVG` y-coord kısmı)
- Eski test yok (frontend test yok) — manuel görsel doğrulama

---

## D. Sıra ve commit stratejisi

| Adım | Süre | Bağımlılık | Riski |
|---|---|---|---|
| C1-C5 (tree fix) | 1-2 saat impl + manual test | Yok | Sadece UI, runtime'a etkisiz |
| B1-B4 (PPL chart) | 30 dk impl | Yok | UI only |
| A1-A2 (dev/train split) | 1 saat impl + 1 saat test | season.py + buckets.py değişiklik gerek | Test edilmesi gerek |
| A3 (regen 1B token) | ~17 saat (background) | A1-A2 | Disk/network |
| A4 (eski silinmesi) | 1 dk | A3 bitince | — |

**Tavsiye edilen sıra**:
1. **Şimdi**: Tree fix + PPL chart (UI restart yeterli, runtime'a etkisiz)
2. **Sonra**: dev/train split impl + test (offline, training etkisiz)
3. **Background başlat**: regen 500M+500M (~17 saat çalışsın)
4. **Bittikten sonra**: yeni training fresh-restart, yeni veri + yeni algoritma + yeni UI ile

Alternatif: önce data regen'i tetikle (background), C+B paralel gelişir, hepsi bittiğinde tek seferde yeni run başlat.

---

## E. Açık sorular (kullanıcıya)

1. **Dev/train ayrımı**: gerçek out-of-sample eval için ayrı dosya yapalım mı (A1-A2)? Yoksa "dev" adlandırması korunsun, sızıntı kabul mü?
2. **PPL chart**: Loss chart'ı **değiştir** (PPL'e dönüştür) mü, yoksa **ayrı yeni chart** olarak ekle mi?
3. **Regen miktarı**: Tam 500M+500M mi, yoksa daha az (örn 200M+200M) ile başlayıp scale up mı? 17 saatlik run'ı sabırlı bekleyebiliyor musun?
4. **Sıra**: Yukarıdaki "tavsiye edilen sıra" tamam mı, yoksa regen'i hemen başlatıp UI fix'leri arkadan mı?
