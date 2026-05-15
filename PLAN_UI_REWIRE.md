# Plan — Yeniden Yazılan UI'ı Backend'e Sapasağlam Bağlama

**Tarih:** 2026-05-14
**Bağlam:** Kullanıcı `mind/server/static/index.html` ve `app.js`'i yeniden yazdırdı; sonuçta UI ile backend arasında bir dizi kırık bağlantı oluştu. En kritik problem: **app.js çalışmıyor** çünkü SyntaxError var. Hiçbir buton, chart, ağaç şu anda canlı değil.

Bu plan **tüm** kırıkları sistematik olarak saptar ve fazlara ayırarak çözer. Plan'ın yapımında `mind/server/static/index.html`, `mind/server/static/app.js`, `mind/server/app.py`, ve `mind/server/routes/*.py` taranmıştır.

---

## 🔴 Faz A — Resüssitasyon (HEMEN, blocker)

JS hiç başlamıyor — bu çözülmeden hiçbir başka iyileştirme gözle görülemez.

### A.1 — Duplicate `const dataV1Btn` SyntaxError
- **Konum:** `mind/server/static/app.js:140` ve `app.js:1376`
- **Sebep:** Aynı isim iki kere `const` ile tanımlanmış → JS parse aşamasında dosyanın tümü iptal oluyor (`node -c` ile doğrulandı).
- **Yapılacak:**
  1. Line 1376–1447 arasındaki blok **failed-merge artığı** — eski bir V1 button handler'ı yeni yapı içinde duruyor.
  2. Mevcut çalışan V1 handler (line 290–328 civarı, `dataBtn`/`dataV1Btn` ile birlikte refresh akışı) **yeterli** ve `btn-faz2-v1` ID'sine bağlı.
  3. Line 1373–1447 bloğunu **tamamen sil**. Korunması gereken parçalar:
     - `checkV1Config()` fonksiyonu (line 1379–1399) → faydalı, **eski blok dışına taşı** ve `dataV1Btn` yerine doğrudan `document.getElementById('btn-faz2-v1')` kullansın. UI'da ayrıca `data-v1-status` elementi olmadığı için `dataV1Status` satırlarını **kaldır** (ya da yeni element ekle).
     - Line 1427: `checkV1Config()` çağrısı → tut, başlangıçta çalışsın.
     - Line 1428–1432: `setInterval(pollSignals, 2000)` vb. **mevcut polling kick-off** → **tut**, çünkü zaten bir yerde yapılması gerek; line 1373 öncesi içinde mi olduğunu kontrol et ve duplikasyon olmasın.
  4. Line 1401, 1424, 1434, 1446 dangling ifade/parantezler → tamamen ortadan kalkacak (1373–1447 silindiği için).

### A.2 — Smoke testler (Faz A bitince)
- **Yapılacak:** Server restart sonrası tarayıcı DevTools console'da hata olmamalı; "Start Evolution Training" butonuna basınca `/api/train/start` çağrılmalı.

---

## 🟠 Faz B — Master Buton Yanlış Hedef (UX bozukluk)

### B.1 — `btn-main-start` ve `btn-main-stop` SPAN'da, BUTTON'da değil
- **Konum:** `index.html:240–248`
  ```html
  <button ...>
      <span class="material-symbols-outlined">play_arrow</span>
      <span id="btn-main-start">Start Evolution Training</span>  ← ID burada!
  </button>
  ```
- **Sorun:**
  - Click event handler `<span>` üzerine bağlı. Kullanıcı **icon'a** tıklarsa event play_arrow span'ından parent button'a bubble eder, ama text span'a (handler'ı taşıyan) **ulaşmaz** → handler tetiklenmez.
  - `mainStartBtn.disabled = true` span üzerinde **no-op** (sadece form elementleri disabled destekler).
- **Yapılacak:**
  - ID'yi span'dan button'ın kendisine taşı. Span'a `id="btn-main-start-label"` (varsa) ver.
  - `index.html:240`:
    ```html
    <button id="btn-main-start" class="...">
        <span class="material-symbols-outlined">play_arrow</span>
        <span>Start Evolution Training</span>
    </button>
    ```
  - Aynısı stop button için.
- **Doğrulama:** İcon ve text üzerinde tıklama testleri; disabled state visualization (opacity/cursor) çalışmalı.

---

## 🟡 Faz C — Eksik ID'ler (Sessiz Başarısızlıklar)

`app.js`'in beklediği, ama HTML'de bulunmayan element ID'leri. Bunlar `getElementById` çağrısında `null` döner ve sonraki kullanımda `Cannot set property of null` atar. Mevcut kod çoğu yerde `if (el)` ile sarıyor, bu yüzden sessiz başarısızlık — kullanıcı eksik bilgiyi görmez.

| Eksik ID | app.js'de Kullanım | Ne Olmalı | Çözüm |
|---|---|---|---|
| `s-sky` | line 1287, 1296–1304 | SkyLadder seviye text | `s-skyladder` cell içine span ekle |
| `s-sky-sub` | line 1288 | SkyLadder commit/detay text | `s-skyladder` cell içine ikinci satır span |
| `dash-status` | line 480 | Dashboard üst bilgi şeridi durumu | Status strip altına küçük strip-status row ekle, ya da kaldır |
| `data-status` | line 142, 295, 1435, 1440, 1443 | Faz 2 V0 data prep durumu | Faz 2 paneli içinde `<span id="data-status">--</span>` ekle |
| `data-buckets` | line 143 | V0 bucket sayım | Faz 2 paneli içinde |
| `data-disk` | line 144 | Disk dolu/boş özeti | Faz 2 paneli içinde |
| `data-disk-pre` | line 145 | Disk debug detay (pre) | Faz 2 paneli içinde collapsible |
| `btn-data-refresh` | line 141, 309 | Disk yenileme butonu | Faz 2 paneli içinde küçük refresh ikonu |
| `warmup-banner` | line 214 | Dataset warmup bilgi banner | Master control'ün altında uyarı şeridi |
| `train-status` | line 332, 368–429 | Smoke/full eğitim durum text | Faz 3 paneli içine ekle |
| `train-ckpt` | line 333 | Son checkpoint yol | Faz 3 paneli içine ekle |
| `manage-status` | line 379 | Clean/Reset işlemi durum text | Faz 3 paneli içine ekle |
| `s-winner` | line 492 | HTML'de `s-last-winner` mevcut! | **app.js'i düzelt:** `'s-winner'` → `'s-last-winner'` |

### C.1 — Strip cell'lerine sub-row ekleme (s-sky/s-sky-sub için)
Mevcut strip cell yapısı:
```html
<div class="glass-panel p-5 rounded-xl flex flex-col justify-between h-28 glass-stroke...">
    <span class="font-label-sm text-outline">SkyLadder</span>
    <span class="font-label-sm text-on-surface text-[15px]" id="s-skyladder">--</span>
</div>
```
**Sonrası:**
```html
<div class="glass-panel p-5 rounded-xl flex flex-col justify-between h-28 glass-stroke...">
    <span class="font-label-sm text-outline">SkyLadder</span>
    <div class="flex flex-col">
        <span class="font-label-sm text-on-surface text-[15px]" id="s-sky">--</span>
        <span class="text-xs text-outline" id="s-sky-sub">commits: --</span>
    </div>
</div>
```
**Eski `s-skyladder` ID'si artık kullanılmayacak** → kaldırılabilir, ya da geriye dönük uyumluluk için her iki isim de span'lara verilebilir. **Karar:** sadece yeni ID'leri kullan (kullanıcı kuralı: backwards-compat shim'i sevmez).

### C.2 — Faz 2/3 panel genişletme
**Mevcut Tools paneli** (line 429–473) çok minimal. Her Faz için sadece tek satır status alanı yok. Ekleme:
```html
<div class="space-y-3">
    <h5 class="font-label-sm text-outline border-b border-white/10 pb-2">Faz 2</h5>
    <button id="btn-faz2-tok" class="...">Verify Tokenizer</button>
    <div class="flex gap-2">
        <button id="btn-faz2-v0" class="flex-grow ...">Prepare V0 Data</button>
        <button id="btn-faz2-v1" class="flex-grow ...">Prepare V1 Data</button>
    </div>
    <button id="btn-faz2-disk" class="...">Disk Status</button>
    <!-- YENİ → -->
    <div class="text-xs space-y-1 mt-2">
        <div><span class="text-outline">Status:</span> <span id="data-status">--</span></div>
        <div><span class="text-outline">Buckets:</span> <span id="data-buckets">--</span></div>
        <div><span class="text-outline">Disk:</span> <span id="data-disk">--</span> <button id="btn-data-refresh" class="text-primary hover:underline">refresh</button></div>
        <pre id="data-disk-pre" class="text-[10px] text-outline/60 hidden"></pre>
    </div>
</div>
```
Aynı yapıyı Faz 3 için `train-status` / `train-ckpt` / `manage-status` ile yap.

### C.3 — `warmup-banner`
Master Control Bar'ın HEMEN ALTINA, normalde gizli, dataset warmup tetiklendiğinde görünür:
```html
<section id="warmup-banner" class="glass-panel p-3 rounded-lg border border-yellow-400/40 bg-yellow-400/5 hidden">
    <span class="material-symbols-outlined text-yellow-400 mr-2">hourglass_top</span>
    <span class="text-sm">Dataset warming up — page cache loading...</span>
</section>
```

---

## 🟢 Faz D — Sahte Hardcoded Değerleri Canlandır

### D.1 — "Population: 128 | Generation: 42"
- **Konum:** `index.html:367`
- **Sorun:** Evrim ağacı başlığı sabit, kullanıcı veriyi okuyamaz.
- **Karar süreci:**
  - "Population" kavramı bizim kuark'ta YOK (single-mind evolution, her step bir mind). → Sil.
  - "Generation" ↔ tournament_index → DİNAMİK.
- **Çözüm:**
  ```html
  <p class="font-label-sm text-outline">
      Tournament: <span id="tree-tournament-idx">0</span>
      · Active branches: <span id="tree-active-branches">0</span>
  </p>
  ```
- `app.js` içinde `renderArenaState()` veya benzeri çağrıda doldur. (`/api/arena/recent` endpoint'i var.)

### D.2 — Sidebar ikonları (decorative-only)
- **Konum:** `index.html:476–490`
- 8 adet ikon var (`psychology`, `hub`, `account_tree`, `tune`, `terminal`, `help`, `settings`). Hiçbir handler yok.
- **Karar:** Tek-sayfa app, navigation gereksiz. **Sidebar'ı tamamen sil** + main margin-left ayarla (`pt-24 pb-12 px-margin-desktop` → değişmeyecek, çünkü sidebar `fixed`).
- Alternatif: psychology icon "current view" göstergesi olarak kalsın, diğerleri silinsin.

### D.3 — Header sağ tarafındaki "Evolution Tree", "Diagnostics", "Hardware", "Logs" linkleri
- **Konum:** `index.html:222–226`
- Hiçbir click handler veya scroll-to-section davranışı yok.
- **Karar:** Tek-sayfa, smooth-scroll anchor link yap.
  ```html
  <a href="#tree" class="hover:text-primary cursor-pointer transition-colors">Evolution Tree</a>
  <a href="#diagnostics" class="...">Diagnostics</a>
  <a href="#hardware" class="...">Hardware</a>  <!-- ya da SİL — UI'da Hardware paneli yok -->
  <a href="#logs" class="...">Logs</a>  <!-- ya da SİL — UI'da Logs paneli yok -->
  ```
- İlgili section'lara `id="tree"`, `id="diagnostics"` ekle.
- **"Hardware" ve "Logs" panelleri yok** → bu linkleri sil ya da daha sonra implement et. **Şimdilik sil**.

### D.4 — Header sağ üst ikonlar (memory, notifications, account_circle)
- **Konum:** `index.html:228–232`
- Hiçbir handler. Görsel süs.
- **Karar:** Sil. UI temiz kalır, kullanıcı (solo dev) için bildirim/profil mantıksız.

### D.5 — Action Legend
- **Konum:** `index.html:404–426`
- Sadece label'lar, sayım yok. Sayımlar `family-table` içinde.
- **Karar:** Legend zaten amaç bu — renk eşleştirmesi. **Olduğu gibi kalsın**, sadece sayım ekleyebiliriz ama bilgi `family-table`'da var. Değişiklik yok.

### D.6 — Run name pill (`v0_genesis`)
- **Durum:** `app.js:668` dinamik dolduruyor → **doğru**, değişiklik gerekmiyor.

---

## 🧹 Faz E — Temizlik

### E.1 — Refactor script artıkları
- `mind/server/static/build_ui.py`
- `mind/server/static/fix_app_js.py`
- `mind/server/static/localize_html.py`
- `mind/server/static/update_strip.py`

Bu dört dosya UI üretildikten sonra **kullanılmıyor**, ama static dizinde duruyorlar. Risk: yanlışlıkla çalıştırılırsa elle düzeltilmiş HTML/JS bozulur. **Sil**.

### E.2 — `app.js:492` ID düzelt
`const sWinner = document.getElementById('s-winner');` → `... ('s-last-winner');`

### E.3 — Pollers ortak yer
A.1 düzeltmesi sırasında `setInterval(pollSignals, 2000)` vb. çağrıların **tek bir yerde** olduğundan emin ol. Şu an muhtemelen ikiye bölünmüş (line 1428–1432 ile başka bir yer).

---

## 📋 Faz Sırası ve Bağımlılıklar

```
A.1 (SyntaxError fix) ━━━ ZORUNLU İLK ADIM
     ↓
A.2 (smoke test) ━━━━━━━━ check console + click main button
     ↓
B.1 (button ID move) ━━━━ master start/stop güvenilir
     ↓
C.1-C.3 (eksik ID'ler) ━━ paralel yapılabilir
     ↓
D.1-D.4 (sahte değerler) ━━ paralel yapılabilir
     ↓
E (temizlik) ━━━━━━━━━━━ son
```

---

## 🧪 Doğrulama Listesi (her faz sonrası)

- [ ] `node -c mind/server/static/app.js` syntax temiz
- [ ] Tarayıcı DevTools console hata-sız
- [ ] Master "Start Evolution Training" → train başlıyor, status değişiyor
- [ ] Strip cell'ler 2 sn'de bir güncelleniyor
- [ ] Loss/PPL chart canlı çiziyor
- [ ] Grad/Throughput/Stability chart canlı
- [ ] Evolution Tree görselleşiyor (turnuva başladığında)
- [ ] Diagnostics: signals/family/veto tabloları doluyor
- [ ] SkyLadder seviye + commits cell'i güncelleniyor
- [ ] Faz 2 V0/V1 Prepare butonları işliyor; status text görünüyor
- [ ] Faz 3 Smoke/Full butonları işliyor; status text görünüyor
- [ ] Header pill'leri (run name / phase / tournaments) doluyor
- [ ] Header'daki nav linkleri (Evolution Tree, Diagnostics) scroll yapıyor
- [ ] Refactor script'leri silinmiş

---

## ⚠️ Belirsizlikler / Advisor'a sorulacak

1. **Sidebar (icon kolonu, line 476–490)**: tamamen silmeli mi, yoksa minimalist tutarak section-navigation olarak yeniden kullanmalı mı? Kullanıcı UI'da gezmiyor (single-page), bu yüzden silme eğilimindeyim.
2. **"Population: 128 | Generation: 42"** alanı için "Active branches" sayısı doğru metrik mi? `tree_state.snapshot()` veya `/api/arena/recent` ne yayıyor — `active_branches` field'i mevcut mu yoksa hesaplamamız mı gerek?
3. **Eski `s-skyladder` ID'sini koru/sil**: kullanıcının "backwards-compat shim sevmem" prensibi var → silmeli. Onaylama lazım.
4. **`dash-status` element'i** — app.js'de gerçekten kullanılan bir görev var mı? Yoksa silebiliriz.
5. **Test stratejisi**: UI değişiklikleri tarayıcı tabanlı manuel test gerektiriyor. Otomatik smoke test mümkün mü (Playwright/Cypress yok), yoksa kullanıcının her faz sonrası refresh + click ile doğrulaması mı gerekecek?

---

## 📦 Çıktı Format

Bu plan dosyası implement edildikten sonra:
- `mind/server/static/index.html` (yeni ID'ler, sidebar/inert link cleanup)
- `mind/server/static/app.js` (SyntaxError fix, line 1373–1447 silme, s-winner→s-last-winner)
- `mind/server/static/build_ui.py`, `fix_app_js.py`, `localize_html.py`, `update_strip.py` (silinir)

Hiçbir backend route değişikliği gerekmez (her şey zaten orada — sadece UI doğru bağlanmamış).
