# Plan v4 — Telemetry Dashboard Refinement (Best Records & UX)

Bu plan, diğer yapay zekanın (meslektaşımın) kusursuz veri bilimi analizleri doğrultusunda güncellenmiştir. "Tüm grafikleri tek bir 0-1 Min-Max ekseninde birleştirme" fikri, matematiksel ve bilişsel kirliliğe yol açacağı için tamamen iptal edilmiş, yerine daha sağlıklı ve profesyonel bir UI/UX iyileştirme planı oluşturulmuştur.

## 🎯 Hedefler ve Tasarım Kararları

1. **Min-Max Sahteciliğinin İptali:** Zamanla değişen (non-stationary) verilerde Min-Max ölçeği kullanmak, yeni rekorlar geldikçe geçmiş çizginin sürekli şekil değiştirmesine (rescaling) ve ufak tefek ama kritik "geç-evrim" başarılarının (örneğin loss'un 4.5'ten 4.45'e inmesinin) chart üzerinde görünmez olmasına neden olur. Çizgiler kendi doğal ölçeklerinde (Logaritmik / Linear) kalacaktır.
2. **Ham ve Best Değerlerin Birleşimi (Onaylanan Ana Fikir):** Üstteki durum çubuğu (Strip), anlık değeri gösterirken hemen altında o metriğin "En İyi" (Best) halini, hangi adımda ulaşıldığı bilgisiyle birlikte gösterecektir.
3. **Tooltip İyileştirmesi:** Grafik üzerindeki tooltip'ler sadece raw değeri değil, ulaşılan "Best" skora olan farkı ve o anki step bilgisini gösterecek şekilde zenginleştirilecektir.
4. **Backend'i Yormamak:** Min/Max hesaplamaları tamamen Frontend (Tarayıcı - `app.js`) tarafında yapılacak. Eğitim motoru (engine.py) ekstra hesaplama yükü altına girmeyecek.

## 📂 Değişecek Dosyalar ve Yapılacaklar

### 1. [MODIFY] `mind/server/static/index.html`
- `<div class="chart-grid">` ve içindeki 5 grafik **KORUNACAK**. Farklı yönlerde iyileşen (Loss için aşağı, TPS için yukarı) ve farklı karakterde (PPL için logaritmik) olan metrikler kendi anlamsal bütünlüklerini koruyacak.
- Üstteki `<section class="strip">` güncellenerek her kutucuğa bir "Best" (Rekor) satırı eklenecek. Örneğin:
  ```html
  <div class="strip-cell">
    <span class="lbl">Train loss</span>
    <span id="s-loss-val" class="val">—</span>
    <span id="s-loss-best" class="sub best-val">Best: —</span>
  </div>
  ```

### 2. [MODIFY] `mind/server/static/app.js`
- **MetricTracker Objesi:** Tüm metrikler için tarihi en iyi değerleri ve bu değere ulaşılan *step* bilgisini tutacak bir obje yazılacak. Yönler dikkate alınacak (Loss için Min, TPS için Max aranacak).
  ```javascript
  const bestTrack = {
    loss: { val: Infinity, step: 0 },
    vloss: { val: Infinity, step: 0 },
    tps: { val: -Infinity, step: 0 },
    underflow: { val: Infinity, step: 0 } // underflow ne kadar azsa o kadar iyi
  };
  ```
- **Strip Güncellemesi:** `renderStatusStrip` fonksiyonu güncellenerek `s-loss-best` gibi alanlara örneğin `Best: 4.31 @ 18200` yazdırılacak.
- **Custom Tooltip:** Chart.js `tooltips: { callbacks: { ... } }` özelliği güncellenerek mouse hover durumunda kullanıcının bilişsel yükünü azaltacak netlikte ham veri sunulacak.

### 3. Evrensel Kıyas Vizyonu (Gelecek Vizyonu)
Eğer gelecekte metrikler arası bir "Health Overview" veya kıyas yapılması gerekirse, bu işlem Min-Max ile **DEĞİL**, matematiksel olarak sağlam olan **Rolling Z-Score (Son 200 adımın ortalama ve varyansına göre standart sapma)** ile yapılacaktır. Bu sayede outlier'lar (NaN gradient patlamaları vb.) grafiği bozmayacaktır.

## Kullanıcıdan Onay Bekleniyor
Plan, diğer AI'ın harika matematiksel düzeltmeleriyle kusursuz hale getirildi. "Best/Rekor" fikriniz strip alanında hayat bulacak. Planı onaylıyorsanız `app.js` ve `index.html` üzerinde ameliyata başlıyorum!
