# Protokol -- Geri uzanmanın tavanı derinlikle büyüyor mu? (2026-07-28)

**Ön-kayıt.** Koşudan ÖNCE yazıldı.

## Soru

Kardeş deney (`../2026-07-28-oracle-vs-search/`) 7 bloklu bir base'de şunu
buldu: bir lego'nun eski katmanlara geri uzanmasından elde edilebilecek
**doğrusal-okunabilir kazanç çok küçük** (en iyi port +0.019 CE, geri kalanı
0.004-0.015).

Ama bu tek bir derinlikte ölçüldü ve proje sürekli büyüyor. Asıl soru:

> Bu tavan **derinlikle yükseliyor mu?**

- Yükseliyorsa: geri uzanma mekanizmaları (AttnRes tarzı) bugün değersiz ama
  hedef rejimde değerli olur; backlog'a "derinlik fazında P1" diye girer.
- Yükselmiyorsa (düz veya düşüyorsa): mekanizmayı kovalamak, derinleştikçe
  daha da anlamsızlaşır. Kapatılır.

## Merdiven

Üçü de eğitilmiş, diskte mevcut, yükleneceği doğrulandı:

| ölçek | blok | dim | checkpoint |
|---|---|---|---|
| scale 1 | 7 | 192 | `runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt` |
| scale 5 | 13 | 320 | `runs/base/scale_5/checkpoints/ckpt_step_0000064628.pt` |
| scale 10 | 16 | 448 | `runs/base/main/checkpoints/ckpt_step_0000003934.pt` |

## Ölçüm

Kardeş deneyin **düzeltilmiş** oracle sondası aynen kullanılır (kod oradan
dosya yolu üzerinden alınır, kopyalanmaz):

- temel çizgi = son base bloğunun ÇIKTISI (lego'nun gerçekte aldığı durum),
- her port `p` için: `[dock_state, kaynak(p)]` ile ridge okuyucu,
- `kazanç(p) = CE(temel) - CE(temel + p)`, ayrık held-out parçada,
- iki kaynak biçimi: kümülatif ve farkı alınmış.

Her ölçek için **tek özet sayı**: `en_iyi_kazanç = max_p kazanç(p)`.
Yan olarak tüm port profili de kaydedilir.

## Karar kuralı (önceden ilan)

Üç nokta bir eğri çizmez; bu yüzden **kesin eşik yok, yön okunur**:

- `en_iyi_kazanç` 7 → 13 → 16 blokta **tekdüze artıyorsa** → tavan derinlikle
  yükseliyor; geri uzanma fikirleri hedef rejimde P1 olarak backlog'a.
- **Düz veya azalıyorsa** → bu ölçek ailesinde tavan derinlikle açılmıyor;
  AttnRes tarzı mekanizmalar kapatılır, sadece not olarak kalır.
- **Karışıksa** (ör. 13'te artıp 16'da düşüyorsa) → sonuçsuz; sebep aranır
  (aşağıdaki kısıt 1 ve 2 ilk şüpheliler).

## Ön-kayıtlı kısıtlar

1. **Ölçekler yalnız derinlikte farklı DEĞİL.** dim de büyüyor (192 → 320 →
   448) ve eğitim bütçeleri farklı (scale_5 64k adım, scale_10 3.9k adım).
   Yani bu bir **temiz derinlik ekseni değil**; "ölçek ekseni". Çıkan eğri
   derinliğe atfedilemez, sadece "ölçek büyüdükçe ne oluyor" sorusunu
   cevaplar. Bu, sonucun EN ZAYIF yeri ve bulgularda böyle yazılacak.
2. **scale_10 az eğitilmiş** (3.934 adım, scale_5'in ~1/16'sı). Az eğitilmiş
   bir modelde katmanlar henüz uzmanlaşmamış olabilir; kazanç düşük çıkarsa
   bu "derinlik yardımcı olmuyor" değil "model daha pişmemiş" demek olabilir.
   Bu yüzden scale_10 için, varsa, daha erken/geç bir checkpoint'le tekrar
   bakılmaz -- tek checkpoint kullanılır ve sınırı açıkça yazılır.
3. **Doğrusal okuyucu.** Tavan, doğrusal-okunabilir tavandır.
4. **Kazanç mutlak CE cinsinden** karşılaştırılıyor ama modellerin taban CE'si
   farklı. Bu yüzden hem mutlak kazanç hem **temel CE'ye oranı** raporlanır.
5. Kardeş deneydeki ana uyarı geçerli: bu sonda eleme aracıdır, kanıt değil.

## Teslimat

`code/depth_curve.py`, `results/depth_curve.json`, `findings.md`.
Motor koduna dokunulmaz; sadece okunur.
