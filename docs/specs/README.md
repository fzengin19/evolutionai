# `docs/specs/` — Damıtılmış Teknik Spec'ler

Bu klasör, ilgili faz tamamlandığında veya kararlar netleştiğinde yazılır. Master plandaki kararın **algoritmik/matematiksel detay açılımıdır** — formüller, edge case'ler, kalibrasyon parametreleri.

## Spec ≠ Master Plan

- **Master plan** "ne" karar verildiğini söyler (yüksek seviyeli karar, gerekçe, ilke).
- **Spec** "tam olarak nasıl" implement edileceğini söyler (formül, parametre, edge case).
- Spec master plana **referans verir** (örn. `§7.2`), master planın yerine geçmez.

## Hangi Spec'ler Yazılacak?

| Dosya | İçerik | Faz |
|---|---|---|
| `ENVIRONMENT_SETUP.md` | `§3`'ün adım adım komutlu detayı, sürüm matrisi, sorun giderme | 0 |
| `KUARK_AXES_REFERENCE.md` | `§5`'in detayı — her eksen seçeneğinin matematiksel tanımı, parametre maliyeti, referans makalesi | 1, 4 |
| `DATA_CURRICULUM.md` | `§8`'in detayı — bucket tanımları, corpus indirme komutları, kalite filtre kriterleri | 2, 9 |
| `SELECTION_ENGINE_SPEC.md` | `§7`'nin algoritmik detayı — composite formülü, bootstrap CI prosedürü, hard veto sırası | 5 |
| `MUTATION_HIERARCHY.md` | `§6`'nın detayı — L0-L7 invariant'ları, A3 büyüme kilidi tam kurallar | 4, 8, 11+ |
| `ENGINE_STATE_MACHINE.md` | `§7.x`'in detayı — 6-state SM transition diyagramı, invariant'lar | 6 |

## Spec Yazma Kuralları

1. **Master planı tekrar etme** — referans ver. "Bkz. master plan §X.Y" yeterli, içeriği kopyalama.
2. **Formüller LaTeX olarak** (Markdown desteklerse) ya da prose ile net şekilde.
3. **Edge case'leri listele** — "X olursa ne olur, Y olursa ne olur".
4. **Test'lere bağla** — spec'in her invariant'ı bir test'le doğrulanır. Test dosya adını referans olarak yaz.
5. **Spec'in karar mercii değil, açılım mercii olduğunu unutma.** Yeni karar ortaya çıktıysa önce master plan güncellenir, sonra spec.

---

*Spec dosyaları faz tamamlandığında türetilir. Şu anda bu klasör boştur.*
