"""Kapsamli dataset rontgeni: LADDER-2 kampanya verisinden okunabilecek
tum istatistik, anomali ve cikarimlari tek komutla raporlar.

Kullanim:
  python analyze_dataset.py                     # canli dataset.jsonl
  python analyze_dataset.py --archive           # arsivdeki eski veriyi de dahil et
  python analyze_dataset.py --gen 1             # tek jenerasyona filtrele
  python analyze_dataset.py --json out.json     # ozet metrikleri json'a da yaz

Salt-okunur: dataset'e asla yazmaz. Yalniz stdlib kullanir.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "scale_1"
DEFAULT_DATASET = RESULTS / "dataset.jsonl"
ARCHIVE_DATASETS = sorted(RESULTS.glob("archive_*/dataset.jsonl"))

FLAGS: list[str] = []  # bolumler kirmizi bayraklari buraya biriktirir
SUMMARY: dict = {}  # --json ciktisi icin ozet metrikler


# ---------------------------------------------------------------- yardimcilar


def load_rows(paths):
    rows, torn = [], 0
    for path in paths:
        if not Path(path).exists():
            continue
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    torn += 1
    return rows, torn


def feat(row, key):
    val = (row.get("features") or {}).get(key)
    return val if isinstance(val, (int, float)) and math.isfinite(val) else None


def drop_of(row):
    return feat(row, "loss_drop_vs_base_last_window") or feat(row, "loss_drop_vs_base_last")


def att_seq(row):
    return tuple((row.get("generator_metadata") or {}).get("attention_sequence") or [])


def genome(row, key):
    return (row.get("candidate_genome") or {}).get(key)


def is_bad(row):
    return bool(row.get("quarantined") or row.get("objective_broken") or row.get("hard_broken"))


def pct(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def avg_rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def spearman(xs, ys):
    if len(xs) < 3:
        return float("nan")
    rx, ry = avg_rank(xs), avg_rank(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def rho_ci(rho, n):
    """Fisher-z ile kabaca %95 guven araligi."""
    if not math.isfinite(rho) or n < 4 or abs(rho) >= 1:
        return (float("nan"), float("nan"))
    z = 0.5 * math.log((1 + rho) / (1 - rho))
    se = 1.06 / math.sqrt(n - 3)
    lo, hi = z - 1.96 * se, z + 1.96 * se
    return (math.tanh(lo), math.tanh(hi))


def fmt(val, digits=5):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "  --  "
    return f"{val:+.{digits}f}"


def header(title):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def flag(msg):
    FLAGS.append(msg)
    print(f"  !! BAYRAK: {msg}")


# ------------------------------------------------------------------ bolumler


def sec_overview(rows, torn):
    header("1. GENEL BAKIS")
    print(f"  satir: {len(rows)}   bozuk/yarim satir: {torn}")
    if torn:
        flag(f"{torn} parse edilemeyen satir (muhtemelen yazim aninda kesilmis son satir)")
    print(f"  jenerasyon: {dict(Counter(r.get('generation_id') for r in rows))}")
    by_gen_n = Counter((r.get("generation_id"), r.get("N")) for r in rows)
    for (gen, n), cnt in sorted(by_gen_n.items()):
        print(f"    gen{gen} N{n}: {cnt}")
    print(f"  sema: {dict(Counter(r.get('dataset_schema_version') for r in rows))}")
    shas = Counter(r.get("git_sha") for r in rows)
    print(f"  git_sha: {dict(shas)}")
    gen_sha = defaultdict(set)
    for r in rows:
        gen_sha[r.get("generation_id")].add(r.get("git_sha"))
    for gen, s in sorted(gen_sha.items()):
        if len(s) > 1:
            flag(f"gen{gen} icinde {len(s)} farkli git_sha karisik: {sorted(s)}")
    print(f"  outcome: {dict(Counter(r.get('outcome') for r in rows))}")
    dupes = Counter((r.get("candidate_id"), r.get("N"), r.get("generation_id")) for r in rows)
    n_dupe = sum(1 for c in dupes.values() if c > 1)
    if n_dupe:
        flag(f"{n_dupe} (aday,N,gen) anahtari birden fazla satirda — cift yazim")
    SUMMARY["rows"] = len(rows)
    SUMMARY["torn_lines"] = torn


def sec_health(rows):
    header("2. SAGLIK (karantina / kirilma / dock)")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r.get("generation_id"), r.get("N"))
        by[key][0] += 1
        if is_bad(r):
            by[key][1] += 1
    for key, (tot, bad) in sorted(by.items()):
        rate = bad / tot if tot else 0.0
        mark = "  <-- yuksek!" if rate > 0.15 else ""
        print(f"  gen{key[0]} N{key[1]}: {bad}/{tot} bozuk ({rate * 100:.1f}%){mark}")
        if rate > 0.30:
            flag(
                f"gen{key[0]} N{key[1]} bozukluk orani %{rate * 100:.0f} — uretec/probe sorunu olabilir"
            )
    broken_flags = Counter()
    for r in rows:
        for k, v in (r.get("broken") or {}).items():
            if v:
                broken_flags[k] += 1
    print(f"  kirilma bayraklari: {dict(broken_flags) or 'yok'}")
    ident_fail = [r for r in rows if (r.get("features") or {}).get("identity_pass") is False]
    if ident_fail:
        flag(f"{len(ident_fail)} adayda identity_pass=False — fonksiyon-koruma bozulmus")
    else:
        print("  identity_pass: hepsi True (fonksiyon-koruyan ekleme saglam)")
    short = [
        r
        for r in rows
        if (r.get("probe") or {}).get("steps_completed") is not None
        and (r.get("probe") or {}).get("steps_requested") is not None
        and (r.get("probe") or {}).get("steps_completed")
        < (r.get("probe") or {}).get("steps_requested")
    ]
    if short:
        flag(f"{len(short)} probe istenen adimdan once kesilmis")
    jumps = [feat(r, "initial_loss_jump_pct") for r in rows]
    jumps = [j for j in jumps if j is not None]
    if jumps and max(jumps) > 0.001:
        flag(f"initial_loss_jump_pct max {max(jumps):.4f} — ekleme aninda sicrama var")
    elif jumps:
        print(f"  ekleme sicramasi: max {max(jumps):.6f} (temiz)")
    quar = sum(1 for r in rows if r.get("quarantined"))
    SUMMARY["quarantined"] = quar


def sec_drops(rows):
    header("3. DROP DAGILIMI (loss_drop_vs_base_last_window)")
    by = defaultdict(list)
    for r in rows:
        if is_bad(r):
            continue
        d = drop_of(r)
        if d is not None:
            by[(r.get("generation_id"), r.get("N"))].append(d)
    print(
        f"  {'gen/N':>10s} {'n':>4s} {'medyan':>9s} {'ort':>9s} {'p90':>9s} {'max':>9s} {'min':>9s} {'neg':>4s}"
    )
    for key, vals in sorted(by.items()):
        neg = sum(1 for v in vals if v < 0)
        print(
            f"  gen{key[0]} N{key[1]:>4} {len(vals):>4d} {st.median(vals):>9.5f} {st.mean(vals):>9.5f}"
            f" {pct(vals, 0.9):>9.5f} {max(vals):>9.5f} {min(vals):>9.5f} {neg:>4d}"
        )
        SUMMARY[f"drop_med_gen{key[0]}_N{key[1]}"] = st.median(vals)
    return by


def _type_table(rows_at, label, extractor):
    by_type = defaultdict(list)
    for r in rows_at:
        d = drop_of(r)
        if d is None:
            continue
        for t in set(extractor(r) or []):
            by_type[t].append(d)
    if not by_type:
        return
    all_drops = sorted((drop_of(r) for r in rows_at if drop_of(r) is not None), reverse=True)
    if not all_drops:
        return
    cut = all_drops[max(0, len(all_drops) // 4 - 1)]
    print(f"  -- {label} --")
    print(f"  {'tip':<14s} {'n':>4s} {'medyan':>9s} {'ort':>9s} {'ust-ceyrek-orani':>17s}")
    for t, vals in sorted(by_type.items(), key=lambda kv: -st.mean(kv[1])):
        topq = sum(1 for v in vals if v >= cut) / len(vals)
        print(
            f"  {t:<14s} {len(vals):>4d} {st.median(vals):>9.5f} {st.mean(vals):>9.5f} {topq * 100:>16.0f}%"
        )


def sec_architecture(rows):
    header("4. MIMARI ETKILER (en dolu tier + en derin tier)")
    ok = [r for r in rows if not is_bad(r)]
    by_n = defaultdict(list)
    for r in ok:
        by_n[r.get("N")].append(r)
    if not by_n:
        return
    targets = {max(by_n, key=lambda n: len(by_n[n]))}
    targets.add(max(by_n))
    for n in sorted(targets):
        sub = by_n[n]
        print(f"\n  [N{n}, n={len(sub)}]")
        _type_table(sub, "attention", att_seq)
        _type_table(
            sub, "ffn", lambda r: (r.get("generator_metadata") or {}).get("ffn_kind_sequence")
        )
        _type_table(sub, "norm", lambda r: (r.get("generator_metadata") or {}).get("norm_sequence"))
        by_d = defaultdict(list)
        for r in sub:
            d = drop_of(r)
            if d is not None and genome(r, "depth") is not None:
                by_d[genome(r, "depth")].append(d)
        print("  -- derinlik --")
        for dep in sorted(by_d):
            vals = by_d[dep]
            print(
                f"  d{dep}: n={len(vals):>3d} medyan={st.median(vals):.5f} ort={st.mean(vals):.5f} max={max(vals):.5f}"
            )


def sec_bigrams(rows):
    header("5. SIRA ETKILERI (katman ciftleri, ilk/son katman)")
    ok = [r for r in rows if not is_bad(r) and drop_of(r) is not None and len(att_seq(r)) >= 2]
    if len(ok) < 30:
        print("  yeterli cok-katmanli aday yok (n<30), atlandi")
        return
    by_n = defaultdict(list)
    for r in ok:
        by_n[r.get("N")].append(r)
    n = max(by_n, key=lambda k: len(by_n[k]))
    sub = by_n[n]
    pairs = defaultdict(list)
    firsts, lasts = defaultdict(list), defaultdict(list)
    for r in sub:
        seq, d = att_seq(r), drop_of(r)
        firsts[seq[0]].append(d)
        lasts[seq[-1]].append(d)
        for a, b in zip(seq, seq[1:]):
            pairs[(a, b)].append(d)
    scored = [(st.mean(v), len(v), p) for p, v in pairs.items() if len(v) >= 5]
    scored.sort(reverse=True)
    print(f"  [N{n}] en iyi 8 cift (n>=5):")
    for m, cnt, (a, b) in scored[:8]:
        print(f"    {a}->{b:<14s} n={cnt:>3d} ort={m:.5f}")
    print("  en kotu 5 cift:")
    for m, cnt, (a, b) in scored[-5:]:
        print(f"    {a}->{b:<14s} n={cnt:>3d} ort={m:.5f}")
    for label, table in (("ILK katman tipi", firsts), ("SON katman tipi", lasts)):
        ranked = sorted(
            ((st.mean(v), len(v), t) for t, v in table.items() if len(v) >= 5), reverse=True
        )
        if ranked:
            best, worst = ranked[0], ranked[-1]
            print(
                f"  {label}: en iyi {best[2]} (ort={best[0]:.5f}, n={best[1]})"
                f" / en kotu {worst[2]} (ort={worst[0]:.5f}, n={worst[1]})"
            )


def composite_scores(sub):
    def z(vals):
        m = st.mean(vals)
        s = st.pstdev(vals) or 1.0
        return [(v - m) / s for v in vals]

    pm = [feat(r, "loss_improvement_per_mparam") or 0.0 for r in sub]
    ac = [feat(r, "improvement_acceleration") or 0.0 for r in sub]
    al = [feat(r, "island_grad_alive_ratio") or 0.0 for r in sub]
    sp = [feat(r, "max_loss_spike") or 0.0 for r in sub]
    zpm, zac, zsp = z(pm), z(ac), z(sp)
    return [zpm[i] + 0.5 * zac[i] + 0.3 * al[i] - 0.5 * zsp[i] for i in range(len(sub))]


def sec_composite(rows):
    header("6. TERFI KOMPOZITI (en yeni jenerasyonun N50 havuzu)")
    gens = sorted({r.get("generation_id") for r in rows})
    if not gens:
        return
    newest = gens[-1]
    sub = [
        r for r in rows if r.get("generation_id") == newest and r.get("N") == 50 and not is_bad(r)
    ]
    if len(sub) < 20:
        print(f"  gen{newest} N50 henuz cok kucuk (n={len(sub)}), atlandi")
        return
    scores = composite_scores(sub)
    ranked = sorted(zip(scores, sub), key=lambda x: -x[0])
    print(f"  [gen{newest}, n={len(sub)}] TOP 15:")
    for s, r in ranked[:15]:
        print(
            f"    {s:+6.2f} d{genome(r, 'depth')} {'+'.join(att_seq(r)):<42s} drop={fmt(drop_of(r))}"
        )
    print("  DIP 8 (taban kohortu adaylari):")
    for s, r in ranked[-8:]:
        print(f"    {s:+6.2f} d{genome(r, 'depth')} {'+'.join(att_seq(r))}")
    quota = min(120, max(1, len(sub) * 24 // 100))
    top = [r for _, r in ranked[:quota]]
    top_att, all_att = Counter(), Counter()
    for r in top:
        for a in set(att_seq(r)):
            top_att[a] += 1
    for r in sub:
        for a in set(att_seq(r)):
            all_att[a] += 1
    print(f"  ust-{quota} temsil orani (tip bazinda):")
    for a in sorted(all_att, key=lambda x: -(top_att[x] / all_att[x])):
        print(
            f"    {a:<14s} {top_att[a]:>3d}/{all_att[a]:>3d} = {top_att[a] / all_att[a] * 100:.0f}%"
        )


def sec_ladder(rows):
    header("7. MERDIVEN TUTARLILIGI (tier'lar arasi rho + kazanc katsayisi)")
    ok = [r for r in rows if not is_bad(r) and drop_of(r) is not None]
    by_gn = defaultdict(dict)
    for r in ok:
        by_gn[(r.get("generation_id"), r.get("N"))][r.get("candidate_id")] = r
    tiers_by_gen = defaultdict(list)
    for gen, n in by_gn:
        tiers_by_gen[gen].append(n)
    any_pair = False
    for gen, ns in sorted(tiers_by_gen.items()):
        ns = sorted(ns)
        for lo, hi in zip(ns, ns[1:]):
            shared = set(by_gn[(gen, lo)]) & set(by_gn[(gen, hi)])
            if len(shared) < 5:
                continue
            any_pair = True
            xs = [drop_of(by_gn[(gen, lo)][c]) for c in shared]
            ys = [drop_of(by_gn[(gen, hi)][c]) for c in shared]
            rho = spearman(xs, ys)
            print(
                f"  gen{gen} N{lo}->N{hi}: rho={rho:+.3f} (n={len(shared)}, tum kohortlar karisik)"
            )
            SUMMARY[f"rho_gen{gen}_N{lo}_N{hi}"] = rho
            # kohort-bazli rho: yansiz olcum yalniz kor-rastgele denetimden gelir
            by_reason = defaultdict(list)
            for c in shared:
                hi_row = by_gn[(gen, hi)][c]
                reason = str((hi_row.get("selection_context") or {}).get("selection_reason") or "?")
                by_reason[reason].append((drop_of(by_gn[(gen, lo)][c]), drop_of(hi_row)))
            for reason, pairs2 in sorted(by_reason.items()):
                if len(pairs2) >= 10:
                    rho_r = spearman([a for a, _ in pairs2], [b for _, b in pairs2])
                    ci = rho_ci(rho_r, len(pairs2))
                    unbiased = (
                        "  <-- YANSIZ pilot olcumu"
                        if "blind" in reason or "birth" in reason
                        else ""
                    )
                    print(
                        f"    {reason:<24s} rho={rho_r:+.3f} CI[{ci[0]:+.2f},{ci[1]:+.2f}]"
                        f" (n={len(pairs2)}){unbiased}"
                    )
                    SUMMARY[f"rho_gen{gen}_N{lo}_N{hi}_{reason}"] = rho_r
                    if unbiased and math.isfinite(rho_r) and rho_r < 0.5 and len(pairs2) >= 20:
                        flag(
                            f"gen{gen} N{lo}->N{hi} YANSIZ kohortta rho={rho_r:.2f} dusuk — merdiven tahmini zayif"
                        )
            # asil secici drop degil KOMPOZIT: onun tahmin gucu ayri olculur
            if lo == 50:
                n50_pool = [r for r in ok if r.get("generation_id") == gen and r.get("N") == 50]
                if len(n50_pool) >= 20:
                    scores = composite_scores(n50_pool)
                    score_of = {r.get("candidate_id"): s for s, r in zip(scores, n50_pool)}
                    joint = [
                        (score_of[c], drop_of(by_gn[(gen, hi)][c])) for c in shared if c in score_of
                    ]
                    if len(joint) >= 10:
                        rho_c = spearman([a for a, _ in joint], [b for _, b in joint])
                        ci = rho_ci(rho_c, len(joint))
                        print(
                            f"    kompozit@N50 -> drop@N{hi}: rho={rho_c:+.3f}"
                            f" CI[{ci[0]:+.2f},{ci[1]:+.2f}] (n={len(joint)})"
                        )
                        SUMMARY[f"rho_composite_gen{gen}_N{hi}"] = rho_c
            gain_by_depth = defaultdict(list)
            for c in shared:
                d_lo, d_hi = drop_of(by_gn[(gen, lo)][c]), drop_of(by_gn[(gen, hi)][c])
                dep = genome(by_gn[(gen, hi)][c], "depth")
                if d_lo and d_lo > 1e-8 and dep is not None:
                    gain_by_depth[dep].append(d_hi / d_lo)
            if gain_by_depth:
                gains = " ".join(
                    f"d{d}:{st.median(v):.1f}x(n={len(v)})"
                    for d, v in sorted(gain_by_depth.items())
                    if len(v) >= 3
                )
                if gains:
                    print(f"    kazanc katsayisi (drop_N{hi}/drop_N{lo}, medyan): {gains}")
    if not any_pair:
        print("  henuz iki tier'da da olculmus ortak aday yok (ilk tier suruyor)")


def sec_selection(rows):
    header("8. SECILEN vs DENETIM KOHORTLARI (survivorship kontrolu)")
    groups = defaultdict(list)
    for r in rows:
        if is_bad(r):
            continue
        reason = (r.get("selection_context") or {}).get("selection_reason")
        d = drop_of(r)
        if reason and d is not None:
            groups[(r.get("generation_id"), r.get("N"), reason)].append(d)
    if not groups:
        print("  selection_reason etiketli satir yok")
        return
    for key, vals in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        gen, n, reason = key
        print(
            f"  gen{gen} N{n} {reason:<24s} n={len(vals):>3d} medyan={st.median(vals):.5f} ort={st.mean(vals):.5f}"
        )
    for (gen, n), reasons in _group_pairs(groups).items():
        top_v = reasons.get("top_score") or reasons.get("top") or []
        rand_v = reasons.get("random_audit") or reasons.get("birth_random_audit") or []
        if len(top_v) >= 5 and len(rand_v) >= 5:
            gap = st.median(top_v) - st.median(rand_v)
            print(
                f"  gen{gen} N{n}: secilen-medyan - rastgele-medyan = {gap:+.5f}"
                f" ({'secim ise yariyor' if gap > 0 else 'SECIM AYIRT ETMIYOR'})"
            )
            if gap <= 0:
                flag(f"gen{gen} N{n}: secilen kohort rastgele denetimden iyi degil")


def _group_pairs(groups):
    out = defaultdict(dict)
    for (gen, n, reason), vals in groups.items():
        out[(gen, n)][str(reason)] = vals
    return out


def sec_gate(rows):
    header("9. KAPI (docking gate) ANALIZI")
    ok = [r for r in rows if not is_bad(r)]
    by_n = defaultdict(list)
    for r in ok:
        gs = (r.get("features") or {}).get("gate_summary")
        if isinstance(gs, dict) and isinstance(gs.get("final"), (int, float)):
            by_n[r.get("N")].append((gs, r))
    for n in sorted(by_n):
        finals = [g["final"] for g, _ in by_n[n]]
        bhf = [
            g.get("boundary_hit_fraction")
            for g, _ in by_n[n]
            if isinstance(g.get("boundary_hit_fraction"), (int, float))
        ]
        lo = sum(1 for v in finals if v < 0.05)
        hi = sum(1 for v in finals if v > 0.95)
        line = (
            f"  N{n}: gate final medyan={st.median(finals):.4f}"
            f" <0.05:{lo}/{len(finals)} >0.95:{hi}/{len(finals)}"
        )
        if bhf:
            line += f"  sinir-carpma medyan={st.median(bhf):.2f}"
        print(line)
        if n >= 200 and finals and st.median(finals) < 0.3:
            flag(
                f"N{n} gate medyani {st.median(finals):.2f} — uzun ufukta bile kapi acilmiyor (entegrasyon darligi)"
            )
    by_n2 = defaultdict(list)
    for r in ok:
        gd, d = feat(r, "gate_delta"), drop_of(r)
        if gd is not None and d is not None:
            by_n2[r.get("N")].append((gd, d))
    for n in sorted(by_n2):
        pairs = by_n2[n]
        if len(pairs) >= 10:
            rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
            print(f"  N{n}: spearman(gate_delta, drop) = {rho:+.3f} (n={len(pairs)})")


def sec_layer_telemetry(rows):
    header("10. KATMAN TELEMETRISI (grad payi adaleti + gec-atesleyenler)")
    ok = [r for r in rows if not is_bad(r)]
    zero_counts = Counter()
    late_ign, rest = [], []
    for r in ok:
        lgs = (r.get("features") or {}).get("layer_grad_summary")
        if not isinstance(lgs, dict):
            continue
        zc = lgs.get("zero_layer_count")
        if isinstance(zc, int):
            zero_counts[zc] += 1
            d = drop_of(r)
            if d is not None:
                (late_ign if zc > 0 else rest).append(d)
    if zero_counts:
        print(f"  zero_layer_count dagilimi: {dict(sorted(zero_counts.items()))}")
        if late_ign and rest:
            print(
                f"  gec-atesleyen (zero>0): n={len(late_ign)} medyan-drop={st.median(late_ign):.5f}"
                f"  vs digerleri medyan={st.median(rest):.5f}"
            )
    share_by_type = defaultdict(list)
    for r in ok:
        series = (r.get("probe") or {}).get("island_layer_grad_rms_series")
        seq = att_seq(r)
        if not (isinstance(series, list) and series and isinstance(series[-1], list)):
            continue
        tail = series[-min(10, len(series)) :]
        n_layers = len(series[-1])
        if n_layers != len(seq) or n_layers < 2:
            continue
        means = [st.mean(step[i] for step in tail if i < len(step)) for i in range(n_layers)]
        total = sum(means)
        if total <= 0:
            continue
        for i, t in enumerate(seq):
            share_by_type[t].append((means[i] / total) * n_layers)  # 1.0 = adil pay
    if share_by_type:
        print("  grad payi adaleti (1.00 = adil, <1 az besleniyor):")
        for t, vals in sorted(share_by_type.items(), key=lambda kv: st.median(kv[1])):
            mark = "  <-- ac kaliyor" if st.median(vals) < 0.75 else ""
            print(f"    {t:<14s} n={len(vals):>4d} medyan={st.median(vals):.2f}{mark}")
            if st.median(vals) < 0.6 and len(vals) >= 20:
                flag(f"{t} katmanlari adil grad payinin %60'indan azini aliyor")


def sec_anchors(rows):
    header("11. CAPALAR (eski bilgiyi koruma)")
    by_n = defaultdict(list)
    for r in rows:
        ao = r.get("anchor_observation") or {}
        m, w = ao.get("mean_loss_delta"), ao.get("worst_loss_delta")
        if isinstance(m, (int, float)):
            by_n[r.get("N")].append((m, w, ao.get("improved_anchor_fraction")))
    if not by_n:
        print("  capa olcumu yok")
        return
    for n in sorted(by_n):
        ms = [m for m, _, _ in by_n[n]]
        ws = [w for _, w, _ in by_n[n] if isinstance(w, (int, float))]
        fr = [f for _, _, f in by_n[n] if isinstance(f, (int, float))]
        line = f"  N{n}: mean_delta ort={st.mean(ms):+.6f} max={max(ms):+.6f}"
        if ws:
            line += f"  worst_delta max={max(ws):+.6f}"
        if fr:
            line += f"  iyilesen-capa orani medyan={st.median(fr):.2f}"
        print(line)
        if st.mean(ms) > 1e-4:
            flag(f"N{n} capa ortalama deltasi pozitif ({st.mean(ms):.5f}) — unutma isareti")


def sec_cost(rows):
    header("12. MALIYET (adim suresi / VRAM / verim)")
    ok = [r for r in rows if not is_bad(r)]
    step_by_type = defaultdict(list)
    for r in ok:
        stime = (r.get("cost") or {}).get("step_time")
        if isinstance(stime, (int, float)):
            for t in set(att_seq(r)):
                step_by_type[t].append(stime)
    if step_by_type:
        allmed = st.median([v for vals in step_by_type.values() for v in vals])
        print(f"  adim suresi (medyan, havuz={allmed:.3f}s):")
        for t, vals in sorted(step_by_type.items(), key=lambda kv: -st.median(kv[1])):
            ratio = st.median(vals) / allmed if allmed else 1.0
            mark = "  <-- pahali" if ratio > 1.25 else ""
            print(f"    {t:<14s} {st.median(vals):.3f}s ({ratio:.2f}x){mark}")
    vram = [
        (r.get("cost") or {}).get("peak_reserved_memory_bytes")
        or (r.get("cost") or {}).get("peak_vram")
        for r in ok
    ]
    vram = [v for v in vram if isinstance(v, (int, float)) and v > 0]
    if vram:
        print(f"  peak_vram: medyan={st.median(vram) / 1e9:.2f}GB max={max(vram) / 1e9:.2f}GB")
    eff = [(feat(r, "loss_improvement_per_second"), r) for r in ok]
    eff = [(e, r) for e, r in eff if e is not None]
    eff.sort(key=lambda x: -x[0])
    if eff:
        print("  saniye-basina-kazanc sampiyonlari (top 5):")
        for e, r in eff[:5]:
            print(f"    {e:+.2e}/s d{genome(r, 'depth')} {'+'.join(att_seq(r))}")


def sec_anomalies(rows):
    header("13. ANOMALI AVI")
    ok = [r for r in rows if not is_bad(r)]
    found = 0
    for key in ("max_loss_spike_pct", "initial_loss_jump_pct", "gate_delta"):
        vals = [(feat(r, key), r) for r in ok]
        vals = [(v, r) for v, r in vals if v is not None]
        if len(vals) < 20:
            continue
        xs = [v for v, _ in vals]
        m, s = st.mean(xs), st.pstdev(xs)
        if s <= 0:
            continue
        outliers = [(v, r) for v, r in vals if abs(v - m) / s > 4]
        for v, r in sorted(outliers, key=lambda x: -abs(x[0]))[:3]:
            print(
                f"  aykiri {key}={v:.3e} (z={(v - m) / s:+.1f})"
                f" gen{r.get('generation_id')} N{r.get('N')} {'+'.join(att_seq(r))}"
            )
            found += 1
    spikers = []
    for r in ok:
        series = (r.get("probe") or {}).get("crn_grown_loss_series")
        if isinstance(series, list) and len(series) > 10:
            jumps = [series[i + 1] - series[i] for i in range(len(series) - 1)]
            worst = max(jumps)
            if worst > 0.05:
                spikers.append((worst, r))
    if spikers:
        spikers.sort(reverse=True)
        print(f"  loss serisinde ani sicrama (>0.05) olan {len(spikers)} aday; en kotu 3:")
        for w, r in spikers[:3]:
            print(f"    +{w:.3f} gen{r.get('generation_id')} N{r.get('N')} {'+'.join(att_seq(r))}")
        found += len(spikers)
    arch_runs = defaultdict(list)
    for r in ok:
        d = drop_of(r)
        if d is not None:
            arch_runs[
                (r.get("architecture_hash"), r.get("N"), r.get("generation_id"), r.get("crn_seed"))
            ].append(d)
    diverging = {
        k: v
        for k, v in arch_runs.items()
        if len(v) > 1 and (max(v) - min(v)) > max(1e-6, abs(st.mean(v)) * 0.5)
    }
    if diverging:
        flag(
            f"{len(diverging)} ayni (arch,N,gen,seed) tekrar kosumu farkli sonuc vermis — CRN suphesi"
        )
    lr_finals = defaultdict(set)
    for r in ok:
        lrs = (r.get("probe") or {}).get("optimizer_lr_series")
        if isinstance(lrs, list) and lrs:
            lr_finals[r.get("N")].add(round(lrs[-1], 8))
    for n, finals in sorted(lr_finals.items()):
        if len(finals) > 1:
            flag(
                f"N{n} icinde birden fazla farkli son-LR degeri: {sorted(finals)} — rampa tutarsiz"
            )
    if not found and not diverging:
        print("  belirgin aykiri deger yok")


def sec_birth_audit(rows):
    header("14. DOGUM-DENETIM DEFTERI")
    marks = defaultdict(list)
    for r in rows:
        sc = r.get("selection_context") or {}
        reason = str(sc.get("selection_reason") or "")
        if "birth" in reason.lower():
            marks[(r.get("generation_id"), r.get("N"))].append(r)
    if not marks:
        print("  dogum-denetim satiri henuz yok (N125+ basamaginda gorunur)")
        return
    for (gen, n), rs in sorted(marks.items()):
        drops = [drop_of(r) for r in rs if drop_of(r) is not None]
        bad = sum(1 for r in rs if is_bad(r))
        line = f"  gen{gen} N{n}: {len(rs)} aday, bozuk={bad}"
        if drops:
            line += f", medyan-drop={st.median(drops):.5f}"
        print(line)


def sec_generation_trend(rows):
    header("15. JENERASYON TRENDI")
    gens = sorted({r.get("generation_id") for r in rows})
    if len(gens) < 2:
        print("  tek jenerasyon var, trend icin erken")
        return
    for gen in gens:
        sub = [r for r in rows if r.get("generation_id") == gen]
        n50 = [
            drop_of(r) for r in sub if r.get("N") == 50 and not is_bad(r) and drop_of(r) is not None
        ]
        bad = sum(1 for r in sub if is_bad(r))
        line = f"  gen{gen}: satir={len(sub)} bozuk={bad}"
        if n50:
            line += f" N50-medyan-drop={st.median(n50):.5f}"
        print(line)
    firsts = [g for g in gens[:-1]]
    lasts = gens[-1]
    n50_first = [
        drop_of(r)
        for r in rows
        if r.get("generation_id") == firsts[0]
        and r.get("N") == 50
        and not is_bad(r)
        and drop_of(r) is not None
    ]
    n50_last = [
        drop_of(r)
        for r in rows
        if r.get("generation_id") == lasts
        and r.get("N") == 50
        and not is_bad(r)
        and drop_of(r) is not None
    ]
    if len(n50_first) >= 20 and len(n50_last) >= 20:
        delta = st.median(n50_last) - st.median(n50_first)
        print(
            f"  ilk->son jenerasyon N50 medyan degisimi: {delta:+.5f}"
            f" ({'havuz iyilesiyor' if delta > 0 else 'iyilesme yok'})"
        )


def sec_gate_speed_vs_gain(rows):
    """16: iyi mutasyon kapiyi daha hizli mi aciyor?

    Hipotez (kullanici, 2026-07-21): dogru mutasyon dock kapisini daha
    hizli acar VE toplam kaybi daha cok dusurur; kapinin yavas acilmasi
    cogu adayin potansiyelini sakliyor olabilir. Bu bolum tier bazinda
    (1) kapi metrikleri ile drop arasindaki sirali korelasyonu ve
    (2) en-cok-dusuren %10'luk dilimin kapi profilini gerisiyle
    karsilastirir. t50 = kapinin kendi final degerinin yarisina ilk
    ulastigi adimin ufka orani (kucuk = hizli acilis).
    """
    header("16. KAPI ACILIS HIZI <-> KAZANC (iyi mutasyon kapiyi hizli mi aciyor?)")
    ok = [r for r in rows if not is_bad(r)]
    by_n = defaultdict(list)
    for r in ok:
        gs = (r.get("features") or {}).get("gate_summary")
        d = drop_of(r)
        if not (isinstance(gs, dict) and d is not None):
            continue
        final = gs.get("final")
        slope = gs.get("slope")
        if not (isinstance(final, (int, float)) and isinstance(slope, (int, float))):
            continue
        t50 = None
        series = (r.get("probe") or {}).get("gate_value_series")
        if isinstance(series, list) and len(series) >= 10 and final and final > 0:
            half = 0.5 * final
            for i, v in enumerate(series):
                if isinstance(v, (int, float)) and v >= half:
                    t50 = i / len(series)
                    break
        by_n[r.get("N")].append({"final": final, "slope": slope, "t50": t50, "drop": d})

    for n in sorted(by_n):
        cands = by_n[n]
        if len(cands) < 20:
            print(f"  N{n}: n={len(cands)} — karsilastirma icin az")
            continue
        drops = [c["drop"] for c in cands]
        cut = pct(drops, 90)
        top = [c for c in cands if c["drop"] >= cut]
        rest = [c for c in cands if c["drop"] < cut]
        if not top or not rest:
            continue
        rho_f = spearman([c["final"] for c in cands], drops)
        rho_s = spearman([c["slope"] for c in cands], drops)
        t50s = [(c["t50"], c["drop"]) for c in cands if c["t50"] is not None]
        line = (
            f"  N{n} (n={len(cands)}): spearman(final,drop)={rho_f:+.3f}"
            f"  spearman(slope,drop)={rho_s:+.3f}"
        )
        if len(t50s) >= 20:
            rho_t = spearman([a for a, _ in t50s], [b for _, b in t50s])
            line += f"  spearman(t50,drop)={rho_t:+.3f} (negatif = hizli acilan cok dusuruyor)"
        print(line)
        med = st.median
        top_f, rest_f = med([c["final"] for c in top]), med([c["final"] for c in rest])
        top_s, rest_s = med([c["slope"] for c in top]), med([c["slope"] for c in rest])
        ratio_f = top_f / rest_f if rest_f else float("inf")
        print(
            f"    tepe-%10 vs geri kalan: gate-final {top_f:.4f} vs {rest_f:.4f}"
            f" ({ratio_f:.1f}x)  slope {top_s:.2e} vs {rest_s:.2e}"
        )
        top_t = [c["t50"] for c in top if c["t50"] is not None]
        rest_t = [c["t50"] for c in rest if c["t50"] is not None]
        if top_t and rest_t:
            print(
                f"    t50 (acilis hizi, kucuk=hizli): tepe {med(top_t):.2f}"
                f" vs geri kalan {med(rest_t):.2f}"
            )
        if n >= 125 and math.isfinite(rho_f) and ratio_f >= 2 and rho_f >= 0.4:
            print(
                f"    -> N{n}: hipotez DESTEKLENIYOR — cok dusurenler kapiyi"
                " belirgin daha cok/hizli aciyor"
            )
        elif n >= 125 and math.isfinite(rho_f) and rho_f < 0.15:
            flag(
                f"N{n} kapi-kazanc iliskisi zayif (rho={rho_f:+.2f}) — kapi"
                " acikligi tek basina iyi mutasyonu ayirt etmiyor"
            )

    SUMMARY["gate_speed_vs_gain"] = {
        str(n): {
            "n": len(c),
            "rho_final_drop": spearman([x["final"] for x in c], [x["drop"] for x in c]),
        }
        for n, c in by_n.items()
        if len(c) >= 20
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--archive", action="store_true", help="arsiv klasorlerindeki eski dataset'leri de dahil et"
    )
    parser.add_argument("--gen", type=int, default=None, help="tek jenerasyona filtrele")
    parser.add_argument(
        "--json", type=Path, default=None, help="ozet metrikleri json dosyasina yaz"
    )
    args = parser.parse_args()

    paths = [args.dataset] + (list(ARCHIVE_DATASETS) if args.archive else [])
    rows, torn = load_rows(paths)
    if args.gen is not None:
        rows = [r for r in rows if r.get("generation_id") == args.gen]
    if not rows:
        print("veri yok")
        return 1

    sec_overview(rows, torn)
    sec_health(rows)
    sec_drops(rows)
    sec_architecture(rows)
    sec_bigrams(rows)
    sec_composite(rows)
    sec_ladder(rows)
    sec_selection(rows)
    sec_gate(rows)
    sec_layer_telemetry(rows)
    sec_anchors(rows)
    sec_cost(rows)
    sec_anomalies(rows)
    sec_birth_audit(rows)
    sec_generation_trend(rows)
    sec_gate_speed_vs_gain(rows)

    header("OZET: KIRMIZI BAYRAKLAR")
    if FLAGS:
        for f in FLAGS:
            print(f"  !! {f}")
    else:
        print("  hicbir kirmizi bayrak yok — veri fabrikasi saglikli")
    SUMMARY["flags"] = list(FLAGS)

    if args.json:
        args.json.write_text(json.dumps(SUMMARY, indent=2))
        print(f"\nozet json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
