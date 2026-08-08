# AGENTS.md — EvolutionAI Agent Working Rules

> Practical guide for the AI agent (me) to work efficiently and correctly.
> This is not a rule file — it is a **cognitive hint**. The plan file
> `PLAN_EVOLUTIONAI_REBUILD.md` is the single source of truth — every entry
> here references a decision/section in the plan; if there is a conflict,
> the plan wins.

**Language note:** All prose in this file is English (matches §3.9-B
"codebase entirely English" rule). However, when talking to the user in
chat, the agent must respond in Turkish (the user's preferred language;
the codebase comment/docstring rule does not apply to chat output).

---

## 0. Read This First

When a new request arrives, **always** follow this order:

1. **Check the plan file** (`PLAN_EVOLUTIONAI_REBUILD.md`) — has this
   been decided? §3.9 (experiment lane + naming), §3.8 (ABC rule + DI +
   composition root), §3.7 (step-loop ownership), §5.0 (no reference to
   old code).
2. **Look at the architecture map** — plan §3.8 table B (who injects
   what) and §2 (directory tree). Where should this live?
3. **Remember §3.9-A/B/C mechanical enforcement** — import-linter +
   naming-lint + `tests/architecture/test_layering.py` must be green
   **before a phase closes**.

If you cannot decide → **ask the user**, do not guess.

---

## 1. Architecture Reminders (to myself)

### 1.1 Rule layer

- **ABC first, impl second.** Every component follows the contract in
  `core/interfaces/`. Do not write code without seeing the contract.
- **DI is one-directional:** all concrete instantiation **only** in
  `orchestration/wiring.py` (composition root). No `= SomeConcreteClass(...)`
  in any other module — EVER.
- **`from evolutionai.config import X` in business logic is FORBIDDEN**
  — config must be injected through the constructor.
- **The step loop has ONE owner — `TrainLoop`.** Probe/Integration do
  NOT rewrite the step loop; they *drive* an existing `TrainLoop`.

### 1.2 ABC rule (§3.8)

Use ABC when: the component is a **swappable policy** (Corpus, Probe,
Detector, Gate, IntegrationStrategy, LRSchedule). Do NOT use ABC when:
a single-implementation pure-composition orchestrator (`Tournament`,
`Triage`, `Sampling`, `state_machine`, `wiring`). ABC-ifying everything
is bloat.

### 1.3 Value-object > string

`MutationDescriptor` (frozen dataclass), `TransitionRewire`,
`IntegrationReport`, `ProbeResult`, `Verdict`, `RunState` — no string
dispatch. **If you see `"depth_add:3"` or `op == "..."` anywhere, that
is a refactor signal.**

---

## 2. §3.9 — Mechanical Enforcement (code cannot break the rule)

| Rule | How it is enforced |
|---|---|
| experiments → evolutionai imports allowed; reverse FORBIDDEN | `import-linter` contract |
| Concrete instantiation only in `wiring.py` | `import-linter` + custom lint |
| Layer direction (0→1→2→3→4→5) | `tests/architecture/test_layering.py` |
| Banned names (inline / smoke / full / full_cold / full_warm / V0-3 / final / v2) | `naming-lint` (pre-commit) + custom regex |
| Config presets only in `config/train.py` (`cold`/`warm`/`dev`) | Lint + path scoping |
| Test markers: `unit` / `integration` / `properties` / `e2e` (no `smoke` marker) | `pytest --strict-markers` |
| Codebase language: **ENTIRELY ENGLISH** (comment, docstring, name, doc) | Custom regex (TR characters outside docstring FORBIDDEN) |

**When proposing a new file/symbol, ask yourself this list.** If there
is a violation, propose a solution to the user (e.g., "Keeping this in
`config/train.py` instead of `config/presets.py` matches §3.9-B — do you
approve?").

---

## 3. Relationship with Old Code (§5.0 — IMMUTABLE)

- `_archive/` is **read-with-eyes-only**, NEVER import/copy-paste.
- Verification is 100% via new code's OWN tests (12 invariants — plan
  §5.0).
- There is NO such thing as a "parity test against the old code".

---

## 4. Work Discipline (for each phase)

Plan §7 order:

1. Write the **ABC + type** (contract) first.
2. Write the **property/unit test** (driven by the new code's OWN
   behavior).
3. Write the **impl** following the contract; `_archive/` is read
   **only with eyes**.
4. Tests green → phase closes. If red, fix the impl, not the contract.
5. Short note at the end of each phase: what was written, which tests
   passed.
6. **Permission:** user approval before each phase starts.

---

## 5. Commit / Git (summary)

- Branch: `main`. No push, no PR — atomic commit directly to `main`.
- Style: **English PLAIN** (matches the codebase language). Example:
  `docs: §3.9 mechanical enforcement + experiment lane`.
- Atomic: 3+ files → min 2 commits; **different directory = different
  commit**.
- Co-author + footer Sisyphus.
- No push (no remote); local until user asks.

---

## 6. Traps (notes to myself)

| Trap | Actual rule |
|---|---|
| "Let me just write concrete without ABC, simpler" | §3.8: ABC is mandatory if policy is swappable. |
| "Let me write impl first, add tests later" | §7-2: test FIRST. |
| "Let me quickly add this to config" | Config DI: `from evolutionai.config import` is FORBIDDEN in business logic. |
| "Let me copy-paste a helper from old `mind/`" | §5.0: NEVER. Clean rewrite. |
| "Let me run an experiment in `experiments/`, then merge it into main" | §3.9-A: experiment first, **deliberate promote** to enter main; never by accident. |
| "User writes in Turkish, so I write comments in Turkish too" | §3.9-B: codebase **ENGLISH** (plan file stays Turkish). |
| "Let me add a `smoke` marker quickly" | §3.9-B: markers FIXED — `unit`/`integration`/`properties`/`e2e`. |
| "Plan §3.9 says no 'inline' but the codebase already has it" | If a banned word is in the codebase, refactor it; if it is in the allowlist (CSS `inline-block`, telemetry field `inline_eval_sec`), do not touch. |

---

## 7. User Interaction

- **Chat responses in Turkish** (user's preference; codebase language
  rule does not apply to chat).
- **Approval mechanism:** user approval before each phase starts (plan
  §7-6) — do not guess, ask.
- **Asking questions:** if multiple interpretations exist, use the
  `question` tool once with options + recommendation.
- **Uncertainty:** "I don't know" > fabrication. "I didn't measure" >
  "approximately X".
- **No jargon soup:** when explaining to the user, use plain Turkish —
  `tournament → yarışma`, `probe → deneme-eğitimi`, `commit → kalıcıya al`.

---

## 8. Emergencies (to myself)

- **3 consecutive failed fixes → STOP.** Call Oracle; do not guess.
- **Multiple files changed + tests broken → revert**, fix piece by piece.
- **Out-of-plan work requested** → "This is outside the plan scope;
  should we add it to §X, or is it a separate plan?"

## 8.5 QA Closure Discipline (user-confirmed rule)

- **Rule:** If a kapsamlı QA (comprehensive review) turunda bug çıkarsa, fix
  uyguladıktan sonra MUTLAKA 1 tur daha QA aç. Eğer son turda 0 bug çıkarsa
  ozaman bitirip kullanıcıya sor.
- **Workflow:**
  1. Phase X review-work (5 paralel QA) çalıştır.
  2. Bug bulunursa → fix-forward commit → 1 tur daha review-work (final).
  3. Final turda 0 bug → kullanıcıya Phase X+1 onayı sor.
  4. Final turda bug → fix-forward → tekrar final QA.
- **Bu döngü kırılamaz.** Kullanıcı ayrıca onay istemeden Phase X'i kapatma,
  fix atmadan review-work'i tekrar çalıştırma.
- **Bilinçli ol:** Yarım fix = daha kötü (örnek: mamba v1 fix sadece A'nın
  işaretini düzeltti, recurrence x² + signed delta kök nedenleri kaldı;
  kullanıcı 1 tur daha QA istedi — doğru karar).

---

## 8.6 Tıkanınca İkinci Ajan (peer sub-agent consultation)

**Kural:** Ana ajan tıkandığında veya tek bir bakış açısıyla kör noktaya
geldiğinde, **farklı personada bir peer sub-agent** açıp fikir al. Bu
sadece **"iş yap"** için değil — eleştirel ikinci görüş / kör nokta
kırmak için.

**Trigger:**
- Aynı bug için 2+ fix denemesi başarısız oldu
- Bir refactoring kararı var ama trade-off'lar belirsiz
- "Ben bunu yanlış yere mi yapıyorum?" hissi var
- Single-pass düşünce çıkmaza girdi

**Nasıl:**
- `task(category="oracle", ...)` — read-only high-IQ consultant (debug/architecture)
- `task(subagent_type="explore", ...)` — codebase keşfi (background grep)
- `task(category="ultrabrain", ...)` — zor logic kararı
- `task(subagent_type="librarian", ...)` — harici referans / OSS örüntüsü
- Background'da çalıştır, sonuç gelene kadar **non-overlapping work** yap
  veya response'u bitir ve notification bekle

**Kapsam:** Tek seferlik karar / fikir için yeterli; orchestrator'ın
kendi işini **devretmek için değil** — o zaten §Phase 2B'nin görevi.

---

## 9. Skill Map (when to use which)

> `/home/cachyos/.config/opencode/skills/` contains 4 main capability
> sets. These are **specialized** — invoke only at appropriate moments;
> do not over-invoke.

### 9.1 `autoresearch` (0-autoresearch-skill)

**Two-loop research orchestrator.** Inner loop = fast experiment
iteration (measurable target), outer loop = synthesis/direction change.
**Overlaps with §3.9-A** but broader: research level (including paper
writing, presentation, literature survey).

**Use when:**
- Planning an `experiments/<topic>/...` experiment series (start inner loop)
- Time for outer-loop reflection (synthesis after 5–10 experiments)
- Starting `research-state.yaml`, `findings.md`, `research-log.md`
- Time to enter paper writing (finalize)

**Do NOT use when:** single-shot tasks (refactor, bug fix, small
feature) — over-engineering.

**Structure:**
```
research-state.yaml, findings.md, research-log.md   (root)
experiments/{slug}/{protocol.md, code/, results/, analysis.md}
```

**`/loop 20m` or cron:** wall-clock rhythm — every 20 min while
inner-loop is running, "continue, save progress" trigger.

### 9.2 `ara-compiler` (compiler/)

**Compiles any research input (PDF, repo, log, note)** into the ARA
(Agent-Native Research Artifact) format. **Seems to overlap with
§3.9-A but differs:** ARA = knowledge-base package (cognitive + physical
layers, exploration graph, evidence); `experiments/` = experiment depot.

**Use when:**
- Reading external paper / repo / log and **extracting knowledge**
  (in ARA format)
- Compiling old `mind/` code into an ARA to build a **leak-free** bridge
  to the new project (at the research level)
- Literature synthesis before paper writing

**Do NOT use when:** code-construction phases like Phase 0–5; this skill
is for knowledge compilation.

**Output:** `ara/PAPER.md`, `logic/{claims,concepts,experiments}.md`,
`logic/solution/{architecture,algorithm,constraints,heuristics}.md`,
`src/execution/*.py`, `trace/exploration_tree.yaml`,
`evidence/{tables,figures}/`.

### 9.3 `ara-research-manager` (research-manager/)

**Post-task epilogue.** AFTER a task completes, scans conversation
history and writes research-significant events (decision, experiment,
dead_end, claim, heuristic, pivot) into `ara/`. Provenance tags
(`user` / `ai-suggested` / `ai-executed` / `user-revised`).

**Use when:**
- Every **phase closure** — what was decided, tried, learned
- After an outer-loop reflection
- When "why was this ABC added?" needs an answer

**Do NOT use when:** during a task (only epilogue). Running during
execution pollutes context.

**Trigger:** "Save this to `ara/`", "phase summary", "where is this
experiment's result?", or routinely at each phase closure.

### 9.4 `ara-rigor-reviewer` (rigor-reviewer/)

**ARA Seal Level 2 — epistemic quality control.** Scores 6 dimensions
(Evidence Relevance, Falsifiability, Scope Calibration, Argument
Coherence, Exploration Integrity, Methodological Rigor). Produces a
severity-ranked findings list.

**Use when:**
- Before an ARA is published / entering Phase 11–12
- When "is this claim actually proven?" is asked
- End-of-phase "is this phase consistent?" self-check

**Do NOT use when:** every commit — only at heavy milestones
(Phase 11 loop-complete, paper draft complete).

### 9.5 Built-ins (playwright, git-master, review-work, ai-slop-remover)

| Skill | When |
|---|---|
| `git-master` | Before every commit (atomic split, style detection, fixup, Sisyphus footer) |
| `playwright` | `serving/` Phase 12 — UI test, scraping, screenshot |
| `frontend-ui-ux` | `serving/static/` Phase 12 — UI/UX polish (visual-engineering category mandatory) |
| `review-work` | Phase closure (5 parallel QA: oracle/oracle/security/QA/context-mining) |
| `ai-slop-remover` | After each file — AI code-smell cleanup (single file in parallel) |

### 9.6 Decision Tree (quick)

```
Did the user say "do an experiment / research"?
  → autoresearch (inner loop)
  → when done, ara-research-manager (epilogue)
  → if needed, ara-rigor-reviewer (milestone)

Did the user say "understand this paper / repo"?
  → ara-compiler

Did the user say "write code / refactor / bug fix"?
  → git-master + AI flow (delegate → execute → verify)

Did the user say "UI test / screenshot / browse"?
  → playwright

Did the user say "review this phase"?
  → review-work
```