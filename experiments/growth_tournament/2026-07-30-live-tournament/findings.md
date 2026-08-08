# Findings — Kosu A end-to-end growth run (2026-07-30)

This is a STUB. It will be filled in after the actual run completes
(RUN_SPEC.md §7 "Acceptance"). The CPU suite (``-m 'not gpu'``) is
green: the driver is faithful to the spec, the test surface proves
R1-R11, the engine footprint is the two §4.0 edits and nothing else.

## What the run will record

Per growth event (written to ``<run_dir>/event_log.jsonl``):

- ``event_index`` — the 0-based event number.
- ``winner_spec`` — the ``LegoSpec`` the tournament picked, in
  JSON-serialisable form (name, layers, hyper_ports, gate_type,
  exit_gate, exit_gate_max_iters, extras). This is the durable
  architecture replay payload; the resume path rebuilds the
  network by iterating the recorded specs and docking each.
- ``trigger`` — ``backstop`` (the token-interval backstop fired,
  which is the PRIMARY mechanism on a Kosu A budget -- RUN_SPEC.md
  §4.2) or ``natural`` (the budget-scaled observed predicate fired
  at the previous eval; the driver tags the next event ``natural``
  so the run produces the calibration data the spec notes we
  currently lack).
- ``observed_predicate`` — the latest verdict of the
  non-gating ``ObservedPredicate`` (sma_improvement, tokens,
  window_tokens, windows_covered, fired). The predicate never
  blocks or forces anything; it rides along for the calibration
  data.
- ``tournament_log_path`` — the per-event JSONL the
  ``TournamentLegoRecipe.next()`` writes (the full candidate list
  with specs, per-rung raw drops, full tel, health verdicts,
  ranking, winner, wall-clock, peak VRAM).
- ``wall_clock_seconds`` — the per-event tournament wall-clock.

Per run (``<run_dir>/run_state.pt``): the engine ``Snapshot`` (net
+ optim byte-exact via ``StateStoreImpl``) plus ``event_index``,
``catalog_hash``, and ``spec_fingerprint``. Atomic tmp -> fsync ->
replace write so a crash mid-write does not corrupt the previous
good state.

## Test coverage (R1-R11)

| id | claim | test | passes on CPU |
|---|---|---|---|
| R1 | Resume reconstructs the same architecture | ``test_r1_resume_reconstructs_same_architecture`` | yes |
| R2 | Event log ahead-of-checkpoint is detected and discarded | ``test_r2_log_ahead_of_checkpoint_is_detected_and_discarded`` | yes |
| R3 | Backstop produces the events | ``test_r3_backstop_produces_seven_events`` | yes |
| R4 | ``natural`` tag is reachable | ``test_r4_natural_tag_reachable`` | yes |
| R5 | Observed predicate gates nothing | ``test_r5_observed_predicate_gates_nothing`` | yes |
| R6 | Frozen-base discipline after every commit | ``test_r6_frozen_base_discipline_after_commit`` | yes |
| R7 | Growth path reaches the measured ladder | ``test_r7_param_ladder_consistent_with_measured_table`` (CPU) / ``test_r7_gpu_full_growth_flow_param_count_matches`` (GPU) | yes / gpu |
| R8 | Ranking is raw drop, health gate first | ``test_r8_ranking_is_raw_drop_health_gate_first`` | yes |
| R9 | Wall-clock ceiling stops cleanly and resumably | ``test_r9_wall_clock_ceiling_stops_cleanly`` | yes |
| R10 | ``evolutionai/`` diff is the two §4.0 edits | ``test_r10_evolutionai_diff_limited_to_permitted_edits`` | yes |
| R11 | ``build_graph(recipe=None)`` is behaviour-preserving | ``test_r11_build_graph_none_recipe_behaviour_preserving`` | yes |

## To be filled after the actual run

- The full ``results/event_log.jsonl`` (one record per growth event).
- The per-event ``results/tournament_event_*.jsonl`` (one per event;
  every candidate recorded, not just the winner).
- The base-side telemetry, the growth-side telemetry, the wall-clock
  per phase, the final param count, the trainable-window behaviour
  at every commit.
- The observed-predicate verdict sequence -- how often the
  budget-scaled rule actually fired on a real (production) budget.
- Any gaps surfaced by the GPU smoke run (the requester runs the
  production-scale ``RUN_A_SPEC`` end-to-end on a CUDA host).

## CPU suite status

    $ /home/cachyos/.venvs/evolutionai-mamba/bin/python -m pytest \
        experiments/growth_tournament/2026-07-30-live-tournament/code/ \
        -q -m "not gpu"
    61 passed, 1 deselected, 37 warnings in 21.69s

The 61 = 18 (new ``test_run_kosu_a.py``) + 43 (existing
``test_tournament.py``, ``-m 'not gpu'``). The one deselected is
``test_r7_gpu_full_growth_flow_param_count_matches`` (the GPU
acceptance placeholder; the real GPU smoke run is the requester's
responsibility).
