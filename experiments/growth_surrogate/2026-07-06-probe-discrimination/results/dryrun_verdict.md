# Phase-1 DRY-RUN verdict

- base: `ckpt_step_0000157204.pt` (step 157204, ~5.15B tok, sha256 eeb58ff2308d1691...)
- mode: DRY-RUN | device: cpu | batch: 4 | perf_fast: False | island_warmup: 200
- ladder: [3] | thresholds: {3: 'provisional-0'}
- **VERDICT: GO at N=3**

| N | kind | candidate | broken | reason |
|---|---|---|---|---|
| 3 | reasonable | softmax_d1 | False | clean |
| 3 | reasonable | mamba2_d1 | False | clean |
| 3 | control_bad | control_non_fp_init | True | gate_delta_fail |
| 3 | control_bad | control_dead_island | True | dead_gradient |
| 3 | control_bad | control_divergent | True | diverge |
| 3 | control_bad | control_construct_fail | True | construct_fail |

- N=3: controls_flagged=4/4  reasonable_flagged=0/2  [thr=provisional-0] -> separates
