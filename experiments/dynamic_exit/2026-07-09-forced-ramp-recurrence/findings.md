# Findings: Forced Two-Pass Ramp on the Saturated Base

## Verdict

PARK. Do not continue the remaining seeds and do not promote this migration.

## Evidence

The second shared-weight pass was blended in over 500 optimizer steps without
a learned gate, ponder penalty, or added trainable parameter.

Seed 0:

| Tokens | Alpha | Validation loss | Hard-subset loss |
| ---: | ---: | ---: | ---: |
| 0 | 0.000 | 3.2549 | 3.3715 |
| 5,013,504 | 0.306 | 3.4020 | 3.5353 |
| 10,027,008 | 0.612 | 4.0332 | 4.2330 |
| 15,040,512 | 0.918 | 5.1023 | 5.3655 |
| 20,054,016 | 1.000 | 5.3861 | 5.6620 |

At the matched endpoint, continuation control had validation loss `3.2551`.
The forced arm's loss-drop disadvantage was `-2.1310`, and its wall-clock
ratio was `1.24x`. Seed 1 reproduced the early damage at 5M tokens
(`3.4024`), after which the campaign was stopped.

The monotonic dose response rules out random validation noise. Reapplying
stages trained for one-pass use pushes hidden states away from their learned
representation distribution. This is a failed transplant, not evidence that
all recurrence or exit policies are useless.

## Consequence

Do not spend more continuation budget trying to force these saturated weights
through the same stages. A future test must train the recurrent architecture
from initialization so the trunk and policy co-adapt. That test must use a
smooth gate, an early exploration floor, no initial compute penalty, and a
later annealed penalty. It remains an isolated experiment until it beats plain
training and compute-matched controls.
