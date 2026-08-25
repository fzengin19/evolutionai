# Where the spike bound came from

**Run on 2026-08-25, on the real device (RTX 5060 Ti, torch 2.13.0+cu130).**
Script: `spike_bound_calibration.py` in this directory. It is a one-off
measurement, not part of the line's module list -- it produced a
pre-registered constant and is kept as the evidence for it.

## The question

`spike_bound` decides who is quarantined and, through `EXCESS_MULTIPLE`, who
is rescued. It carried the value 0.50 inline in `campaign.py`, inherited from
the earlier PARALLEL lego work.

That inheritance does not transfer, and the reason is mechanical: in that
work a dock genuinely perturbed the model. Here `MaskedBlock` initialises its
gate at 1e-4, so a docked candidate starts at the base's own loss and every
excess afterwards is TRAINING-induced. There is no docking shock for the
bound to absorb -- so what the bound must clear is the model's own wander.

## What was measured

The noise floor: how far the loss rises above its starting point with **no
growth at all**, at this scale's geometry (dim 192, 7 blocks, vocab 32k, seq
256, micro-batch 64) on the real corpus.

Two details that decide whether the number means anything:

* **Warm up first.** A dock happens at a STALL, not at initialisation. A first
  attempt measured from a fresh random net and reported a ceiling of 0.0001 to
  0.006 -- it was measuring the initial descent, a regime the health gate never
  sees. The run below warms for 1,500 steps before it starts recording.
* **Take the max over the horizon, from the step the recording starts.** That
  is exactly what `max_loss_spike` computes during a probe.

## The readings

| seed | max(loss - loss_0) over 1,000 steps | dock-time loss | final loss |
|---|---|---|---|
| 0 | 0.19711 | 5.5837 | 5.1858 |
| 1 | 0.19935 | 5.5474 | 5.1463 |
| 2 | 0.19137 | 5.5581 | 5.1491 |

Identical at N50, N125, N400 and N1000 in every seed.

## What it says

**An untouched base wanders up to ~0.20 nats on its own.** The three seeds
agree to within 0.008, so this is a property of the regime rather than a
sample. Any bound at or below 0.20 would quarantine healthy candidates for
ordinary batch-to-batch variation.

**0.50 stands, now with evidence under it: 2.5x the measured floor.** The
margin is wanted rather than tolerated -- a docked candidate carries the
ramping gate's variance ON TOP of this floor, and that part is not measured
here. Honestly stated: 0.50 is bounded below by measurement and above by
judgement.

The pre-review claim that "0.5 is meaningless in a serial, function-preserving
line" was wrong, and this run is what corrected it. The reasoning behind the
claim was sound -- no docking shock -- but it assumed the remaining wander was
negligible, and it is not.

**Second reading, unlooked for.** In every seed the maximum fell inside the
first 50 steps and never moved afterwards. `max_loss_spike` is an N50 statistic
in practice; the deeper rungs contribute nothing to it. Worth remembering when
the analysis asks which features are horizon-dependent.

## The safety net

`max_loss_spike` is recorded raw on every row (H6). The threshold can be
re-examined in analysis without re-collecting anything -- only the quarantine
FLAG depends on the chosen value.
