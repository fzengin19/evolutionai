"""Unit tests for the LR-fusion experiment (Stage 1 harness).

Real-flow tests only -- no mocks of the optimizer or
the network. The whole point of the harness is to
prove the optimizer step path runs end-to-end on the
real ``MindNetwork`` + ``MaskedBlock`` topology.

Coverage:
  - ``test_baselines.py`` -- CRN-deterministic
    swept-LR runner + best-LR selection.
  - ``test_paired_comparison.py`` -- paired-CR
    + bootstrap CI returned; arm-losses paired.
  - ``test_trajectory.py`` -- generic trajectory
    recorder captures per-group ``lr`` / ``weight_decay``
    for both ``NormuonFactory`` and ``AdamWFactory``.
  - ``test_import_discipline.py`` --
    ``verdict.py`` has no ``evolutionai`` imports
    (architectural invariant for the ``experiments``
    lane).
"""