"""Evolution package: watchdog, lineage, detectors.

Phase 9.5b removed the dead operator-stack and the
``trial / tournament / probe / sampling / triage / arena_log /
meta_predictor / apoptosis`` modules. The remaining modules
(``watchdog``, ``lineage``, ``detector``) feed Phase 10's
``GrowthController`` -- their wiring is settled in a later
phase, but their value-object surface stays here.

Step-loop ownership stays in ``evolutionai.training.loop.TrainLoop``;
the modules here drive an existing TrainLoop rather than
reimplementing the loop (plan section 3.7).
"""
