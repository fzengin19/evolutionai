"""Growth layer (plan section A.2, A.3 Phase 8).

The growth/ package is the post-Faz 7.5 home for the long-horizon
evolutionary controller. It replaces the search-stack portions of the
older ``evolution/`` package one module at a time:

- ``growth/snapshot.py`` -- StateStore implementation (Phase 8)
- ``growth/watchdog.py`` -- post-Phase 9.5b migration of the
  evolution.watchdog value-object (Phase 10 wiring)
- ``growth/lineage.py`` -- post-Phase 9.5b migration of the
  evolution.lineage value-object (Phase 10 wiring)
- ``growth/freeze_controller.py`` -- ‹Faz 9.5/10›
- ``growth/saturation_detector.py`` -- ‹Faz 9.5/10›
- ``growth/growth_controller.py`` -- ‹Faz 9.5/10›

Each module migrates in its own phase with its own regression test;
this package is the destination directory for that migration. The
``evolution/`` package now hosts only the ``detector/`` subpackage
(Faz-10 wiring is TBD; left in place per Phase 9.5b decision).
"""
