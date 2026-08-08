"""Layer 2 mutation package: operators, init strategies, and integration strategies.

This package owns the entire mutation lifecycle:
``MutationOperator.enumerate`` -> ``apply`` -> ``absorb``. The
specific strategies (mask ramp, frozen warmup, asymmetric optim) live
in ``evolutionai.mutation.integration``.
"""
