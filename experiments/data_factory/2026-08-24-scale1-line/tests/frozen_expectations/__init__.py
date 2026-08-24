"""Frozen, restated expectations -- this line's substitute for an import.

Nothing here imports another experiment. Each module states, as literal data,
what some external consumer requires, together with the file and date it was
read from. If that consumer changes, these expectations do not silently
follow it; a human re-reads the source and updates the literal, which is a
visible commit rather than an invisible drift.
"""
