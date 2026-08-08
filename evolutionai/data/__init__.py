"""Layer 2 data package: corpus, sampling, prefetch, tokenizer.

The package owns the boundary to disk-backed tokenized data. The
multrenizer-backed tokenizer lives at ``evolutionai.data.tokenizer``.
Concrete instantiation happens in ``evolutionai.orchestration.wiring``.
"""
