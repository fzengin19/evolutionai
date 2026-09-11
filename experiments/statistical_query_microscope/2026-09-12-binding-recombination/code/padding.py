"""The one padding recipe. Everything that builds a batch imports it from here.

`preregistration_c.md` section 6: next-token cross-entropy over every non-pad
position, right padding to `max_seq_len`, and the ignore index on the padding
targets AND on the position after the final real token. A second copy of this
recipe living in a test is how a training batch and the claim a test makes
about it drift apart, so there is one copy and the test imports it.
"""

from __future__ import annotations

from . import corpus as C

IGNORE = -100


def padded_example(tokens, width: int, pad: int = C.PAD):
    """`(x, y)` for one scene: inputs, and next-token targets with the mask.

    `y[t]` is the target for `x[t]`, so the answer's logits are read at
    `target_position - 1`. Nothing here shifts anything a second time: the
    library's loss flattens `y` as given.
    """
    tokens = list(tokens)
    if len(tokens) > width:
        raise ValueError(f"scene of {len(tokens)} tokens does not fit width {width}")
    body = tokens + [pad] * (width - len(tokens))
    x = body[:-1]
    y = [t if at + 1 < len(tokens) else IGNORE for at, t in enumerate(body[1:])]
    return x, y
