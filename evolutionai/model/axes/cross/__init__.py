"""Cross-connection implementations (plan §3.1, identity contract)."""

from evolutionai.model.axes.cross.base import CrossAxis
from evolutionai.model.axes.cross.hyper import HyperCross
from evolutionai.model.axes.cross.multi_skip import MultiSkipCross
from evolutionai.model.axes.cross.none import NoneCross
from evolutionai.model.axes.cross.single_skip import SingleSkipCross

SingleSkip = SingleSkipCross
MultiSkip = MultiSkipCross
Hyper = HyperCross

__all__ = [
    "CrossAxis",
    "NoneCross",
    "SingleSkipCross",
    "MultiSkipCross",
    "HyperCross",
    "SingleSkip",
    "MultiSkip",
    "Hyper",
]
# Note: `None` is a Python keyword, cannot be aliased at module scope.
# Import via: from evolutionai.model.axes.cross.none import NoneCross
