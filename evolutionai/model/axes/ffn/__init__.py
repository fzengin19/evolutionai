"""FFN-axis implementations (plan §3.1)."""

from evolutionai.model.axes.ffn.base import FFNAxis
from evolutionai.model.axes.ffn.geglu import GeGLUFFN
from evolutionai.model.axes.ffn.relu2_ffn import ReLU2FFN
from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN
from evolutionai.model.axes.ffn.vanilla import VanillaFFN

SwiGLU = SwiGLUFFN
GeGLU = GeGLUFFN
Vanilla = VanillaFFN
Relu2FFN = ReLU2FFN

__all__ = [
    "FFNAxis",
    "SwiGLUFFN",
    "GeGLUFFN",
    "VanillaFFN",
    "ReLU2FFN",
    "SwiGLU",
    "GeGLU",
    "Vanilla",
    "Relu2FFN",
]
