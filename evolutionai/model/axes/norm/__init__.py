"""Norm-axis implementations (plan §3.1)."""

from evolutionai.model.axes.norm.base import NormAxis
from evolutionai.model.axes.norm.deep import DeepNorm
from evolutionai.model.axes.norm.post_rms import PostRMSNorm
from evolutionai.model.axes.norm.pre_rms import PreRMSNorm
from evolutionai.model.axes.norm.sandwich import SandwichNorm

PreRMS = PreRMSNorm
PostRMS = PostRMSNorm
Sandwich = SandwichNorm
Deep = DeepNorm

__all__ = [
    "NormAxis",
    "PreRMSNorm",
    "PostRMSNorm",
    "SandwichNorm",
    "DeepNorm",
    "PreRMS",
    "PostRMS",
    "Sandwich",
    "Deep",
]
