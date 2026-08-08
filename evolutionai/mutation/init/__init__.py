"""Init strategies for newly-inserted blocks (plan section 3.3, function-preserving + symmetry-break)."""

from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.init.symmetry_break import SymmetryBreakInit

__all__ = ["FunctionPreservingInit", "SymmetryBreakInit"]
