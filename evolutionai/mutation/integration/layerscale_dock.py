"""LAYERSCALE_DOCK integration strategy (plan §C.2 -- the growth method).

The learnable-gate dock REPLACES the forced ``MaskRampIntegration``
mask ramp. A freshly docked block carries a trainable LayerScale gate
(``MaskedBlock`` with ``learnable_gate=True``) committed at ``1e-4``: the
dock is function-preserving by tolerance (perturbation ~ ``gate *
block_delta``), and the model LEARNS how far to open the gate during the
normal training rounds that follow -- it decides for itself, instead of a
fixed linear ramp forcing the mask to 1.0.

This strategy therefore performs NO forced ramp and runs NO training of
its own: integration is just the commit point. It does not touch the
optimizer either -- the ``GrowthController`` rebuilds the island-only
optimizer (``_refresh_optimizer``) immediately after ``integrate``
returns, so any param registration here would be redundant.

It drives nothing on the injected ``TrainLoop`` (the ABC from
``core.interfaces``, never the concrete loop -- plan §3.4 layer rule) and
never rewrites the step loop (plan §3.7 ownership rule).
"""

from __future__ import annotations

from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle
from evolutionai.core.types.records import IntegrationReport

__all__ = ["LayerScaleDockIntegration"]


class LayerScaleDockIntegration(IntegrationStrategy):
    """Commit a learnable-gate dock with NO forced mask ramp.

    The gate starts at its init (1e-4) and is trained in the island by
    the ordinary training rounds; the dock is function-preserving by
    construction, so integration simply reports a converged, finite
    outcome at the pre-grow baseline loss.
    """

    def integrate(
        self,
        net: Network,
        handle: MutationHandle,
        optimizer: object,  # torch.optim.Optimizer -- kept as object (no import)
        trainer: TrainLoop,
        baseline_loss: float,
        *,
        max_steps: int,
    ) -> IntegrationReport:
        if max_steps <= 0:
            raise ValueError(
                f"LayerScaleDockIntegration max_steps must be > 0; got {max_steps}"
            )
        return IntegrationReport(
            steps_used=0,
            final_loss=float(baseline_loss),
            converged=True,
            reason=(
                "learnable-gate dock: no forced ramp; the LayerScale gate "
                "(init 1e-4) trains in the island during the normal rounds"
            ),
        )
