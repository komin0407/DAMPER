"""Exact fixed-weight scalarization control for DAMPER/RPTGS.

This model deliberately reuses the same TD3 critic update and the same
nonterminal squared temporal objective as ``DAMPERLegacyTD3``.  The only
changed component is the actor-gradient merge:

    g = g_return + smooth_lambda * g_temporal.

Keeping the objectives and sampled transitions identical makes a lambda sweep
a controlled test of adaptive magnitude control rather than a comparison
against a different smoothness loss.
"""

from __future__ import annotations

import math
from typing import Any

import torch as th

from td3.models.temporal_td3 import (
    GradientTuple,
    MergeDiagnostics,
    ParameterTuple,
    TemporalGradientTD3,
    _assign_flat_gradient,
    _flat_gradients,
)


def _set_fixed_scalar_gradients(
    parameters: ParameterTuple,
    return_gradients: GradientTuple,
    temporal_gradients: GradientTuple,
    smooth_lambda: float,
) -> MergeDiagnostics:
    """Assign ``g_return + lambda * g_temporal`` to ``parameter.grad``."""
    if not math.isfinite(smooth_lambda) or smooth_lambda < 0.0:
        raise ValueError(f"smooth_lambda must be finite and nonnegative, got {smooth_lambda}")

    return_flat = _flat_gradients(parameters, return_gradients)
    temporal_flat = _flat_gradients(parameters, temporal_gradients)
    return_norm_sq = th.dot(return_flat, return_flat)
    temporal_norm_sq = th.dot(temporal_flat, temporal_flat)
    merged = return_flat + smooth_lambda * temporal_flat
    _assign_flat_gradient(parameters, merged)

    return_norm = float(return_norm_sq.sqrt().item())
    temporal_norm = float(temporal_norm_sq.sqrt().item())
    cosine: float | None = None
    if return_norm > 0.0 and temporal_norm > 0.0:
        cosine = float(
            (th.dot(return_flat, temporal_flat) / (return_norm_sq.sqrt() * temporal_norm_sq.sqrt())).item()
        )
    return cosine, return_norm, temporal_norm, float(smooth_lambda)


class FixedScalarTD3(TemporalGradientTD3):
    """TD3 with the exact DAMPER temporal gradient at a fixed scalar weight."""

    ablation_name = "fixed_scalar_exact_temporal"
    projection_always = False

    def __init__(
        self,
        policy: Any,
        env: Any,
        *,
        smooth_lambda: float = 0.1,
        **kwargs: Any,
    ) -> None:
        if not math.isfinite(float(smooth_lambda)) or float(smooth_lambda) < 0.0:
            raise ValueError(
                f"smooth_lambda must be finite and nonnegative, got {smooth_lambda}"
            )
        self.smooth_lambda = float(smooth_lambda)
        # eta is unused by this subclass.  Supplying a fixed valid value keeps
        # the shared TD3 training infrastructure and save/load path unchanged.
        kwargs.pop("eta", None)
        super().__init__(policy=policy, env=env, eta=0.0, **kwargs)

    def _merge_actor_gradients(
        self,
        parameters: ParameterTuple,
        return_gradients: GradientTuple,
        temporal_gradients: GradientTuple,
    ) -> MergeDiagnostics:
        return _set_fixed_scalar_gradients(
            parameters,
            return_gradients,
            temporal_gradients,
            self.smooth_lambda,
        )

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        super().train(gradient_steps=gradient_steps, batch_size=batch_size)
        self.logger.record("train/fixed_scalar_lambda", self.smooth_lambda)
        self.logger.record("train/fixed_scalar_exact_temporal", 1)


__all__ = ["FixedScalarTD3", "_set_fixed_scalar_gradients"]
