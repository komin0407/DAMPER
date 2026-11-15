"""Raw conditional PCGrad+ only; exact AST extraction from the tested source."""

from __future__ import annotations

import torch as th

from td3.models.temporal_td3 import (
    GradientTuple,
    MergeDiagnostics,
    ParameterTuple,
    _assign_flat_gradient,
    _flat_gradients,
    TemporalGradientTD3,
)

def _conditional_projection(
    return_flat: th.Tensor,
    temporal_flat: th.Tensor,
    return_norm_sq: th.Tensor,
) -> tuple[th.Tensor, th.Tensor]:
    """Return the PCGrad+ auxiliary direction and raw cosine similarity."""
    dot_product = th.dot(return_flat, temporal_flat)
    if float(dot_product.item()) < 0.0:
        epsilon = th.finfo(return_flat.dtype).eps
        denominator = return_norm_sq.clamp_min(epsilon * epsilon)
        projected = temporal_flat - (dot_product / denominator) * return_flat
    else:
        projected = temporal_flat
    return projected, dot_product

def _prepare_nonzero_gradients(
    parameters: ParameterTuple,
    return_gradients: GradientTuple,
    temporal_gradients: GradientTuple,
) -> tuple[
    th.Tensor,
    th.Tensor,
    th.Tensor,
    th.Tensor,
    bool,
    bool,
]:
    return_flat = _flat_gradients(parameters, return_gradients)
    temporal_flat = _flat_gradients(parameters, temporal_gradients)
    return_norm_sq = th.dot(return_flat, return_flat)
    temporal_norm_sq = th.dot(temporal_flat, temporal_flat)
    has_return = bool(return_norm_sq.item() > 0.0)
    has_temporal = bool(temporal_norm_sq.item() > 0.0)
    return (
        return_flat,
        temporal_flat,
        return_norm_sq,
        temporal_norm_sq,
        has_return,
        has_temporal,
    )

def _fallback_merge(
    return_flat: th.Tensor,
    temporal_flat: th.Tensor,
    return_norm_sq: th.Tensor,
    temporal_norm_sq: th.Tensor,
    has_return: bool,
    has_temporal: bool,
) -> tuple[th.Tensor, float, float]:
    """Match the released method's exact-zero objective fallbacks."""
    if has_return:
        return return_flat, float(return_norm_sq.sqrt().item()), 0.0
    if has_temporal:
        return temporal_flat, 0.0, float(temporal_norm_sq.sqrt().item())
    return th.zeros_like(return_flat), 0.0, 0.0

def _set_pcgrad_plus_raw(
    parameters: ParameterTuple,
    return_gradients: GradientTuple,
    temporal_gradients: GradientTuple,
) -> MergeDiagnostics:
    """Assign the primary-preserving raw PCGrad+ merge ``g = r + p``.

    Only the auxiliary gradient is projected, and only on a negative dot
    product.  No cap, normalization, or interpolation is applied.
    """
    (
        return_flat,
        temporal_flat,
        return_norm_sq,
        temporal_norm_sq,
        has_return,
        has_temporal,
    ) = _prepare_nonzero_gradients(parameters, return_gradients, temporal_gradients)

    if has_return and has_temporal:
        epsilon = th.finfo(return_flat.dtype).eps
        return_norm = return_norm_sq.sqrt().clamp_min(epsilon)
        temporal_norm = temporal_norm_sq.sqrt().clamp_min(epsilon)
        projected, dot_product = _conditional_projection(
            return_flat,
            temporal_flat,
            return_norm_sq,
        )
        merged = return_flat + projected
        cosine = float((dot_product / (return_norm * temporal_norm)).item())
        return_norm_value = float(return_norm.item())
        temporal_norm_value = float(temporal_norm.item())
        weight_value = 1.0
    else:
        merged, return_norm_value, temporal_norm_value = _fallback_merge(
            return_flat,
            temporal_flat,
            return_norm_sq,
            temporal_norm_sq,
            has_return,
            has_temporal,
        )
        cosine = None
        weight_value = 0.0

    _assign_flat_gradient(parameters, merged)
    return cosine, return_norm_value, temporal_norm_value, weight_value

class _ConditionalProjectionTD3(TemporalGradientTD3):
    """Shared training wrapper with corrected conditional-projection logging."""

    projection_always = False

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        super().train(gradient_steps=gradient_steps, batch_size=batch_size)
        # The reused base is written for fixed-branch ablations.  Overwrite its
        # diagnostic flag because all methods here use the cosine condition.
        self.logger.record("train/rptgs_conflict_condition", 1)
        self.logger.record("train/rptgs_magnitude_ablation", self.ablation_name)

class PCGradPlusTD3(_ConditionalProjectionTD3):
    """Primary-preserving conditional PCGrad+ with raw auxiliary magnitude."""

    ablation_name = "pcgrad_plus_raw"

    def _merge_actor_gradients(
        self,
        parameters: ParameterTuple,
        return_gradients: GradientTuple,
        temporal_gradients: GradientTuple,
    ) -> MergeDiagnostics:
        return _set_pcgrad_plus_raw(parameters, return_gradients, temporal_gradients)
