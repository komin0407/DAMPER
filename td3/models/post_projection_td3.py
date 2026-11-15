"""User-supplied post-projection interpolation equation, without global scaling.

For r=g_R, t=g_T, n_R=||r||:
    p = t - dot(r,t)/n_R**2 * r if dot(r,t)<0 else t
    n_P = ||p||
    q = min(n_P/n_R, 1)
    w = q**(1-eta)
    g = r + n_R/n_P * w * p

No factor 1/2 or 1/(1+eta). All projected norm occurrences use n_P, not
the original ||t||. Exact zero objectives and zero/tiny projected norms need
defined numerical fallbacks because the displayed equation divides by zero
there; these are documented in the helper below. Other TD3 updates and the
temporal objective are reused unchanged from the shared ablation base.
"""
from __future__ import annotations

import math
import torch as th
from td3.models.temporal_td3 import (
    TemporalGradientTD3, _flat_gradients, _assign_flat_gradient,
    ParameterTuple, GradientTuple, MergeDiagnostics,
)


def _set_post_projection_interpolation(
    parameters: ParameterTuple,
    return_gradients: GradientTuple,
    temporal_gradients: GradientTuple,
    eta: float,
) -> tuple[MergeDiagnostics, dict[str, float]]:
    """Apply the literal unscaled formula and report post-projection diagnostics.

    Zero r -> raw t; zero t -> raw r; ||p||<=machine epsilon -> raw r.
    For nonzero norms no objective is half-scaled. Projection's n_R**2
    denominator is protected at eps**2 for subnormal numerical safety.
    """
    if not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta must lie in [0,1], got {eta}")
    r = _flat_gradients(parameters, return_gradients)
    t = _flat_gradients(parameters, temporal_gradients)
    n_r_sq, n_t_sq = th.dot(r,r), th.dot(t,t)
    n_r, n_t = n_r_sq.sqrt(), n_t_sq.sqrt()
    n_r_value, n_t_value = float(n_r.item()), float(n_t.item())
    if not math.isfinite(n_r_value) or not math.isfinite(n_t_value):
        raise FloatingPointError("non-finite objective gradient norm")
    details = dict(projected_norm=0.0, q=0.0, w=0.0, coefficient=0.0,
                   global_scale=1.0, projected_zero_guard=0.0)
    if n_r_value == 0.0:
        merged, cosine, coefficient = t, None, 1.0 if n_t_value else 0.0
    elif n_t_value == 0.0:
        merged, cosine, coefficient = r, None, 0.0
    else:
        epsilon = th.finfo(r.dtype).eps
        dot = th.dot(r,t)
        projected = t - dot/n_r_sq.clamp_min(epsilon*epsilon)*r if float(dot.item())<0 else t
        n_p = th.linalg.vector_norm(projected)
        n_p_value = float(n_p.item())
        cosine = float((dot/(n_r*n_t).clamp_min(epsilon*epsilon)).item())
        details["projected_norm"] = n_p_value
        if n_p_value <= epsilon:
            merged, coefficient = r, 0.0
            details["projected_zero_guard"] = 1.0
        else:
            q = th.clamp(n_p/n_r, max=1.0)
            w = q ** (1.0-float(eta))
            beta = n_r/n_p*w
            merged = r + beta*projected
            coefficient = float(beta.item())
            details.update(q=float(q.item()),w=float(w.item()),coefficient=coefficient)
            if not math.isfinite(coefficient):
                raise FloatingPointError("non-finite post-projection coefficient")
    details["coefficient"] = coefficient
    _assign_flat_gradient(parameters, merged)
    return (cosine,n_r_value,n_t_value,coefficient),details


class PostProjectionTD3(TemporalGradientTD3):
    """TD3 using the exact pictured post-projection family, global scale=1."""

    ablation_name = "post_projection_interpolation_no_global_scale"
    projection_always = False

    def _merge_actor_gradients(self, parameters, return_gradients, temporal_gradients):
        result, details = _set_post_projection_interpolation(
            parameters, return_gradients, temporal_gradients, self.eta)
        for name,value in details.items():
            self.logger.record(f"train/post_projection_{name}",value)
        return result

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        super().train(gradient_steps=gradient_steps,batch_size=batch_size)
        self.logger.record("train/rptgs_conflict_condition",1)
        self.logger.record("train/merge_global_scale",1.0)
        self.logger.record("train/merge_eta",self.eta)


__all__ = ["PostProjectionTD3","_set_post_projection_interpolation"]
