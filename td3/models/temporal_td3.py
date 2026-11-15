"""Shared TD3 update for the two fixed-branch RPTGS ablations.

This module deliberately contains only new ablation infrastructure.  The
released unified and legacy no-conflict implementations remain untouched.
Subclasses supply the gradient merge while this base keeps the actor
objectives, zero-objective handling call site, critic update, delayed actor
update, and target-network updates identical across the two ablations.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional, Tuple, Union

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F

from stable_baselines3 import TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.td3.policies import TD3Policy


ParameterTuple = Tuple[nn.Parameter, ...]
GradientTuple = Tuple[Optional[th.Tensor], ...]
MergeDiagnostics = Tuple[Optional[float], float, float, float]


def _flat_gradients(
    parameters: ParameterTuple,
    gradients: GradientTuple,
) -> th.Tensor:
    """Flatten a task gradient, treating unused parameters as exact zeros."""
    return th.cat(
        [
            th.zeros_like(parameter).reshape(-1)
            if gradient is None
            else gradient.detach().reshape(-1)
            for parameter, gradient in zip(parameters, gradients)
        ]
    )


def _assign_flat_gradient(parameters: ParameterTuple, merged: th.Tensor) -> None:
    """Assign a flat merged gradient to the actor parameters."""
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = merged[offset : offset + count].view_as(parameter).clone()
        offset += count


class TemporalGradientTD3(TD3):
    """Common TD3 training loop for an unconditional RPTGS merge branch."""

    ablation_name: ClassVar[str] = "unconfigured"
    projection_always: ClassVar[bool] = False

    def __init__(
        self,
        policy: Union[str, type[TD3Policy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 1e-3,
        buffer_size: int = 1_000_000,
        learning_starts: int = 100,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: Union[int, tuple[int, str]] = 1,
        gradient_steps: int = 1,
        action_noise: Optional[ActionNoise] = None,
        replay_buffer_class: Optional[type[ReplayBuffer]] = None,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        policy_delay: int = 2,
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        eta: float = 0.5,
    ) -> None:
        if not (0.0 <= eta <= 1.0):
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        self.eta = float(eta)

        if policy_kwargs is None:
            policy_kwargs = {}
        if "activation_fn" not in policy_kwargs:
            policy_kwargs["activation_fn"] = nn.SiLU

        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            action_noise=action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            optimize_memory_usage=optimize_memory_usage,
            policy_delay=policy_delay,
            target_policy_noise=target_policy_noise,
            target_noise_clip=target_noise_clip,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
        )

        # load() first constructs with deferred model setup, before the actor
        # and critic attributes exist.
        if _init_setup_model:
            actor_activations = [module for module in self.actor.modules() if isinstance(module, nn.SiLU)]
            critic_activations = [module for module in self.critic.modules() if isinstance(module, nn.SiLU)]
            print(f"[*] Actor Activation: {'SiLU' if actor_activations else 'Other'}")
            print(f"[*] Critic Activation: {'SiLU' if critic_activations else 'Other'}")
            print(f"[*] RPTGS branch ablation: {self.ablation_name}, eta={self.eta}")

    def _merge_actor_gradients(
        self,
        parameters: ParameterTuple,
        return_gradients: GradientTuple,
        temporal_gradients: GradientTuple,
    ) -> MergeDiagnostics:
        raise NotImplementedError

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """Run the standard TD3 update with the subclass's fixed merge branch."""
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        temporal_losses: list[float] = []
        cosines: list[float] = []
        return_norms: list[float] = []
        temporal_norms: list[float] = []
        weights: list[float] = []

        for _ in range(gradient_steps):
            self._n_updates += 1
            replay_data = self.replay_buffer.sample(  # type: ignore[union-attr]
                batch_size,
                env=self._vec_normalize_env,
            )

            # Standard TD3 critic update.
            with th.no_grad():
                noise = replay_data.actions.clone().data.normal_(0, self.target_policy_noise)
                noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
                next_actions = (
                    self.actor_target(replay_data.next_observations) + noise
                ).clamp(-1, 1)
                next_q_values = th.cat(
                    self.critic_target(replay_data.next_observations, next_actions),
                    dim=1,
                )
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                target_q_values = (
                    replay_data.rewards
                    + (1 - replay_data.dones) * self.gamma * next_q_values
                )

            current_q_values = self.critic(
                replay_data.observations,
                replay_data.actions,
            )
            critic_loss = sum(
                F.mse_loss(current_q, target_q_values)
                for current_q in current_q_values
            )
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Delayed actor update with the same two objectives as unified
            # RPTGS; only their merge is supplied by the subclass.
            if self._n_updates % self.policy_delay == 0:
                actor_parameters = tuple(self.actor.parameters())

                for parameter in self.critic.parameters():
                    parameter.requires_grad_(False)
                try:
                    return_loss = -self.critic.q1_forward(
                        replay_data.observations,
                        self.actor(replay_data.observations),
                    ).mean()
                    return_gradients = th.autograd.grad(
                        return_loss,
                        actor_parameters,
                        allow_unused=True,
                    )

                    nonterminal = replay_data.dones.squeeze(-1) < 0.5
                    if bool(nonterminal.any().item()):
                        observations = replay_data.observations[nonterminal]
                        next_observations = replay_data.next_observations[nonterminal]
                        current_actions = self.actor(observations)
                        next_actions = self.actor(next_observations)
                        temporal_loss = (
                            (next_actions - current_actions).square().sum(dim=-1)
                        ).mean()
                        temporal_gradients = th.autograd.grad(
                            temporal_loss,
                            actor_parameters,
                            allow_unused=True,
                        )
                        temporal_losses.append(temporal_loss.item())
                    else:
                        temporal_gradients = tuple(None for _ in actor_parameters)

                    self.actor.optimizer.zero_grad()
                    cosine, return_norm, temporal_norm, weight = (
                        self._merge_actor_gradients(
                            actor_parameters,
                            return_gradients,
                            temporal_gradients,
                        )
                    )
                    self.actor.optimizer.step()

                    actor_losses.append(return_loss.item())
                    if cosine is not None:
                        cosines.append(cosine)
                    return_norms.append(return_norm)
                    temporal_norms.append(temporal_norm)
                    weights.append(weight)
                finally:
                    for parameter in self.critic.parameters():
                        parameter.requires_grad_(True)

                polyak_update(
                    self.critic.parameters(),
                    self.critic_target.parameters(),
                    self.tau,
                )
                polyak_update(
                    self.actor.parameters(),
                    self.actor_target.parameters(),
                    self.tau,
                )
                polyak_update(
                    self.critic_batch_norm_stats,
                    self.critic_batch_norm_stats_target,
                    1.0,
                )
                polyak_update(
                    self.actor_batch_norm_stats,
                    self.actor_batch_norm_stats_target,
                    1.0,
                )

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if actor_losses:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))

        self.logger.record("train/rptgs_eta", self.eta)
        self.logger.record("train/rptgs_conflict_condition", 0)
        self.logger.record(
            "train/rptgs_projection_always",
            int(self.projection_always),
        )
        if temporal_losses:
            self.logger.record(
                "train/rptgs_temporal_loss",
                np.mean(temporal_losses),
            )
        if return_norms:
            self.logger.record(
                "train/rptgs_return_grad_norm",
                np.mean(return_norms),
            )
            self.logger.record(
                "train/rptgs_temporal_grad_norm",
                np.mean(temporal_norms),
            )
            self.logger.record("train/rptgs_w", np.mean(weights))
        if cosines:
            self.logger.record("train/rptgs_grad_cosine", np.mean(cosines))
