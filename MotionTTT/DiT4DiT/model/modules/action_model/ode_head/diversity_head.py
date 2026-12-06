"""Optional detached GMM Diversity Head for multi-modal ODE Policy (arXiv:2611.01729 §4.4)."""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from DiT4DiT.model.masked_losses import valid_element_mean
from DiT4DiT.model.modules.action_model.ActionDiT import CategorySpecificLinear
from DiT4DiT.model.modules.action_model.ode_head.vector_field import (
    _fp32_cat_linear,
    _fp32_layer_norm,
    _fp32_linear,
)


class DetachedGMMDiversityHead(nn.Module):
    """Detached K-component Gaussian Mixture diversity head over velocity offsets.

    Reads strictly detached chunk-start vector-field features ``sg(h_0)`` and fits
    strictly detached trajectory residuals ``sg(target - pred)``, guaranteeing
    exact zero gradient back to ``FiLMVectorField``, ``ActionDiT``, and ``TTTLayer``.
    """

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        num_rate_knots: int,
        num_components: int = 12,
        hidden_dim: int = 512,
        multi_embodiment: bool = False,
        num_embodiments: int = 32,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)
        self.num_rate_knots = int(num_rate_knots)
        self.num_components = int(num_components)
        self.hidden_dim = int(hidden_dim)
        self.multi_embodiment = bool(multi_embodiment)
        self.num_embodiments = int(num_embodiments)

        self.in_norm = nn.LayerNorm(self.feature_dim)
        self.fc1 = nn.Linear(self.feature_dim, self.hidden_dim)
        self.mid_norm = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_norm = nn.LayerNorm(self.hidden_dim)

        self.weight_logits = nn.Linear(self.hidden_dim, self.num_components)
        if self.multi_embodiment:
            self.mean_head = CategorySpecificLinear(
                self.num_embodiments, self.hidden_dim, self.num_components * self.action_dim
            )
            self.std_head = CategorySpecificLinear(
                self.num_embodiments, self.hidden_dim, self.num_components * self.action_dim
            )
            self.rate_head = CategorySpecificLinear(
                self.num_embodiments, self.hidden_dim, self.num_rate_knots * self.action_dim
            )
        else:
            self.mean_head = nn.Linear(self.hidden_dim, self.num_components * self.action_dim)
            self.std_head = nn.Linear(self.hidden_dim, self.num_components * self.action_dim)
            self.rate_head = nn.Linear(self.hidden_dim, self.num_rate_knots * self.action_dim)

    def _project_head(self, layer: nn.Module, h: Tensor, embodiment_id: Optional[Tensor]) -> Tensor:
        if self.multi_embodiment:
            if embodiment_id is None:
                raise ValueError("DetachedGMMDiversityHead requires embodiment_id in multi_embodiment mode.")
            return _fp32_cat_linear(h, layer, embodiment_id)
        return _fp32_linear(h, layer)

    def _encode_params(
        self,
        h_start: Tensor,
        embodiment_id: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (log_weights [N, K], means [N, K, D], stds [N, K, D], rates [N, H_r, D]) in true FP32."""
        device = h_start.device
        with torch.autocast(device_type=device.type, enabled=False):
            h_det = h_start.detach().float()
            h = _fp32_layer_norm(
                F.silu(_fp32_linear(_fp32_layer_norm(h_det, self.in_norm), self.fc1)),
                self.mid_norm,
            )
            h = _fp32_layer_norm(F.silu(_fp32_linear(h, self.fc2)), self.out_norm)

            log_weights = F.log_softmax(_fp32_linear(h, self.weight_logits).float(), dim=-1)
            n = h.shape[0]
            means = self._project_head(self.mean_head, h, embodiment_id).float().view(
                n, self.num_components, self.action_dim
            )
            raw_stds = self._project_head(self.std_head, h, embodiment_id).float().view(
                n, self.num_components, self.action_dim
            )
            stds = torch.clamp(F.softplus(raw_stds) + 1e-3, max=5.0)
            raw_rates = self._project_head(self.rate_head, h, embodiment_id).float().view(
                n, self.num_rate_knots, self.action_dim
            )
            rates = F.softplus(raw_rates) + 1e-4
            return log_weights, means, stds, rates

    @staticmethod
    def _interpolate_rates(
        rates: Tensor,
        query_times: Tensor,
        total_time: float,
    ) -> Tensor:
        """Linearly interpolate rate knots ``[N, H_r, D]`` to physical query times ``[T]``."""
        num_knots = rates.shape[1]
        if num_knots == 1:
            return rates.expand(-1, query_times.shape[0], -1)
        frac = torch.clamp(query_times / max(float(total_time), 1e-12), 0.0, 1.0)
        pos = frac * float(num_knots - 1)
        lo = torch.floor(pos).long().clamp(0, num_knots - 1)
        hi = (lo + 1).clamp(0, num_knots - 1)
        alpha = (pos - lo.float()).view(1, -1, 1)
        return (1.0 - alpha) * rates[:, lo, :] + alpha * rates[:, hi, :]

    def compute_loss(
        self,
        h_start: Tensor,
        target_actions: Tensor,
        pred_actions: Tensor,
        action_mask: Tensor,
        dt_steps: Tensor,
        *,
        total_time: float,
        elapsed_times: Optional[Tensor] = None,
        valid_decision_mask: Optional[Tensor] = None,
        is_perturbed: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute detached masked scale + GMM NLL loss strictly in FP32.

        Args:
            h_start: ``(N, feature_dim)`` vector-field top features at chunk start (detached inside).
            target_actions: ``(N, T, D)`` target trajectory (detached inside).
            pred_actions: ``(N, T, D)`` plain ODE trajectory (detached inside).
            action_mask: ``(N, T, D)`` bool element supervision mask.
            dt_steps: ``(T,)`` physical step durations for each target step.
            total_time: Total physical chunk duration in seconds.
            elapsed_times: Optional ``(T,)`` elapsed physical times for rate interpolation.
            valid_decision_mask: Optional ``(N,)`` bool mask of valid decisions.
            is_perturbed: Optional ``(N,)`` bool mask indicating contractive perturbation.
            embodiment_id: Optional ``(N,)`` long tensor.
        """
        device = h_start.device
        with torch.autocast(device_type=device.type, enabled=False):
            log_weights, means, stds, raw_rates = self._encode_params(h_start, embodiment_id)

            n, t_steps, d_a = pred_actions.shape
            dt_vec = dt_steps.to(device=device, dtype=torch.float32).view(1, t_steps, 1)

            if t_steps == self.num_rate_knots and elapsed_times is None:
                step_rates = raw_rates
            else:
                q_times = (
                    elapsed_times.to(device=device, dtype=torch.float32)
                    if elapsed_times is not None
                    else torch.cumsum(dt_steps.to(device=device, dtype=torch.float32), dim=0)
                )
                step_rates = self._interpolate_rates(raw_rates, q_times, total_time)

            # Cumulative physical-time shift Lambda_m = sum_{i<=m} dt_i * lambda_i.
            cum_scale = torch.cumsum(dt_vec * step_rates, dim=1).clamp_min(1e-4)  # (N, T, D)

            # Strictly stop-gradient residual targets.
            residuals = (target_actions.detach() - pred_actions.detach()).float()
            mask = action_mask.to(device=device, dtype=torch.bool)
            if valid_decision_mask is not None:
                vdm = valid_decision_mask.to(device=device, dtype=torch.bool)
            else:
                vdm = mask.any(dim=(1, 2))

            # Clean-sample filter: prefer unperturbed valid decisions when present.
            if is_perturbed is not None:
                clean_decisions = vdm & (~is_perturbed.to(device=device, dtype=torch.bool))
                use_decisions = clean_decisions if bool(clean_decisions.any().item()) else vdm
            else:
                use_decisions = vdm

            eff_mask = mask & use_decisions[:, None, None]
            dim_mask = eff_mask.any(dim=1)  # (N, D)

            # Scale NLL: 0.5 * (e / Lambda)^2 + log(Lambda).
            safe_e = torch.where(eff_mask, residuals, torch.zeros_like(residuals))
            scale_nll_elem = 0.5 * (safe_e / cum_scale).square() + torch.log(cum_scale)
            scale_nll_masked = torch.where(eff_mask, scale_nll_elem, torch.zeros_like(scale_nll_elem))
            loss_scale = valid_element_mean(scale_nll_masked.sum(), eff_mask.sum())

            # Closed-form optimal direction eps* per valid action channel.
            lam_masked = torch.where(eff_mask, cum_scale, torch.zeros_like(cum_scale))
            num = (lam_masked * safe_e).sum(dim=1)
            den = (lam_masked * lam_masked).sum(dim=1).clamp_min(1e-6)
            eps_star = torch.where(dim_mask, num / den, torch.zeros_like(num)).detach()  # (N, D)

            # Masked GMM log-likelihood strictly over active dimensions.
            diff = eps_star.unsqueeze(1) - means  # (N, K, D)
            log_prob_dim = (
                -0.5 * (diff / stds).square()
                - torch.log(stds)
                - 0.5 * math.log(2.0 * math.pi)
            )
            log_prob_dim = torch.where(
                dim_mask.unsqueeze(1), log_prob_dim, torch.zeros_like(log_prob_dim)
            )
            log_prob_comp = log_weights + log_prob_dim.sum(dim=-1)  # (N, K)
            gmm_nll_per_sample = -torch.logsumexp(log_prob_comp, dim=-1)  # (N,)
            gmm_nll_masked = torch.where(
                use_decisions, gmm_nll_per_sample, torch.zeros_like(gmm_nll_per_sample)
            )
            loss_gmm = valid_element_mean(gmm_nll_masked.sum(), dim_mask.sum())
            return loss_scale + loss_gmm

    def make_velocity_offset_fn(
        self,
        h_start: Tensor,
        *,
        total_time: float,
        mode: str = "component_mean",
        dof_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
    ) -> Optional[Callable[[float], Tensor]]:
        """Sample a mode direction eps and return a continuous-time offset fn ``t -> lambda(t) * eps``."""
        mode_l = str(mode).lower()
        if mode_l == "none":
            return None
        if mode_l not in ("component_mean", "sample"):
            raise ValueError(f"Unsupported diversity_infer_mode: {mode!r}")

        device = h_start.device
        with torch.autocast(device_type=device.type, enabled=False):
            log_weights, means, stds, rates = self._encode_params(h_start, embodiment_id)
            probs = torch.exp(log_weights)
            comp_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (N,)
            batch_idx = torch.arange(h_start.shape[0], device=device)
            chosen_mean = means[batch_idx, comp_idx]
            if mode_l == "component_mean":
                eps = chosen_mean
            else:
                chosen_std = stds[batch_idx, comp_idx]
                eps = chosen_mean + chosen_std * torch.randn_like(chosen_mean)
            if dof_mask is not None:
                dm = dof_mask.to(device=device, dtype=torch.bool)
                eps = torch.where(dm, eps, torch.zeros_like(eps))

            num_knots = rates.shape[1]
            t_total = max(float(total_time), 1e-12)

            def _offset_at(t_phys: float) -> Tensor:
                if num_knots == 1:
                    lam = rates[:, 0, :]
                else:
                    frac = min(max(float(t_phys) / t_total, 0.0), 1.0)
                    pos = frac * float(num_knots - 1)
                    lo = min(int(math.floor(pos)), num_knots - 1)
                    hi = min(lo + 1, num_knots - 1)
                    alpha = pos - float(lo)
                    lam = (1.0 - alpha) * rates[:, lo, :] + alpha * rates[:, hi, :]
                out = lam * eps
                if dof_mask is not None:
                    out = torch.where(dm, out, torch.zeros_like(out))
                return out

            return _offset_at
