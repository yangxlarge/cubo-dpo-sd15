"""Core CUBO-DPO (Form A & Bounded Adaptive-Order CUBO-A) losses and optional float32 ModelEMA.

Exact Rényi-alpha variational upper-bound Diffusion-DPO (zero hard clipping, zero concave terms):
  - Replaces Wallace et al.'s reversed-Jensen ELBO lower bound on losers with the valid single-step
    Rényi-alpha variational upper bound B_alpha(l) (alpha > 1), flipping the illegal concave -||delta_l||^2
    into a strictly convex +(alpha - 1) ||delta_l||^2 penalty;
  - Paired homoscedastic timestep variance scale s_pair = max(0.5 * sg(ref_mse_w + ref_mse_l), ref_floor),
    matching exact DDPM single-step weight w_t(t) and removing s_w != s_l sharpness bias;
  - Two globally strictly convex, C^inf smooth, coercive variants (both supporting 3D/4D/5D tensors):
      1) Form A (v1 / Stabilized v3): constant alpha > 1 with optional 2nd-order chi^2 barrier
         phi_kappa(k) = k + kl_quad * k^2:
             L = (1 / beta) * softplus(-beta * [m_lin - (alpha - 1) * phi_kappa(rel_kl_l)])
                 + lambda_w * (rel_dw + kl_quad * rel_kl_w^2)
      2) CUBO-A (Bounded Adaptive-Order chi^2-CUBO, recommended): smoothly adapts Rényi order
         alpha(delta_l) = 1 + c_max * (1 - atan(r_l) / r_l) in (1, 1 + c_max) (c_max = 1.0 => alpha in (1, 2),
         strictly tighter than canonical chi^2 CUBO everywhere!) via P_{u_0}(k) = c_max * (k - u_0 * atan(k / u_0)):
             L = (1 / beta) * softplus(-beta * [m_lin - P_{u_0}(rel_kl_l)])
                 + lambda_w * (rel_dw + P_{u_0}(rel_kl_w))
         Eliminating early origin KL drag (O(||delta||^6) flatness), bounding heavy-tail outlier stiffness <= c_max,
         safely unlocking ref_floor = 0.01, and removing one hyperparameter relative to v3.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F


def cubo_dpo_loss_and_stats(
    policy: torch.Tensor,
    reference: torch.Tensor,
    noise: torch.Tensor,
    *,
    alpha: float = 1.5,
    beta: float = 50.0,
    lambda_w: float = 0.5,
    ref_floor: float = 0.01,
    kl_quad: float = 0.0,
):
    """Compute CUBO-DPO (Form A) loss and exact per-pair diagnostics in float32.

    Supports both DDPM noise prediction (4D latents ``(2*B, C, H, W)``) and Flow Matching / Rectified Flow
    velocity prediction (e.g., FLUX/SD3 3D packed DiT tokens ``(2*B, L, C)`` or 5D video latents ``(2*B, C, T, H, W)``)
    by passing ``noise = v_target = eps - x_0``.

    Args:
        policy: Predicted noise/velocity tensor of shape ``(2*B, ...)``, stacked as ``[winners, losers]``.
        reference: Frozen reference prediction tensor of shape ``(2*B, ...)``.
        noise: Shared target tensor of shape ``(2*B, ...)`` (Gaussian noise for DDPM, or ``eps - x_0`` for Flow Matching).
        alpha: Rényi-alpha upper-bound order (strictly > 1.0; 2.0 is canonical chi^2 CUBO, 1.5 default).
        beta: Logistic inverse temperature on dimensionless m_cubo (strictly > 0.0).
        lambda_w: Weight on Winner-ELBO manifold anchor rel_dw (>= 0.0; >= 0.5 guarantees zero winner overshoot).
        ref_floor: Numerical floor epsilon_0 on paired timestep variance scale s_pair (> 0.0).
        kl_quad: Optional 2nd-order chi^2 convex KL trust-region coefficient kappa >= 0.0 upgrading
            ``k -> phi_kappa(k) = k + kl_quad * k^2`` (0.0 = canonical Form A; 25.0 = stabilized long-horizon config).

    Returns:
        total_loss: Scalar float32 loss tensor with gradients flowing cleanly into both winner and loser branches.
        metrics: 24-element detached float32 diagnostic vector averaged over the batch.
        pair_stats: Tuple of per-pair detached tensors (m_cubo, drift_w, drift_l) of shape (B,).
    """
    if not (math.isfinite(alpha) and alpha > 1.0):
        raise ValueError(f"CUBO-DPO requires finite alpha > 1.0, got {alpha}")
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"CUBO-DPO requires finite beta > 0.0, got {beta}")
    if not (math.isfinite(lambda_w) and lambda_w >= 0.0):
        raise ValueError(f"CUBO-DPO requires finite lambda_w >= 0.0, got {lambda_w}")
    if not (math.isfinite(ref_floor) and ref_floor > 0.0):
        raise ValueError(f"CUBO-DPO requires finite ref_floor > 0.0, got {ref_floor}")
    if not (math.isfinite(kl_quad) and kl_quad >= 0.0):
        raise ValueError(f"CUBO-DPO requires finite kl_quad >= 0.0, got {kl_quad}")
    if policy.ndim < 2 or policy.shape[0] % 2 != 0:
        raise ValueError(f"Expected policy tensor of shape (2*B, ...), got {tuple(policy.shape)}")

    policy_f = policy.float()
    reference_f = reference.float()
    noise_f = noise.float()
    delta = policy_f - reference_f
    ref_err = reference_f - noise_f
    reduce_dims = tuple(range(1, delta.ndim))

    # Compute exact float32 MSEs & direct inner products to avoid catastrophic cancellation of (policy_mse - ref_mse).
    policy_mse = (policy_f - noise_f).square().mean(dim=reduce_dims)
    ref_mse = ref_err.square().mean(dim=reduce_dims)
    kl_mse = delta.square().mean(dim=reduce_dims)
    lin_err = 2.0 * (delta * ref_err).mean(dim=reduce_dims)
    drift = lin_err + kl_mse

    lin_w, lin_l = lin_err.chunk(2)
    drift_w, drift_l = drift.chunk(2)
    kl_w, kl_l = kl_mse.chunk(2)
    pol_w, pol_l = policy_mse.detach().chunk(2)
    ref_w, ref_l = ref_mse.detach().chunk(2)

    # Paired homoscedastic timestep variance scale s_pair = max(0.5 * sg(ref_mse_w + ref_mse_l), ref_floor).
    s_pair = (0.5 * (ref_w + ref_l)).clamp_min(ref_floor)

    m_lin = (lin_l - lin_w) / s_pair
    rel_kl_w = kl_w / s_pair
    rel_kl_l = kl_l / s_pair
    rel_dw = drift_w / s_pair
    rel_dl = drift_l / s_pair

    # Smooth convex 2nd-order chi^2 KL barrier: phi_kappa(k) = k + kl_quad * k^2 (phi'(k) = 1 + 2*kl_quad*k >= 1).
    # At kl_quad=0 this is bit-for-bit identical to canonical Form A; for kl_quad>0 it remains C^inf smooth,
    # globally strictly convex, and strictly valid as variational upper/lower bounds while braking high-KL memorization.
    phi_kl_l = rel_kl_l + kl_quad * rel_kl_l.square() if kl_quad > 0.0 else rel_kl_l
    quad_penalty_vec = (alpha - 1.0) * phi_kl_l
    m_cubo = m_lin - quad_penalty_vec

    # C^inf smooth Rényi-alpha CUBO logistic loss + Winner-ELBO manifold anchor (-lambda_w * B_{0+}(w)).
    pref_loss_vec = F.softplus(-beta * m_cubo) / beta
    win_anchor_vec = rel_dw + kl_quad * rel_kl_w.square() if kl_quad > 0.0 else rel_dw
    win_loss_vec = lambda_w * win_anchor_vec

    pref_loss = pref_loss_vec.mean()
    win_loss = win_loss_vec.mean()
    total_loss = pref_loss + win_loss

    with torch.no_grad():
        raw_rel_margin = rel_dl.detach() - rel_dw.detach()
        raw_implicit_acc = (raw_rel_margin > 0).float().mean()
        cubo_acc = (m_cubo.detach() > 0).float().mean()
        p_weight = torch.sigmoid(-beta * m_cubo.detach())
        eff_cw = 1.0 + 2.0 * kl_quad * rel_kl_w.detach()
        eff_cl = 1.0 + 2.0 * kl_quad * rel_kl_l.detach()

        metrics = torch.stack((
            total_loss.detach(),
            pref_loss.detach(),
            win_loss.detach(),
            raw_implicit_acc,
            cubo_acc,
            pol_w.mean(),
            pol_l.mean(),
            ref_w.mean(),
            ref_l.mean(),
            kl_w.detach().mean(),
            kl_l.detach().mean(),
            drift_w.detach().mean(),
            drift_l.detach().mean(),
            rel_dw.detach().mean(),
            rel_dl.detach().mean(),
            rel_kl_w.detach().mean(),
            rel_kl_l.detach().mean(),
            m_lin.detach().mean(),
            quad_penalty_vec.detach().mean(),
            m_cubo.detach().mean(),
            p_weight.mean(),
            s_pair.mean(),
            eff_cw.mean(),
            eff_cl.mean(),
        ))
        pair_stats = (m_cubo.detach(), drift_w.detach(), drift_l.detach())
    return total_loss, metrics, pair_stats


def atan_cubo_barrier(k: torch.Tensor, u0: float, c_max: float = 1.0) -> torch.Tensor:
    """Evaluate P_{u_0}(k) = c_max * (k - u_0 * atan(k / u_0)) with <1e-5 float32 precision for all k >= 0.

    Uses a clamped 5-term Taylor polynomial for r = k / u_0 < 0.25 to eliminate catastrophic cancellation
    near k = 0 in both forward value and autograd backward derivative, while clamping `r_small` prevents
    polynomial overflow (0 * inf -> NaN) inside `torch.where` for arbitrarily large k.
    """
    r = k / u0
    r_small = r.clamp_max(0.25)
    r2_s = r_small * r_small
    series = u0 * (r_small * r2_s) * (
        (1.0 / 3.0) - r2_s * ((1.0 / 5.0) - r2_s * ((1.0 / 7.0) - r2_s * ((1.0 / 9.0) - r2_s * (1.0 / 11.0))))
    )
    direct = k - u0 * torch.atan(r)
    return c_max * torch.where(r < 0.25, series, direct)


def cubo_a_loss_and_stats(
    policy: torch.Tensor,
    reference: torch.Tensor,
    noise: torch.Tensor,
    *,
    u0: float = 0.015,
    c_max: float = 1.0,
    beta: float = 70.0,
    lambda_w: float = 0.5,
    ref_floor: float = 0.01,
):
    """Compute CUBO-A (Bounded Adaptive-Order chi^2 Rényi CUBO-DPO) loss and 25-element diagnostics in float32.

    Supports 4D DDPM latents ``(2*B, C, H, W)``, 3D packed DiT Flow-Matching tokens ``(2*B, L, C)``,
    and 5D video latents ``(2*B, C, T, H, W)`` by passing ``noise = v_target = eps - x_0``.
    """
    if not (math.isfinite(u0) and u0 > 0.0):
        raise ValueError(f"CUBO-A requires finite u0 > 0.0, got {u0}")
    if not (math.isfinite(c_max) and c_max > 0.0):
        raise ValueError(f"CUBO-A requires finite c_max > 0.0, got {c_max}")
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"CUBO-A requires finite beta > 0.0, got {beta}")
    if not (math.isfinite(lambda_w) and lambda_w >= 0.0):
        raise ValueError(f"CUBO-A requires finite lambda_w >= 0.0, got {lambda_w}")
    if not (math.isfinite(ref_floor) and ref_floor > 0.0):
        raise ValueError(f"CUBO-A requires finite ref_floor > 0.0, got {ref_floor}")
    if policy.ndim < 2 or policy.shape[0] % 2 != 0:
        raise ValueError(f"Expected policy tensor of shape (2*B, ...), got {tuple(policy.shape)}")

    policy_f = policy.float()
    reference_f = reference.float()
    noise_f = noise.float()
    delta = policy_f - reference_f
    ref_err = reference_f - noise_f
    reduce_dims = tuple(range(1, delta.ndim))

    policy_mse = (policy_f - noise_f).square().mean(dim=reduce_dims)
    ref_mse = ref_err.square().mean(dim=reduce_dims)
    kl_mse = delta.square().mean(dim=reduce_dims)
    lin_err = 2.0 * (delta * ref_err).mean(dim=reduce_dims)
    drift = lin_err + kl_mse

    lin_w, lin_l = lin_err.chunk(2)
    drift_w, drift_l = drift.chunk(2)
    kl_w, kl_l = kl_mse.chunk(2)
    pol_w, pol_l = policy_mse.detach().chunk(2)
    ref_w, ref_l = ref_mse.detach().chunk(2)

    s_pair = (0.5 * (ref_w + ref_l)).clamp_min(ref_floor)

    m_lin = (lin_l - lin_w) / s_pair
    rel_kl_w = kl_w / s_pair
    rel_kl_l = kl_l / s_pair
    rel_dw = drift_w / s_pair
    rel_dl = drift_l / s_pair

    pen_l = atan_cubo_barrier(rel_kl_l, u0=u0, c_max=c_max)
    pen_w = atan_cubo_barrier(rel_kl_w, u0=u0, c_max=c_max)
    m_cubo = m_lin - pen_l

    pref_loss_vec = F.softplus(-beta * m_cubo) / beta
    win_loss_vec = lambda_w * (rel_dw + pen_w)

    pref_loss = pref_loss_vec.mean()
    win_loss = win_loss_vec.mean()
    total_loss = pref_loss + win_loss

    with torch.no_grad():
        raw_rel_margin = rel_dl.detach() - rel_dw.detach()
        raw_implicit_acc = (raw_rel_margin > 0).float().mean()
        cubo_acc = (m_cubo.detach() > 0).float().mean()
        p_weight = torch.sigmoid(-beta * m_cubo.detach())
        rw2 = (rel_kl_w.detach() / u0).square()
        rl2 = (rel_kl_l.detach() / u0).square()
        eff_cw = 1.0 + c_max * (rw2 / (1.0 + rw2))
        eff_cl = c_max * (rl2 / (1.0 + rl2))
        alpha_eff = 1.0 + torch.where(
            rel_kl_l.detach() > 1e-12,
            pen_l.detach() / rel_kl_l.detach().clamp_min(1e-12),
            torch.zeros_like(rel_kl_l),
        )

        metrics = torch.stack((
            total_loss.detach(),
            pref_loss.detach(),
            win_loss.detach(),
            raw_implicit_acc,
            cubo_acc,
            pol_w.mean(),
            pol_l.mean(),
            ref_w.mean(),
            ref_l.mean(),
            kl_w.detach().mean(),
            kl_l.detach().mean(),
            drift_w.detach().mean(),
            drift_l.detach().mean(),
            rel_dw.detach().mean(),
            rel_dl.detach().mean(),
            rel_kl_w.detach().mean(),
            rel_kl_l.detach().mean(),
            m_lin.detach().mean(),
            pen_l.detach().mean(),
            m_cubo.detach().mean(),
            p_weight.mean(),
            s_pair.mean(),
            eff_cw.mean(),
            eff_cl.mean(),
            alpha_eff.mean(),
        ))
        pair_stats = (m_cubo.detach(), drift_w.detach(), drift_l.detach())
    return total_loss, metrics, pair_stats


class ModelEMA:
    """Optional float32 EMA shadow copy of U-Net parameters (rank-0 only; zero DDP overhead)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995, warmup: bool = True):
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> float:
        self.updates += 1
        d = self.effective_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=one_minus_d)
        return d

    @contextmanager
    def apply_to(self, model: torch.nn.Module):
        """Temporarily load EMA weights into `model`, restoring live weights cleanly on exit."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
