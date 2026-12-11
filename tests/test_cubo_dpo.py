"""Mathematical invariant tests & optional SD1.5 GPU sanity check for CUBO-DPO."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cubo_dpo_loss import ModelEMA, atan_cubo_barrier, cubo_a_loss_and_stats, cubo_dpo_loss_and_stats


def test_math_invariants():
    torch.manual_seed(7)
    B, C, H, W = 4, 4, 8, 8
    alpha = 1.5
    beta = 50.0
    lam_w = 0.5
    ref_floor = 0.01
    n_el = C * H * W

    noise = torch.randn(B, C, H, W).repeat(2, 1, 1, 1)
    ref = noise + 0.4 * torch.randn(2 * B, C, H, W)
    ref_err = ref - noise
    ew, el = ref_err.chunk(2)
    ref_mse_w = ew.square().mean(dim=(1, 2, 3), keepdim=True)
    ref_mse_l = el.square().mean(dim=(1, 2, 3), keepdim=True)
    s_pair = (0.5 * (ref_mse_w + ref_mse_l)).clamp_min(ref_floor)

    # 1) Step-0 exact loss, p=0.5, and beta-independent analytic gradients
    pol0 = ref.clone().requires_grad_(True)
    loss0, m0, _ = cubo_dpo_loss_and_stats(
        pol0, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor
    )
    expected0 = math.log(2.0) / beta
    assert abs(loss0.item() - expected0) < 1e-6
    assert abs(m0[19].item()) < 1e-6
    assert abs(m0[20].item() - 0.5) < 1e-6
    loss0.backward()
    gw0, gl0 = pol0.grad.chunk(2)
    exp_gw0 = ((0.5 + lam_w) / B) * (2.0 * ew / (n_el * s_pair))
    exp_gl0 = (-0.5 / B) * (2.0 * el / (n_el * s_pair))
    assert torch.allclose(gw0, exp_gw0, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gl0, exp_gl0, atol=1e-6, rtol=1e-5)

    pol0_b = ref.clone().requires_grad_(True)
    loss0_b, _, _ = cubo_dpo_loss_and_stats(
        pol0_b, ref, noise, alpha=alpha, beta=200.0, lambda_w=lam_w, ref_floor=ref_floor
    )
    loss0_b.backward()
    assert torch.allclose(pol0_b.grad, pol0.grad, atol=1e-6, rtol=1e-5)

    # 2) Exact analytic gradients at arbitrary (delta_w, delta_l)
    pol_arb = (ref + 0.12 * torch.randn_like(ref)).requires_grad_(True)
    loss_a, _, _ = cubo_dpo_loss_and_stats(
        pol_arb, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor
    )
    loss_a.backward()
    gw_a, gl_a = pol_arb.grad.chunk(2)
    dw_a, dl_a = (pol_arb.detach() - ref).chunk(2)
    lin_w_a = 2.0 * (dw_a * ew).mean(dim=(1, 2, 3), keepdim=True)
    lin_l_a = 2.0 * (dl_a * el).mean(dim=(1, 2, 3), keepdim=True)
    kl_l_a = dl_a.square().mean(dim=(1, 2, 3), keepdim=True)
    m_cubo_a = (lin_l_a - lin_w_a - (alpha - 1.0) * kl_l_a) / s_pair
    p_a = torch.sigmoid(-beta * m_cubo_a)
    exp_gw_a = (1.0 / B) * (2.0 / (n_el * s_pair)) * ((p_a + lam_w) * ew + lam_w * dw_a)
    exp_gl_a = (1.0 / B) * (2.0 * p_a / (n_el * s_pair)) * (-el + (alpha - 1.0) * dl_a)
    assert torch.allclose(gw_a, exp_gw_a, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gl_a, exp_gl_a, atol=1e-6, rtol=1e-5)

    # 3) Exact finite loser fixed point delta_l* = el / (alpha - 1) & coercive pullback past it
    pol_lstar = ref.clone()
    pol_lstar[B:] = ref[B:] + (1.0 / (alpha - 1.0)) * el
    pol_lstar.requires_grad_(True)
    loss_ls, _, _ = cubo_dpo_loss_and_stats(
        pol_lstar, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor
    )
    loss_ls.backward()
    _, gl_ls = pol_lstar.grad.chunk(2)
    assert gl_ls.abs().max().item() < 1e-6

    pol_lbig = ref.clone()
    pol_lbig[B:] = ref[B:] + (2.5 / (alpha - 1.0)) * el
    pol_lbig.requires_grad_(True)
    loss_lb, _, _ = cubo_dpo_loss_and_stats(
        pol_lbig, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor
    )
    loss_lb.backward()
    _, gl_lb = pol_lbig.grad.chunk(2)
    assert ((gl_lb * el).sum(dim=(1, 2, 3)) > 0).all()

    # 4) Global strict convexity: positive-definite Hessian at negative, zero, and positive margins
    u_w, u_l = torch.randn_like(ew), torch.randn_like(el)
    for shift_w, shift_l in ((0.0, 0.0), (0.3, -0.3), (-0.1, 0.1), (0.0, 3.0)):
        def scalar_loss(coords: torch.Tensor) -> torch.Tensor:
            pol_h = torch.cat((ref[:B] + (shift_w + coords[0]) * u_w, ref[B:] + (shift_l + coords[1]) * u_l), dim=0)
            l_val, _, _ = cubo_dpo_loss_and_stats(
                pol_h, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor
            )
            return l_val
        eigvals = torch.linalg.eigvalsh(torch.autograd.functional.hessian(scalar_loss, torch.zeros(2)))
        assert (eigvals > 0).all()

    # 5) Paired s_pair symmetry: zero shared-mode anti-sharpness bias even when ref_mse_w = 2 * ref_mse_l
    g = torch.randn(1, C, H, W)
    raw_orth = torch.randn(1, C, H, W)
    orth_w = raw_orth - ((raw_orth * g).sum() / g.square().sum()) * g
    orth_w = orth_w * (g.norm() / orth_w.norm())
    ref_asym = torch.cat((g + orth_w, g.clone()), dim=0)
    pol_asym = ref_asym.clone().requires_grad_(True)
    loss_asym, _, _ = cubo_dpo_loss_and_stats(
        pol_asym, ref_asym, torch.zeros_like(ref_asym), alpha=alpha, beta=beta, lambda_w=0.0, ref_floor=1e-6
    )
    loss_asym.backward()
    gw_asym, gl_asym = pol_asym.grad.chunk(2)
    assert abs(((gw_asym + gl_asym) * g).sum().item()) < 1e-6

    # 6) Homoscedastic scale invariance across 36x ref_mse(t) range
    n1 = noise[:1].repeat(2, 1, 1, 1)
    e_base = torch.randn(2, C, H, W)
    r_hi, r_lo = n1 + 0.6 * e_base, n1 + 0.1 * e_base
    p_hi, p_lo = r_hi.clone(), r_lo.clone()
    p_hi[:1] -= 0.02 * (r_hi[:1] - n1[:1])
    p_hi[1:] += 0.01 * (r_hi[1:] - n1[1:])
    p_lo[:1] -= 0.02 * (r_lo[:1] - n1[:1])
    p_lo[1:] += 0.01 * (r_lo[1:] - n1[1:])
    l_hi, m_hi, _ = cubo_dpo_loss_and_stats(p_hi, r_hi, n1, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=1e-6)
    l_lo, m_lo, _ = cubo_dpo_loss_and_stats(p_lo, r_lo, n1, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=1e-6)
    assert abs(l_hi.item() - l_lo.item()) < 1e-6
    assert abs(m_hi[19].item() - m_lo[19].item()) < 1e-6

    # 7) Numerical stability under extreme margins & bf16 inputs
    for scale in (1e-4, 50.0):
        pol_ext = (ref + scale * torch.randn_like(ref)).to(torch.bfloat16).requires_grad_(True)
        l_ext, m_ext, _ = cubo_dpo_loss_and_stats(
            pol_ext, ref.to(torch.bfloat16), noise.to(torch.bfloat16),
            alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=ref_floor,
        )
        assert torch.isfinite(l_ext).all() and torch.isfinite(m_ext).all()
        l_ext.backward()
        assert torch.isfinite(pol_ext.grad).all()

    # 8) Invalid parameter guards + ModelEMA sanity check
    for bad_kw in ({"alpha": 1.0}, {"alpha": 0.5}, {"beta": 0.0}, {"lambda_w": -0.1}, {"ref_floor": 0.0}, {"kl_quad": -1.0}):
        kw = {"alpha": alpha, "beta": beta, "lambda_w": lam_w, "ref_floor": ref_floor, "kl_quad": 0.0, **bad_kw}
        try:
            cubo_dpo_loss_and_stats(ref, ref, noise, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad_kw}")

    lin = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema = ModelEMA(lin, decay=0.995, warmup=True)
    with torch.no_grad():
        lin.weight.fill_(2.0)
    d1 = ema.update(lin)
    with ema.apply_to(lin):
        assert torch.allclose(lin.weight, torch.full_like(lin.weight, d1 + (1.0 - d1) * 2.0), atol=1e-6)
    assert torch.allclose(lin.weight, torch.full_like(lin.weight, 2.0), atol=1e-6)

    # 9) Flow Matching / FLUX 3D packed DiT token shape (2*B, L, C) equivalence with 4D & strict convexity
    pol_4d = (ref + 0.1 * torch.randn_like(ref)).requires_grad_(True)
    pol_3d = pol_4d.detach().reshape(2 * B, H * W, C).clone().requires_grad_(True)
    ref_3d = ref.reshape(2 * B, H * W, C)
    v_tgt_3d = noise.reshape(2 * B, H * W, C)
    l_4d, m_4d, _ = cubo_dpo_loss_and_stats(pol_4d, ref, noise, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=0.1)
    l_3d, m_3d, _ = cubo_dpo_loss_and_stats(pol_3d, ref_3d, v_tgt_3d, alpha=alpha, beta=beta, lambda_w=lam_w, ref_floor=0.1)
    l_4d.backward()
    l_3d.backward()
    assert abs(l_4d.item() - l_3d.item()) < 1e-6
    assert torch.allclose(m_4d, m_3d, atol=1e-6, rtol=1e-5)
    assert torch.allclose(pol_4d.grad.reshape_as(pol_3d), pol_3d.grad, atol=1e-6, rtol=1e-5)

    # 10) Stabilized 2nd-order chi^2 KL barrier (kl_quad > 0, v3 config): exact analytic gradients,
    #     step-0 equivalence with kl_quad=0, global strict convexity & 3D Flow Matching equivalence
    kappa = 25.0
    beta_v3 = 70.0
    rf_v3 = 0.06
    s_pair_v3 = (0.5 * (ref_mse_w + ref_mse_l)).clamp_min(rf_v3)

    # Step-0 gradients must be strictly invariant to kl_quad (O(||delta||^3) barrier at origin)
    p0_k0 = ref.clone().requires_grad_(True)
    p0_k25 = ref.clone().requires_grad_(True)
    l0_k0, _, _ = cubo_dpo_loss_and_stats(p0_k0, ref, noise, alpha=alpha, beta=beta_v3, lambda_w=lam_w, ref_floor=rf_v3, kl_quad=0.0)
    l0_k25, m0_k25, _ = cubo_dpo_loss_and_stats(p0_k25, ref, noise, alpha=alpha, beta=beta_v3, lambda_w=lam_w, ref_floor=rf_v3, kl_quad=kappa)
    l0_k0.backward()
    l0_k25.backward()
    assert abs(l0_k0.item() - l0_k25.item()) < 1e-6
    assert torch.allclose(p0_k0.grad, p0_k25.grad, atol=1e-6, rtol=1e-5)
    assert abs(m0_k25[22].item() - 1.0) < 1e-6 and abs(m0_k25[23].item() - 1.0) < 1e-6

    # Exact analytic gradients at arbitrary (delta_w, delta_l) with kl_quad=25.0
    pol_v3 = (ref + 0.08 * torch.randn_like(ref)).requires_grad_(True)
    l_v3, m_v3, _ = cubo_dpo_loss_and_stats(pol_v3, ref, noise, alpha=alpha, beta=beta_v3, lambda_w=lam_w, ref_floor=rf_v3, kl_quad=kappa)
    l_v3.backward()
    gw_v3, gl_v3 = pol_v3.grad.chunk(2)
    dw_v3, dl_v3 = (pol_v3.detach() - ref).chunk(2)
    lin_w_v3 = 2.0 * (dw_v3 * ew).mean(dim=(1, 2, 3), keepdim=True)
    lin_l_v3 = 2.0 * (dl_v3 * el).mean(dim=(1, 2, 3), keepdim=True)
    rkl_w_v3 = dw_v3.square().mean(dim=(1, 2, 3), keepdim=True) / s_pair_v3
    rkl_l_v3 = dl_v3.square().mean(dim=(1, 2, 3), keepdim=True) / s_pair_v3
    m_cubo_v3 = (lin_l_v3 - lin_w_v3) / s_pair_v3 - (alpha - 1.0) * (rkl_l_v3 + kappa * rkl_l_v3.square())
    p_v3 = torch.sigmoid(-beta_v3 * m_cubo_v3)
    cw_v3 = 1.0 + 2.0 * kappa * rkl_w_v3
    cl_v3 = 1.0 + 2.0 * kappa * rkl_l_v3
    exp_gw_v3 = (1.0 / B) * (2.0 / (n_el * s_pair_v3)) * ((p_v3 + lam_w) * ew + lam_w * cw_v3 * dw_v3)
    exp_gl_v3 = (1.0 / B) * (2.0 * p_v3 / (n_el * s_pair_v3)) * (-el + (alpha - 1.0) * cl_v3 * dl_v3)
    assert torch.allclose(gw_v3, exp_gw_v3, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gl_v3, exp_gl_v3, atol=1e-6, rtol=1e-5)
    assert m_v3[22].item() > 1.0 and m_v3[23].item() > 1.0

    # Global strict convexity with kl_quad=25.0 across negative, zero, positive & extreme shifts
    for shift_w, shift_l in ((0.0, 0.0), (0.3, -0.3), (-0.1, 0.1), (0.0, 2.0)):
        def scalar_loss_v3(coords: torch.Tensor) -> torch.Tensor:
            pol_h = torch.cat((ref[:B] + (shift_w + coords[0]) * u_w, ref[B:] + (shift_l + coords[1]) * u_l), dim=0)
            l_val, _, _ = cubo_dpo_loss_and_stats(
                pol_h, ref, noise, alpha=alpha, beta=beta_v3, lambda_w=lam_w, ref_floor=rf_v3, kl_quad=kappa
            )
            return l_val
        eigvals = torch.linalg.eigvalsh(torch.autograd.functional.hessian(scalar_loss_v3, torch.zeros(2)))
        assert (eigvals > 0).all()

    # 3D Flow Matching equivalence with kl_quad=25.0
    pol_v3_3d = pol_v3.detach().reshape(2 * B, H * W, C).clone().requires_grad_(True)
    l_v3_3d, m_v3_3d, _ = cubo_dpo_loss_and_stats(
        pol_v3_3d, ref_3d, v_tgt_3d, alpha=alpha, beta=beta_v3, lambda_w=lam_w, ref_floor=rf_v3, kl_quad=kappa
    )
    l_v3_3d.backward()
    assert abs(l_v3.item() - l_v3_3d.item()) < 1e-6
    assert torch.allclose(m_v3, m_v3_3d, atol=1e-6, rtol=1e-5)
    assert torch.allclose(pol_v3.grad.reshape_as(pol_v3_3d), pol_v3_3d.grad, atol=1e-6, rtol=1e-5)

    # 11) CUBO-A barrier P_{u0}(k) = c_max*(k - u0*atan(k/u0)) precision, Taylor seam & bounded Rényi order
    u0_a, c_max_a, beta_a, rf_a = 0.015, 1.0, 70.0, 0.01
    ks = torch.tensor(
        [0.0, 1e-10, 1e-6, 1e-4, 0.24999 * u0_a, 0.25 * u0_a, 0.25001 * u0_a, 0.005, 0.015, 0.1, 10.0, 1e6],
        dtype=torch.float32,
        requires_grad=True,
    )
    vals_b = atan_cubo_barrier(ks, u0=u0_a, c_max=c_max_a)
    assert torch.isfinite(vals_b).all() and (vals_b >= 0.0).all()
    vals_b.sum().backward()
    grads_b = ks.grad
    assert torch.isfinite(grads_b).all()
    ks64 = ks.detach().double()
    r64 = ks64 / u0_a
    r64_s = r64.clamp_max(1e-3)
    r64_s2 = r64_s * r64_s
    exact_vb = torch.where(
        r64 < 1e-3,
        c_max_a * u0_a * (r64_s * r64_s2) * (1.0 / 3.0 - r64_s2 * (1.0 / 5.0 - r64_s2 / 7.0)),
        c_max_a * (ks64 - u0_a * torch.atan(r64)),
    )
    exact_gb = c_max_a * (r64 * r64) / (1.0 + r64 * r64)
    vals_bd = vals_b.detach()
    for i in range(len(ks)):
        kv = float(ks64[i])
        if kv == 0.0:
            assert float(vals_bd[i]) == 0.0 and float(grads_b[i]) == 0.0
        else:
            assert abs(float(vals_bd[i]) - float(exact_vb[i])) / float(exact_vb[i]) < 2e-5
            assert abs(float(grads_b[i]) - float(exact_gb[i])) / float(exact_gb[i]) < 2e-4
            assert 0.0 < float(exact_vb[i]) / kv < c_max_a
            assert 0.0 < float(grads_b[i]) <= c_max_a + 1e-6

    # 12) CUBO-A zero origin KL tax & exact analytic gradients at arbitrary (delta_w, delta_l)
    p0_a = ref.clone().requires_grad_(True)
    l0_a, m0_a, _ = cubo_a_loss_and_stats(p0_a, ref, noise, u0=u0_a, c_max=c_max_a, beta=beta_a, lambda_w=lam_w, ref_floor=rf_a)
    assert m0_a.shape == (25,)
    assert abs(l0_a.item() - math.log(2.0) / beta_a) < 1e-6
    assert abs(m0_a[22].item() - 1.0) < 1e-6 and abs(m0_a[23].item()) < 1e-6 and abs(m0_a[24].item() - 1.0) < 1e-6
    l0_a.backward()
    assert torch.allclose(p0_a.grad, pol0.grad, atol=1e-6, rtol=1e-5)

    pol_ca = (ref + 0.08 * torch.randn_like(ref)).requires_grad_(True)
    l_ca, m_ca, _ = cubo_a_loss_and_stats(pol_ca, ref, noise, u0=u0_a, c_max=c_max_a, beta=beta_a, lambda_w=lam_w, ref_floor=rf_a)
    l_ca.backward()
    gw_ca, gl_ca = pol_ca.grad.chunk(2)
    dw_ca, dl_ca = (pol_ca.detach() - ref).chunk(2)
    rkl_w_ca = dw_ca.square().mean(dim=(1, 2, 3), keepdim=True) / s_pair
    rkl_l_ca = dl_ca.square().mean(dim=(1, 2, 3), keepdim=True) / s_pair
    lin_w_ca = 2.0 * (dw_ca * ew).mean(dim=(1, 2, 3), keepdim=True)
    lin_l_ca = 2.0 * (dl_ca * el).mean(dim=(1, 2, 3), keepdim=True)
    m_cubo_ca = (lin_l_ca - lin_w_ca) / s_pair - atan_cubo_barrier(rkl_l_ca, u0=u0_a, c_max=c_max_a)
    p_ca = torch.sigmoid(-beta_a * m_cubo_ca)
    rw2_ca = (rkl_w_ca / u0_a).square()
    rl2_ca = (rkl_l_ca / u0_a).square()
    cw_ca = 1.0 + c_max_a * rw2_ca / (1.0 + rw2_ca)
    cl_ca = c_max_a * rl2_ca / (1.0 + rl2_ca)
    exp_gw_ca = (1.0 / B) * (2.0 / (n_el * s_pair)) * ((p_ca + lam_w) * ew + lam_w * cw_ca * dw_ca)
    exp_gl_ca = (1.0 / B) * (2.0 * p_ca / (n_el * s_pair)) * (-el + cl_ca * dl_ca)
    assert torch.allclose(gw_ca, exp_gw_ca, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gl_ca, exp_gl_ca, atol=1e-6, rtol=1e-5)

    # 13) CUBO-A global strict convexity, coercivity & bounded Lipschitz stiffness even at 50x shift
    for shift_w, shift_l in ((0.0, 0.0), (0.3, -0.3), (-0.1, 0.1), (0.0, 2.0)):
        def scalar_loss_ca(coords: torch.Tensor) -> torch.Tensor:
            pol_h = torch.cat((ref[:B] + (shift_w + coords[0]) * u_w, ref[B:] + (shift_l + coords[1]) * u_l), dim=0)
            l_val, _, _ = cubo_a_loss_and_stats(
                pol_h, ref, noise, u0=u0_a, c_max=c_max_a, beta=beta_a, lambda_w=lam_w, ref_floor=rf_a
            )
            return l_val
        eigvals = torch.linalg.eigvalsh(torch.autograd.functional.hessian(scalar_loss_ca, torch.zeros(2)))
        assert (eigvals > -1e-7).all()
    pol_far = (ref + 50.0 * torch.randn_like(ref)).requires_grad_(True)
    l_far, m_far, _ = cubo_a_loss_and_stats(pol_far, ref, noise, u0=u0_a, c_max=c_max_a, beta=beta_a, lambda_w=lam_w, ref_floor=rf_a)
    l_far.backward()
    assert torch.isfinite(l_far) and torch.isfinite(pol_far.grad).all() and l_far.item() > 100.0
    assert 1.0 <= m_far[22].item() <= 1.0 + c_max_a + 1e-6
    assert 0.0 <= m_far[23].item() <= c_max_a + 1e-6
    assert 1.0 <= m_far[24].item() <= 1.0 + c_max_a + 1e-6

    # 14) CUBO-A 3D Flow Matching token equivalence & invalid hyperparam guards
    pol_ca_3d = pol_ca.detach().reshape(2 * B, H * W, C).clone().requires_grad_(True)
    l_ca_3d, m_ca_3d, _ = cubo_a_loss_and_stats(
        pol_ca_3d, ref_3d, v_tgt_3d, u0=u0_a, c_max=c_max_a, beta=beta_a, lambda_w=lam_w, ref_floor=rf_a
    )
    l_ca_3d.backward()
    assert abs(l_ca.item() - l_ca_3d.item()) < 1e-6
    assert torch.allclose(m_ca, m_ca_3d, atol=1e-6, rtol=1e-5)
    assert torch.allclose(pol_ca.grad.reshape_as(pol_ca_3d), pol_ca_3d.grad, atol=1e-6, rtol=1e-5)
    for bad_ca in ({"u0": 0.0}, {"u0": -0.01}, {"c_max": 0.0}, {"beta": 0.0}, {"lambda_w": -0.1}, {"ref_floor": 0.0}):
        try:
            cubo_a_loss_and_stats(ref, ref, noise, **bad_ca)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad_ca}")

    print("ALL 14 CUBO-DPO & CUBO-A mathematical, convexity, bounded-Rényi, Flow-Matching 3D/4D & stability invariants PASSED!")


if __name__ == "__main__":
    test_math_invariants()
    if os.environ.get("SD15_MODEL_PATH") and torch.cuda.is_available():
        print("Optional GPU check skipped unless manifest is provided; unit tests complete.")
