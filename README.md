# CUBO-DPO & CUBO-A: Exact Rényi-$\alpha$ Variational Upper-Bound Diffusion-DPO

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone PyTorch / Diffusers implementation of **CUBO-DPO (Form A)** and **CUBO-A (Bounded Adaptive-Order $\chi^2$-CUBO)** — globally strictly convex, $C^\infty$-smooth, zero-hard-clipping Diffusion-DPO objectives for offline pairwise preference alignment of Stable Diffusion 1.5 (without any external reward model).

---

## 1. Motivation & Core Methods

In trajectory/marginal Diffusion-DPO, the ideal preference loss
$$-\log \sigma\!\left(\beta \log \frac{p_\theta(x_0^w)}{p_{\mathrm{ref}}(x_0^w)} - \beta \log \frac{p_\theta(x_0^l)}{p_{\mathrm{ref}}(x_0^l)}\right)$$
is **monotonically decreasing** in the margin. Constructing a valid variational **upper bound** therefore requires a **lower bound** on the winner log-ratio and an **upper bound** on the loser log-ratio.

For a single Gaussian reverse-diffusion transition $r_t = \frac{p_\theta(x_{t-1}|x_t)}{p_{\mathrm{ref}}(x_{t-1}|x_t)}$ under the forward posterior $q(x_{t-1}|x_t, x_0)$, the Rényi-$\alpha$ variational family admits an exact closed form ($\delta = \epsilon_\theta - \epsilon_{\mathrm{ref}}$, $e = \epsilon_{\mathrm{ref}} - \epsilon$):

$$\mathcal{B}_\alpha(x_t, x_0) = \frac{1}{\alpha}\log \mathbb{E}_q\!\left[r_t^\alpha\right] = -\frac{w_t}{2}\Big(2\langle \delta, e\rangle - (\alpha - 1)\|\delta\|^2\Big)$$

- **Original Diffusion-DPO (Wallace et al.)** applies the ELBO lower bound $\mathcal{B}_{0^+}$ to **both** winners and losers, reversing Jensen's inequality on the loser branch and introducing an illegal concave term $-\|\delta_l\|^2$ that rewards exploiting the variational gap $D_{\mathrm{KL}}(q \| p_\theta)$ until the loser MSE explodes.
- **CUBO-DPO (Form A, v1 / Stabilized v3)** replaces the loser bound with the valid constant-order Rényi-$\alpha$ ($\alpha > 1$) upper bound $\mathcal{B}_\alpha(l)$, paired with a homoscedastic timestep scale $s_{\mathrm{pair}}$ and a Winner-ELBO manifold anchor $\lambda_w \tilde{\Delta}_w = -\lambda_w \mathcal{B}_{0^+}(w)$:

$$s_{\mathrm{pair}} = \max\!\left(\tfrac{1}{2}\operatorname{sg}\!\big(\|e_w\|^2 + \|e_l\|^2\big),\ \epsilon_0\right), \qquad \tilde{m}_{\mathrm{lin}} = \frac{2\langle \delta_l, e_l\rangle - 2\langle \delta_w, e_w\rangle}{s_{\mathrm{pair}}}, \qquad \widetilde{\mathrm{KL}} = \frac{\|\delta\|^2}{s_{\mathrm{pair}}}$$

$$\tilde{m}_{\mathrm{CUBO}} = \tilde{m}_{\mathrm{lin}} - (\alpha - 1)\,\phi_\kappa(\widetilde{\mathrm{KL}}_l), \qquad \mathcal{L}_{\mathrm{CUBO\text{-}DPO}} = \frac{1}{\beta}\operatorname{softplus}\!\big(-\beta \tilde{m}_{\mathrm{CUBO}}\big) + \lambda_w\!\left(\frac{2\langle \delta_w, e_w\rangle}{s_{\mathrm{pair}}} + \phi_\kappa(\widetilde{\mathrm{KL}}_w)\right)$$
where $\phi_\kappa(k) = k + \kappa k^2$ ($\kappa = 0$ gives canonical **v1**; $\kappa = 25, \epsilon_0 = 0.06, \beta = 70$ gives **Stabilized v3**).

### 1.1 CUBO-A: Bounded Adaptive-Order $\chi^2$-CUBO (Recommended)

While **CUBO-DPO v3** eliminates collapse and breaks `0.21304 @ s35k`, its constant $\alpha = 1.5$ imposes a linear origin KL tax ($+0.5\,\widetilde{\mathrm{KL}}_l$ from step 0) and its unbounded quartic barrier $\kappa k^2$ requires raising $\epsilon_0 = 0.06$ to prevent high-$t$ heavy-tail spikes — slowing early convergence (`s1k–s16k`).

By Lyapunov's inequality, **any** pointwise order $\alpha(\delta_l) \in (1, 1 + c_{\max})$ remains a **strictly valid Rényi-$\alpha$ upper bound** ($\log\mathbb{E}_q[r_t] \le \mathcal{B}_{\alpha(\delta_l)} < \mathcal{B}_{1+c_{\max}}$). **CUBO-A** introduces the closed-form $C^\infty$ smooth, globally strictly convex, bounded-slope Rényi barrier:

$$P_{u_0}(k) = c_{\max}\!\left(k - u_0 \arctan\!\frac{k}{u_0}\right), \qquad P'_{u_0}(k) = c_{\max}\frac{(k/u_0)^2}{1 + (k/u_0)^2} \in [0,\ c_{\max})$$

$$\alpha(\delta_l) = 1 + \frac{P_{u_0}(\widetilde{\mathrm{KL}}_l)}{\widetilde{\mathrm{KL}}_l} = 1 + c_{\max}\!\left(1 - \frac{\arctan(\widetilde{\mathrm{KL}}_l / u_0)}{\widetilde{\mathrm{KL}}_l / u_0}\right) \in \big(1,\; 1 + c_{\max}\big)$$

$$\tilde{m}_{\mathrm{CUBO\text{-}A}} = \tilde{m}_{\mathrm{lin}} - P_{u_0}\!\big(\widetilde{\mathrm{KL}}_l\big), \qquad \mathcal{L}_{\mathrm{CUBO\text{-}A}} = \frac{1}{\beta}\operatorname{softplus}\!\big(-\beta \tilde{m}_{\mathrm{CUBO\text{-}A}}\big) + \lambda_w\!\Big(\tilde{\Delta}_w + P_{u_0}\!\big(\widetilde{\mathrm{KL}}_w\big)\Big)$$

Setting the canonical $\chi^2$-CUBO ceiling **$c_{\max} = 1.0$** ($\alpha(\delta_l) \in (1, 2)$ strictly everywhere!) replaces both `alpha` and `kl_quad` from v3 with **one single dimensionless trust scale $u_0 = 0.015$**:
1. **Strictly tighter than canonical $\chi^2$-CUBO everywhere**: $\log\mathbb{E}_q[r_t] \le \mathcal{B}_{\alpha(\delta_l)} < \mathcal{B}_2$.
2. **Zero origin KL tax ($\mathcal{O}(\|\delta\|^6)$ flatness)**: as $\delta_l \to 0$, $\alpha(\delta_l) \to 1^+$ and $P'_{u_0}(0) = 0$, unlocking `1.6×` faster early convergence (`s1k–s23k`).
3. **Bounded Lipschitz stiffness & `ref_floor = 0.01` safety**: $P'_{u_0}(k) < 1.0$ even on 1% heavy-tail high-$t$ outliers, restoring full high-$t$ composition gradients without gradient spikes.
4. **Globally strictly convex, $C^\infty$ smooth, globally coercive, and float32 exact**: $P''_{u_0}(k) = \frac{2 k u_0^2}{(k^2 + u_0^2)^2} > 0$ for all $k > 0$; a clamped 5-term Taylor branch for $k / u_0 < 0.25$ ensures `< 1e-5` relative precision from $k = 0$ to $10^6$ (all 14 invariants verified in `tests/test_cubo_dpo.py`).

---

## 2. Training Data & Evaluation Protocol

- **Training Dataset**: **2,926 human-audited offline preference pairs** curated from **Pick-a-Pic** (strictly offline, zero online/offline reward model).
  - Each pair provides a `512×512` preferred (winner) RGB image, a `512×512` rejected (loser) RGB image, and a shared prompt (`<= 77` CLIP tokens).
  - During training, winner and loser within each pair share identical forward Gaussian noise $\epsilon$, uniformly sampled timestep $t \in \{0,\dots,999\}$, and CLIP text conditioning.
  - Expected JSONL manifest format:
    ```json
    {"pair_id": "...", "caption": "a cinematic portrait...", "preferred": "/path/to/win.png", "rejected": "/path/to/lose.png"}
    ```
- **Model & Optimization**: Full U-Net fine-tuning of **Stable Diffusion 1.5** (`bf16` mixed precision, `float32` loss & inner products), `AdamW8bit` (`lr=3.2e-7`, `weight_decay=0.01`), `constant_with_warmup` (50 steps), global batch size `32` pairs (`8 GPUs × 4 grad accum`), `max_grad_norm=1.0`, zero external tricks (no horizontal flips, no Logit-Normal timestep biasing, no L2-SP, no LR decay).
- **Evaluation Benchmark**: Frozen **500-prompt PickScore** evaluation (`512×512`, `DDIM` 50 steps, `CFG=7.5`, `eta=0.0`, fixed per-prompt seeds), scored by `CLIP-ViT-H-14` + `yuvalkirstain/PickScore_v1` cosine similarity (`Base SD1.5 = 0.20744`).

---

## 3. Experimental Results (SD1.5 · 2,926 Offline Pairs · 500-Prompt PickScore)

| Method | Weights Eval | `s4k` / `s10k` / `s16k` | Peak PickScore (vs Base `0.20744`) | Latest / Long-Horizon | Loser KL / Drift Stability |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Base SD1.5 | — | `0.20744` | `0.20744` | `0.20744` | Reference (`KL = 0`) |
| Winner-SFT | Live (`EMA=0`) | `0.21239 / 0.21170 / 0.21105` | `0.21248 @ s3k` | `0.21120 @ s38k` | Stable (no contrastive signal) |
| Orig Diffusion-DPO (`β=1500`) | Live (`EMA=0`) | `0.21146 / 0.21158 / 0.20441` | `0.21265 @ s8k` | `0.19429 @ s32k` | **Collapses** (`kl_l=0.1094`, `l_dr=+0.1098`, `w_dr=+0.0612`) |
| **CUBO-DPO v1 (`α=1.5, β=50, ε_0=0.01, κ=0`)** | Live (`EMA=0`) | `0.21163 / 0.21226 / 0.21259` | `0.21259 @ s16k` (WR `74.8%`) | `0.21205 @ s28k` | Zero collapse (`kl_l=0.00110 < kl_w=0.00173`, `l_dr=-0.00044`) |
| **CUBO-DPO v1 EMA (`0.995`)** | EMA (`0.995`) | `0.21149 / 0.21225 / 0.21261` | `0.21261 @ s16k` (WR `73.8%`) | `0.21201 @ s22k` | Matches v1 live (late drift is constant-LR memorization) |
| **CUBO-DPO v3 (`α=1.5, β=70, ε_0=0.06, κ=25`)** | Live (`EMA=0`) | `0.21108 / 0.21189 / 0.21223` | `0.21304 @ s35k` (Peak WR `78.6%`) | **`0.21287 @ s37k`** (WR `76.2%`, 415 ep) | **415-epoch flat lock** (`kl_l=0.00076 < kl_w=0.00120`, `l_dr=-0.00038`) |
| **CUBO-A (`u_0=0.015, c_max=1, β=70, ε_0=0.01`) ★** | **Live (`EMA=0`)** | **`0.21163 / 0.21238 / 0.21269`** | **`0.21309 @ s23k`** (WR `76.8%`, running) | **`0.21309 @ s23k`** (still rising) | **23/23 clean sweep over v3** (`kl_l=0.00080 < kl_w=0.00105`, `eff_cw=1.33`, `eff_cl=0.20`, `α_eff=1.08`) |

### Key Observations
- **CUBO-A beats CUBO-DPO v3 on 23/23 consecutive checkpoints (`s1k–s23k`) and breaks a new peak `0.21309 @ s23k` (WR `76.8%`) — 12,000 steps earlier than v3**: By removing the constant $\alpha=1.5$ origin tax and restoring `ref_floor = 0.01` with bounded stiffness ($P'_{u_0}(k) < 1$), **CUBO-A** outperforms `Orig Diffusion-DPO` across `s1k–s4k`, overtakes `Orig DPO` by `s10k` (`0.21238` vs `0.21158`), surpasses `Orig DPO`'s all-time peak (`0.21265`) at `s13k` (`0.21266`, 7,000 steps earlier than v3), crosses `0.21300` at `s22k`, and reaches **`0.21309 @ s23k`** (`+0.00565` over Base SD1.5, `+0.00044` over Orig DPO peak) with `1` fewer hyperparameter than v3.
- **Smooth, bounded self-locking telemetry at `s23k`**: Unlike `v1` (which peaked at `s16k = 0.21259` and slid down to `0.21205`), **CUBO-A** keeps climbing smoothly past `s16k` (`0.21269 → 0.21275 @ s19k → 0.21289 @ s20k → 0.21299 @ s21k → 0.21300 @ s22k → 0.21309 @ s23k`) while holding `kl_winner = 0.00105`, `kl_loser = 0.00080` (**137× lower** than Orig DPO's `0.1094`), `eff_cw = 1.33`, `eff_cl = 0.20`, `alpha_eff = 1.08`, and `grad_norm = 0.336` — zero spikes, zero clipping, zero EMA, zero LR decay.
- **415-epoch zero-collapse stability verified by CUBO-DPO v3**: Running to **37,925 steps (~415 epochs)**, `v3` achieves `0.21304 @ s35k` and ends at `0.21287 @ s37k` (`-0.00017` from peak, `s19k–s37k` mean `0.21278`, `kl_loser = 0.00076`), proving the Rényi-$\alpha$ upper-bound framework remains rock-solid even past 400 epochs on 2,926 pairs.

---

## 4. Extending to FLUX & Flow Matching Models

Although the controlled benchmark above targets **SD1.5 (DDPM $\epsilon$-prediction)**, both **CUBO-A** and **CUBO-DPO** extend directly and exact-mathematically to **FLUX.1, SD3 / SD3.5, Wan**, and other Flow Matching (Rectified Flow) models:

### 4.1 Exact Reverse-SDE Equivalence
For linear conditional flow interpolation $x_t = (1 - t)x_0 + t\epsilon$ ($t \in (0, 1)$, velocity target $v^* = \epsilon - x_0$), Tweedie's identity gives an exact affine score-velocity relation:

$$\nabla_{x_t}\log p_t(x_t) = -\frac{x_t + (1 - t)v_\theta(x_t, t)}{t}$$

Consequently, any reverse-time SDE sharing the same marginals $p_t(x_t)$ as the probability flow ODE $\mathrm{d}x_t = v_\theta(x_t, t)\,\mathrm{d}t$ has a **Gaussian single-step transition $p_\theta(x_{t-\Delta t} \mid x_t)$** whose mean is affine in $v_\theta$ and whose variance is independent of $\theta$. Substituting velocity residuals

$$\delta = v_\theta(x_t, t) - v_{\mathrm{ref}}(x_t, t), \qquad e = v_{\mathrm{ref}}(x_t, t) - v^*$$

yields the **exact same Rényi-$\alpha$ closed form** $\mathcal{B}_\alpha = -\frac{w_t}{2}(2\langle\delta, e\rangle - (\alpha-1)\|\delta\|^2)$ and fixes the exact same reversed-Jensen $-\|\delta_l\|^2$ failure mode in vanilla Flow-DPO.

### 4.2 Practical Adaptation Notes (FLUX / SD3 / Video DiT)
1. **Zero loss-formula changes & native 3D/4D/5D support**: Both `cubo_a_loss_and_stats` and `cubo_dpo_loss_and_stats` reduce over `tuple(range(1, delta.ndim))`, natively supporting 4D image latents `(2B, C, H, W)`, 3D packed DiT tokens `(2B, L, C)` (FLUX), and 5D video latents `(2B, C, T, H, W)`. Simply pass `v_target = noise - latents` as `noise`.
2. **Cleaner `s_pair` scaling**: Unlike DDPM $\epsilon$-prediction (whose `ref_mse(t)` spans ~30×), Flow Matching velocity target variance $\mathrm{Var}(\epsilon - x_0) \approx 2$ stays nearly flat across $t \in [0, 1]$, making paired `s_pair` normalization even cleaner (set e.g. `ref_floor=0.1`).
3. **Timestep sampling & guidance**: Keep the backbone's native Logit-Normal + resolution-shift timestep schedule clipped away from singularities ($t \in [0.02, 0.98]$). For guidance-distilled FLUX.1-dev, pass a fixed `guidance` scalar (e.g. `3.5`) identically to both policy and reference forwards.
4. **Memory-efficient 12B LoRA training**: Under LoRA, obtain frozen `v_ref` via `with torch.no_grad(), model.disable_adapter():` — avoiding a second 12B reference checkpoint in VRAM.

```python
# Minimal FLUX / Flow Matching CUBO-A step (3D packed tokens (2B, L, C) or 4D/5D latents)
x_t = (1.0 - t) * latents + t * noise
v_target = noise - latents

with torch.no_grad(), model.disable_adapter():
    v_ref = model(x_t, timestep=t, guidance=guidance, **cond).sample
v_pol = model(x_t, timestep=t, guidance=guidance, **cond).sample

loss, metrics, _ = cubo_a_loss_and_stats(
    v_pol, v_ref, v_target, u0=0.015, c_max=1.0, beta=70.0, lambda_w=0.5, ref_floor=0.1
)
```

---

## 5. Repository Structure

```text
cubo-dpo-sd15/
├── src/
│   ├── cubo_dpo_loss.py    # Framework-agnostic CUBO-A & CUBO-DPO losses (3D/4D/5D) + float32 ModelEMA
│   ├── train_cubo_dpo.py   # Full U-Net SD1.5 distributed training script (--cubo_variant cubo_a|form_a)
│   └── eval_pickscore.py   # Standalone distributed 500-prompt PickScore evaluator
├── scripts/
│   └── train_sd15_8gpu.sh  # 8-GPU accelerate launch script (defaults to CUBO-A; supports v3 & v1)
├── tests/
│   └── test_cubo_dpo.py    # 14 mathematical, convexity, bounded-Rényi & Flow-Matching 3D/4D invariants
├── requirements.txt
└── README.md
```

---

## 6. Quickstart

```bash
pip install -r requirements.txt

# 1. Verify all 14 mathematical, convexity, bounded-Rényi CUBO-A, kl_quad v3 & Flow-Matching 3D/4D invariants
python tests/test_cubo_dpo.py

# 2. Train SD1.5 full U-Net on 8 GPUs — Recommended CUBO-A (Peak 0.21309 @ s23k, 23/23 sweep over v3)
SD15_MODEL=runwayml/stable-diffusion-v1-5 \
TRAIN_MANIFEST=/path/to/train.jsonl \
EVAL_PROMPTS=/path/to/prompts_500.jsonl \
CUBO_VARIANT=cubo_a CUBO_U0=0.015 CUBO_C_MAX=1.0 CUBO_BETA=70.0 CUBO_LAMBDA_W=0.5 CUBO_REF_FLOOR=0.01 EMA_DECAY=0.0 \
bash scripts/train_sd15_8gpu.sh outputs/cubo-a-live 30000

# (Optional) Stabilized CUBO-DPO v3 (Peak 0.21304 @ s35k, 0.21287 @ s37k):
# CUBO_VARIANT=form_a CUBO_ALPHA=1.5 CUBO_BETA=70.0 CUBO_REF_FLOOR=0.06 CUBO_KL_QUAD=25.0 bash scripts/train_sd15_8gpu.sh outputs/cubo-dpo-v3-live 38000

# (Optional) Canonical CUBO-DPO v1 (Peak 0.21259 @ s16k):
# CUBO_VARIANT=form_a CUBO_ALPHA=1.5 CUBO_BETA=50.0 CUBO_REF_FLOOR=0.01 CUBO_KL_QUAD=0.0 bash scripts/train_sd15_8gpu.sh outputs/cubo-dpo-v1-live 30000
```
