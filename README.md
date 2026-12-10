# CUBO-DPO: Exact Rényi-$\alpha$ Variational Upper-Bound Diffusion-DPO

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone PyTorch / Diffusers implementation of **CUBO-DPO (Form A)** — a globally strictly convex, $C^\infty$-smooth, zero-hard-clipping Diffusion-DPO objective for offline pairwise preference alignment of Stable Diffusion 1.5 (without any external reward model).

---

## 1. Motivation & Core Method

In trajectory/marginal Diffusion-DPO, the ideal preference loss
$$-\log \sigma\!\left(\beta \log \frac{p_\theta(x_0^w)}{p_{\mathrm{ref}}(x_0^w)} - \beta \log \frac{p_\theta(x_0^l)}{p_{\mathrm{ref}}(x_0^l)}\right)$$
is **monotonically decreasing** in the margin. Constructing a valid variational **upper bound** therefore requires a **lower bound** on the winner log-ratio and an **upper bound** on the loser log-ratio.

For a single Gaussian reverse-diffusion transition $r_t = \frac{p_\theta(x_{t-1}|x_t)}{p_{\mathrm{ref}}(x_{t-1}|x_t)}$ under the forward posterior $q(x_{t-1}|x_t, x_0)$, the Rényi-$\alpha$ variational family admits an exact closed form ($\delta = \epsilon_\theta - \epsilon_{\mathrm{ref}}$, $e = \epsilon_{\mathrm{ref}} - \epsilon$):

$$\mathcal{B}_\alpha(x_t, x_0) = \frac{1}{\alpha}\log \mathbb{E}_q\!\left[r_t^\alpha\right] = -\frac{w_t}{2}\Big(2\langle \delta, e\rangle - (\alpha - 1)\|\delta\|^2\Big)$$

- **Original Diffusion-DPO (Wallace et al.)** applies the ELBO lower bound $\mathcal{B}_{0^+}$ to **both** winners and losers, reversing Jensen's inequality on the loser branch and introducing an illegal concave term $-\|\delta_l\|^2$ that rewards exploiting the variational gap $D_{\mathrm{KL}}(q \| p_\theta)$ until the loser MSE explodes.
- **CUBO-DPO (Form A)** corrects this directly by replacing the loser bound with the valid Rényi-$\alpha$ ($\alpha > 1$, $\chi^2$-CUBO at $\alpha = 2$) upper bound $\mathcal{B}_\alpha(l)$, pairing it with a homoscedastic timestep scale $s_{\mathrm{pair}}$ and a Winner-ELBO manifold anchor $\lambda_w \tilde{\Delta}_w = -\lambda_w \mathcal{B}_{0^+}(w)$:

$$s_{\mathrm{pair}} = \max\!\left(\tfrac{1}{2}\operatorname{sg}\!\big(\|e_w\|^2 + \|e_l\|^2\big),\ \epsilon_0\right)$$

$$\tilde{m}_{\mathrm{CUBO}} = \frac{2\langle \delta_l, e_l\rangle - 2\langle \delta_w, e_w\rangle}{s_{\mathrm{pair}}} - (\alpha - 1)\,\phi_\kappa\!\left(\frac{\|\delta_l\|^2}{s_{\mathrm{pair}}}\right), \qquad \phi_\kappa(k) = k + \kappa k^2\ (\kappa \ge 0)$$

$$\mathcal{L}_{\mathrm{CUBO\text{-}DPO}} = \frac{1}{\beta}\operatorname{softplus}\!\big(-\beta \tilde{m}_{\mathrm{CUBO}}\big) + \lambda_w\!\left(\frac{2\langle \delta_w, e_w\rangle}{s_{\mathrm{pair}}} + \phi_\kappa\!\left(\frac{\|\delta_w\|^2}{s_{\mathrm{pair}}}\right)\right)$$

Setting $\kappa = 0$ gives canonical **CUBO-DPO (v1)**; setting $\kappa > 0$ (e.g. **Stabilized CUBO-DPO v3**, $\kappa = 25, \epsilon_0 = 0.06, \beta = 70$) upgrades linear relative KL $k$ to a $C^\infty$ smooth 2nd-order $\chi^2$ trust-region barrier $\phi_\kappa(k) = k + \kappa k^2$ with **exact zero distortion at initialization** ($\phi_\kappa'(0) = 1$) while smoothly braking small-dataset constant-LR memorization drift at 200–320+ epochs.

**Key theoretical properties** (all verified in `tests/test_cubo_dpo.py`):
1. **Globally strictly convex & coercive** in $(\delta_w, \delta_l)$ for all $\alpha > 1, \beta > 0, \lambda_w > 0, \kappa \ge 0$ — zero hard clipping, zero `stop_grad` hacks, zero escape directions at infinity.
2. **Exact finite loser ceiling**: $\delta_l^* = \frac{1}{\alpha - 1}\mu_l$ at $\kappa=0$, tightened smoothly by effective stiffness $1 + 2\kappa\widetilde{\mathrm{KL}}_l$ when $\kappa > 0$ (eliminating loser explosion).
3. **Zero winner overshoot boundary**: $\delta_w^* = -\big(1 + \frac{p}{\lambda_w}\big)\mu_w$ satisfies $1 + \frac{p}{\lambda_w} \le 2$ from step 1 whenever $\lambda_w \ge 0.5$.
4. **Zero anti-sharpness bias**: shared paired scale $s_{\mathrm{pair}}$ matches exact DDPM timestep weights $w_t(t)$ and cancels shared-mode bias even when winner/loser texture variances differ.
5. **Valid variational bounds preserved for $\kappa \ge 0$**: since $\phi_\kappa(k) \ge k$, both the loser Rényi-$\alpha$ upper bound and the winner ELBO lower bound remain strictly valid while adding a smooth quartic trust region ($\mathcal{O}(\|\delta\|^4)$).

---

## 2. Training Data & Evaluation Protocol

- **Training Dataset**: **2,926 human-audited offline preference pairs** curated from **Pick-a-Pic** (strictly offline, zero online/offline reward model).
  - Each pair provides a `512×512` preferred (winner) RGB image, a `512×512` rejected (loser) RGB image, and a shared prompt (`<= 77` CLIP tokens).
  - During training, winner and loser within each pair share identical forward Gaussian noise $\epsilon$, uniformly sampled timestep $t \in \{0,\dots,999\}$, and CLIP text conditioning.
  - Expected JSONL manifest format:
    ```json
    {"pair_id": "...", "caption": "a cinematic portrait...", "preferred": "/path/to/win.png", "rejected": "/path/to/lose.png"}
    ```
- **Model & Optimization**: Full U-Net fine-tuning of **Stable Diffusion 1.5** (`bf16` mixed precision, `float32` loss & inner products), `AdamW8bit` (`lr=3.2e-7`, `weight_decay=0.01`), `constant_with_warmup` (50 steps), global batch size `32` pairs (`8 GPUs × 4 grad accum`), `max_grad_norm=1.0`, zero external tricks (no horizontal flips, no Logit-Normal timestep biasing, no L2-SP).
- **Evaluation Benchmark**: Frozen **500-prompt PickScore** evaluation (`512×512`, `DDIM` 50 steps, `CFG=7.5`, `eta=0.0`, fixed per-prompt seeds), scored by `CLIP-ViT-H-14` + `yuvalkirstain/PickScore_v1` cosine similarity (`Base SD1.5 = 0.20744`).

---

## 3. Experimental Results (SD1.5 · 2,926 Offline Pairs · 500-Prompt PickScore)

| Method | Weights Eval | Peak PickScore (vs Base `0.20744`) | Long-Horizon Score | Loser KL / Drift Stability |
| :--- | :---: | :---: | :---: | :--- |
| Base SD1.5 | — | `0.20744` | `0.20744` | Reference (`KL = 0`) |
| Winner-SFT | Live (`EMA=0`) | `0.21248 @ s3k` | `0.21120 @ s38k` | Stable (no contrastive signal) |
| Orig Diffusion-DPO (`β=1500`) | Live (`EMA=0`) | `0.21265 @ s8k` | `0.19429 @ s32k` | **Collapses** (`kl_l=0.1094`, `l_dr=+0.1098`, `w_dr=+0.0612`) |
| **CUBO-DPO v1 (`α=1.5, β=50, λ_w=0.5, ε_0=0.01, κ=0`)** | **Live (`EMA=0`)** | `0.21259 @ s16k` (WR `74.8%`) | `0.21205 @ s28k` | Zero collapse (`kl_l=0.00110 < kl_w=0.00173`, `l_dr=-0.00044`) |
| **CUBO-DPO v1 (`α=1.5, β=50, λ_w=0.5, ε_0=0.01, κ=0`)** | **EMA (`0.995`)** | `0.21261 @ s16k` (WR `73.8%`) | `0.21201 @ s22k` | Matches v1 live peak/trajectory (late drift is not live jitter) |
| **CUBO-DPO v3 (`α=1.5, β=70, λ_w=0.5, ε_0=0.06, κ=25`)** | **Live (`EMA=0`)** | **`0.21304 @ s35k`** (Peak WR `78.6%`) | **`0.21287 @ s37k`** (WR `76.2%`, 415 ep) | **Best peak & 415-epoch flat plateau** (`kl_l=0.00076 < kl_w=0.00120`, `l_dr=-0.00038`, `w_dr=-0.00320`) |

### Key Observations
- **Strictly outperforms Original Diffusion-DPO in BOTH peak quality and 415-epoch stability**: With the smooth 2nd-order $\chi^2$ KL trust-region barrier (`κ=25`) and balanced high-noise variance floor (`ε_0=0.06`), **CUBO-DPO v3** runs cleanly to **37,925 steps (~415 epochs)**, breaking **`0.21304 @ s35k` (`+0.00039` above Orig Diffusion-DPO's peak `0.21265`, Peak Win Rate `78.6% @ s25k`)**, with `s36k = 0.21298` and final evaluated checkpoint **`0.21287 @ s37k`** (WR `76.2%`, only `-0.00017` below peak and still `+0.00022` above Orig DPO's all-time peak and `+0.00167` above Winner-SFT at `s38k`). Across **19 consecutive 1k-step checkpoints (`s19k–s37k`)**, it averages **`0.21278`** (range `[0.21259, 0.21304]`).
- **144× tighter loser KL, zero hard clipping**: At `s37.9k`, CUBO-DPO v3 holds `kl_loser = 0.00076` (`< kl_winner = 0.00120`), `winner_mse_drift = -0.00320`, and `loser_mse_drift = -0.00038` with `>=14k` step-to-step jitter `0.00013` (smoother than v1's `0.00017` and matching Winner-SFT) — **100% natively from the globally strictly convex $C^\infty$ objective** (zero EMA, zero LR decay, zero clipping).
- **Controlled ablation clarifies the drift mechanism**: Comparing v1 Live (`0.21259 → 0.21205`) vs v1 EMA (`0.21261 → 0.21201`) proved late drift on 2,926 pairs was constant-LR memorization rather than live weight noise; adding `φ_κ(k) = k + 25 k^2` + `ε_0 = 0.06` eliminated that residual drift over 415 epochs and unlocked `+0.00045` higher peak (`0.21304`) and `+0.00082` higher long-horizon score (`0.21287`).

---

## 4. Extending to FLUX & Flow Matching Models

Although the controlled benchmark above targets **SD1.5 (DDPM $\epsilon$-prediction)**, **CUBO-DPO extends directly and exact-mathematically to FLUX.1, SD3 / SD3.5, Wan, and other Flow Matching (Rectified Flow) models**:

### 4.1 Exact Reverse-SDE Equivalence
For linear conditional flow interpolation $x_t = (1 - t)x_0 + t\epsilon$ ($t \in (0, 1)$, velocity target $v^* = \epsilon - x_0$), Tweedie's identity gives an exact affine score-velocity relation:

$$\nabla_{x_t}\log p_t(x_t) = -\frac{x_t + (1 - t)v_\theta(x_t, t)}{t}$$

Consequently, any reverse-time SDE sharing the same marginals $p_t(x_t)$ as the probability flow ODE $\mathrm{d}x_t = v_\theta(x_t, t)\,\mathrm{d}t$ has a **Gaussian single-step transition $p_\theta(x_{t-\Delta t} \mid x_t)$** whose mean is affine in $v_\theta$ and whose variance is independent of $\theta$. Substituting velocity residuals

$$\delta = v_\theta(x_t, t) - v_{\mathrm{ref}}(x_t, t), \qquad e = v_{\mathrm{ref}}(x_t, t) - v^*$$

yields the **exact same Rényi-$\alpha$ closed form** $\mathcal{B}_\alpha = -\frac{w_t}{2}(2\langle\delta, e\rangle - (\alpha-1)\|\delta\|^2)$ and fixes the exact same reversed-Jensen $-\|\delta_l\|^2$ failure mode in vanilla Flow-DPO.

### 4.2 Practical Adaptation Notes (FLUX / SD3 / Video DiT)
1. **Zero loss-formula changes & native 3D/4D/5D support**: `cubo_dpo_loss_and_stats` reduces over `tuple(range(1, delta.ndim))`, natively supporting 4D image latents `(2B, C, H, W)`, 3D packed DiT tokens `(2B, L, C)` (FLUX), and 5D video latents `(2B, C, T, H, W)`. Simply pass `v_target = noise - latents` as `noise`.
2. **Cleaner `s_pair` scaling**: Unlike DDPM $\epsilon$-prediction (whose `ref_mse(t)` spans ~30×), Flow Matching velocity target variance $\mathrm{Var}(\epsilon - x_0) \approx 2$ stays nearly flat across $t \in [0, 1]$, making paired `s_pair` normalization even cleaner (set e.g. `ref_floor=0.1`).
3. **Timestep sampling & guidance**: Keep the backbone's native Logit-Normal + resolution-shift timestep schedule clipped away from singularities ($t \in [0.02, 0.98]$). For guidance-distilled FLUX.1-dev, pass a fixed `guidance` scalar (e.g. `3.5`) identically to both policy and reference forwards.
4. **Memory-efficient 12B LoRA training**: Under LoRA, obtain frozen `v_ref` via `with torch.no_grad(), model.disable_adapter():` — avoiding a second 12B reference checkpoint in VRAM.

```python
# Minimal FLUX / Flow Matching CUBO-DPO step (3D packed tokens (2B, L, C) or 4D/5D latents)
x_t = (1.0 - t) * latents + t * noise
v_target = noise - latents

with torch.no_grad(), model.disable_adapter():
    v_ref = model(x_t, timestep=t, guidance=guidance, **cond).sample
v_pol = model(x_t, timestep=t, guidance=guidance, **cond).sample

loss, metrics, _ = cubo_dpo_loss_and_stats(
    v_pol, v_ref, v_target, alpha=1.5, beta=70.0, lambda_w=0.5, ref_floor=0.1, kl_quad=25.0
)
```

---

## 5. Repository Structure

```text
cubo-dpo-sd15/
├── src/
│   ├── cubo_dpo_loss.py    # Framework-agnostic CUBO-DPO Form-A loss (3D/4D/5D) & float32 ModelEMA
│   ├── train_cubo_dpo.py   # Full U-Net SD1.5 distributed training script
│   └── eval_pickscore.py   # Standalone distributed 500-prompt PickScore evaluator
├── scripts/
│   └── train_sd15_8gpu.sh  # 8-GPU accelerate launch script
├── tests/
│   └── test_cubo_dpo.py    # 10 mathematical, convexity, kl_quad trust-region & Flow-Matching 3D/4D invariants
├── requirements.txt
└── README.md
```

---

## 6. Quickstart

```bash
pip install -r requirements.txt

# 1. Verify all 10 mathematical, convexity, kl_quad trust-region, Flow-Matching 3D/4D & numerical invariants
python tests/test_cubo_dpo.py

# 2. Train SD1.5 full U-Net on 8 GPUs — Recommended Stabilized CUBO-DPO v3 (Peak 0.21304 @ s35k, 0.21287 @ s37k)
SD15_MODEL=runwayml/stable-diffusion-v1-5 \
TRAIN_MANIFEST=/path/to/train.jsonl \
EVAL_PROMPTS=/path/to/prompts_500.jsonl \
CUBO_ALPHA=1.5 CUBO_BETA=70.0 CUBO_LAMBDA_W=0.5 CUBO_REF_FLOOR=0.06 CUBO_KL_QUAD=25.0 EMA_DECAY=0.0 \
bash scripts/train_sd15_8gpu.sh outputs/cubo-dpo-v3-live 38000

# (Optional) Canonical CUBO-DPO v1 without quartic KL trust region:
# CUBO_BETA=50.0 CUBO_REF_FLOOR=0.01 CUBO_KL_QUAD=0.0 EMA_DECAY=0.0 bash scripts/train_sd15_8gpu.sh outputs/cubo-dpo-v1-live 30000
```
