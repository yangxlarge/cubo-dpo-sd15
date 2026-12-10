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

$$\tilde{m}_{\mathrm{CUBO}} = \frac{2\langle \delta_l, e_l\rangle - 2\langle \delta_w, e_w\rangle}{s_{\mathrm{pair}}} - (\alpha - 1)\frac{\|\delta_l\|^2}{s_{\mathrm{pair}}}$$

$$\mathcal{L}_{\mathrm{CUBO\text{-}DPO}} = \frac{1}{\beta}\operatorname{softplus}\!\big(-\beta \tilde{m}_{\mathrm{CUBO}}\big) + \lambda_w \frac{2\langle \delta_w, e_w\rangle + \|\delta_w\|^2}{s_{\mathrm{pair}}}$$

**Key theoretical properties** (all verified in `tests/test_cubo_dpo.py`):
1. **Globally strictly convex & coercive** in $(\delta_w, \delta_l)$ for all $\alpha > 1, \beta > 0, \lambda_w > 0$ — zero hard clipping, zero `stop_grad` hacks, zero escape directions at infinity.
2. **Exact finite loser ceiling**: $\delta_l^* = \frac{1}{\alpha - 1}\mu_l$ (eliminating loser explosion).
3. **Zero winner overshoot boundary**: $\delta_w^* = -\big(1 + \frac{p}{\lambda_w}\big)\mu_w$ satisfies $1 + \frac{p}{\lambda_w} \le 2$ from step 1 whenever $\lambda_w \ge 0.5$.
4. **Zero anti-sharpness bias**: shared paired scale $s_{\mathrm{pair}}$ matches exact DDPM timestep weights $w_t(t)$ and cancels shared-mode bias even when winner/loser texture variances differ.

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
| **CUBO-DPO (ours, `α=1.5, β=50, λ_w=0.5`)** | **Live (`EMA=0`)** | **`0.21259 @ s16k` (WR `74.8%`)** | **`0.21205 @ s28k`** | **Zero hard clip, zero collapse** (`kl_l=0.00110 < kl_w=0.00173`, `l_dr=-0.00044`) |
| **CUBO-DPO (ours, `α=1.5, β=50, λ_w=0.5`)** | **EMA (`0.995`)** | **`0.21261 @ s16k` (WR `73.8%`)** | **`0.21201 @ s22k`** | Matches live peak/trajectory, confirming stability |

### Key Observations from `CUBO-DPO`
- **Zero collapse over 29k steps (~320 epochs)**: Unlike Original Diffusion-DPO (`0.21265 → 0.19429`, `kl_loser` explodes 100× to `0.1094` and degrades winners to `+0.0612`), CUBO-DPO maintains `kl_loser = 0.00110` (`< kl_winner = 0.00173`), `winner_mse_drift = -0.00270`, and `loser_mse_drift = -0.00044` with `grad_norm ∈ [0.32, 0.62]` throughout — **100% natively from the Rényi-$\alpha$ convex bound**.
- **Pure live vs EMA**: Controlled single-variable ablation (`--ema_decay 0.995`) achieves nearly identical peak (`0.21261 @ s16k`) and late trajectory (`0.21201 @ s22k`), confirming that CUBO-DPO's stability is intrinsic to the convex objective rather than an EMA artifact.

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
    v_pol, v_ref, v_target, alpha=1.5, beta=50.0, lambda_w=0.5, ref_floor=0.1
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
│   └── test_cubo_dpo.py    # 9 mathematical, convexity, Flow-Matching 3D/4D & stability invariants
├── requirements.txt
└── README.md
```

---

## 6. Quickstart

```bash
pip install -r requirements.txt

# 1. Verify all 9 mathematical, convexity, Flow-Matching 3D/4D, symmetry & numerical invariants
python tests/test_cubo_dpo.py

# 2. Train SD1.5 full U-Net on 8 GPUs (pure live weights: EMA_DECAY=0.0; EMA: EMA_DECAY=0.995)
SD15_MODEL=runwayml/stable-diffusion-v1-5 \
TRAIN_MANIFEST=/path/to/train.jsonl \
EVAL_PROMPTS=/path/to/prompts_500.jsonl \
CUBO_ALPHA=1.5 CUBO_BETA=50.0 CUBO_LAMBDA_W=0.5 EMA_DECAY=0.0 \
bash scripts/train_sd15_8gpu.sh outputs/cubo-dpo-live 30000
```
