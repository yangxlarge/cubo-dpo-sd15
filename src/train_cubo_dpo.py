"""Full U-Net Stable Diffusion 1.5 trainer for CUBO-DPO (Form A).

Strictly offline pairwise preference alignment (zero reward model, zero hard clipping):
  - Shared noise, timestep, and CLIP conditioning per (winner, loser) pair;
  - Paired homoscedastic timestep variance scale s_pair = max(0.5 * sg(ref_mse_w + ref_mse_l), ref_floor);
  - Exact Rényi-alpha variational upper bound on losers + Winner-ELBO manifold anchor;
  - Standard diffusers UNet safetensors checkpoint export with optional float32 rank-0 ModelEMA.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import count, islice
import json
import math
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import set_seed
import bitsandbytes as bnb
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from cubo_dpo_loss import ModelEMA, cubo_a_loss_and_stats, cubo_dpo_loss_and_stats
from eval_pickscore import evaluate_pickscore_checkpoint


class PreferencePairs(Dataset):
    """Offline pairwise preference dataset backed by a JSONL manifest.

    Each JSONL row must contain:
      - "preferred": path to the winning image
      - "rejected": path to the losing image
      - "caption": text prompt (<= 77 CLIP tokens; truncated if longer when allow_truncation=True)

    If a sibling `summary.json` with `train_manifest_sha256` and `pairs` exists, integrity is verified.
    """

    def __init__(self, manifest: Path, tokenizer: CLIPTokenizer, *, allow_truncation: bool = False):
        raw = manifest.read_bytes()
        summary_path = manifest.with_name("summary.json")
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if "train_manifest_sha256" in summary and sha256(raw).hexdigest() != summary["train_manifest_sha256"]:
                raise ValueError("Training manifest SHA-256 mismatch against summary.json")
        else:
            summary = None
        self.rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if summary is not None and "pairs" in summary and len(self.rows) != summary["pairs"]:
            raise ValueError("Unexpected number of preference pairs compared to summary.json")
        ids = tokenizer(
            [r["caption"] for r in self.rows],
            padding="max_length",
            max_length=77,
            truncation=allow_truncation,
            return_tensors="pt",
        ).input_ids
        if ids.shape != (len(self.rows), 77):
            raise ValueError("Expected all paired captions to fit the 77-token CLIP context")
        self.tokens = ids

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        pixels = []
        for field in ("preferred", "rejected"):
            with Image.open(row[field]) as image:
                rgb = image.convert("RGB")
                if rgb.size != (512, 512):
                    rgb = ImageOps.fit(rgb, (512, 512), Image.Resampling.BICUBIC)
                pixels.append(pil_to_tensor(rgb))
        return torch.stack(pixels), self.tokens[index]


@dataclass
class FrozenModels:
    vae: AutoencoderKL
    clip: CLIPTextModel
    reference: UNet2DConditionModel
    noise_scheduler: DDPMScheduler

    @torch.no_grad()
    def training_batch(self, images: torch.Tensor, tokens: torch.Tensor, *, min_timestep: int = 0):
        # Stack winners first, then losers; both share identical noise, timestep, and text per pair.
        pixels = torch.cat(images.unbind(dim=1)).float().div_(127.5).sub_(1.0)
        latents = self.vae.encode(pixels).latent_dist.sample() * self.vae.config.scaling_factor
        count_pairs = tokens.shape[0]
        noise = torch.randn_like(latents[:count_pairs]).repeat(2, 1, 1, 1)
        steps = torch.randint(
            min_timestep,
            self.noise_scheduler.config.num_train_timesteps,
            (count_pairs,),
            device=latents.device,
        ).repeat(2)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, steps)
        text = self.clip(tokens)[0].repeat(2, 1, 1)
        return (noisy_latents, steps, text), noise


def save_unet_checkpoint(args, accelerator, unet, step: int, ema: ModelEMA | None = None) -> Path:
    """Save U-Net weights in standard diffusers safetensors format (live or EMA)."""
    ckpt_dir = args.output_dir / f"unet-step{step:08d}"
    staging = args.output_dir / f".unet-step{step:08d}"
    raw_unet = accelerator.unwrap_model(unet)
    if ema is not None:
        with ema.apply_to(raw_unet):
            raw_unet.save_pretrained(staging, safe_serialization=True)
    else:
        raw_unet.save_pretrained(staging, safe_serialization=True)
    meta = {
        "step": step,
        "training_method": "cubo-a" if args.cubo_variant == "cubo_a" else "cubo-dpo",
        "cubo_variant": args.cubo_variant,
        "cubo_alpha": args.cubo_alpha,
        "cubo_u0": args.cubo_u0,
        "cubo_c_max": args.cubo_c_max,
        "cubo_beta": args.cubo_beta,
        "cubo_lambda_w": args.cubo_lambda_w,
        "cubo_ref_floor": args.cubo_ref_floor,
        "cubo_kl_quad": args.cubo_kl_quad,
        "ema_decay": args.ema_decay,
        "weights_type": "ema" if ema is not None else "live",
    }
    (staging / "cubo_dpo_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    staging.rename(ckpt_dir)
    print(f"Saved {ckpt_dir.name} ({meta['weights_type']})", flush=True)
    return ckpt_dir


def train(args):
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="bf16",
        log_with="tensorboard",
        project_dir=args.logging_dir,
        step_scheduler_with_optimizer=False,
    )
    set_seed(args.seed, device_specific=True)
    device = accelerator.device
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("SD1.5 CUBO-DPO requires a BF16-capable CUDA device")

    load_kwargs = {"local_files_only": args.local_files_only}
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer", **load_kwargs)
    pairs = PreferencePairs(args.dataset_config, tokenizer, allow_truncation=args.allow_truncation)
    sampler = DistributedSampler(
        pairs, accelerator.num_processes, accelerator.process_index, seed=args.seed, drop_last=True,
    )
    loader = DataLoader(
        pairs, sampler=sampler, batch_size=args.train_batch_size,
        num_workers=2, pin_memory=True, persistent_workers=True,
    )
    accumulation = args.gradient_accumulation_steps
    updates_per_epoch = len(loader) // accumulation
    if not updates_per_epoch:
        raise ValueError("Too few preference pairs for one global batch")
    total = args.max_train_steps
    epochs = math.ceil(total / updates_per_epoch) if total is not None else "unlimited"

    def load(cls, component, **extra):
        return cls.from_pretrained(args.pretrained_model_name_or_path, subfolder=component, **load_kwargs, **extra)

    noise_scheduler = load(DDPMScheduler, "scheduler")
    timestep_count = noise_scheduler.config.num_train_timesteps
    if noise_scheduler.config.prediction_type != "epsilon":
        raise ValueError("Expected epsilon-prediction SD1.5 scheduler")

    policy = load(UNet2DConditionModel, "unet", use_safetensors=True)
    policy.enable_gradient_checkpointing()
    frozen = FrozenModels(
        vae=load(AutoencoderKL, "vae", use_safetensors=True).requires_grad_(False).eval().to(device),
        clip=load(CLIPTextModel, "text_encoder", use_safetensors=True).requires_grad_(False).eval().to(device),
        reference=load(UNet2DConditionModel, "unet", use_safetensors=True).requires_grad_(False).eval().to(device),
        noise_scheduler=noise_scheduler,
    )

    optimizer = bnb.optim.AdamW8bit(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_scheduler("constant_with_warmup", optimizer, num_warmup_steps=args.warmup_steps)
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)

    ema = None
    if args.ema_decay > 0.0 and accelerator.is_main_process:
        ema = ModelEMA(accelerator.unwrap_model(policy), decay=args.ema_decay, warmup=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    is_cubo_a = args.cubo_variant == "cubo_a"
    accelerator.init_trackers("cubo-dpo", config={
        "method": "cubo-a" if is_cubo_a else "cubo-dpo",
        "cubo_variant": args.cubo_variant,
        "cubo_alpha": args.cubo_alpha,
        "cubo_u0": args.cubo_u0,
        "cubo_c_max": args.cubo_c_max,
        "cubo_beta": args.cubo_beta,
        "cubo_lambda_w": args.cubo_lambda_w,
        "cubo_ref_floor": args.cubo_ref_floor,
        "cubo_kl_quad": args.cubo_kl_quad,
        "ema_decay": args.ema_decay,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "training_pairs": len(pairs),
        "global_batch_pairs": accelerator.num_processes * args.train_batch_size * accumulation,
        "max_steps": total if total is not None else "unlimited",
        "seed": args.seed,
    })
    if is_cubo_a:
        obj_desc = (
            f"objective: CUBO-A (Bounded Adaptive chi^2 Rényi, u0={args.cubo_u0}, c_max={args.cubo_c_max}, "
            f"beta={args.cubo_beta}, lambda_w={args.cubo_lambda_w}, ref_floor={args.cubo_ref_floor}, "
            f"ema_decay={args.ema_decay})"
        )
    else:
        obj_desc = (
            f"objective: CUBO-DPO (Form A, paired s_pair, alpha={args.cubo_alpha}, beta={args.cubo_beta}, "
            f"lambda_w={args.cubo_lambda_w}, ref_floor={args.cubo_ref_floor}, kl_quad={args.cubo_kl_quad}, "
            f"ema_decay={args.ema_decay})"
        )
    accelerator.print(
        f"{obj_desc}\n"
        f"num pairs: {len(pairs)} | epochs: {epochs} | global_batch: "
        f"{accelerator.num_processes * args.train_batch_size * accumulation} | lr: {args.learning_rate}",
        flush=True,
    )

    progress = tqdm(total=total, initial=0, desc="steps", disable=not accelerator.is_main_process)
    step = 0
    metrics = torch.zeros(25 if is_cubo_a else 24, device=device)
    t1 = timestep_count // 3
    t2 = (2 * timestep_count) // 3
    timestep_ranges = ((0, t1 - 1), (t1, t2 - 1), (t2, timestep_count - 1))
    timestep_metrics = torch.zeros((len(timestep_ranges), 4), device=device)
    last_grad_norm = 0.0

    for epoch in count(1):
        sampler.set_epoch(epoch - 1)
        policy.train()
        batches = islice(loader, 0, updates_per_epoch * accumulation)
        for images, tokens in batches:
            with accelerator.accumulate(policy):
                images = images.to(device, non_blocking=True)
                tokens = tokens.to(device, non_blocking=True)
                with accelerator.autocast():
                    features, noise = frozen.training_batch(images, tokens, min_timestep=args.min_timestep)
                    with torch.no_grad():
                        reference = frozen.reference(*features).sample
                    prediction = policy(*features).sample
                if is_cubo_a:
                    loss, m_vec, pair_stats = cubo_a_loss_and_stats(
                        prediction, reference, noise,
                        u0=args.cubo_u0,
                        c_max=args.cubo_c_max,
                        beta=args.cubo_beta,
                        lambda_w=args.cubo_lambda_w,
                        ref_floor=args.cubo_ref_floor,
                    )
                else:
                    loss, m_vec, pair_stats = cubo_dpo_loss_and_stats(
                        prediction, reference, noise,
                        alpha=args.cubo_alpha,
                        beta=args.cubo_beta,
                        lambda_w=args.cubo_lambda_w,
                        ref_floor=args.cubo_ref_floor,
                        kl_quad=args.cubo_kl_quad,
                    )
                accelerator.backward(loss)
                metrics += m_vec
                pair_margin, pair_w_drift, pair_l_drift = pair_stats
                steps_pair = features[1][:pair_margin.numel()]
                groups = torch.stack(
                    [(steps_pair >= lo) & (steps_pair <= hi) for lo, hi in timestep_ranges]
                ).float()
                timestep_metrics[:, 0] += (groups * pair_margin).sum(dim=1)
                timestep_metrics[:, 1] += (groups * pair_w_drift).sum(dim=1)
                timestep_metrics[:, 2] += (groups * pair_l_drift).sum(dim=1)
                timestep_metrics[:, 3] += groups.sum(dim=1)

                if accelerator.sync_gradients:
                    gn = accelerator.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                    last_grad_norm = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(accelerator.unwrap_model(policy))

            if not accelerator.sync_gradients:
                continue
            step += 1
            reduced = (accelerator.reduce(metrics, reduction="mean") / accumulation).tolist()
            (
                total_loss_v, pref_loss_v, win_loss_v, raw_acc_v, cubo_acc_v,
                w_mse, l_mse, ref_w_mse, ref_l_mse,
                kl_w, kl_l, w_drift, l_drift,
                rel_dw, rel_dl, rel_kl_w, rel_kl_l,
                m_lin_v, quad_pen_v, m_cubo_v, p_mean_v, s_pair_v,
                eff_cw_v, eff_cl_v,
            ) = reduced[:24]
            alpha_eff_v = reduced[24] if is_cubo_a else args.cubo_alpha
            if not math.isfinite(total_loss_v):
                raise RuntimeError(f"Non-finite CUBO-DPO loss at step {step}")
            metrics.zero_()

            logs = {
                "dpo/loss": total_loss_v,
                "dpo/pref_loss": pref_loss_v,
                "dpo/manifold_loss": win_loss_v,
                "dpo/implicit_accuracy": raw_acc_v,
                "dpo/winner_mse": w_mse,
                "dpo/loser_mse": l_mse,
                "dpo/ref_winner_mse": ref_w_mse,
                "dpo/ref_loser_mse": ref_l_mse,
                "dpo/winner_mse_drift": w_drift,
                "dpo/loser_mse_drift": l_drift,
                "dpo/kl_winner": kl_w,
                "dpo/kl_loser": kl_l,
                "dpo/kl_ratio": kl_l / max(kl_w, 1e-12),
                "dpo/linear_margin": m_lin_v,
                "dpo/quad_penalty": quad_pen_v,
                "lr/unet": scheduler.get_last_lr()[0],
                "cubo/m_lin": m_lin_v,
                "cubo/m_cubo": m_cubo_v,
                "cubo/p_mean": p_mean_v,
                "cubo/cubo_accuracy": cubo_acc_v,
                "cubo/rel_dw": rel_dw,
                "cubo/rel_dl": rel_dl,
                "cubo/rel_kl_w": rel_kl_w,
                "cubo/rel_kl_l": rel_kl_l,
                "cubo/s_pair": s_pair_v,
                "cubo/eff_cw": eff_cw_v,
                "cubo/eff_cl": eff_cl_v,
                "cubo/alpha_eff": alpha_eff_v,
                "cubo/grad_norm": last_grad_norm,
            }
            totals = accelerator.reduce(timestep_metrics, reduction="sum").tolist()
            for (lo, hi), (m_sum, wd_sum, ld_sum, cnt) in zip(timestep_ranges, totals):
                if cnt:
                    logs[f"dpo/margin_t{lo}_{hi}"] = m_sum / cnt
                    logs[f"dpo/winner_drift_t{lo}_{hi}"] = wd_sum / cnt
                    logs[f"dpo/loser_drift_t{lo}_{hi}"] = ld_sum / cnt
            timestep_metrics.zero_()

            accelerator.log(logs, step=step)
            progress.update()
            progress.set_postfix(
                loss=f"{total_loss_v:.5f}",
                pref=f"{pref_loss_v:.4f}",
                win=f"{win_loss_v:+.4f}",
                mcubo=f"{m_cubo_v:+.4f}",
                p=f"{p_mean_v:.2f}",
                acc=f"{raw_acc_v:.3f}",
                gn=f"{last_grad_norm:.2f}",
            )

            if step % args.save_steps == 0 or step == total:
                accelerator.wait_for_everyone()
                ckpt_dir = args.output_dir / f"unet-step{step:08d}"
                if accelerator.is_main_process:
                    save_unet_checkpoint(args, accelerator, policy, step, ema=ema)
                accelerator.wait_for_everyone()
                if args.eval_prompts:
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(device)
                    try:
                        eval_logs = evaluate_pickscore_checkpoint(
                            args.pretrained_model_name_or_path,
                            ckpt_dir,
                            args.eval_prompts,
                            args.output_dir.parent / "pickscore" / f"step-{step:06d}",
                            device=device,
                            process_index=accelerator.process_index,
                            num_processes=accelerator.num_processes,
                            pickscore_processor_id=args.pickscore_processor,
                            pickscore_model_id=args.pickscore_model,
                            local_files_only=args.local_files_only,
                            wait_fn=accelerator.wait_for_everyone,
                        )
                    finally:
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(cuda_rng, device)
                    if eval_logs:
                        accelerator.log(eval_logs, step=step)
                        mode_str = "EMA" if args.ema_decay > 0.0 else "live"
                        print(f"Step {step} PickScore ({mode_str}): {eval_logs['eval/pickscore']:.5f}", flush=True)
            if step == total:
                progress.close()
                accelerator.end_training()
                return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_model_name_or_path", required=True,
                        help="Path or Hugging Face ID for Stable Diffusion 1.5.")
    parser.add_argument("--dataset_config", type=Path, required=True,
                        help="Path to pairwise preference JSONL manifest.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--logging_dir", type=Path, required=True)
    parser.add_argument("--learning_rate", type=float, default=3.2e-7)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--train_batch_size", type=int, default=1, help="Preference pairs per GPU per micro-step.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--cubo_variant", choices=("cubo_a", "form_a"), default="cubo_a",
                        help="Loss variant: 'cubo_a' (Bounded Adaptive chi^2 Rényi, default) or 'form_a' (v1/v3).")
    parser.add_argument("--cubo_u0", type=float, default=0.015,
                        help="[cubo_a] Relative KL trust scale u_0 > 0 in P_{u_0}(k) = c_max*(k - u_0*atan(k/u_0)).")
    parser.add_argument("--cubo_c_max", type=float, default=1.0,
                        help="[cubo_a] Asymptotic Rényi excess c_max > 0 (default 1.0 => alpha in (1, 2], chi^2 CUBO).")
    parser.add_argument("--cubo_alpha", type=float, default=1.5,
                        help="[form_a] Rényi-alpha upper-bound order (alpha > 1.0; 2.0 is canonical chi^2 CUBO).")
    parser.add_argument("--cubo_beta", type=float, default=70.0,
                        help="Logistic preference inverse temperature beta > 0 on dimensionless m_cubo.")
    parser.add_argument("--cubo_lambda_w", type=float, default=0.5,
                        help="Weight on Winner-ELBO manifold anchor rel_dw (default 0.5).")
    parser.add_argument("--cubo_ref_floor", type=float, default=0.01,
                        help="Numerical floor on paired timestep variance scale s_pair (0.01 cubo_a/v1; 0.06 v3).")
    parser.add_argument("--cubo_kl_quad", type=float, default=0.0,
                        help="[form_a] 2nd-order chi^2 convex KL trust-region barrier kappa >= 0.0 (0.0 v1; 25.0 v3).")
    parser.add_argument("--ema_decay", type=float, default=0.0,
                        help="Optional float32 EMA decay for saved/eval weights (0.0 = live weights; 0.995 = EMA).")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--min_timestep", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_train_steps", type=int, default=None, help="Run continuously when omitted.")
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--eval_prompts", type=Path, default=None,
                        help="Optional JSONL prompt manifest for distributed PickScore evaluation.")
    parser.add_argument("--pickscore_processor", default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    parser.add_argument("--pickscore_model", default="yuvalkirstain/PickScore_v1")
    parser.add_argument("--allow_truncation", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--seed", type=int, default=771825)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise SystemExit("--max_train_steps must be positive")
    if not (math.isfinite(args.cubo_u0) and args.cubo_u0 > 0.0):
        raise SystemExit("--cubo_u0 must be finite and positive")
    if not (math.isfinite(args.cubo_c_max) and args.cubo_c_max > 0.0):
        raise SystemExit("--cubo_c_max must be finite and positive")
    if not (math.isfinite(args.cubo_alpha) and args.cubo_alpha > 1.0):
        raise SystemExit("--cubo_alpha must be finite and strictly > 1.0")
    if not (math.isfinite(args.cubo_beta) and args.cubo_beta > 0.0):
        raise SystemExit("--cubo_beta must be finite and positive")
    if not (math.isfinite(args.cubo_lambda_w) and args.cubo_lambda_w >= 0.0):
        raise SystemExit("--cubo_lambda_w must be finite and non-negative")
    if not (math.isfinite(args.cubo_ref_floor) and args.cubo_ref_floor > 0.0):
        raise SystemExit("--cubo_ref_floor must be finite and positive")
    if not (math.isfinite(args.cubo_kl_quad) and args.cubo_kl_quad >= 0.0):
        raise SystemExit("--cubo_kl_quad must be finite and non-negative")
    if not (math.isfinite(args.ema_decay) and 0.0 <= args.ema_decay < 1.0):
        raise SystemExit("--ema_decay must be in [0, 1)")
    train(args)
