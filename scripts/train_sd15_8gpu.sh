#!/usr/bin/env bash
set -euo pipefail

# Generic 8-GPU SD1.5 CUBO-DPO / CUBO-A launch script.
# Default parameters match the best-performing Bounded Adaptive-Order chi^2-CUBO (CUBO-A) configuration:
#   variant=cubo_a, u0=0.015, c_max=1.0, beta=70.0, lambda_w=0.5, ref_floor=0.01 (Peak 0.21309 @ s23k, 23/23 over v3).
# For Stabilized Form A (v3, Peak 0.21304 @ s35k, 0.21287 @ s37k):
#   CUBO_VARIANT=form_a CUBO_ALPHA=1.5 CUBO_BETA=70.0 CUBO_REF_FLOOR=0.06 CUBO_KL_QUAD=25.0
# For Canonical Form A (v1, Peak 0.21259 @ s16k):
#   CUBO_VARIANT=form_a CUBO_ALPHA=1.5 CUBO_BETA=50.0 CUBO_REF_FLOOR=0.01 CUBO_KL_QUAD=0.0
# Example:
#   SD15_MODEL=/path/to/stable-diffusion-v1-5 \
#   TRAIN_MANIFEST=/path/to/train.jsonl \
#   EVAL_PROMPTS=/path/to/prompts.jsonl \
#   EMA_DECAY=0.0 \
#   bash scripts/train_sd15_8gpu.sh outputs/cubo-a-live 30000

OUT_ROOT="${1:?Usage: bash scripts/train_sd15_8gpu.sh <output_root> [max_steps]}"
MAX_STEPS="${2:-30000}"

SD15_MODEL="${SD15_MODEL:?Set SD15_MODEL to a local SD1.5 path or HF repo ID}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:?Set TRAIN_MANIFEST to your pairwise preference JSONL}"
EVAL_PROMPTS="${EVAL_PROMPTS:-}"

NUM_GPUS="${NUM_GPUS:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LEARNING_RATE="${LEARNING_RATE:-3.2e-7}"
CUBO_VARIANT="${CUBO_VARIANT:-cubo_a}"
CUBO_U0="${CUBO_U0:-0.015}"
CUBO_C_MAX="${CUBO_C_MAX:-1.0}"
CUBO_ALPHA="${CUBO_ALPHA:-1.5}"
CUBO_BETA="${CUBO_BETA:-70.0}"
CUBO_LAMBDA_W="${CUBO_LAMBDA_W:-0.5}"
CUBO_REF_FLOOR="${CUBO_REF_FLOOR:-0.01}"
CUBO_KL_QUAD="${CUBO_KL_QUAD:-0.0}"
EMA_DECAY="${EMA_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
MAIN_PORT="${MAIN_PORT:-29529}"
SEED="${SEED:-771825}"

mkdir -p "$OUT_ROOT/checkpoints" "$OUT_ROOT/logs"

CMD=(
  accelerate launch
  --num_processes "$NUM_GPUS"
  --num_machines 1
  --mixed_precision bf16
  --main_process_port "$MAIN_PORT"
  --multi_gpu
  src/train_cubo_dpo.py
  --pretrained_model_name_or_path "$SD15_MODEL"
  --dataset_config "$TRAIN_MANIFEST"
  --output_dir "$OUT_ROOT/checkpoints"
  --logging_dir "$OUT_ROOT/logs"
  --gradient_accumulation_steps "$GRAD_ACCUM"
  --learning_rate "$LEARNING_RATE"
  --cubo_variant "$CUBO_VARIANT"
  --cubo_u0 "$CUBO_U0"
  --cubo_c_max "$CUBO_C_MAX"
  --cubo_alpha "$CUBO_ALPHA"
  --cubo_beta "$CUBO_BETA"
  --cubo_lambda_w "$CUBO_LAMBDA_W"
  --cubo_ref_floor "$CUBO_REF_FLOOR"
  --cubo_kl_quad "$CUBO_KL_QUAD"
  --ema_decay "$EMA_DECAY"
  --max_grad_norm "$MAX_GRAD_NORM"
  --warmup_steps 50
  --save_steps "$SAVE_STEPS"
  --max_train_steps "$MAX_STEPS"
  --seed "$SEED"
)

if [[ -n "$EVAL_PROMPTS" ]]; then
  CMD+=(--eval_prompts "$EVAL_PROMPTS")
fi

exec "${CMD[@]}"
