"""Standalone distributed PickScore evaluator for Stable Diffusion 1.5 U-Net checkpoints.

Protocol:
  - 512x512 generation with DDIMScheduler (50 inference steps, CFG=7.5, eta=0.0, per-prompt fixed seed);
  - Scoring via CLIP-ViT-H-14 processor + PickScore_v1 cosine similarity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image
import torch
from transformers import AutoModel, AutoProcessor


@torch.inference_mode()
def evaluate_pickscore_checkpoint(
    base_model: str,
    unet_dir: Path | None,
    prompt_manifest: Path,
    output_dir: Path,
    *,
    device: torch.device,
    process_index: int = 0,
    num_processes: int = 1,
    pickscore_processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    pickscore_model_id: str = "yuvalkirstain/PickScore_v1",
    batch_size: int = 8,
    score_batch_size: int = 16,
    local_files_only: bool = False,
    wait_fn=None,
) -> dict[str, float] | None:
    """Generate images across distributed shards and compute mean PickScore on rank 0."""
    rows = [json.loads(line) for line in prompt_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    images_dir = output_dir / "images"
    summary_file = output_dir / "summary.json"
    if summary_file.is_file():
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        return {"eval/pickscore": float(data["mean_pickscore_cosine"])} if process_index == 0 else None

    if process_index == 0:
        images_dir.mkdir(parents=True, exist_ok=True)
    if wait_fn is not None:
        wait_fn()

    pending = [
        (row, images_dir / f"{row.get('image_uid', f'prompt_{idx:04d}')}.png")
        for idx, row in enumerate(rows)
        if not (images_dir / f"{row.get('image_uid', f'prompt_{idx:04d}')}.png").is_file()
    ]
    shard = pending[process_index::num_processes]

    if shard:
        pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_files_only,
        )
        if unet_dir is not None:
            pipe.unet = UNet2DConditionModel.from_pretrained(
                unet_dir, torch_dtype=torch.bfloat16, local_files_only=True
            )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        pipe = pipe.to(device)

        for start in range(0, len(shard), batch_size):
            batch = shard[start:start + batch_size]
            gens = [torch.Generator(device=device).manual_seed(int(row["seed"])) for row, _ in batch]
            imgs = pipe(
                [row["caption"] for row, _ in batch],
                height=512,
                width=512,
                num_inference_steps=50,
                guidance_scale=7.5,
                eta=0.0,
                generator=gens,
            ).images
            for (_, path), img in zip(batch, imgs, strict=True):
                tmp = path.with_suffix(".tmp.png")
                img.save(tmp)
                tmp.replace(path)
        del pipe
        torch.cuda.empty_cache()

    if wait_fn is not None:
        wait_fn()

    if process_index != 0:
        return None

    processor = AutoProcessor.from_pretrained(pickscore_processor_id, local_files_only=local_files_only)
    scorer = AutoModel.from_pretrained(pickscore_model_id, local_files_only=local_files_only).eval().to(device)

    all_scores: list[float] = []
    for start in range(0, len(rows), score_batch_size):
        batch_rows = rows[start:start + score_batch_size]
        imgs = [
            Image.open(images_dir / f"{r.get('image_uid', f'prompt_{start + i:04d}')}.png").convert("RGB")
            for i, r in enumerate(batch_rows)
        ]
        image_inputs = processor(images=imgs, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        text_inputs = processor(
            text=[r["caption"] for r in batch_rows],
            padding=True, truncation=True, max_length=77, return_tensors="pt",
        ).to(device)
        img_embs = scorer.get_image_features(**image_inputs)
        img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
        txt_embs = scorer.get_text_features(**text_inputs)
        txt_embs = txt_embs / txt_embs.norm(dim=-1, keepdim=True)
        cos = (txt_embs * img_embs).sum(dim=-1).float().cpu().tolist()
        all_scores.extend(cos)

    del processor, scorer
    torch.cuda.empty_cache()

    mean_score = statistics.fmean(all_scores)
    summary = {
        "base_model": base_model,
        "unet_dir": str(unet_dir) if unet_dir is not None else None,
        "prompts": len(rows),
        "mean_pickscore_cosine": mean_score,
        "inference": {"width": 512, "height": 512, "steps": 50, "cfg": 7.5, "sampler": "DDIM", "eta": 0.0},
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"eval/pickscore": mean_score}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--unet_dir", type=Path, default=None)
    parser.add_argument("--prompt_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--pickscore_processor", default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    parser.add_argument("--pickscore_model", default="yuvalkirstain/PickScore_v1")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    res = evaluate_pickscore_checkpoint(
        args.base_model,
        args.unet_dir,
        args.prompt_manifest,
        args.output_dir,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        pickscore_processor_id=args.pickscore_processor,
        pickscore_model_id=args.pickscore_model,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(res, indent=2))
