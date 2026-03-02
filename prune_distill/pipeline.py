#!/usr/bin/env python3
"""
End-to-end LLM → SLM Pipeline

Orchestrates: Prune → Distill → Evaluate

Supports any HuggingFace decoder-only model:
  DeepSeek, Kimi (Moonshot), LLaMA, Mistral, Qwen, Gemma, Phi, etc.

Usage:
  # Full pipeline: DeepSeek 8B → 3B student
  python pipeline.py \\
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \\
    --output-dir ./output/deepseek-3b \\
    --target-size 3B

  # Kimi → 1B student
  python pipeline.py \\
    --model moonshotai/Moonlight-16B-A3B-Instruct \\
    --output-dir ./output/kimi-1b \\
    --target-size 1B \\
    --prune-strategy combined \\
    --distill-dataset c4 \\
    --distill-epochs 3

  # Skip pruning, distill from existing pruned model
  python pipeline.py \\
    --model meta-llama/Llama-3.1-8B \\
    --student-path ./my_pruned_model \\
    --output-dir ./output/llama-3b \\
    --skip-prune

  # Evaluate only
  python pipeline.py \\
    --model ./my_distilled_model \\
    --baseline meta-llama/Llama-3.1-8B \\
    --skip-prune --skip-distill
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Full LLM → SLM pipeline: prune + distill + evaluate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Core ─────────────────────────────────────────────────────────────────
    p.add_argument("--model", required=True,
                   help="Source LLM: HuggingFace model ID or local path")
    p.add_argument("--output-dir", default="./output",
                   help="Root output directory (subdirs created automatically)")
    p.add_argument("--target-size", default="3B",
                   help="Target model size: '1B', '1.5B', '3B', etc.")
    p.add_argument("--token", default=None,
                   help="HuggingFace API token for gated models")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)

    # ── Pipeline control ──────────────────────────────────────────────────────
    p.add_argument("--skip-prune", action="store_true",
                   help="Skip pruning step (use --student-path to supply pre-pruned model)")
    p.add_argument("--skip-distill", action="store_true",
                   help="Skip distillation step")
    p.add_argument("--skip-eval", action="store_true",
                   help="Skip evaluation step")
    p.add_argument("--student-path", default=None,
                   help="Path to pre-pruned student model (used when --skip-prune)")

    # ── Pruning ───────────────────────────────────────────────────────────────
    p.add_argument("--prune-strategy", default="combined",
                   choices=["width", "depth", "combined"])
    p.add_argument("--calibration-dataset", default="wikitext",
                   choices=["wikitext", "c4", "ptb", "openwebtext"])
    p.add_argument("--calibration-samples", type=int, default=512)
    p.add_argument("--max-calib-length", type=int, default=2048)

    # ── Distillation ──────────────────────────────────────────────────────────
    p.add_argument("--distill-dataset", default="c4",
                   choices=["c4", "wikitext", "openwebtext", "alpaca", "dolly", "slim_pajama"])
    p.add_argument("--distill-epochs", type=int, default=3)
    p.add_argument("--distill-batch-size", type=int, default=2)
    p.add_argument("--distill-grad-accum", type=int, default=8)
    p.add_argument("--distill-lr", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--feature-alpha", type=float, default=0.1)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--use-lora", action="store_true",
                   help="Use LoRA adapters during distillation")
    p.add_argument("--distill-num-samples", type=int, default=None,
                   help="Limit distillation samples (useful for quick experiments)")

    # ── Evaluation ────────────────────────────────────────────────────────────
    p.add_argument("--eval-tasks", default="core",
                   help="Evaluation benchmarks (see evaluate.py for options)")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--baseline", default=None,
                   help="Baseline model for comparison (defaults to --model)")
    p.add_argument("--eval-limit", type=float, default=None,
                   help="Fraction of eval data to use (e.g. 0.1 for fast testing)")

    # ── Logging ───────────────────────────────────────────────────────────────
    p.add_argument("--wandb", action="store_true",
                   help="Enable Weights & Biases logging")
    p.add_argument("--run-name", default=None)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Stage runners (invoke submodules directly, not subprocess)
# ─────────────────────────────────────────────────────────────────────────────

def run_prune_stage(args, pruned_dir: Path) -> bool:
    """Run the pruning stage."""
    logger.info("=" * 60)
    logger.info("STAGE 1: STRUCTURED PRUNING")
    logger.info("=" * 60)

    # Import and run prune directly
    import types, sys

    prune_args = types.SimpleNamespace(
        model=args.model,
        output=str(pruned_dir),
        target_params=args.target_size,
        prune_strategy=args.prune_strategy,
        calibration_dataset=args.calibration_dataset,
        calibration_samples=args.calibration_samples,
        max_length=args.max_calib_length,
        dtype=args.dtype,
        device="auto",
        token=args.token,
        seed=args.seed,
        head_prune_ratio=None,
        neuron_prune_ratio=None,
        layer_prune_ratio=None,
    )

    try:
        from prune import run_pruning
        run_pruning(prune_args)
        logger.info(f"Pruning complete. Student saved to: {pruned_dir}")
        return True
    except Exception as e:
        logger.error(f"Pruning failed: {e}")
        raise


def run_distill_stage(args, teacher_path: str, student_path: str, distilled_dir: Path) -> bool:
    """Run the knowledge distillation stage."""
    logger.info("=" * 60)
    logger.info("STAGE 2: KNOWLEDGE DISTILLATION")
    logger.info("=" * 60)

    import types

    distill_args = types.SimpleNamespace(
        teacher=teacher_path,
        student=student_path,
        output=str(distilled_dir),
        token=args.token,
        dataset=args.distill_dataset,
        num_samples=args.distill_num_samples,
        max_length=2048,
        epochs=args.distill_epochs,
        batch_size=args.distill_batch_size,
        gradient_accumulation=args.distill_grad_accum,
        lr=args.distill_lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        temperature=args.temperature,
        alpha=args.alpha,
        feature_alpha=args.feature_alpha,
        layer_mapping="uniform",
        dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        use_lora=args.use_lora,
        lora_rank=16,
        lora_alpha=32.0,
        save_steps=500,
        logging_steps=50,
        seed=args.seed,
        wandb=args.wandb,
        run_name=args.run_name,
    )

    try:
        from distill import run_distillation
        run_distillation(distill_args)
        logger.info(f"Distillation complete. Model saved to: {distilled_dir}")
        return True
    except Exception as e:
        logger.error(f"Distillation failed: {e}")
        raise


def run_eval_stage(args, model_path: str, baseline_path: str, eval_dir: Path) -> dict:
    """Run evaluation benchmarks."""
    logger.info("=" * 60)
    logger.info("STAGE 3: BENCHMARK EVALUATION")
    logger.info("=" * 60)

    import types

    eval_args = types.SimpleNamespace(
        model=model_path,
        baseline=baseline_path,
        tasks=args.eval_tasks,
        output=str(eval_dir / "eval_results.json"),
        batch_size=args.eval_batch_size,
        dtype=args.dtype,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu",
        token=args.token,
        limit=args.eval_limit,
        no_cache=False,
        max_batch_size=None,
    )

    try:
        from evaluate import run_evaluation
        results = run_evaluation(eval_args)
        logger.info(f"Evaluation complete. Results saved to: {eval_dir}")
        return results
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Hardware info
# ─────────────────────────────────────────────────────────────────────────────

def log_system_info():
    import torch
    import platform
    logger.info(f"Platform : {platform.system()} {platform.release()}")
    logger.info(f"Python   : {sys.version.split()[0]}")
    logger.info(f"PyTorch  : {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / (1024 ** 3)
            logger.info(f"GPU {i}    : {props.name} ({mem_gb:.1f} GB VRAM)")
    else:
        logger.warning("No GPU detected — training will be very slow on CPU")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    start_time = time.time()

    log_system_info()

    # ── Directory layout ─────────────────────────────────────────────────────
    model_name = Path(args.model).name if Path(args.model).exists() else args.model.split("/")[-1]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = args.run_name or f"{model_name}_{args.target_size}_{run_id}"

    output_root = Path(args.output_dir) / run_tag
    pruned_dir  = output_root / "1_pruned"
    distill_dir = output_root / "2_distilled"
    eval_dir    = output_root / "3_eval"

    output_root.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run directory: {output_root}")

    # Save run config
    with open(output_root / "pipeline_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Stage 1: Prune ────────────────────────────────────────────────────────
    if args.skip_prune:
        if args.student_path:
            pruned_model_path = args.student_path
        else:
            pruned_model_path = args.model
        logger.info(f"Skipping pruning. Using student: {pruned_model_path}")
    else:
        run_prune_stage(args, pruned_dir)
        pruned_model_path = str(pruned_dir)

    # ── Stage 2: Distill ──────────────────────────────────────────────────────
    if args.skip_distill:
        final_model_path = pruned_model_path
        logger.info("Skipping distillation.")
    else:
        run_distill_stage(args, args.model, pruned_model_path, distill_dir)
        final_model_path = str(distill_dir)

    # ── Stage 3: Evaluate ─────────────────────────────────────────────────────
    if not args.skip_eval:
        baseline = args.baseline or args.model
        eval_dir.mkdir(parents=True, exist_ok=True)
        results = run_eval_stage(args, final_model_path, baseline, eval_dir)
    else:
        logger.info("Skipping evaluation.")
        results = {}

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    hours, rem = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(rem, 60)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Source model   : {args.model}")
    logger.info(f"Target size    : {args.target_size}")
    logger.info(f"Final model    : {final_model_path}")
    logger.info(f"Total time     : {hours:02d}h {minutes:02d}m {seconds:02d}s")
    logger.info(f"Output dir     : {output_root}")
    logger.info("=" * 60)

    summary = {
        "source_model": args.model,
        "target_size": args.target_size,
        "prune_strategy": args.prune_strategy,
        "distill_dataset": args.distill_dataset,
        "final_model_path": final_model_path,
        "elapsed_seconds": int(elapsed),
        "stages_run": {
            "prune": not args.skip_prune,
            "distill": not args.skip_distill,
            "eval": not args.skip_eval,
        },
        "eval_results": results.get("student_scores", {}),
    }
    with open(output_root / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Summary saved to {output_root / 'pipeline_summary.json'}")


if __name__ == "__main__":
    main()
