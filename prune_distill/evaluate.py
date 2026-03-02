#!/usr/bin/env python3
"""
Benchmark evaluation using EleutherAI lm-evaluation-harness.

Evaluates any HuggingFace causal LM on standard LLM benchmarks and
prints a comparison table.

Supported benchmarks:
  hellaswag, mmlu, arc_easy, arc_challenge, winogrande,
  truthfulqa_mc2, gsm8k, humaneval, piqa, lambada_openai

Usage:
  # Evaluate a single model
  python evaluate.py --model ./distilled_model --tasks hellaswag,mmlu,arc_easy

  # Compare student vs teacher
  python evaluate.py \\
    --model ./distilled_model \\
    --baseline deepseek-ai/DeepSeek-R1-Distill-Llama-8B \\
    --tasks all \\
    --output ./eval_results.json
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Optional, List, Dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark registry
# ─────────────────────────────────────────────────────────────────────────────

BENCHMARK_GROUPS = {
    "core": [
        "hellaswag",
        "arc_easy",
        "arc_challenge",
        "winogrande",
        "piqa",
    ],
    "knowledge": [
        "mmlu",
        "truthfulqa_mc2",
    ],
    "reasoning": [
        "gsm8k",
        "mathqa",
    ],
    "language": [
        "lambada_openai",
    ],
    "all": [
        "hellaswag",
        "arc_easy",
        "arc_challenge",
        "winogrande",
        "piqa",
        "mmlu",
        "truthfulqa_mc2",
        "gsm8k",
        "lambada_openai",
    ],
}

# Human-readable benchmark names and their primary metric
BENCHMARK_META = {
    "hellaswag":       ("HellaSwag",       "acc_norm"),
    "arc_easy":        ("ARC-Easy",        "acc_norm"),
    "arc_challenge":   ("ARC-Challenge",   "acc_norm"),
    "winogrande":      ("WinoGrande",      "acc"),
    "piqa":            ("PIQA",            "acc_norm"),
    "mmlu":            ("MMLU (5-shot)",   "acc"),
    "truthfulqa_mc2":  ("TruthfulQA MC2",  "acc"),
    "gsm8k":           ("GSM8K",           "exact_match"),
    "lambada_openai":  ("LAMBADA",         "acc"),
    "humaneval":       ("HumanEval",       "pass@1"),
    "mathqa":          ("MathQA",          "acc"),
}

# Number of few-shot examples per benchmark
FEW_SHOT_MAP = {
    "hellaswag":      10,
    "arc_easy":        0,
    "arc_challenge":  25,
    "winogrande":      5,
    "piqa":            0,
    "mmlu":            5,
    "truthfulqa_mc2":  0,
    "gsm8k":           5,
    "lambada_openai":  0,
    "humaneval":       0,
    "mathqa":          0,
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="LLM/SLM benchmark evaluation")
    p.add_argument("--model", required=True,
                   help="Model to evaluate: HuggingFace ID or local path")
    p.add_argument("--baseline", default=None,
                   help="Baseline (teacher) model for comparison table")
    p.add_argument("--tasks", default="core",
                   help=(
                       "Comma-separated benchmark names, or group name: "
                       "'core', 'knowledge', 'reasoning', 'all'. "
                       "Example: 'hellaswag,mmlu,arc_easy'"
                   ))
    p.add_argument("--output", default="./eval_results.json",
                   help="Path to save evaluation results JSON")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Evaluation batch size")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", default="cuda",
                   help="Device: cuda or cpu")
    p.add_argument("--max-batch-size", type=int, default=None,
                   help="Override max batch size in lm-eval")
    p.add_argument("--token", default=None, help="HuggingFace API token")
    p.add_argument("--limit", type=float, default=None,
                   help="Fraction or count of samples to use per task (for fast testing)")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable result caching")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Task expansion
# ─────────────────────────────────────────────────────────────────────────────

def expand_tasks(task_str: str) -> List[str]:
    """Convert task string to list of task names."""
    if task_str in BENCHMARK_GROUPS:
        return BENCHMARK_GROUPS[task_str]
    tasks = [t.strip() for t in task_str.split(",")]
    # Expand any group names within the list
    expanded = []
    for t in tasks:
        if t in BENCHMARK_GROUPS:
            expanded.extend(BENCHMARK_GROUPS[t])
        else:
            expanded.append(t)
    return list(dict.fromkeys(expanded))  # deduplicate, preserve order


# ─────────────────────────────────────────────────────────────────────────────
# lm-eval runner
# ─────────────────────────────────────────────────────────────────────────────

def run_lm_eval(
    model_path: str,
    tasks: List[str],
    batch_size: int,
    dtype: str,
    device: str,
    token: Optional[str],
    limit: Optional[float],
    no_cache: bool,
) -> Dict:
    """Run lm-evaluation-harness and return results dict."""
    try:
        import lm_eval
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        logger.error(
            "lm-eval not installed. Run: pip install lm-eval>=0.4.3"
        )
        sys.exit(1)

    # Determine few-shot config per task
    task_manager = lm_eval.tasks.TaskManager()

    logger.info(f"Evaluating: {model_path}")
    logger.info(f"Tasks: {tasks}")

    # Build model args for HFLM
    model_args = f"pretrained={model_path},dtype={dtype},trust_remote_code=True"
    if token:
        model_args += f",token={token}"

    try:
        results = evaluator.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=None,  # use per-task defaults
            batch_size=batch_size,
            device=device,
            limit=limit,
            cache_requests=(not no_cache),
            log_samples=False,
        )
    except Exception as e:
        logger.error(f"lm-eval failed: {e}")
        logger.info("Falling back to per-task evaluation…")
        results = {"results": {}}
        for task in tasks:
            try:
                n_shot = FEW_SHOT_MAP.get(task, 0)
                r = evaluator.simple_evaluate(
                    model="hf",
                    model_args=model_args,
                    tasks=[task],
                    num_fewshot=n_shot,
                    batch_size=batch_size,
                    device=device,
                    limit=limit,
                    cache_requests=(not no_cache),
                )
                results["results"].update(r.get("results", {}))
            except Exception as te:
                logger.warning(f"Task {task} failed: {te}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Result extraction & display
# ─────────────────────────────────────────────────────────────────────────────

def extract_scores(results: Dict, tasks: List[str]) -> Dict[str, Optional[float]]:
    """Pull the primary metric score for each task."""
    scores = {}
    raw = results.get("results", {})
    for task in tasks:
        meta = BENCHMARK_META.get(task, (task, "acc"))
        metric_key = meta[1]

        if task in raw:
            task_results = raw[task]
            # lm-eval v0.4+ uses comma-separated key like "acc,none"
            score = None
            for key_variant in [metric_key, f"{metric_key},none", f"{metric_key},flexible-extract"]:
                if key_variant in task_results:
                    score = task_results[key_variant]
                    break
            if score is None:
                # Try any acc key
                for k, v in task_results.items():
                    if "acc" in k or "exact_match" in k or "pass" in k:
                        score = v
                        break
            scores[task] = score
        else:
            scores[task] = None
    return scores


def print_comparison_table(
    tasks: List[str],
    student_scores: Dict[str, Optional[float]],
    baseline_scores: Optional[Dict[str, Optional[float]]] = None,
    student_label: str = "Student",
    baseline_label: str = "Teacher",
):
    """Print a rich comparison table."""
    try:
        from rich.console import Console
        from rich.table import Table
        console = Console()

        table = Table(title="Benchmark Comparison", show_lines=True)
        table.add_column("Benchmark", style="bold cyan", min_width=20)
        table.add_column(student_label, justify="center", min_width=12)
        if baseline_scores:
            table.add_column(baseline_label, justify="center", min_width=12)
            table.add_column("Ratio", justify="center", min_width=10)

        for task in tasks:
            display_name = BENCHMARK_META.get(task, (task, ""))[0]
            s_score = student_scores.get(task)
            s_str = f"{s_score*100:.2f}%" if s_score is not None else "N/A"

            if baseline_scores:
                b_score = baseline_scores.get(task)
                b_str = f"{b_score*100:.2f}%" if b_score is not None else "N/A"
                if s_score is not None and b_score is not None and b_score > 0:
                    ratio = s_score / b_score
                    color = "green" if ratio >= 0.95 else "yellow" if ratio >= 0.88 else "red"
                    ratio_str = f"[{color}]{ratio:.1%}[/{color}]"
                else:
                    ratio_str = "N/A"
                table.add_row(display_name, s_str, b_str, ratio_str)
            else:
                table.add_row(display_name, s_str)

        console.print(table)

    except ImportError:
        # Fallback: plain text table
        header = f"{'Benchmark':<25} {student_label:<15}"
        if baseline_scores:
            header += f" {baseline_label:<15} {'Ratio':<10}"
        print("\n" + "─" * len(header))
        print(header)
        print("─" * len(header))
        for task in tasks:
            display_name = BENCHMARK_META.get(task, (task, ""))[0]
            s_score = student_scores.get(task)
            s_str = f"{s_score*100:.2f}%" if s_score is not None else "N/A"
            row = f"{display_name:<25} {s_str:<15}"
            if baseline_scores:
                b_score = baseline_scores.get(task)
                b_str = f"{b_score*100:.2f}%" if b_score is not None else "N/A"
                if s_score and b_score and b_score > 0:
                    ratio_str = f"{s_score/b_score:.1%}"
                else:
                    ratio_str = "N/A"
                row += f" {b_str:<15} {ratio_str:<10}"
            print(row)
        print("─" * len(header) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(args):
    tasks = expand_tasks(args.tasks)
    logger.info(f"Tasks to evaluate: {tasks}")

    # Evaluate student
    student_results = run_lm_eval(
        model_path=args.model,
        tasks=tasks,
        batch_size=args.batch_size,
        dtype=args.dtype,
        device=args.device,
        token=args.token,
        limit=args.limit,
        no_cache=args.no_cache,
    )
    student_scores = extract_scores(student_results, tasks)

    # Evaluate baseline (teacher) if provided
    baseline_scores = None
    if args.baseline:
        logger.info(f"Evaluating baseline: {args.baseline}")
        baseline_results = run_lm_eval(
            model_path=args.baseline,
            tasks=tasks,
            batch_size=args.batch_size,
            dtype=args.dtype,
            device=args.device,
            token=args.token,
            limit=args.limit,
            no_cache=args.no_cache,
        )
        baseline_scores = extract_scores(baseline_results, tasks)

    # Print table
    student_label = Path(args.model).name if Path(args.model).exists() else args.model.split("/")[-1]
    baseline_label = (Path(args.baseline).name if args.baseline and Path(args.baseline).exists()
                      else (args.baseline.split("/")[-1] if args.baseline else "Baseline"))

    print_comparison_table(
        tasks, student_scores, baseline_scores,
        student_label=student_label,
        baseline_label=baseline_label,
    )

    # Save results
    output = {
        "student_model": args.model,
        "baseline_model": args.baseline,
        "tasks": tasks,
        "student_scores": student_scores,
        "baseline_scores": baseline_scores,
        "student_raw": student_results.get("results", {}),
        "baseline_raw": baseline_results.get("results", {}) if baseline_scores else {},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Results saved to {args.output}")

    # Compute average retention
    if baseline_scores:
        ratios = []
        for task in tasks:
            s = student_scores.get(task)
            b = baseline_scores.get(task)
            if s is not None and b is not None and b > 0:
                ratios.append(s / b)
        if ratios:
            avg = sum(ratios) / len(ratios)
            logger.info(f"\nAverage accuracy retention: {avg:.1%} ({avg*100:.1f}% of teacher)")

    return output


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args)
