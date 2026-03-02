#!/usr/bin/env python3
"""
LLM Structured Pruning — Minitron-style Width + Depth Pruning

Supports any LLaMA-architecture model: DeepSeek, Kimi, Mistral, Qwen, Gemma, Phi, etc.

References:
  - NVIDIA Minitron: https://arxiv.org/abs/2407.14679
  - LLM-Pruner:      https://arxiv.org/abs/2305.11627
  - Wanda:           https://arxiv.org/abs/2306.11695

Usage:
  python prune.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
                  --output ./pruned_model \
                  --target-params 3B \
                  --prune-strategy combined
"""

import os
import sys
import copy
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

# ── local utilities ──────────────────────────────────────────────────────────
from utils import (
    count_parameters, format_params, parse_target_params,
    load_model_and_tokenizer, load_calibration_data,
    get_model_architecture, get_transformer_layers,
    print_model_summary, save_json, set_seed,
)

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
        description="Structured pruning: LLM → SLM (Minitron-style)"
    )
    p.add_argument("--model", required=True,
                   help="HuggingFace model ID or local path")
    p.add_argument("--output", default="./pruned_model",
                   help="Output directory for pruned model")
    p.add_argument("--target-params", default="3B",
                   help="Target parameter count, e.g. '1B', '3B', '1.5B'")
    p.add_argument("--prune-strategy", default="combined",
                   choices=["width", "depth", "combined"],
                   help="Pruning strategy")
    p.add_argument("--calibration-dataset", default="wikitext",
                   choices=["wikitext", "c4", "ptb", "openwebtext"],
                   help="Dataset for importance score calibration")
    p.add_argument("--calibration-samples", type=int, default=512,
                   help="Number of calibration samples")
    p.add_argument("--max-length", type=int, default=2048,
                   help="Max token length per calibration sample")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--token", default=None,
                   help="HuggingFace API token (for gated models)")
    p.add_argument("--seed", type=int, default=42)
    # Fine-grained ratio overrides
    p.add_argument("--head-prune-ratio", type=float, default=None,
                   help="Override: fraction of attention heads to prune (0–1)")
    p.add_argument("--neuron-prune-ratio", type=float, default=None,
                   help="Override: fraction of MLP neurons to prune (0–1)")
    p.add_argument("--layer-prune-ratio", type=float, default=None,
                   help="Override: fraction of layers to prune (0–1)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Importance Scorer
# ─────────────────────────────────────────────────────────────────────────────

class MimiImportanceScorer:
    """
    Collects activation-based importance scores for:
      - Attention heads   → output L2-norm per head
      - MLP neurons       → activation magnitude per neuron
      - Transformer layers → mean output L2-norm
    Matches the Minitron sensitivity analysis methodology.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.cfg = model.config
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)

        # Accumulation buffers
        self._head_acc: Dict[int, List[torch.Tensor]] = {}
        self._neuron_acc: Dict[int, List[torch.Tensor]] = {}
        self._layer_acc: Dict[int, List[float]] = {}
        self._hooks: List = []

    # ── Hook factories ────────────────────────────────────────────────────────

    def _make_attn_hook(self, idx: int):
        num_heads = self.cfg.num_attention_heads
        head_dim = self.cfg.hidden_size // num_heads

        def hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            # hidden: [B, S, H]
            B, S, H = hidden.shape
            if H != num_heads * head_dim:
                # heads already merged; approximate per-head via reshape
                pass
            reshaped = hidden.view(B, S, num_heads, head_dim)
            scores = reshaped.norm(dim=-1).mean(dim=(0, 1)).detach().cpu()  # [num_heads]
            self._head_acc.setdefault(idx, []).append(scores)

        return hook

    def _make_mlp_hook(self, idx: int):
        def hook(module, inp, out):
            # out: [B, S, intermediate_size]
            hidden = out[0] if isinstance(out, tuple) else out
            scores = hidden.abs().mean(dim=(0, 1)).detach().cpu()  # [ffn_dim]
            self._neuron_acc.setdefault(idx, []).append(scores)

        return hook

    def _make_layer_hook(self, idx: int):
        def hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            score = hidden.norm(dim=-1).mean().item()
            self._layer_acc.setdefault(idx, []).append(score)

        return hook

    # ── Install / remove hooks ────────────────────────────────────────────────

    def _install(self):
        for i, layer in enumerate(self.layers):
            # Attention hook — on the self_attn submodule
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            if attn is not None:
                self._hooks.append(attn.register_forward_hook(self._make_attn_hook(i)))

            # MLP hook — on the intermediate activation if available, else whole MLP
            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
            if mlp is not None:
                # For SwiGLU models, hook the gate activation function
                act_fn = getattr(mlp, "act_fn", None)
                if act_fn is not None:
                    self._hooks.append(act_fn.register_forward_hook(self._make_mlp_hook(i)))
                else:
                    self._hooks.append(mlp.register_forward_hook(self._make_mlp_hook(i)))

            # Layer hook (whole decoder block output)
            self._hooks.append(layer.register_forward_hook(self._make_layer_hook(i)))

    def _remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Main scoring loop ─────────────────────────────────────────────────────

    @torch.no_grad()
    def compute(
        self, calibration_data: List[torch.Tensor], device: torch.device
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Run calibration forward passes and return aggregated scores.

        Returns:
            head_scores   : {layer_idx: tensor[num_heads]}
            neuron_scores : {layer_idx: tensor[intermediate_size]}
            layer_scores  : {layer_idx: float}
        """
        self._install()
        self.model.eval()

        logger.info("Running calibration forward passes for importance scoring …")
        for tokens in tqdm(calibration_data, desc="Calibration"):
            try:
                tokens = tokens.to(device)
                self.model(input_ids=tokens)
            except torch.cuda.OutOfMemoryError:
                logger.warning("OOM on calibration sample — skipping")
                torch.cuda.empty_cache()
            except Exception as e:
                logger.warning(f"Error during calibration: {e}")

        self._remove()

        # Aggregate
        head_scores = {i: torch.stack(v).mean(0) for i, v in self._head_acc.items()}
        neuron_scores = {i: torch.stack(v).mean(0) for i, v in self._neuron_acc.items()}
        layer_scores = {i: float(np.mean(v)) for i, v in self._layer_acc.items()}

        logger.info(
            f"Scores collected — "
            f"layers: {len(layer_scores)}, "
            f"head layers: {len(head_scores)}, "
            f"neuron layers: {len(neuron_scores)}"
        )
        return head_scores, neuron_scores, layer_scores


# ─────────────────────────────────────────────────────────────────────────────
# Pruning ratio estimation
# ─────────────────────────────────────────────────────────────────────────────

def estimate_pruning_ratios(
    model,
    target_params: int,
    strategy: str,
    head_override: Optional[float],
    neuron_override: Optional[float],
    layer_override: Optional[float],
) -> Tuple[float, float, float]:
    """
    Given a target parameter budget, estimate per-component pruning ratios.
    Returns (head_ratio, neuron_ratio, layer_ratio).
    """
    arch = get_model_architecture(model)
    current = count_parameters(model)
    reduction = 1.0 - (target_params / current)
    logger.info(
        f"Need to reduce {format_params(current)} → {format_params(target_params)} "
        f"(reduction: {reduction:.1%})"
    )

    if head_override is not None or neuron_override is not None or layer_override is not None:
        return (
            head_override or 0.0,
            neuron_override or 0.0,
            layer_override or 0.0,
        )

    if strategy == "width":
        # Split reduction evenly between heads and neurons
        r = min(reduction * 1.2, 0.6)  # cap at 60%
        return r, r, 0.0

    elif strategy == "depth":
        # Remove layers only
        r = min(reduction * 1.5, 0.5)  # cap at 50% layers
        return 0.0, 0.0, r

    else:  # combined
        # Minitron default: 30% from depth, 70% from width
        layer_r = min(reduction * 0.5, 0.35)
        width_r = min(reduction * 0.85, 0.50)
        return width_r, width_r, layer_r


# ─────────────────────────────────────────────────────────────────────────────
# Depth pruning (layer removal)
# ─────────────────────────────────────────────────────────────────────────────

def prune_layers(model, layer_scores: Dict[int, float], ratio: float) -> nn.Module:
    """Remove the least-important transformer layers."""
    layers = get_transformer_layers(model)
    n_total = len(layers)
    n_remove = max(1, int(n_total * ratio))
    n_keep = n_total - n_remove

    # Sort layers by importance (ascending = least important first)
    sorted_layers = sorted(layer_scores.items(), key=lambda x: x[1])
    layers_to_remove = {idx for idx, _ in sorted_layers[:n_remove]}

    # Always preserve first and last layers
    layers_to_remove.discard(0)
    layers_to_remove.discard(n_total - 1)

    keep_indices = sorted(i for i in range(n_total) if i not in layers_to_remove)
    logger.info(
        f"Layer pruning: keeping {len(keep_indices)}/{n_total} layers "
        f"(removing: {sorted(layers_to_remove)})"
    )

    # Build new layer list
    new_layers = nn.ModuleList([layers[i] for i in keep_indices])

    # Patch model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        model.model.layers = new_layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        model.transformer.h = new_layers

    # Update config
    model.config.num_hidden_layers = len(new_layers)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Width pruning — Attention Heads
# ─────────────────────────────────────────────────────────────────────────────

def _prune_linear_rows(weight: torch.Tensor, keep_indices: torch.Tensor) -> nn.Linear:
    """Return a new Linear with only the specified output rows."""
    new_out = len(keep_indices)
    new_w = weight[keep_indices].clone()
    layer = nn.Linear(new_w.shape[1], new_out, bias=False, device=weight.device, dtype=weight.dtype)
    layer.weight = nn.Parameter(new_w)
    return layer


def _prune_linear_cols(weight: torch.Tensor, keep_indices: torch.Tensor) -> nn.Linear:
    """Return a new Linear with only the specified input columns."""
    new_in = len(keep_indices)
    new_w = weight[:, keep_indices].clone()
    layer = nn.Linear(new_in, new_w.shape[0], bias=False, device=weight.device, dtype=weight.dtype)
    layer.weight = nn.Parameter(new_w)
    return layer


def prune_attention_heads(model, head_scores: Dict[int, torch.Tensor], ratio: float):
    """
    Prune attention heads across all layers using global importance ranking.
    Handles both standard MHA and GQA (grouped-query attention).
    """
    cfg = model.config
    num_heads = cfg.num_attention_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
    head_dim = cfg.hidden_size // num_heads
    groups = num_heads // num_kv_heads  # heads per KV group

    # Build global ranking of (layer, head_local_idx, score)
    all_scores = []
    for layer_idx, scores in head_scores.items():
        for h, s in enumerate(scores.tolist()):
            all_scores.append((layer_idx, h, s))

    all_scores.sort(key=lambda x: x[2])  # ascending: low score = prune
    n_total = len(all_scores)
    n_prune = int(n_total * ratio)

    # Decide which (layer, head) to prune
    pruned = set((li, hi) for li, hi, _ in all_scores[:n_prune])
    logger.info(f"Attention head pruning: removing {n_prune}/{n_total} heads globally")

    layers = get_transformer_layers(model)
    for layer_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is None:
            continue

        heads_to_keep_q = [h for h in range(num_heads) if (layer_idx, h) not in pruned]
        if len(heads_to_keep_q) == num_heads:
            continue  # nothing to prune here

        # Map Q heads → KV heads (GQA)
        kv_to_keep = sorted(set(h // groups for h in heads_to_keep_q))
        n_new_q = len(heads_to_keep_q)
        n_new_kv = len(kv_to_keep)

        # Indices in weight space
        q_row_idx = torch.tensor(
            [h * head_dim + d for h in heads_to_keep_q for d in range(head_dim)],
            dtype=torch.long,
        )
        kv_row_idx = torch.tensor(
            [h * head_dim + d for h in kv_to_keep for d in range(head_dim)],
            dtype=torch.long,
        )
        o_col_idx = q_row_idx  # o_proj columns correspond to Q heads

        # Prune projections if they exist
        for proj_name, row_idx in [("q_proj", q_row_idx), ("k_proj", kv_row_idx), ("v_proj", kv_row_idx)]:
            proj = getattr(attn, proj_name, None)
            if proj is not None and hasattr(proj, "weight"):
                new_proj = _prune_linear_rows(proj.weight, row_idx)
                setattr(attn, proj_name, new_proj)

        o_proj = getattr(attn, "o_proj", None)
        if o_proj is not None and hasattr(o_proj, "weight"):
            new_o = _prune_linear_cols(o_proj.weight, o_col_idx)
            setattr(attn, "o_proj", new_o)

    # Update config
    model.config.num_attention_heads = num_heads - int(n_total / len(layers) * ratio + 0.5)
    model.config.num_attention_heads = max(1, model.config.num_attention_heads)
    if hasattr(model.config, "num_key_value_heads"):
        model.config.num_key_value_heads = max(1, model.config.num_attention_heads // groups)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Width pruning — MLP Neurons
# ─────────────────────────────────────────────────────────────────────────────

def prune_mlp_neurons(model, neuron_scores: Dict[int, torch.Tensor], ratio: float):
    """
    Prune MLP intermediate neurons using global importance ranking.
    Supports LLaMA-style SwiGLU: gate_proj, up_proj, down_proj.
    """
    # Build global list
    all_scores = []
    for layer_idx, scores in neuron_scores.items():
        for n, s in enumerate(scores.tolist()):
            all_scores.append((layer_idx, n, s))

    all_scores.sort(key=lambda x: x[2])
    n_total = len(all_scores)
    n_prune = int(n_total * ratio)
    pruned = set((li, ni) for li, ni, _ in all_scores[:n_prune])
    logger.info(f"MLP neuron pruning: removing {n_prune}/{n_total} neurons globally")

    layers = get_transformer_layers(model)
    for layer_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        if mlp is None:
            continue

        # Figure out intermediate size for this layer
        if hasattr(mlp, "gate_proj"):
            ffn_dim = mlp.gate_proj.out_features
        elif hasattr(mlp, "up_proj"):
            ffn_dim = mlp.up_proj.out_features
        elif hasattr(mlp, "fc1"):
            ffn_dim = mlp.fc1.out_features
        else:
            continue

        keep_idx = torch.tensor(
            [n for n in range(ffn_dim) if (layer_idx, n) not in pruned],
            dtype=torch.long,
        )
        if len(keep_idx) == ffn_dim:
            continue

        # SwiGLU: gate_proj & up_proj rows, down_proj cols
        for proj_name in ("gate_proj", "up_proj"):
            proj = getattr(mlp, proj_name, None)
            if proj is not None and hasattr(proj, "weight"):
                new_proj = _prune_linear_rows(proj.weight, keep_idx)
                setattr(mlp, proj_name, new_proj)

        for proj_name in ("down_proj",):
            proj = getattr(mlp, proj_name, None)
            if proj is not None and hasattr(proj, "weight"):
                new_proj = _prune_linear_cols(proj.weight, keep_idx)
                setattr(mlp, proj_name, new_proj)

        # Standard FFN: fc1 (rows) + fc2 (cols)
        if hasattr(mlp, "fc1"):
            new_fc1 = _prune_linear_rows(mlp.fc1.weight, keep_idx)
            setattr(mlp, "fc1", new_fc1)
        if hasattr(mlp, "fc2"):
            new_fc2 = _prune_linear_cols(mlp.fc2.weight, keep_idx)
            setattr(mlp, "fc2", new_fc2)

    # Update config
    if hasattr(model.config, "intermediate_size"):
        layers_with_scores = len(neuron_scores)
        if layers_with_scores:
            sample_scores = next(iter(neuron_scores.values()))
            est_new_ffn = max(64, int(len(sample_scores) * (1 - ratio)))
            model.config.intermediate_size = est_new_ffn

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main pruning orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_pruning(args):
    set_seed(args.seed)

    # 1. Load teacher model
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        dtype=args.dtype,
        device_map=args.device,
        token=args.token,
    )
    print_model_summary(model, label="Original (Teacher)")

    # Determine the actual device for calibration tensors
    if hasattr(model, "device"):
        device = model.device
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # 2. Load calibration data
    calibration_data = load_calibration_data(
        args.calibration_dataset,
        tokenizer,
        num_samples=args.calibration_samples,
        max_length=args.max_length,
        seed=args.seed,
    )

    # 3. Compute importance scores
    scorer = MimiImportanceScorer(model)
    head_scores, neuron_scores, layer_scores = scorer.compute(calibration_data, device)

    # 4. Estimate pruning ratios
    target = parse_target_params(args.target_params)
    head_ratio, neuron_ratio, layer_ratio = estimate_pruning_ratios(
        model, target, args.prune_strategy,
        args.head_prune_ratio, args.neuron_prune_ratio, args.layer_prune_ratio,
    )
    logger.info(
        f"Pruning ratios → head: {head_ratio:.0%}  "
        f"neuron: {neuron_ratio:.0%}  layer: {layer_ratio:.0%}"
    )

    # 5. Apply pruning
    if layer_ratio > 0 and args.prune_strategy in ("depth", "combined"):
        logger.info("Applying depth pruning (layer removal)…")
        model = prune_layers(model, layer_scores, layer_ratio)

    if head_ratio > 0 and args.prune_strategy in ("width", "combined"):
        logger.info("Applying width pruning (attention heads)…")
        model = prune_attention_heads(model, head_scores, head_ratio)

    if neuron_ratio > 0 and args.prune_strategy in ("width", "combined"):
        logger.info("Applying width pruning (MLP neurons)…")
        model = prune_mlp_neurons(model, neuron_scores, neuron_ratio)

    # 6. Report
    print_model_summary(model, label="Pruned (Student)")
    compression = count_parameters(model) / parse_target_params("1B") * 1e9
    logger.info(
        f"Compression ratio: "
        f"{count_parameters(model) / (sum(p.numel() for p in model.parameters()) + 1):.2%}"
    )

    # 7. Save
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving pruned model to {output_path} …")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    # Save pruning metadata
    metadata = {
        "source_model": args.model,
        "prune_strategy": args.prune_strategy,
        "target_params": args.target_params,
        "actual_params": format_params(count_parameters(model)),
        "head_prune_ratio": head_ratio,
        "neuron_prune_ratio": neuron_ratio,
        "layer_prune_ratio": layer_ratio,
        "calibration_dataset": args.calibration_dataset,
        "calibration_samples": args.calibration_samples,
        "num_layers_final": getattr(model.config, "num_hidden_layers", "unknown"),
    }
    save_json(metadata, str(output_path / "pruning_metadata.json"))
    logger.info("Pruning complete.")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_pruning(args)
