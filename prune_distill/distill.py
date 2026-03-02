#!/usr/bin/env python3
"""
Knowledge Distillation: Teacher LLM → Student SLM

Implements:
  1. Response-based distillation  — KL divergence on output logits (with temperature)
  2. Feature-based distillation   — MSE on hidden states (with learned projectors)
  3. Combined loss                — α·CE + (1−α)·T²·KL + β·Feature

References:
  - MiniLLM:   https://arxiv.org/abs/2306.08543
  - DistiLLM:  https://arxiv.org/abs/2402.03898
  - DistilBERT: https://arxiv.org/abs/1910.01108

Usage:
  python distill.py \\
    --teacher deepseek-ai/DeepSeek-R1-Distill-Llama-8B \\
    --student  ./pruned_model \\
    --output   ./distilled_model \\
    --dataset  c4 \\
    --epochs   3
"""

import os
import math
import json
import logging
import argparse
from pathlib import Path
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from utils import (
    count_parameters, format_params,
    load_model_and_tokenizer,
    load_training_dataset, get_transformer_layers,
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
        description="Knowledge distillation: LLM teacher → SLM student"
    )
    # Models
    p.add_argument("--teacher", required=True,
                   help="Teacher model: HuggingFace ID or local path")
    p.add_argument("--student", required=True,
                   help="Student model: HuggingFace ID or local path (pruned model)")
    p.add_argument("--output", default="./distilled_model",
                   help="Output directory for distilled student")
    p.add_argument("--token", default=None, help="HuggingFace API token")
    # Data
    p.add_argument("--dataset", default="c4",
                   choices=["c4", "wikitext", "openwebtext", "alpaca", "dolly", "slim_pajama"],
                   help="Training dataset for distillation")
    p.add_argument("--num-samples", type=int, default=None,
                   help="Limit training samples (default: use full dataset)")
    p.add_argument("--max-length", type=int, default=2048,
                   help="Max token sequence length")
    # Training
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2,
                   help="Per-device training batch size")
    p.add_argument("--gradient-accumulation", type=int, default=8,
                   help="Gradient accumulation steps (effective batch = batch_size × accumulation)")
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    p.add_argument("--warmup-ratio", type=float, default=0.05,
                   help="Fraction of total steps used for LR warmup")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # Distillation hyper-params
    p.add_argument("--temperature", type=float, default=2.0,
                   help="Softmax temperature for soft-label KD")
    p.add_argument("--alpha", type=float, default=0.7,
                   help="Weight for KD loss; (1−alpha) weights hard CE loss")
    p.add_argument("--feature-alpha", type=float, default=0.1,
                   help="Weight for feature-level distillation loss (0 to disable)")
    p.add_argument("--layer-mapping", default="uniform",
                   choices=["uniform", "first", "last"],
                   help="How to align teacher↔student layers for feature KD")
    # Efficiency
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="Enable gradient checkpointing to save VRAM")
    p.add_argument("--use-lora", action="store_true",
                   help="Use LoRA adapters on the student (memory-efficient)")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32)
    p.add_argument("--save-steps", type=int, default=500,
                   help="Save checkpoint every N optimizer steps")
    p.add_argument("--logging-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--run-name", default=None, help="W&B run name")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Hidden-state feature projectors (for feature distillation)
# ─────────────────────────────────────────────────────────────────────────────

class FeatureProjector(nn.Module):
    """Linear projector to align student hidden dim → teacher hidden dim."""

    def __init__(self, student_dim: int, teacher_dim: int):
        super().__init__()
        self.proj = nn.Linear(student_dim, teacher_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_layer_mapping(
    teacher_layers: int, student_layers: int, strategy: str
) -> Dict[int, int]:
    """Map student layer index → teacher layer index for feature distillation."""
    if strategy == "uniform":
        ratio = teacher_layers / student_layers
        return {s: min(teacher_layers - 1, int(s * ratio)) for s in range(student_layers)}
    elif strategy == "first":
        return {s: s for s in range(student_layers)}
    elif strategy == "last":
        offset = teacher_layers - student_layers
        return {s: s + offset for s in range(student_layers)}
    else:
        raise ValueError(f"Unknown layer mapping: {strategy}")


# ─────────────────────────────────────────────────────────────────────────────
# Distillation losses
# ─────────────────────────────────────────────────────────────────────────────

def kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    ignore_index: int = -100,
    labels: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Soft-label KL divergence:
      KL(teacher_soft || student_soft)  with temperature scaling.
    """
    T = temperature
    # Mask padding positions
    if labels is not None:
        mask = (labels != ignore_index).unsqueeze(-1).float()
    else:
        mask = torch.ones_like(student_logits[..., :1])

    s_log_prob = F.log_softmax(student_logits / T, dim=-1)
    t_prob = F.softmax(teacher_logits / T, dim=-1)

    loss = F.kl_div(s_log_prob, t_prob, reduction="none").sum(-1)  # [B, S]
    loss = (loss * mask.squeeze(-1)).sum() / mask.sum().clamp(min=1)
    return loss * (T ** 2)


def ce_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard cross-entropy on hard labels."""
    B, S, V = student_logits.shape
    return F.cross_entropy(
        student_logits.view(B * S, V),
        labels.view(B * S),
        ignore_index=ignore_index,
    )


def feature_distillation_loss(
    student_hiddens: List[torch.Tensor],
    teacher_hiddens: List[torch.Tensor],
    projectors: nn.ModuleList,
    layer_map: Dict[int, int],
) -> torch.Tensor:
    """MSE loss between projected student hidden states and teacher hidden states."""
    total = 0.0
    count = 0
    for s_idx, proj in enumerate(projectors):
        t_idx = layer_map.get(s_idx, s_idx)
        if t_idx >= len(teacher_hiddens):
            continue
        s_h = proj(student_hiddens[s_idx].float())
        t_h = teacher_hiddens[t_idx].float().detach()
        total += F.mse_loss(s_h, t_h)
        count += 1
    return total / max(count, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Collator for streaming / map datasets
# ─────────────────────────────────────────────────────────────────────────────

class TextDataCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tok = tokenizer
        self.max_length = max_length

    def __call__(self, examples):
        texts = [ex["text"] if isinstance(ex, dict) and "text" in ex
                 else ex.get("instruction", "") for ex in examples]
        enc = self.tok(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        labels = enc["input_ids"].clone()
        labels[labels == self.tok.pad_token_id] = -100
        enc["labels"] = labels
        return enc


class StreamingTextDataset(IterableDataset):
    """Wraps a HuggingFace streaming dataset for DataLoader compatibility."""

    def __init__(self, hf_dataset, text_field: str, tokenizer, max_length: int, max_samples: int):
        self.dataset = hf_dataset
        self.field = text_field
        self.tok = tokenizer
        self.max_length = max_length
        self.max_samples = max_samples

    def __iter__(self):
        count = 0
        for item in self.dataset:
            text = item.get(self.field, item.get("text", ""))
            if not text or len(text) < 20:
                continue
            enc = self.tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=False,
            )
            ids = enc["input_ids"][0]
            if len(ids) < 16:
                continue
            yield {"input_ids": ids, "text": text}
            count += 1
            if self.max_samples and count >= self.max_samples:
                break


def streaming_collate(batch, tokenizer, max_length):
    ids = [ex["input_ids"] for ex in batch]
    max_len = min(max(x.size(0) for x in ids), max_length)
    padded = torch.zeros(len(ids), max_len, dtype=torch.long)
    padded.fill_(tokenizer.pad_token_id)
    for i, x in enumerate(ids):
        l = min(x.size(0), max_len)
        padded[i, :l] = x[:l]
    labels = padded.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {"input_ids": padded, "attention_mask": (padded != tokenizer.pad_token_id).long(), "labels": labels}


# ─────────────────────────────────────────────────────────────────────────────
# LoRA setup (optional)
# ─────────────────────────────────────────────────────────────────────────────

def apply_lora(model, rank: int = 16, lora_alpha: float = 32.0):
    """Wrap student with LoRA adapters using PEFT."""
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        logger.warning("PEFT not installed — skipping LoRA. pip install peft")
        return model

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main distillation trainer
# ─────────────────────────────────────────────────────────────────────────────

def run_distillation(args):
    set_seed(args.seed)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # ── W&B ──────────────────────────────────────────────────────────────────
    if args.wandb:
        try:
            import wandb
            wandb.init(
                project="llm-pruning-distillation",
                name=args.run_name or f"distill-{Path(args.student).name}",
                config=vars(args),
            )
        except ImportError:
            logger.warning("wandb not installed — skipping")

    # ── Load teacher (frozen) ─────────────────────────────────────────────────
    logger.info("Loading teacher model…")
    teacher, tokenizer = load_model_and_tokenizer(
        args.teacher, dtype=args.dtype, device_map="auto", token=args.token
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print_model_summary(teacher, "Teacher")

    # ── Load student ───────────────────────────────────────────────────────────
    logger.info("Loading student model…")
    from transformers import AutoModelForCausalLM
    student, _ = load_model_and_tokenizer(
        args.student, dtype=args.dtype, device_map="auto", token=args.token
    )

    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable()

    if args.use_lora:
        student = apply_lora(student, rank=args.lora_rank, lora_alpha=args.lora_alpha)

    print_model_summary(student, "Student (before distillation)")

    # ── Feature distillation setup ────────────────────────────────────────────
    use_feature_kd = args.feature_alpha > 0
    projectors = nn.ModuleList()
    layer_map: Dict[int, int] = {}

    if use_feature_kd:
        teacher_layers = get_transformer_layers(teacher)
        student_layers = get_transformer_layers(student)
        n_t, n_s = len(teacher_layers), len(student_layers)
        layer_map = build_layer_mapping(n_t, n_s, args.layer_mapping)

        t_hidden = teacher.config.hidden_size
        s_hidden = student.config.hidden_size
        for _ in student_layers:
            projectors.append(FeatureProjector(s_hidden, t_hidden))

        device = next(student.parameters()).device
        projectors = projectors.to(device=device, dtype=torch.float32)
        logger.info(f"Feature KD: {n_s} student layers → {n_t} teacher layers (mapping: {args.layer_mapping})")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    params = list(student.parameters())
    if use_feature_kd:
        params += list(projectors.parameters())
    optimizer = torch.optim.AdamW(
        [p for p in params if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    logger.info(f"Loading dataset: {args.dataset}")
    dataset, text_field = load_training_dataset(
        args.dataset, tokenizer, max_length=args.max_length,
        num_samples=args.num_samples,
    )

    streaming = hasattr(dataset, "__iter__") and not hasattr(dataset, "__len__")

    if streaming:
        train_ds = StreamingTextDataset(
            dataset, text_field, tokenizer, args.max_length,
            max_samples=args.num_samples or 500_000,
        )
        collate_fn = lambda b: streaming_collate(b, tokenizer, args.max_length)
    else:
        train_ds = dataset
        collate_fn = None

    dataloader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(not streaming),
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    # ── Scheduler ─────────────────────────────────────────────────────────────
    if streaming:
        total_steps = args.epochs * 10_000  # estimate
    else:
        steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation)
        total_steps = args.epochs * steps_per_epoch

    warmup_steps = int(total_steps * args.warmup_ratio)

    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.1)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # ── Training loop ─────────────────────────────────────────────────────────
    global_step = 0
    best_loss = float("inf")
    student.train()

    def forward_with_hidden(model, input_ids, attention_mask, labels=None):
        """Forward pass collecting hidden states for feature KD."""
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=use_feature_kd,
        )
        return outputs

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            device = next(student.parameters()).device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch["labels"].to(device) if "labels" in batch else None

            # Teacher forward (no grad)
            with torch.no_grad():
                t_out = forward_with_hidden(teacher, input_ids, attention_mask)
                teacher_logits = t_out.logits
                teacher_hiddens = t_out.hidden_states if use_feature_kd else None

            # Student forward
            s_out = forward_with_hidden(student, input_ids, attention_mask, labels)
            student_logits = s_out.logits
            student_hiddens = s_out.hidden_states if use_feature_kd else None

            # ── Losses ─────────────────────────────────────────────────────
            loss_kl = kl_divergence_loss(
                student_logits, teacher_logits, args.temperature,
                labels=labels
            )
            loss_ce = s_out.loss if s_out.loss is not None else ce_loss(student_logits, labels)

            loss = args.alpha * loss_kl + (1 - args.alpha) * loss_ce

            if use_feature_kd and student_hiddens and teacher_hiddens:
                # Skip embedding layer (index 0), use transformer block hiddens
                s_block_hiddens = list(student_hiddens[1:])
                t_block_hiddens = list(teacher_hiddens[1:])
                loss_feat = feature_distillation_loss(
                    s_block_hiddens, t_block_hiddens, projectors, layer_map
                )
                loss = loss + args.feature_alpha * loss_feat
            else:
                loss_feat = torch.tensor(0.0)

            # Normalize for gradient accumulation
            loss = loss / args.gradient_accumulation
            loss.backward()

            epoch_loss += loss.item() * args.gradient_accumulation
            n_batches += 1

            if (step + 1) % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in params if p.requires_grad], args.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.logging_steps == 0:
                    avg_loss = epoch_loss / n_batches
                    lr_now = scheduler.get_last_lr()[0]
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "kl": f"{loss_kl.item():.4f}",
                        "ce": f"{loss_ce.item():.4f}",
                        "lr": f"{lr_now:.2e}",
                    })
                    if args.wandb:
                        try:
                            import wandb
                            wandb.log({
                                "train/loss": avg_loss,
                                "train/kl_loss": loss_kl.item(),
                                "train/ce_loss": loss_ce.item(),
                                "train/feat_loss": loss_feat.item() if hasattr(loss_feat, "item") else 0,
                                "train/lr": lr_now,
                                "step": global_step,
                            })
                        except Exception:
                            pass

                if global_step % args.save_steps == 0:
                    ckpt_path = output_path / f"checkpoint-{global_step}"
                    student.save_pretrained(str(ckpt_path))
                    tokenizer.save_pretrained(str(ckpt_path))
                    logger.info(f"Saved checkpoint → {ckpt_path}")

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        logger.info(f"Epoch {epoch+1} complete — avg loss: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            student.save_pretrained(str(output_path / "best"))
            tokenizer.save_pretrained(str(output_path / "best"))

    # ── Final save ────────────────────────────────────────────────────────────
    # Merge LoRA weights back if used
    if args.use_lora:
        try:
            student = student.merge_and_unload()
            logger.info("LoRA weights merged into base model")
        except Exception as e:
            logger.warning(f"LoRA merge failed: {e}")

    student.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print_model_summary(student, "Distilled Student (final)")

    meta = {
        "teacher": args.teacher,
        "student_source": args.student,
        "dataset": args.dataset,
        "epochs": args.epochs,
        "temperature": args.temperature,
        "alpha": args.alpha,
        "feature_alpha": args.feature_alpha,
        "final_params": format_params(count_parameters(student)),
        "final_loss": best_loss,
    }
    save_json(meta, str(output_path / "distillation_metadata.json"))
    logger.info(f"Distillation complete. Model saved to {output_path}")

    if args.wandb:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass

    return student, tokenizer


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_distillation(args)
