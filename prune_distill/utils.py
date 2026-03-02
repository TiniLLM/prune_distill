#!/usr/bin/env python3
"""
Shared utilities for the LLM → SLM pruning and distillation pipeline.
"""

import os
import re
import json
import logging
import math
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter count helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count total (or trainable) parameters in a model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_params(n: int) -> str:
    """Format parameter count as human-readable string."""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def parse_target_params(target: str) -> int:
    """Convert '1B', '3B', '1.5B', '750M' etc. to integer."""
    target = target.strip().upper()
    multipliers = {"B": 1_000_000_000, "M": 1_000_000, "K": 1_000}
    for suffix, mult in multipliers.items():
        if target.endswith(suffix):
            return int(float(target[:-1]) * mult)
    return int(target)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def get_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping.get(dtype_str, torch.bfloat16)


def load_model_and_tokenizer(
    model_id: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    token: Optional[str] = None,
    use_flash_attention: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
):
    """
    Load a HuggingFace causal LM and its tokenizer.
    Supports DeepSeek, Kimi, LLaMA, Mistral, Qwen, Gemma, Phi, etc.
    """
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    logger.info(f"Loading tokenizer for: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        token=token,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    torch_dtype = get_dtype(dtype)

    model_kwargs = dict(
        trust_remote_code=True,
        token=token,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )

    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
        )
    elif load_in_8bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    if use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    logger.info(f"Loading model: {model_id} [{dtype}]")
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.eval()

    n_params = count_parameters(model)
    logger.info(f"Loaded model with {format_params(n_params)} parameters")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Calibration / training data
# ─────────────────────────────────────────────────────────────────────────────

def load_calibration_data(
    dataset_name: str,
    tokenizer,
    num_samples: int = 512,
    max_length: int = 2048,
    seed: int = 42,
) -> List[torch.Tensor]:
    """
    Load tokenized calibration data for importance scoring.
    Supported: wikitext, c4, ptb, openwebtext, slim_pajama
    """
    from datasets import load_dataset

    logger.info(f"Loading calibration data: {dataset_name} ({num_samples} samples)")
    np.random.seed(seed)

    dataset_configs = {
        "wikitext": ("wikitext", "wikitext-2-raw-v1", "train", "text"),
        "ptb": ("ptb_text_only", None, "train", "sentence"),
        "c4": ("allenai/c4", "en", "train", "text"),
        "openwebtext": ("openwebtext", None, "train", "text"),
        "slim_pajama": ("cerebras/SlimPajama-627B", None, "train", "text"),
    }

    if dataset_name not in dataset_configs:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(dataset_configs.keys())}")

    name, config, split, text_key = dataset_configs[dataset_name]

    streaming = dataset_name in ("c4", "slim_pajama")
    if config:
        dataset = load_dataset(name, config, split=split, streaming=streaming, trust_remote_code=True)
    else:
        dataset = load_dataset(name, split=split, streaming=streaming, trust_remote_code=True)

    calibration_tokens: List[torch.Tensor] = []
    for item in dataset:
        text = item[text_key] if isinstance(item, dict) else item
        if not text or len(text.strip()) < 50:
            continue
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        ids = enc["input_ids"]
        if ids.shape[1] < 32:
            continue
        calibration_tokens.append(ids)
        if len(calibration_tokens) >= num_samples:
            break

    logger.info(f"Collected {len(calibration_tokens)} calibration samples")
    return calibration_tokens


def load_training_dataset(
    dataset_name: str,
    tokenizer,
    max_length: int = 2048,
    num_samples: Optional[int] = None,
    seed: int = 42,
):
    """Load and tokenize a training dataset for distillation."""
    from datasets import load_dataset

    dataset_map = {
        "c4": ("allenai/c4", "en", "train"),
        "wikitext": ("wikitext", "wikitext-2-raw-v1", "train"),
        "openwebtext": ("openwebtext", None, "train"),
        "alpaca": ("tatsu-lab/alpaca", None, "train"),
        "dolly": ("databricks/databricks-dolly-15k", None, "train"),
        "slim_pajama": ("cerebras/SlimPajama-627B", None, "train"),
    }

    if dataset_name not in dataset_map:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    name, config, split = dataset_map[dataset_name]
    streaming = dataset_name in ("c4", "slim_pajama")

    if config:
        dataset = load_dataset(name, config, split=split, streaming=streaming, trust_remote_code=True)
    else:
        dataset = load_dataset(name, split=split, streaming=streaming, trust_remote_code=True)

    # Determine text field
    text_field = "text"
    if dataset_name == "alpaca":
        text_field = "instruction"
    elif dataset_name == "dolly":
        text_field = "instruction"

    def tokenize(examples):
        texts = examples.get(text_field, examples.get("text", [""]))
        if isinstance(texts, str):
            texts = [texts]
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    if streaming:
        return dataset, text_field
    else:
        if num_samples:
            dataset = dataset.select(range(min(num_samples, len(dataset))))
        tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
        tokenized.set_format("torch")
        return tokenized, text_field


# ─────────────────────────────────────────────────────────────────────────────
# Architecture introspection
# ─────────────────────────────────────────────────────────────────────────────

def get_model_architecture(model) -> Dict:
    """Extract architecture info from a HuggingFace LM config."""
    cfg = model.config
    info = {
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_layers": getattr(cfg, "num_hidden_layers", None),
        "num_attention_heads": getattr(cfg, "num_attention_heads", None),
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", None)),
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "head_dim": None,
        "architecture": type(model).__name__,
        "model_type": getattr(cfg, "model_type", "unknown"),
    }
    if info["hidden_size"] and info["num_attention_heads"]:
        info["head_dim"] = info["hidden_size"] // info["num_attention_heads"]
    return info


def is_llama_style(model) -> bool:
    """Check if the model follows LLaMA-style architecture (most modern models do)."""
    cfg = model.config
    model_type = getattr(cfg, "model_type", "").lower()
    llama_types = {
        "llama", "mistral", "qwen2", "deepseek", "deepseek_v2",
        "gemma", "gemma2", "phi", "phi3", "internlm2", "baichuan",
        "yi", "falcon", "moonshot", "cohere",
    }
    return any(t in model_type for t in llama_types)


def get_transformer_layers(model) -> List[nn.Module]:
    """Return the list of transformer decoder layers."""
    # Standard HF layout
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers
    raise ValueError("Cannot locate transformer layers. Check model architecture.")


# ─────────────────────────────────────────────────────────────────────────────
# Misc utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def print_model_summary(model, label: str = "Model"):
    arch = get_model_architecture(model)
    n = count_parameters(model)
    logger.info(
        f"\n{'─'*50}\n"
        f"  {label}\n"
        f"  Parameters : {format_params(n)}\n"
        f"  Layers     : {arch['num_layers']}\n"
        f"  Attn Heads : {arch['num_attention_heads']} "
        f"(KV: {arch['num_key_value_heads']})\n"
        f"  Hidden     : {arch['hidden_size']}\n"
        f"  FFN        : {arch['intermediate_size']}\n"
        f"  Model Type : {arch['model_type']}\n"
        f"{'─'*50}"
    )


def save_json(data: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved JSON to {path}")


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
