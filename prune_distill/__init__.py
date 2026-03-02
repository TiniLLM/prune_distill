# prune_distill — LLM → SLM via Structured Pruning + Knowledge Distillation
from .prune import MimiPruner, prune_model
from .distill import DistillationTrainer, distill
from .evaluate import evaluate_model
from .utils import load_model, count_parameters

__version__ = "0.1.0"
__all__ = [
    "MimiPruner", "prune_model",
    "DistillationTrainer", "distill",
    "evaluate_model",
    "load_model", "count_parameters",
]
