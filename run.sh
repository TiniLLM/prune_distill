#!/usr/bin/env bash
# ============================================================
#  LLM → SLM: Prune + Distill + Evaluate
#  Quick-start shell wrapper
#
#  Usage:
#    bash run.sh <preset>               # run a named preset
#    bash run.sh custom <args...>       # pass raw args to pipeline.py
#
#  Presets:
#    deepseek-3b        DeepSeek-R1 8B → 3B
#    deepseek-1b        DeepSeek-R1 8B → 1B
#    kimi-3b            Kimi Moonlight 16B → 3B
#    kimi-1b            Kimi Moonlight 16B → 1B
#    llama-3b           LLaMA-3.1 8B → 3B
#    llama-1b           LLaMA-3.1 8B → 1B
#    mistral-3b         Mistral 7B → 3B
#    qwen-3b            Qwen2.5 7B → 3B
#    phi-1b             Phi-4 14B → 1B
#    eval-only          Evaluate an existing model
#    prune-only         Prune only (no distillation)
#
# ============================================================

set -euo pipefail

# ── Color output ────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${GREEN}[INFO]${RESET} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET} $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*" >&2; }
header()  { echo -e "\n${BOLD}${CYAN}$*${RESET}\n"; }

# ── Check Python & deps ─────────────────────────────────────
check_env() {
    if ! command -v python3 &>/dev/null; then
        error "python3 not found. Please install Python 3.10+"
        exit 1
    fi
    if ! python3 -c "import torch" 2>/dev/null; then
        warn "PyTorch not installed. Run: pip install -r requirements.txt"
    fi
    PYTHON=python3
}

# ── GPU info ─────────────────────────────────────────────────
show_gpu_info() {
    if command -v nvidia-smi &>/dev/null; then
        info "GPU Info:"
        nvidia-smi --query-gpu=name,memory.total,memory.free \
                   --format=csv,noheader,nounits 2>/dev/null \
            | while IFS=, read -r name total free; do
                echo "  GPU: $name | Total: ${total}MiB | Free: ${free}MiB"
              done
    else
        warn "nvidia-smi not found — CPU mode"
    fi
}

# ── HuggingFace token ─────────────────────────────────────────
HF_TOKEN="${HF_TOKEN:-}"
TOKEN_FLAG=""
if [[ -n "$HF_TOKEN" ]]; then
    TOKEN_FLAG="--token $HF_TOKEN"
    info "HuggingFace token loaded from \$HF_TOKEN"
fi

# ── Common flags ──────────────────────────────────────────────
COMMON_FLAGS="--dtype bfloat16 --gradient-checkpointing $TOKEN_FLAG"

# ═════════════════════════════════════════════════════════════
# PRESETS
# ═════════════════════════════════════════════════════════════

run_deepseek_3b() {
    header "DeepSeek-R1 8B → 3B SLM"
    $PYTHON pipeline.py \
        --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
        --output-dir ./output/deepseek-3b \
        --target-size 3B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 3 \
        --distill-batch-size 2 \
        --distill-grad-accum 8 \
        --distill-lr 2e-5 \
        --temperature 2.0 \
        --alpha 0.7 \
        --feature-alpha 0.1 \
        --eval-tasks hellaswag,mmlu,arc_easy,arc_challenge,winogrande \
        $COMMON_FLAGS
}

run_deepseek_1b() {
    header "DeepSeek-R1 8B → 1B SLM"
    $PYTHON pipeline.py \
        --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
        --output-dir ./output/deepseek-1b \
        --target-size 1B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 5 \
        --distill-batch-size 2 \
        --distill-grad-accum 16 \
        --distill-lr 1e-5 \
        --temperature 3.0 \
        --alpha 0.8 \
        --feature-alpha 0.15 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_kimi_3b() {
    header "Kimi Moonlight 16B → 3B SLM"
    $PYTHON pipeline.py \
        --model moonshotai/Moonlight-16B-A3B-Instruct \
        --output-dir ./output/kimi-3b \
        --target-size 3B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 3 \
        --distill-batch-size 2 \
        --distill-grad-accum 8 \
        --temperature 2.0 \
        --alpha 0.7 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_kimi_1b() {
    header "Kimi Moonlight 16B → 1B SLM"
    $PYTHON pipeline.py \
        --model moonshotai/Moonlight-16B-A3B-Instruct \
        --output-dir ./output/kimi-1b \
        --target-size 1B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 5 \
        --distill-batch-size 2 \
        --distill-grad-accum 16 \
        --temperature 3.0 \
        --alpha 0.8 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_llama_3b() {
    header "LLaMA-3.1 8B → 3B SLM"
    $PYTHON pipeline.py \
        --model meta-llama/Llama-3.1-8B \
        --output-dir ./output/llama-3b \
        --target-size 3B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 3 \
        --distill-batch-size 2 \
        --distill-grad-accum 8 \
        --temperature 2.0 \
        --alpha 0.7 \
        --feature-alpha 0.1 \
        --eval-tasks hellaswag,mmlu,arc_easy,arc_challenge,winogrande,truthfulqa_mc2 \
        $COMMON_FLAGS
}

run_llama_1b() {
    header "LLaMA-3.1 8B → 1B SLM"
    $PYTHON pipeline.py \
        --model meta-llama/Llama-3.1-8B \
        --output-dir ./output/llama-1b \
        --target-size 1B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 5 \
        --distill-batch-size 2 \
        --distill-grad-accum 16 \
        --temperature 3.0 \
        --alpha 0.8 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_mistral_3b() {
    header "Mistral 7B → 3B SLM"
    $PYTHON pipeline.py \
        --model mistralai/Mistral-7B-v0.3 \
        --output-dir ./output/mistral-3b \
        --target-size 3B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 3 \
        --distill-batch-size 2 \
        --distill-grad-accum 8 \
        --temperature 2.0 \
        --alpha 0.7 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_qwen_3b() {
    header "Qwen2.5 7B → 3B SLM"
    $PYTHON pipeline.py \
        --model Qwen/Qwen2.5-7B \
        --output-dir ./output/qwen-3b \
        --target-size 3B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --distill-dataset c4 \
        --distill-epochs 3 \
        --distill-batch-size 2 \
        --distill-grad-accum 8 \
        --temperature 2.0 \
        --alpha 0.7 \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_phi_1b() {
    header "Phi-4 14B → 1B SLM"
    $PYTHON pipeline.py \
        --model microsoft/phi-4 \
        --output-dir ./output/phi-1b \
        --target-size 1B \
        --prune-strategy combined \
        --calibration-dataset wikitext \
        --calibration-samples 256 \
        --distill-dataset c4 \
        --distill-epochs 5 \
        --distill-batch-size 1 \
        --distill-grad-accum 32 \
        --temperature 3.0 \
        --alpha 0.8 \
        --use-lora \
        --eval-tasks core \
        $COMMON_FLAGS
}

run_eval_only() {
    header "Evaluation Only"
    if [[ -z "${MODEL_PATH:-}" ]]; then
        error "Set MODEL_PATH env var to the model to evaluate"
        error "Example: MODEL_PATH=./output/my-model bash run.sh eval-only"
        exit 1
    fi
    $PYTHON evaluate.py \
        --model "$MODEL_PATH" \
        --baseline "${BASELINE_PATH:-}" \
        --tasks "${EVAL_TASKS:-all}" \
        --batch-size 8 \
        --output "${EVAL_OUTPUT:-./eval_results.json}" \
        $TOKEN_FLAG
}

run_prune_only() {
    header "Prune Only"
    if [[ -z "${MODEL_PATH:-}" ]]; then
        error "Set MODEL_PATH env var to the source model"
        exit 1
    fi
    $PYTHON prune.py \
        --model "$MODEL_PATH" \
        --output "${OUTPUT_PATH:-./pruned_model}" \
        --target-params "${TARGET_SIZE:-3B}" \
        --prune-strategy "${PRUNE_STRATEGY:-combined}" \
        --calibration-dataset wikitext \
        --calibration-samples 512 \
        --dtype bfloat16 \
        $TOKEN_FLAG
}

# ═════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════

PRESET="${1:-help}"
shift || true

check_env
show_gpu_info

case "$PRESET" in
    deepseek-3b)   run_deepseek_3b ;;
    deepseek-1b)   run_deepseek_1b ;;
    kimi-3b)       run_kimi_3b ;;
    kimi-1b)       run_kimi_1b ;;
    llama-3b)      run_llama_3b ;;
    llama-1b)      run_llama_1b ;;
    mistral-3b)    run_mistral_3b ;;
    qwen-3b)       run_qwen_3b ;;
    phi-1b)        run_phi_1b ;;
    eval-only)     run_eval_only ;;
    prune-only)    run_prune_only ;;

    custom)
        # Pass remaining args directly to pipeline.py
        header "Custom Pipeline"
        $PYTHON pipeline.py "$@"
        ;;

    help|--help|-h|*)
        echo ""
        echo -e "${BOLD}LLM → SLM: Prune + Distill + Evaluate${RESET}"
        echo ""
        echo -e "${CYAN}Usage:${RESET}"
        echo "  bash run.sh <preset>"
        echo "  bash run.sh custom --model <id> --target-size <size> [options]"
        echo ""
        echo -e "${CYAN}Presets:${RESET}"
        echo "  deepseek-3b   DeepSeek-R1-Distill-Llama-8B → 3B"
        echo "  deepseek-1b   DeepSeek-R1-Distill-Llama-8B → 1B"
        echo "  kimi-3b       Kimi Moonlight 16B → 3B"
        echo "  kimi-1b       Kimi Moonlight 16B → 1B"
        echo "  llama-3b      LLaMA-3.1-8B → 3B"
        echo "  llama-1b      LLaMA-3.1-8B → 1B"
        echo "  mistral-3b    Mistral-7B → 3B"
        echo "  qwen-3b       Qwen2.5-7B → 3B"
        echo "  phi-1b        Phi-4 14B → 1B"
        echo "  eval-only     Evaluate MODEL_PATH (set env var)"
        echo "  prune-only    Prune MODEL_PATH (set env var)"
        echo ""
        echo -e "${CYAN}Environment variables:${RESET}"
        echo "  HF_TOKEN       HuggingFace API token (for gated models)"
        echo "  MODEL_PATH     Source model path (for eval-only/prune-only)"
        echo "  BASELINE_PATH  Baseline model for comparison (eval-only)"
        echo "  TARGET_SIZE    Target size: 1B/3B (prune-only, default: 3B)"
        echo "  EVAL_TASKS     Tasks to eval (eval-only, default: all)"
        echo ""
        echo -e "${CYAN}Examples:${RESET}"
        echo "  bash run.sh deepseek-3b"
        echo "  HF_TOKEN=hf_xxx bash run.sh llama-3b"
        echo "  bash run.sh custom --model Qwen/Qwen2.5-14B --target-size 3B --skip-eval"
        echo "  MODEL_PATH=./output/my-model bash run.sh eval-only"
        echo ""
        ;;
esac
