#!/usr/bin/env bash
# RTX desktop run. One command does everything:
#     bash run.sh            setup + checks + main comparison + SparQ/FIER comparison + results archive
#     bash run.sh main       only the main comparison (FA2, Quest, KIVI, ShadowKV, SnapKV, StreamingLLM, PopKV, OURS)
#     bash run.sh review     only the SparQ / FIER comparison (vs FA2 and OURS)
#     bash run.sh hash       only HashAttention (vs FA2). Needs hash_weights/*.pt, pushed to this repo when trained
# Safe to stop with Ctrl+C and start again: finished cells are kept and skipped (resume).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"
WHAT="${1:-all}"
mkdir -p results logs
LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 1. environment ----------
find_cuda_home() {
    [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]] && { echo "${CUDA_HOME}"; return 0; }
    command -v nvcc >/dev/null 2>&1 && { dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")"; return 0; }
    for d in /usr/local/cuda-13.* /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda; do
        [[ -x "${d}/bin/nvcc" ]] && { echo "${d}"; return 0; }
    done
    return 1
}
command -v nvidia-smi >/dev/null 2>&1 || { say "ERROR: nvidia-smi not found. Install the NVIDIA driver first."; exit 1; }
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | sed 's/^/[GPU] /'
CH="$(find_cuda_home || true)"
if [[ -z "${CH}" ]]; then
    say "ERROR: CUDA toolkit (nvcc) not found. The kernels compile on first use and need CUDA 12.8 or newer."
    say "       Ubuntu: sudo apt-get install -y cuda-toolkit-12-8   (from NVIDIA's CUDA apt repo), then run again."
    exit 1
fi
export CUDA_HOME="${CH}" PATH="${CH}/bin:${PATH}" LD_LIBRARY_PATH="${CH}/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')}"
say "CUDA_HOME=${CUDA_HOME} ($(nvcc --version | tail -n1)), arch ${TORCH_CUDA_ARCH_LIST}"

if [[ -z "${PY:-}" ]]; then
    if [[ ! -x .venv/bin/python ]]; then
        say "Creating .venv (first run only)"
        python3 -m venv .venv || { say "ERROR: python3-venv missing. sudo apt-get install -y python3-venv python3-dev build-essential ninja-build"; exit 1; }
    fi
    PY="${HERE}/.venv/bin/python"
fi
if ! "${PY}" -c "import torch; assert torch.cuda.is_available(); torch.ones(1, device='cuda')" 2>/dev/null; then
    say "Installing PyTorch with CUDA 12.8 (first run only, a few GB)"
    "${PY}" -m pip install -q --upgrade pip wheel setuptools
    "${PY}" -m pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128 || exit 1
fi
if ! "${PY}" -c "import transformers, accelerate, bitsandbytes, sentencepiece, pynvml, psutil, ninja, datasets" 2>/dev/null; then
    say "Installing Python packages (first run only)"
    "${PY}" -m pip install -q "transformers>=4.51" accelerate bitsandbytes sentencepiece protobuf nvidia-ml-py psutil ninja numpy datasets || exit 1
fi
"${PY}" -c "import torch, transformers; print('[ENV] torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0))"

# ---------- 2. machine checks ----------
# The 5 models are 71 GB. They are kept in .hf_cache next to this script (the drive you cloned onto),
# not in ~/.cache, which is often a small partition. Set HF_HOME yourself to use another drive.
export HF_HOME="${HF_HOME:-${HERE}/.hf_cache}"
mkdir -p "${HF_HOME}/hub"
RAM_GB=$(free -g | awk '/^Mem:/{print $7}')
say "Model cache: ${HF_HOME}. Free RAM: ${RAM_GB:-?} GB (close browsers and big apps)."
OLD_HUB="${HOME}/.cache/huggingface/hub"
for m in Qwen--Qwen2.5-7B-Instruct-1M gradientai--Llama-3-8B-Instruct-Gradient-1048k aws-prototyping--MegaBeam-Mistral-7B-512k \
         unsloth--gemma-3-4b-it ibm-granite--granite-3.1-8b-instruct; do
    if [[ "${HF_HOME}/hub" != "${OLD_HUB}" && -d "${OLD_HUB}/models--${m}" && ! -e "${HF_HOME}/hub/models--${m}" ]]; then
        say "NOTE: ${m//--//} is already in ${OLD_HUB}. To reuse it instead of downloading again (and free that drive): mv \"${OLD_HUB}/models--${m}\" \"${HF_HOME}/hub/\""
    fi
done

# ---------- 3. correctness checks ----------
say "Unit tests for SparQ / FIER / HashAttention reference code"
PYTHONPATH="${HERE}" "${PY}" tests/test_review_methods.py | tail -n 3 || { say "ERROR: unit tests failed, stopping."; exit 1; }
sha256sum bitplane_attn/*.py bitplane_attn/_kernels.cu benchmarks/*.py tests/*.py > results/SHIPPED_SHA256.txt

export PYTHONPATH="${HERE}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_plan() {   # $1 = plan file, $2 = runner script, $3 = output json, $4... = extra runner flags
    local plan="$1" runner="$2" out="$3" args n=0 total
    shift 3
    total=$(wc -l < "${plan}")
    while read -r _ args; do
        n=$((n + 1))
        say "GROUP ${n}/${total} START: ${args}"
        # shellcheck disable=SC2086
        "${PY}" -u "${runner}" --profile t4 --out "${out}" --resume "$@" ${args} < /dev/null
        say "GROUP ${n}/${total} END rc=$?: ${args}"
    done < "${plan}"
}

# ---------- 3b. download all 5 models first, with visible byte progress ----------
say "Downloading the 5 models (71 GB, finished files are skipped). The disk space is checked first. Progress bars show bytes per file."
"${PY}" download_models.py < /dev/null
RC=$?
if [[ ${RC} -eq 2 ]]; then
    say "ERROR: not enough free disk space for the models, see above. Nothing was downloaded."
    exit 1
elif [[ ${RC} -ne 0 ]]; then
    say "ERROR: model download failed. Check the internet connection and run again (it resumes)."
    exit 1
fi

# ---------- 4. main comparison (about 2 to 4 h) ----------
if [[ "${WHAT}" == "all" || "${WHAT}" == "main" ]]; then
    say "MAIN comparison: 5 models, 16K to 1M"
    run_plan .plan_main.txt benchmarks/gpu_5arch_fp16_decisive.py results/rtx5070ti_5arch_16k_1m.json
fi

# ---------- 5. SparQ / FIER comparison (about 1 h) ----------
if [[ "${WHAT}" == "all" || "${WHAT}" == "review" ]]; then
    say "REVIEW comparison: SparQ and FIER vs FA2 and OURS (HashAttention needs trained mappings, recorded as not available)"
    run_plan .plan_review.txt benchmarks/gpu_competitors_review.py results/rtx5070ti_review_16k_1m.json
fi

# ---------- 6. HashAttention (needs the trained mappings) ----------
if [[ "${WHAT}" == "all" || "${WHAT}" == "hash" ]]; then
    if ls hash_weights/*.pt >/dev/null 2>&1; then
        say "HASHATTENTION comparison vs FA2, mappings: $(ls hash_weights/*.pt | xargs -n1 basename | tr '\n' ' ')"
        run_plan .plan_review.txt benchmarks/gpu_competitors_review.py results/rtx5070ti_review_hash_16k_1m.json \
            --only-hash --hash-weights-dir "${HERE}/hash_weights"
    else
        say "HashAttention skipped: no trained mappings in hash_weights/ yet. Later: git pull && bash run.sh hash"
    fi
fi

# ---------- 7. archive ----------
ARC="rtx_results_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "${ARC}" results logs
say "DONE. Send back this one file: ${HERE}/${ARC}"
