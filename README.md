# RTX run kit

Runs the full 16K to 1M comparison on one NVIDIA RTX GPU (built for the RTX 5070 Ti, 16 GB, Ubuntu).

What it runs: all 5 models (Qwen2.5-7B-1M, Llama-3-8B-1M, MegaBeam-Mistral-7B, Gemma-3-4B, Granite-3.1-8B), at all 7 lengths (16K, 32K, 64K, 128K, 256K, 512K, 1M), with every method:

- Main comparison: FA2 (exact), Quest, KIVI 2-bit, ShadowKV, SnapKV, StreamingLLM, PopKV, OURS Fast and OURS High-Acc
- Review comparison: SparQ and FIER, against FA2 and OURS
- HashAttention: runs once its trained mappings are added to `hash_weights/`

When a length does not fit in this GPU's memory or the machine's RAM, that cell is recorded as not runnable. It is never skipped silently.

## How to run

You need an NVIDIA driver, the CUDA 12.8+ toolkit (`nvcc`), about 80 GB of free disk and an internet connection.
The 5 models are 71 GB. They are stored in a `.hf_cache` folder inside the cloned folder, so clone onto a drive with enough room. To keep them somewhere else, run `HF_HOME=/path/on/a/bigger/drive/hf bash run.sh`.

```bash
git clone https://github.com/shahzaibshazoo/bitplane-rtx-run.git
cd bitplane-rtx-run
bash run.sh
```

That's all. The first run installs PyTorch and the other packages into `.venv` and downloads the models. Close browsers and other big apps before you start, because the long lengths need most of the RAM.

- It takes roughly 3 to 5 hours. You can stop with Ctrl+C at any time and run `bash run.sh` again later. Finished cells are kept.
- When it finishes it prints `DONE. Send back this one file: .../rtx_results_<date>.tar.gz`. Send that file back.

## Running only one part

```bash
bash run.sh main     # main comparison only
bash run.sh review   # SparQ and FIER only
bash run.sh hash     # HashAttention only (after: git pull)
```

## If something fails

- `not enough free disk space`: the script checks the room before it downloads anything and tells you how much is missing. Free up space or use a bigger drive with `HF_HOME=/path/on/a/bigger/drive/hf bash run.sh`. Finished downloads are kept.
- `nvcc not found`: install the CUDA toolkit with `sudo apt-get install -y cuda-toolkit-12-8` (from NVIDIA's CUDA apt repo).
- `python3-venv missing`: `sudo apt-get install -y python3-venv python3-dev build-essential ninja-build`
- Any other error: send back the newest file in `logs/`.
