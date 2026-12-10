"""Download the 5 benchmark models into the Hugging Face cache, after checking that the disk has room.

    python download_models.py            check the space, then download (resumes, skips finished files)
    python download_models.py --check    only report how much is still to download and how much room there is

Exit code 0 = ready, 2 = not enough free disk space, anything else = network or download problem.
The cache folder comes from HF_HOME (run.sh sets it to a folder next to this file).
"""
import argparse
import os
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct-1M",
    "gradientai/Llama-3-8B-Instruct-Gradient-1048k",
    "aws-prototyping/MegaBeam-Mistral-7B-512k",
    "unsloth/gemma-3-4b-it",
    "ibm-granite/granite-3.1-8b-instruct",
]
SKIP = (".bin", ".pth", ".pt", ".gguf", ".onnx", ".msgpack", ".h5")  # the safetensors copy is enough
MARGIN_GB = 3.0  # headroom for temporary files while a download finishes
GB = 1e9


def list_files(api, repo_id):
    """(file name, size in bytes) for every file that is downloaded from this repo."""
    info = api.model_info(repo_id, files_metadata=True)
    return [(s.rfilename, s.size or 0) for s in info.siblings
            if not s.rfilename.endswith(SKIP) and not s.rfilename.startswith("original/")]


def is_cached(repo_id, filename):
    return isinstance(try_to_load_from_cache(repo_id, filename), str)


def partial_bytes(cache_dir):
    """Bytes already on disk in unfinished downloads. They are resumed, so they do not need new room."""
    total = 0
    for root, _, names in os.walk(cache_dir):
        for name in names:
            if name.endswith(".incomplete"):
                total += os.path.getsize(os.path.join(root, name))
    return total


def make_plan(api, models=MODELS):
    """One entry per model: (repo id, all files, files still missing from the cache)."""
    steps = []
    for rid in models:
        files = list_files(api, rid)
        steps.append((rid, files, [(f, n) for f, n in files if not is_cached(rid, f)]))
    return steps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check the disk space, download nothing")
    args = ap.parse_args(argv)

    os.makedirs(HF_HUB_CACHE, exist_ok=True)
    steps = make_plan(HfApi(), MODELS)
    need = max(0, sum(n for _, _, missing in steps for _, n in missing) - partial_bytes(HF_HUB_CACHE))
    free = shutil.disk_usage(HF_HUB_CACHE).free
    print(f"[DISK] model cache folder: {HF_HUB_CACHE}", flush=True)
    print(f"[DISK] still to download: {need / GB:.1f} GB. Free on that drive: {free / GB:.1f} GB "
          f"(plus {MARGIN_GB:.0f} GB headroom).", flush=True)
    if free < need + MARGIN_GB * GB:
        short = (need + MARGIN_GB * GB - free) / GB
        print(f"[DISK] NOT ENOUGH SPACE. Short by {short:.1f} GB. Finished files are kept, so fix this and run again:\n"
              "         1. free up space on that drive, or\n"
              "         2. keep the models on a bigger drive:   HF_HOME=/path/on/a/bigger/drive/hf bash run.sh",
              flush=True)
        return 2
    if args.check:
        return 0
    for i, (rid, files, missing) in enumerate(steps, 1):
        left = sum(n for _, n in missing)
        print(f"[{i}/{len(steps)}] {rid}: {len(files)} files, {len(missing)} still to download ({left / GB:.1f} GB)",
              flush=True)
        for filename, _ in missing:
            hf_hub_download(rid, filename)
    print("[DOWNLOAD] all models ready", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
