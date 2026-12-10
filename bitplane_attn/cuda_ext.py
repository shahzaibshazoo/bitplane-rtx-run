"""JIT compiler and SASS 0-multiply auditor for BitPlane-Attn V3.2 CUDA kernels.

Supports NVIDIA Blackwell RTX 5070 Ti (sm_120), Ada L4/RTX 4090 (sm_89),
Ampere A100/RTX 3090 (sm_80/sm_86), and Turing T4 (sm_75).
"""
import os
import pathlib
import re
import shutil
import subprocess
from typing import Any, Dict, Optional

import torch
from torch.utils.cpp_extension import load_inline

_EXT_CACHE = None
_KERNEL_PATH = pathlib.Path(__file__).resolve().parent / "_kernels.cu"


def detect_cuda_arch() -> str:
    """Auto-detects the active CUDA compute capability (e.g., '12.0' for RTX 5070 Ti)."""
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(0)
    return f"{major}.{minor}"


def get_device_profile() -> Dict[str, Any]:
    """Returns hardware telemetry profile for VRAM-adaptive defaults."""
    host_ram_gb = -1.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_ram_gb = int(line.split()[1]) / 1e6
                    break
    except Exception:
        pass

    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "CPU",
            "sm": "cpu",
            "sm_count": 0,
            "vram_gb": 0.0,
            "vram_gib": 0.0,
            "host_ram_gb": host_ram_gb,
            "is_16gb_class": False,
            "cuda_version": None,
            "pytorch_version": torch.__version__,
        }

    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = props.total_memory / 1e9
    vram_gib = props.total_memory / (1024 ** 3)
    return {
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "sm": f"sm_{cap[0]}{cap[1]}",
        "compute_cap": f"{cap[0]}.{cap[1]}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": float(vram_gb),
        "vram_gib": float(vram_gib),
        "host_ram_gb": float(host_ram_gb),
        "is_16gb_class": bool(vram_gb < 22.0),
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
    }


def resolve_cuda_home() -> Optional[str]:
    """Auto-discovers a valid CUDA toolkit root (CUDA_HOME) containing bin/nvcc.

    Checks CUDA_HOME/CUDA_PATH env vars, PATH (`which nvcc`), versioned
    `/usr/local/cuda-13*` / `/usr/local/cuda-12.*` / `/usr/local/cuda` directories,
    and `/usr/lib/nvidia-cuda-toolkit`. Sets `CUDA_HOME` and `PATH` in `os.environ`
    when found so `torch.utils.cpp_extension.load_inline` succeeds out-of-the-box.
    """
    candidates = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)

    nvcc_in_path = shutil.which("nvcc")
    if nvcc_in_path:
        candidates.append(str(pathlib.Path(nvcc_in_path).resolve().parent.parent))

    # Prefer newest versioned toolkit (CUDA 12.8+ required for Blackwell sm_120)
    usr_local = pathlib.Path("/usr/local")
    if usr_local.is_dir():
        versioned = sorted(
            [str(p) for p in usr_local.glob("cuda-*") if p.is_dir()],
            reverse=True,
        )
        candidates.extend(versioned)
    candidates.extend(["/usr/local/cuda", "/usr/lib/nvidia-cuda-toolkit"])

    for root in candidates:
        nvcc_path = pathlib.Path(root) / "bin" / "nvcc"
        if nvcc_path.is_file():
            resolved = str(pathlib.Path(root).resolve())
            os.environ["CUDA_HOME"] = resolved
            cuda_bin = str(pathlib.Path(resolved) / "bin")
            if cuda_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{cuda_bin}:{os.environ.get('PATH', '')}"
            return resolved
    return None


def get_cuda_ext(verbose: bool = False, force_rebuild: bool = False):
    """Compiles (or loads cached) BitPlane-Attn V3.2 + SOTA CUDA extension."""
    global _EXT_CACHE
    if _EXT_CACHE is not None and not force_rebuild:
        return _EXT_CACHE

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to compile and run BitPlane-Attn CUDA kernels.")

    cuda_home = resolve_cuda_home()
    if cuda_home is None:
        raise RuntimeError(
            "CUDA Toolkit (nvcc) not found, so CUDA_HOME cannot be set.\n"
            "PyTorch includes the CUDA runtime, but compiling custom CUDA kernels requires nvcc.\n"
            "On Ubuntu 22.04/24.04 for RTX 5070 Ti (sm_120, requires CUDA 12.8+), install CUDA 12.8 Toolkit:\n"
            "  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$(lsb_release -rs | tr -d .)/x86_64/cuda-keyring_1.1-1_all.deb\n"
            "  sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update && sudo apt-get install -y cuda-toolkit-12-8\n"
            "  export CUDA_HOME=/usr/local/cuda-12.8 && export PATH=$CUDA_HOME/bin:$PATH\n"
            "Then re-run: source .venv/bin/activate && python scripts/verify_equivalence.py"
        )

    arch = detect_cuda_arch()
    # Set TORCH_CUDA_ARCH_LIST cleanly if not explicitly overridden by user
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch

    cuda_src = _KERNEL_PATH.read_text(encoding="utf-8")
    arch_tag = arch.replace(".", "")
    ext_name = f"bitplane_attn_v32i_sm{arch_tag}"

    _EXT_CACHE = load_inline(
        name=ext_name,
        cpp_sources="",
        cuda_sources=cuda_src,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=verbose,
    )
    return _EXT_CACHE


def audit_sass_zero_mul(ext: Optional[Any] = None) -> Dict[str, Any]:
    """Disassembles the compiled CUDA binary via cuobjdump -sass and asserts 0 FP/INT muls
    in the pure bit-plane scorer (bp_v32_popc_scorer_0mul_audit)."""
    if ext is None:
        ext = get_cuda_ext()

    cuda_home = resolve_cuda_home()
    cuobj = None
    if cuda_home:
        cand = os.path.join(cuda_home, "bin", "cuobjdump")
        if os.path.exists(cand):
            cuobj = cand
    if not cuobj:
        cuobj = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"

    cap = torch.cuda.get_device_capability(0)
    sass = subprocess.check_output([cuobj, "-sass", ext.__file__], text=True)
    audit: Dict[str, Any] = {"sm": f"sm_{cap[0]}{cap[1]}", "so_path": ext.__file__}

    for gnum in ("4", "5", "7", "8"):
        marker = f"bp_v3_fused_popc_splitk_kernelILi{gnum}E"
        pos = sass.find(marker)
        if pos >= 0:
            end = sass.find("\n\t\t..", pos + 200)
            if end < 0:
                end = sass.find("Function :", pos + 50)
            blk = sass[pos:end] if end > pos else sass[pos : pos + 80000]
            insns = [l for l in blk.splitlines() if "/*" in l and "*/" in l]
            popcs = sum(1 for l in insns if "POPC" in l)
            lop3s = sum(1 for l in insns if "LOP3" in l)
            audit[f"GRP_{gnum}"] = {
                "sass_insns": len(insns),
                "popc": popcs,
                "lop3": lop3s,
            }

    for gnum in ("1", "2", "4"):
        marker = f"bp_v3_fused_popc_splitk_d256_kernelILi{gnum}E"
        pos = sass.find(marker)
        if pos >= 0:
            end = sass.find("\n\t\t..", pos + 200)
            if end < 0:
                end = sass.find("Function :", pos + 50)
            blk = sass[pos:end] if end > pos else sass[pos : pos + 80000]
            insns = [l for l in blk.splitlines() if "/*" in l and "*/" in l]
            popcs = sum(1 for l in insns if "POPC" in l)
            lop3s = sum(1 for l in insns if "LOP3" in l)
            audit[f"D256_GRP_{gnum}"] = {
                "sass_insns": len(insns),
                "popc": popcs,
                "lop3": lop3s,
            }

    m_sc = re.search(r"bp_v32_popc_scorer_0mul_audit(?!_d256)", sass)
    pos_sc = m_sc.start() if m_sc is not None else -1
    if pos_sc < 0:
        raise RuntimeError("Could not find bp_v32_popc_scorer_0mul_audit in SASS disassembly.")

    end_sc = sass.find("\n\t\t..", pos_sc + 100)
    if end_sc < 0:
        end_sc = sass.find("Function :", pos_sc + 50)
    blk_sc = sass[pos_sc:end_sc] if end_sc > pos_sc else sass[pos_sc : pos_sc + 40000]
    ins_sc = [l for l in blk_sc.splitlines() if "/*" in l and "*/" in l]
    popc_sc = sum(1 for l in ins_sc if "POPC" in l)
    lop3_sc = sum(1 for l in ins_sc if "LOP3" in l)
    fp_muls = sum(
        1
        for l in ins_sc
        if any(op in l for op in ("FMUL", "FFMA", "DMUL", "DFMA", "HMUL", "HFMA"))
    )
    int_imul = sum(1 for l in ins_sc if "IMUL" in l)

    verified = bool(popc_sc > 0 and fp_muls == 0 and int_imul == 0)
    audit["scorer_0mul_audit"] = {
        "verified_0mul": verified,
        "sass_insns": len(ins_sc),
        "popc": popc_sc,
        "lop3": lop3_sc,
        "fp_mul_fma": fp_muls,
        "imul": int_imul,
    }
    if not verified:
        raise AssertionError(f"SASS 0-mul audit FAILED: {audit['scorer_0mul_audit']}")

    pos_sc256 = sass.find("bp_v32_popc_scorer_0mul_audit_d256")
    if pos_sc256 >= 0:
        end_sc256 = sass.find("\n\t\t..", pos_sc256 + 100)
        if end_sc256 < 0:
            end_sc256 = sass.find("Function :", pos_sc256 + 50)
        blk_256 = sass[pos_sc256:end_sc256] if end_sc256 > pos_sc256 else sass[pos_sc256 : pos_sc256 + 60000]
        ins_256 = [l for l in blk_256.splitlines() if "/*" in l and "*/" in l]
        popc_256 = sum(1 for l in ins_256 if "POPC" in l)
        lop3_256 = sum(1 for l in ins_256 if "LOP3" in l)
        fp_256 = sum(1 for l in ins_256 if any(op in l for op in ("FMUL", "FFMA", "DMUL", "DFMA", "HMUL", "HFMA")))
        im_256 = sum(1 for l in ins_256 if "IMUL" in l)
        ver_256 = bool(popc_256 > 0 and fp_256 == 0 and im_256 == 0)
        audit["scorer_0mul_audit_d256"] = {
            "verified_0mul": ver_256,
            "sass_insns": len(ins_256),
            "popc": popc_256,
            "lop3": lop3_256,
            "fp_mul_fma": fp_256,
            "imul": im_256,
        }
        if not ver_256:
            raise AssertionError(f"SASS 0-mul D=256 audit FAILED: {audit['scorer_0mul_audit_d256']}")
    return audit
