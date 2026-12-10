"""Tests for download_models.py. They use fake Hub objects, so they need no network and download nothing."""
import contextlib
import io
import pathlib
import sys
import tempfile
import types
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import download_models as dm  # noqa: E402

GB = 1e9
SIZES = {
    "org/a": [("model-1.safetensors", 30 * GB), ("config.json", 1e3), ("pytorch_model.bin", 99 * GB),
              ("original/consolidated.pth", 50 * GB)],
    "org/b": [("model.safetensors", 40 * GB), ("tokenizer.json", 2e6)],
}
NEED_ALL = 70 * GB + 1e3 + 2e6


class FakeApi:
    def model_info(self, rid, files_metadata=True):
        return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=f, size=n) for f, n in SIZES[rid]])


def run(free_gb, argv=(), cached=(), partial=0.0):
    """Run main() against the fake Hub with the given free space. Returns (exit code, downloaded files, printed text)."""
    downloads = []
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(dm, "MODELS", list(SIZES)), \
            mock.patch.object(dm, "HfApi", FakeApi), \
            mock.patch.object(dm, "HF_HUB_CACHE", tmp), \
            mock.patch.object(dm, "is_cached", lambda rid, f: (rid, f) in cached), \
            mock.patch.object(dm, "partial_bytes", lambda d: partial), \
            mock.patch.object(dm, "hf_hub_download", lambda rid, f: downloads.append((rid, f))), \
            mock.patch.object(dm.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=free_gb * GB)), \
            contextlib.redirect_stdout(out):
        rc = dm.main(list(argv))
    return rc, downloads, out.getvalue()


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    return bool(cond)


ok = True

rc, dl, text = run(free_gb=100)
ok &= check("enough room: exit 0 and every wanted file is downloaded", rc == 0 and len(dl) == 4)
ok &= check("skipped types (.bin, .pth, original/) are neither counted nor downloaded",
            not any(f.endswith((".bin", ".pth")) or f.startswith("original/") for _, f in dl)
            and "still to download: 70.0 GB" in text)

rc, dl, text = run(free_gb=12)
ok &= check("12 GB free (the failed run): exit 2, nothing downloaded, clear message",
            rc == 2 and dl == [] and "NOT ENOUGH SPACE" in text and "HF_HOME=" in text)

rc, dl, _ = run(free_gb=NEED_ALL / GB + dm.MARGIN_GB + 0.01)
ok &= check("just above need plus headroom passes", rc == 0 and len(dl) == 4)
rc, dl, _ = run(free_gb=NEED_ALL / GB + dm.MARGIN_GB - 0.01)
ok &= check("just below need plus headroom stops", rc == 2 and dl == [])

rc, dl, text = run(free_gb=45, cached={("org/a", "model-1.safetensors")})
ok &= check("a finished file is neither counted nor downloaded again",
            rc == 0 and ("org/a", "model-1.safetensors") not in dl and len(dl) == 3 and "still to download: 40.0 GB" in text)

rc, dl, _ = run(free_gb=68)
ok &= check("68 GB free stops", rc == 2)
rc, dl, _ = run(free_gb=68, partial=10 * GB)
ok &= check("68 GB free passes when 10 GB is already on disk as partial downloads", rc == 0)

rc, dl, text = run(free_gb=100, argv=["--check"])
ok &= check("--check reports and downloads nothing", rc == 0 and dl == [] and "[DISK]" in text)
rc, dl, _ = run(free_gb=12, argv=["--check"])
ok &= check("--check also reports not enough space with exit 2", rc == 2 and dl == [])

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
