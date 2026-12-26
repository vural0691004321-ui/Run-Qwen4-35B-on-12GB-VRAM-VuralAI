"""One-Click Auto-Setup & Launcher for Run-Qwen4-35B-on-12GB-VRAM-VuralAI (No Ollama Needed)."""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(ROOT, "runtime")
MODEL_DIR = os.path.join(ROOT, "models", "UD-IQ3_XXS")

HF_BASE = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS"
MODEL_FILES = [
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
]


def find_llama_server() -> str | None:
    """Locate llama-server.exe in local runtime/, PATH, or common lab folder."""
    candidates = [
        os.path.join(RUNTIME_DIR, "llama-server.exe"),
        shutil.which("llama-server.exe") or "",
        shutil.which("llama-server") or "",
        r"C:\model_lab\llama_cpp\llama-server.exe",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def download_llama_cpp_cuda() -> str:
    """Download latest Windows CUDA 12.4 llama.cpp binaries automatically into runtime/."""
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    print("[1/2] Downloading llama.cpp CUDA 12.4 runtime...")
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5",
        headers={"User-Agent": "VuralAI-Installer"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    target_rel = next(
        (r for r in releases if any("win-cuda-12.4-x64.zip" in a["name"] for a in r.get("assets", []))),
        None,
    )
    if not target_rel:
        raise RuntimeError("Could not find Windows CUDA 12.4 release on ggml-org/llama.cpp")

    for asset in target_rel["assets"]:
        name = asset["name"]
        if "win-cuda-12.4-x64.zip" in name:
            zpath = os.path.join(RUNTIME_DIR, name)
            print(f"      Fetching {name}...")
            subprocess.check_call(["curl.exe", "-L", "-C", "-", "-o", zpath, asset["browser_download_url"]])
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(RUNTIME_DIR)
            os.remove(zpath)

    exe = find_llama_server()
    if not exe:
        raise RuntimeError("llama-server.exe not found after extraction")
    return exe


def ensure_model_files() -> str:
    """Download Qwen4-35B-A3B-UD-IQ3_XXS GGUF parts automatically if missing."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    for fname in MODEL_FILES:
        fpath = os.path.join(MODEL_DIR, fname)
        if not os.path.isfile(fpath) or os.path.getsize(fpath) < 1_000_000_000:
            url = f"{HF_BASE}/{fname}"
            print(f"[2/2] Downloading {fname} (resumable)...")
            subprocess.check_call(["curl.exe", "-L", "-C", "-", "-o", fpath, url])
    return os.path.join(MODEL_DIR, MODEL_FILES[0])


def main() -> int:
    print("=== VuralAI Standalone Engine Setup (No Ollama Required) ===")
    llama_bin = find_llama_server() or download_llama_cpp_cuda()
    gguf_path = ensure_model_files()
    print(f"Engine Binary : {llama_bin}")
    print(f"Model Weights : {gguf_path}")
    print("Starting VuralAI OpenAI-compatible server on http://127.0.0.1:8095 ...")
    cmd = [
        sys.executable,
        "-m",
        "qwen4_engine.server",
        "--port",
        "8095",
        "--ctx",
        "8192",
        "--gguf",
        gguf_path,
        "--llama-bin",
        llama_bin,
    ]
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
