"""Compile Qwen4's graph fusions against the shared ggml CUDA ABI."""

import hashlib
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
TOP_K = "251a9c05cfd7dcee9f3df47de400841e688c44080b3eae3c4cf0b32fe937fc1f"


def build(fork: Path, build_dir: Path, out: Path, arch: str) -> None:
    cuda = fork / "ggml/src/ggml-cuda"
    original = cuda / "top-k.cu"
    if hashlib.sha256(original.read_bytes()).hexdigest() != TOP_K:
        raise ValueError("Unsupported top-k kernel revision")
    flags = build_dir / "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/flags.make"
    settings = dict(line.split(" = ", 1) for line in flags.read_text().splitlines() if line.startswith("CUDA_"))
    options = [arg for k in ("CUDA_DEFINES", "CUDA_INCLUDES") for arg in shlex.split(settings[k])]
    work = out / "runtime"
    work.mkdir()
    edited = work / "top-k.cu"
    subprocess.run(["patch", "--batch", "--fuzz=0", "-o", edited, original, HERE / "top-k.patch"], check=True)
    sm = "90a" if arch == "90" else arch
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-O3",
            "--shared",
            "--cudart=shared",
            f"-arch=sm_{sm}",
            "-Xcompiler=-fPIC",
            "--use_fast_math",
            f"-I{cuda}",
            f"-I{fork / 'ggml/src'}",
            *options,
            HERE / "p1_runtime.cu",
            edited,
            f"-L{build_dir / 'bin'}",
            "-lggml-base",
            "-lggml-cuda",
            "-ldl",
            "-o",
            out / "runtime.so",
        ],
        check=True,
    )
