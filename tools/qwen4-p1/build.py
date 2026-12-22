"""Build the NariQ Qwen4 server without changing the default build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from gateway import build as gateway
from host import build as host
from runtime import build as runtime
from seal import build as seal
from serve import ASSETS, PRELOAD
from trellis import build as trellis
from vision import build as vision

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[1]
SOURCE_DIRS = (
    "cmake",
    "common",
    "scripts",
    "ggml",
    "include",
    "src",
    "tools",
    "ui/apps/chat",
    "vendor",
    "licenses",
)


def snapshot(dest):
    dest.mkdir()
    for name in ("CMakeLists.txt", "LICENSE"):
        shutil.copyfile(FORK / name, dest / name)
    for name in SOURCE_DIRS:
        # Include local source edits and omit generated files and this tool itself.
        ignore = shutil.ignore_patterns(
            "qwen4-p1", "__pycache__", "node_modules", "dist", ".svelte-kit", ".git", ".check"
        )
        shutil.copytree(FORK / name, dest / name, ignore=ignore)
    host.apply(FORK, dest)
    trellis.apply(FORK, dest)
    vision.apply(FORK, dest)
    gateway.apply(dest)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root, arch, jobs):
    if root.is_relative_to(FORK) or any(c in str(root) for c in ": \n\t"):
        raise ValueError("Choose a fresh build directory outside the fork without whitespace or colons")
    root.mkdir(parents=True, mode=0o700)
    dest, obj = root / "source", root / "build"
    snapshot(dest)
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(root))
    subprocess.run(
        [
            "cmake",
            "-S",
            dest,
            "-B",
            obj,
            "-G",
            "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_CONNECT=OFF",
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_GRAPHS=ON",
            "-DGGML_CUDA_NCCL=OFF",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        ],
        env=env,
        check=True,
    )
    subprocess.run(["cmake", "--build", obj, "--target", "llama-server", "-j", str(jobs)], env=env, check=True)

    for module in (trellis, runtime, seal, vision):
        module.build(dest, obj, root, arch)
    files = [root / name for name in ASSETS] + [obj / "bin/llama-server", *(obj / "bin").glob("*.so*")]
    manifest = {
        "arch": arch,
        "preload": PRELOAD,
        "sha256": {str(p.relative_to(root)): digest(p) for p in sorted(files) if p.is_file()},
    }
    (root / "p1.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arch", required=True, choices=("86", "89", "90"))
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--start", action="store_true")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    if args.start:
        build(args.directory.resolve(), args.arch, args.jobs)
    else:
        print(
            f"Will build llama-server and the P1 libraries for SM{args.arch} in {args.directory}. Add --start to compile."
        )
