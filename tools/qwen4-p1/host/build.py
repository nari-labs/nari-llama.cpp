"""Apply the P1 loader, router, cache and sampler to an isolated source tree."""

import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

PATCH = Path(__file__).resolve().with_name("host.patch")
PATCH_SHA256 = "79bacb9b58fc5b67da275ff7d0540f32a5c2c5c91d45684c91f8152cc29b15ca"
CONTEXT_HEADER = "488d128e6a9a033baa7b26191bfe141c3942cb0771c47b459e0969153aa78a03"

# Input and output hashes for each patched source.
SOURCES = {
    "ggml/src/ggml-cuda/ggml-cuda.cu": (
        "2b7bc42a1518f88bbc43fd02d0799ab3f033eac7d8603a705b8e0010f0e31dde",
        "86e6cffa5fe249d42e3d65cd4365f0757403060cbe20068b3aedafa384ca30e8",
    ),
    "ggml/src/ggml.c": (
        "288856add7299be2aaa4ea7db4e026b6b2b290746f1d9b09c2d35acd96770360",
        "c037ed144921a738a5e66b251f39c1ff8cbe6e1572a2b2e6f464abc9252263df",
    ),
    "src/llama-model.cpp": (
        "18a4819d235e639019172cb8773585cae50673bb323e5e966a59e39de6d70ca5",
        "c0c6790f54b919d8913f795b60d2cfbcc802ed827280fefe9fc1a850f7cba381",
    ),
    "src/models/qwen4exp.cpp": (
        "0ee1670a53baf4d63dcd4963592c9a2fc8a5bd3ec5d4105ce7cf475329d9164a",
        "b8f0f5582f9339d2daccbedd6c27638ff4fbebd2831cff2c41f8e42c10f4295b",
    ),
    "src/llama-memory-hybrid-idx.cpp": (
        "63b37b894ec173e64b53b49a1d8e70dd777aa35ca5de381da392c249c8fcccab",
        "8b05c520bf733b1f091d7ad4919e39aab1e163af5f62c1f58a3d21755e19d14a",
    ),
    "src/llama-context.cpp": (
        "1e6f75bddc0e1d9e8cf22549ea498d348d1f2ff9efd04edd04a98d8562888195",
        "5e2886866f2df07749d06d53397fd54baa8fa3d9d20b67c11b3806903336ef48",
    ),
    "common/sampling.cpp": (
        "7d0a3f2d8573ac73dcb7972c03724602b6f0b8c5ee72d96f537ed3b5588cc251",
        "c625bfcb5cbf3b06e387394ec8ad260399b7837b16467e35cf0b8d8b8f17f58d",
    ),
    "common/CMakeLists.txt": (
        "a75f926c104d654b25a13c02d92731bbcefc5c2e91b18af01bb7e677d05b091f",
        "6d2f3e830fcb70e9013364efa218bebb907870f0958c974b0ac74428db44b839",
    ),
}


def check(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected P1 source revision: {path}")


def apply(fork: Path, dest: Path) -> None:
    """Verify both trees, then apply only to a detached copy, before CMake."""
    fork = fork.resolve(strict=True)
    dest = dest.resolve(strict=True)
    if fork == dest:
        raise ValueError("P1 requires a detached source copy")

    check(PATCH, PATCH_SHA256)
    for tree in (fork, dest):
        check(tree / "src/llama-context.h", CONTEXT_HEADER)

    with TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        for name, (before, _) in SOURCES.items():
            original = fork / name
            target = dest / name
            if target.resolve(strict=True) != target or target.samefile(original):
                raise ValueError(f"Expected an independent source file: {target}")
            check(original, before)
            check(target, before)
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(target, stage / name)

        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", PATCH],
            cwd=stage,
            check=True,
        )
        for name, (_, after) in SOURCES.items():
            check(stage / name, after)
        for name in SOURCES:
            (stage / name).replace(dest / name)
