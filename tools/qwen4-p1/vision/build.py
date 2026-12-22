"""Build the optional fast projector and install the shared P1 server scheduler."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SERVER = Path("tools/server/server-context.cpp")
ORIGINAL = "c4e8de2ec348812edd6067d33aef95a412c348c92e719b8ff5a95e90d80c92ab"
PATCHED = "a069ba8b9a453c046e8957163cbaefe2c0ce0543ec012c22c7ec198fbe024f7f"
CUDA = "libggml-cuda.so.1"
FLASH = "p1_sealkv_attention"
SCHEDULER = "ggml_backend_sched_graph_compute"
STREAM = "cudaStreamCreateWithFlags"
FLAGS = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror"]


def check(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected P1 vision source revision: {path}")


def apply(fork: Path, dest: Path) -> None:
    """Install the scheduler on an independent source copy before the gateway patch."""
    original = fork.resolve(strict=True) / SERVER
    target = dest.resolve(strict=True) / SERVER
    if target.resolve(strict=True) != target or target.samefile(original):
        raise ValueError("P1 vision requires a detached server source")
    check(original, ORIGINAL)
    check(target, ORIGINAL)
    patch = HERE / "server.patch"
    check(patch, "0657bf43b60828ddd4e55ab1c282956cdf6fa409ca7656bd6f28a61a842f4347")
    with TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp) / SERVER.name
        shutil.copy(target, stage)
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", stage, patch], check=True)
        check(stage, PATCHED)
        headers = target.parent / "p1-vision"
        headers.mkdir()
        for name in ("encoder.h", "slice.h", "prefill.h"):
            shutil.copy(HERE / name, headers)
        stage.replace(target)


def output(*args: str | Path) -> str:
    return subprocess.check_output(args, text=True)


def check_abi(lib: Path) -> None:
    # Interpose only the matching GGML entry points. Never silently skip an overlay.
    for name, symbols in ((CUDA, (STREAM,)), ("libmtmd.so.1", (SCHEDULER,))):
        relocs = output("readelf", "-rW", lib / name)
        jumps = {line.split()[4].split("@")[0] for line in relocs.splitlines() if "JUMP_SLOT" in line}
        if name == CUDA and not any(
            f" {FLASH} " in line and ("GLOB_DAT" in line or "JUMP_SLOT" in line) for line in relocs.splitlines()
        ):
            raise ValueError("Missing P1 attention hook in GGML CUDA")
        for symbol in symbols:
            if symbol not in jumps:
                raise ValueError(f"{name} does not import {symbol} through the PLT")
    exports = output("nm", "-D", "--defined-only", lib / "libggml-cpu.so.1")
    if not any(line.endswith(" ggml_table_gelu_f16") for line in exports.splitlines()):
        raise ValueError("Missing GGML reference GELU table")


def compile_route(include: Path, work: Path) -> None:
    subprocess.run(
        ["g++", *FLAGS, "-fPIC", "-fvisibility=hidden", "-I", include, "-c", HERE / "route.cpp", "-o", "route.o"],
        cwd=work,
        check=True,
    )


def build(fork: Path, build_dir: Path, out: Path, arch: str) -> None:
    include = (fork / "ggml/include").resolve()
    lib = (build_dir / "bin").resolve()
    check_abi(lib)
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        compile_route(include, work)
        # Preserve the reference projector's separate multiply and add operations.
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "--std=c++17",
                "--fmad=false",
                "--cudart=shared",
                f"-arch=sm_{arch}",
                "-shared",
                "-Xcompiler=-fPIC,-fvisibility=hidden",
                "-I",
                include,
                HERE / "graph.cu",
                "route.o",
                "-Xlinker=-z,defs,-z,now",
                "-L",
                lib,
                "-l:libggml-base.so.1",
                "-ldl",
                "-o",
                "vision.so",
            ],
            cwd=work,
            check=True,
        )
        overlay = work / "vision.so"
        exports = output("nm", "-D", "--defined-only", overlay)
        expected = {("T", FLASH), ("T", SCHEDULER), ("T", STREAM)}
        if {tuple(line.split()[-2:]) for line in exports.splitlines()} != expected:
            raise ValueError("Unexpected vision entry points")
        overlay.replace(out / "vision.so")
