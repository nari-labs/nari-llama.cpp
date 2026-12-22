"""Build the P1 packed trellis preloads and their native prompt fallback."""

import hashlib
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
CUDA = Path("ggml/src/ggml-cuda")
GEMV = "libtrellis/src/gemv.cu"
PREFILL = "libtrellis/include/qwen4-prefill.cuh"
HEADERS = {
    "trellis.cuh": "710c020914654b0237dcd354f6d9eda372c86dd6f2eacd2ac827ad4c29111c52",
    "libtrellis/src/common.cuh": "76f5131f4cbabaade862db92e1468e842c368d89c275c560792daf4dfb93e868",
    "libtrellis/include/libtrellis.h": "98f2c1bc6d8938490a65eb371b83a5200c0f0f3e004c880d870fd62fd7798ac8",
}
ORIGINAL = {
    "trellis.cu": "d973e80256cc052f4fdd31056e6dba517764769f267dd51b8430729bdda8219e",
    GEMV: "f0dcf6483ffb842739aa916dcf87e0ff612ad301b05567b9a08ec2d198b9b836",
}
FALLBACK = {
    "trellis.cu": "0166a18372e78e4c18ceae5e50199eca52df1a07fac8627b1ddb5d3844c0f921",
    GEMV: "ef44b8908205a21c7d3892de5cd1f71e5a7ffa6451e8555bc7b30c8f700f82e8",
    PREFILL: "3067760598f7c1adfd093a14ae5606855b5ae8dc70b6f6aecd1b161880fee278",
}


def _check(root: Path, expected: dict[str, str]) -> None:
    for name, sha in expected.items():
        path = root / CUDA / name
        if not path.resolve().is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unsupported P1 trellis source {path}")


def _patch(root: Path, name: str, *, reverse: bool = False) -> None:
    direction = "--reverse" if reverse else "--forward"
    subprocess.run(
        ["patch", "-p1", "--batch", direction, "--fuzz=0", "-i", HERE / name],
        cwd=root,
        check=True,
        env=dict(os.environ, TMPDIR=str(root)),
    )


def apply(fork: Path, dest: Path) -> None:
    """Give the detached core its prompt kernel before CMake builds libggml-cuda."""
    fork, dest = fork.resolve(), dest.resolve()
    if dest == fork or (dest / CUDA / PREFILL).exists():
        raise ValueError("Expected a fresh source copy")
    _check(fork, {**HEADERS, **ORIGINAL})
    _check(dest, {**HEADERS, **ORIGINAL})
    _patch(dest, "prefill.patch")
    _check(dest, FALLBACK)


def _prepare(fork: Path, work: Path) -> None:
    # RTLD_NEXT resolves to the patched core. Only the preloads use the original base.
    _check(fork, {**HEADERS, **FALLBACK})
    for name in FALLBACK:
        target = work / CUDA / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fork / CUDA / name, target)
    _patch(work, "prefill.patch", reverse=True)
    _check(work, ORIGINAL)
    _patch(work / CUDA, "trellis.patch")
    _patch(work / CUDA / "libtrellis/src", "gemv.patch")


def build(fork: Path, build_dir: Path, out: Path, arch: str) -> None:
    """Compile the isolated prefill and four-row expert reuse path for one CUDA target."""
    if arch not in {"86", "89", "90"}:
        raise ValueError("P1 trellis targets sm_86, sm_89 or sm_90")
    fork, build_dir, out = fork.resolve(), build_dir.resolve(), out.resolve()
    cu = fork / CUDA
    bins = build_dir / "bin"
    flags = build_dir / CUDA / "CMakeFiles/ggml-cuda.dir/flags.make"
    settings = dict(line.split(" = ", 1) for line in flags.read_text().splitlines() if line.startswith("CUDA_"))
    defines = shlex.split(settings["CUDA_DEFINES"])
    if "-DGGML_CUDA_TRELLIS" not in defines or "-DGGML_CUDA_USE_GRAPHS" not in defines:
        raise ValueError("P1 needs a CUDA build with trellis and graphs")
    cache = (build_dir / "CMakeCache.txt").read_text().splitlines()
    nvcc = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_CUDA_COMPILER:"))
    if any((out / name).exists() for name in ("adapt.so", "gemv.so")):
        raise FileExistsError("P1 trellis outputs already exist")

    with TemporaryDirectory(dir=out, prefix="trellis-") as tmp:
        work = Path(tmp)
        _prepare(fork, work)
        shared = [
            nvcc,
            "-O3",
            "-std=c++17",
            "--cudart=shared",
            f"-arch=sm_{arch}",
            "-shared",
            "-Xcompiler=-fPIC",
            "--expt-relaxed-constexpr",
            "-DNDEBUG",
            f"-I{cu / 'libtrellis/src'}",
            f"-I{cu / 'libtrellis/include'}",
            f"-I{HERE}",
        ]
        # Omit --use_fast_math on the preloads to preserve P1 rounding.
        adapter = [
            *shared,
            f"-I{cu}",
            f"-I{cu.parent}",
            f"-I{fork / 'ggml/include'}",
            *defines,
            f"-Xlinker=--version-script={HERE / 'exports.map'}",
            work / CUDA / "trellis.cu",
            f"-L{bins}",
            "-lggml-cuda",
            "-lggml-base",
            "-ldl",
            "-o",
            "adapt.so",
        ]
        gemv = [*shared, work / CUDA / GEMV, f"-L{bins}", "-lggml-cuda", "-o", "gemv.so"]
        for cmd in (adapter, gemv):
            subprocess.run(cmd, cwd=work, check=True, env=dict(os.environ, TMPDIR=tmp))
        for name in ("adapt.so", "gemv.so"):
            (work / name).replace(out / name)
