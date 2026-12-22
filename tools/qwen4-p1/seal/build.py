"""Build compact Qwen4 P1 attention against the configured CUDA backend."""

from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def check_checkpoint(fork: Path, build_dir: Path) -> None:
    """Run the host-only checkpoint lifecycle checks against the build's GGML."""
    bins = build_dir / "bin"
    lines = (build_dir / "CMakeCache.txt").read_text().splitlines()
    compiler = next((s.split("=", 1)[1] for s in lines if s.startswith("CMAKE_CXX_COMPILER:")), "c++")
    with TemporaryDirectory(dir=build_dir) as tmp:
        exe = Path(tmp) / "test-checkpoint"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-UNDEBUG",
                f"-I{fork / 'include'}",
                f"-I{fork / 'ggml/include'}",
                HERE / "test_checkpoint.cpp",
                f"-L{bins}",
                f"-Wl,-rpath={bins}",
                "-lggml-base",
                "-o",
                exe,
            ],
            check=True,
        )
        # Intentional rejection paths emit diagnostics to stderr.
        result = subprocess.run([exe], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"SealKV checkpoint test failed ({result.returncode})\n{result.stdout}{result.stderr}")
        print(result.stdout.strip())


def build(fork: Path, build_dir: Path, out: Path, arch: str) -> None:
    if arch not in {"86", "89", "90"}:
        raise ValueError(f"Unsupported P1 CUDA architecture {arch!r}")
    sm = "90a" if arch == "90" else arch
    cuda = fork / "ggml/src/ggml-cuda"
    flags = build_dir / "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/flags.make"
    settings = dict(line.split(" = ", 1) for line in flags.read_text().splitlines() if line.startswith("CUDA_"))
    defines = [arg for arg in shlex.split(settings["CUDA_DEFINES"]) if arg.startswith("-D")]
    bins = build_dir / "bin"
    for name in ("libggml-base.so", "libggml-cuda.so"):
        if not (bins / name).is_file():
            raise FileNotFoundError(bins / name)
    check_checkpoint(fork, build_dir)
    dest = out / "seal"
    dest.mkdir()
    for name in ("LICENSE", "NOTICE", "PROVENANCE.md"):
        shutil.copyfile(HERE / "sealkv" / name, dest / name)
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-O3",
            "--shared",
            "--cudart=shared",
            f"-arch=sm_{sm}",
            "-Xcompiler=-fPIC",
            f"-I{cuda}",
            f"-I{fork / 'include'}",
            f"-I{fork / 'ggml/include'}",
            f"-I{fork / 'ggml/src'}",
            f"-I{cuda / 'libtrellis/include'}",
            *defines,
            f"-Xlinker=--version-script={HERE / 'exports.map'}",
            "-Xlinker=--no-undefined",
            HERE / "fast.cu",
            f"-L{bins}",
            "-lggml-base",
            "-lggml-cuda",
            "-ldl",
            "-o",
            dest / "fast.so",
        ],
        check=True,
    )
