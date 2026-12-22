"""CPU-only checks for the actual P1 server scheduler, worker and GPU dispatch."""

import os
import resource
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import build
else:
    import build

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[2]


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(cmd, work):
    subprocess.run(cmd, cwd=work, check=True)


def check_install(work):
    source = work / "source"
    detached = work / "copy"
    for tree in (source, detached):
        (tree / build.SERVER).parent.mkdir(parents=True)
    original = source / build.SERVER
    target = detached / build.SERVER
    shutil.copy(FORK / build.SERVER, original)
    target.hardlink_to(original)
    for dest in (source, detached):
        try:
            build.apply(source, dest)
        except ValueError:
            continue
        raise RuntimeError("Expected the installer to reject a shared server source")
    target.unlink()
    shutil.copy(original, target)
    build.apply(source, detached)
    build.check(original, build.ORIGINAL)
    build.check(target, build.PATCHED)
    print("PASS shared-source refusal and detached scheduler installation")


def check_worker(work):
    flags = [f"-I{FORK / path}" for path in ("include", "ggml/include", "tools/mtmd")]
    run(["g++", *build.FLAGS, "-pthread", "-UNDEBUG", *flags, HERE / "check_worker.cpp", "-o", "worker"], work)
    test = subprocess.run(["./worker"], cwd=work, check=True, capture_output=True, text=True, timeout=15)
    if not test.stdout.startswith("PASS ") or test.stderr.splitlines() != [
        "P1 vision async ready workers=1 rows=128",
        "P1 vision async submitted=104 completed=1 cancelled=101 slices=0 errors=2",
    ]:
        raise ValueError("Async worker checks failed")
    print(test.stdout.strip())


def check_schedule(work):
    # Exercise the same hybrid splitter as the production build.
    code = (FORK / "src/llama-batch.cpp").read_text()
    begin = code.index("llama_ubatch llama_batch_allocr::split_equal(")
    end = code.index("llama_ubatch llama_batch_allocr::split_seq(", begin)
    (work / "split.inc").write_text(code[begin:end])
    run(["g++", *build.FLAGS, "-UNDEBUG", "-I", work, HERE / "check_schedule.cpp", "-o", "schedule"], work)
    run(["./schedule"], work)


def check_routes(work):
    include = FORK / "ggml/include"
    build.compile_route(include, work)
    common = ["g++", *build.FLAGS, "-fno-optimize-sibling-calls", "-I", include, HERE / "check_route.cpp"]
    shared = [*common, "-shared", "-fPIC"]
    for name, mode in (
        ("libggml-base.so.1", "BASE"),
        ("libmtmd.so.1", "MTMD"),
        ("libggml-cpu.so.1", "CPU"),
        (build.CUDA, "STOCK"),
        ("seal.so", "SEAL"),
    ):
        run([*shared, "-D" + mode, "-Wl,-soname," + name, "-o", name], work)
    build.check_abi(work)
    run([*shared, "-DEXECUTOR", "route.o", "-ldl", "-o", "probe.so"], work)
    run([*common, "-L.", "-l:libmtmd.so.1", "-l:libggml-base.so.1", "-l:" + build.CUDA, "-o", "probe"], work)
    cases = {
        "dispatch": {},
        "after_seal": {"LD_PRELOAD": "./seal.so:./probe.so"},
        "missing_seal": {"LD_PRELOAD": "./probe.so"},
        "global_override": {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"},
        "unscoped_attention": {"BAD_FLASH": "1"},
        "wrong_size": {"BAD_SIZE": "1"},
        "no_priority": {"NO_PRIORITY": "1"},
    }
    env = {"PATH": os.environ["PATH"], "LD_PRELOAD": "./probe.so:./seal.so", "LD_LIBRARY_PATH": "."}
    for name, extra in cases.items():
        test = subprocess.run(
            ["./probe"],
            check=False,
            cwd=work,
            env={**env, **extra},
            text=True,
            capture_output=True,
            preexec_fn=no_core,
            timeout=15,
        )
        if name == "dispatch":
            if (
                test.returncode
                or test.stdout.strip() != "PASS"
                or test.stderr.splitlines()
                != [
                    "P1 vision CUDA dispatch ready stock=libggml-cuda.so.1",
                    "P1 vision CUDA streams text_priority=-5 projector_priority=0 fences=54",
                    "P1 vision CUDA matched active patches=64 heads=16 width=72 layers=27",
                    "P1 vision CUDA graphs=2 errors=0",
                    "P1 vision CUDA calls=54 text=2 errors=0",
                ]
            ):
                raise ValueError(f"Broken projector routing {test.stderr}")
        elif not test.returncode or "P1 vision CUDA refused" not in test.stderr or "errors=1" not in test.stderr:
            raise ValueError(f"Missing refusal for {name}")
    print("PASS projector, SealKV, stock attention, stream priority and invalid overlay refusal")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        work = Path(temp)
        check_install(work)
        check_worker(work)
        check_schedule(work)
        check_routes(work)
