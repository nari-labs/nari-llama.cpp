"""Start the NariQ Qwen4 server on loopback with a verified engine and two GGUF files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

P1 = (11_864_033_280, "1ee9e981da65e9d3ec60acefa090b654e172026acdda5251b339f396a8c38e94")
ENGRAM = (21_760_490_432, "5897b3df7a52f48b300655f0b2900c5e8e2f6000718ce299bfa8ae995452d860")
PROJECTOR = (899_283_200, "cfa9370dc236fc3ecb8cdf8b49f6f3a6f78a6d108c247a9b284bd52d3585f2a4")
TEMPLATE = "source/tools/server/agent.jinja"
PRELOAD = ("adapt.so", "gemv.so", "runtime.so", "seal/fast.so")
VISION_PRELOAD = (*PRELOAD[:-1], "vision.so", PRELOAD[-1])
ASSETS = (*VISION_PRELOAD, TEMPLATE)
# Slots, tokens per slot (prompt and generation together), prompt batch.
PROFILES = {"12gb": (1, 131_584, 128), "h100": (8, 262_144, 1024)}


def verify(path, expected):
    size, sha = expected
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Incorrect file size for {path}")
    with path.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    if digest != sha:
        raise ValueError(f"Incorrect SHA-256 for {path}")


def command(root, profile, model, engram, port, mmproj=None):
    if mmproj is not None and profile != "h100":
        raise ValueError("GPU vision requires the h100 profile")
    slots, capacity, batch = PROFILES[profile]
    return [
        str(root / "build/bin/llama-server"),
        "--offline",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--cors-origins",
        "localhost",
        "--no-ui",
        "-m",
        str(model),
        "--ple",
        str(engram),
        "--fit",
        "off",
        "-ngl",
        "999",
        "-np",
        str(slots),
        "-c",
        str(slots * capacity),
        "--no-kv-unified",
        "-b",
        str(batch),
        "-ub",
        "128",
        "-t",
        "2",
        "-tb",
        "8",
        "-fa",
        "on",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "--cache-ram",
        "0",
        "--no-cache-idle-slots",
        "--no-context-shift",
        "--ctx-checkpoints",
        "1",
        "--alias",
        "Qwen/Qwen4-35B-A3B",
        "--chat-template-file",
        str(root / TEMPLATE),
        "--reasoning-effort",
        "xhigh",
        "--seed",
        "323198294",
        "--samplers",
        "top_k;top_p;temperature",
        "--backend-sampling",
        "--jinja",
        "--temp",
        "1",
        "--top-k",
        "20",
        "--top-p",
        "0.95",
        "--min-p",
        "0",
        *(["--mmproj", str(mmproj), "--mmproj-offload"] if mmproj is not None else []),
    ]


def environment(root, profile, gpu, vision=False):
    # Keep the CUDA loader and P1 hooks local to this child.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "P1_", "NARI_", "MTMD_"))}
    bins = root / "build/bin"
    env.update(
        CUDA_VISIBLE_DEVICES=gpu,
        P1_SESSION_CAPACITY=str(PROFILES[profile][1]),
        P1_SEAL_REWIND="1",
        LLAMA_ATTN_ROT_DISABLE="1",
        LLAMA_ARG_LOG_VERBOSITY="4",
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, (str(bins), env.get("LD_LIBRARY_PATH")))),
        LD_PRELOAD=os.pathsep.join(str(root / name) for name in (VISION_PRELOAD if vision else PRELOAD)),
    )
    if profile == "h100":
        env["P1_PREFILL_DECODE_TURNS"] = "2"
    return env


def check_runtime(root, profile, cmd, env):
    if any(c.isspace() or c == ":" for c in str(root)):
        raise ValueError("The preload directory cannot contain whitespace or colons")
    info = json.loads((root / "p1.json").read_bytes())
    if tuple(info["preload"]) != PRELOAD or info["arch"] not in ("86", "89", "90"):
        raise ValueError("Unexpected P1 engine or preload order")
    if profile == "h100" and info["arch"] != "90":
        raise ValueError("Build the H100 profile with --arch 90")
    hooks = VISION_PRELOAD if "--mmproj" in cmd else PRELOAD
    if env.get("LD_PRELOAD") != os.pathsep.join(str(root / name) for name in hooks):
        raise ValueError("Inconsistent P1 preload order for selected profile")
    paths = [root / name for name in ASSETS]
    bins = root / "build/bin"
    paths.extend([bins / "llama-server", *bins.glob("*.so*")])
    if {str(p.relative_to(root)) for p in paths} != set(info["sha256"]):
        raise ValueError("Runtime file set differs from the P1 build")
    checked = {}
    for path in paths:
        target = path.resolve(strict=True)
        if not target.is_relative_to(root):
            raise ValueError(f"Library outside runtime directory: {path}")
        if target not in checked:
            with target.open("rb") as data:
                checked[target] = hashlib.file_digest(data, "sha256").hexdigest()
        if checked[target] != info["sha256"][str(path.relative_to(root))]:
            raise ValueError(f"Incorrect SHA-256 for {path}")
    # The Linux loader can ignore a broken preload and still run the server.
    # A missing cache hook would reinterpret compact data as ordinary Q4.
    trace = subprocess.run(
        cmd,
        env=dict(env, LD_TRACE_LOADED_OBJECTS="1", LD_WARN="1", LD_BIND_NOW="1"),
        text=True,
        capture_output=True,
        check=True,
    )
    loaded = {line.strip().split(" (0x")[0].split(" => ")[-1] for line in trace.stdout.splitlines()}
    if (
        trace.stderr
        or "not found" in trace.stdout
        or any(str(root / name) not in loaded for name in hooks)
        or any(
            Path(p).name.startswith(("libggml", "libllama", "libmtmd")) and Path(p).parent != bins for p in loaded
        )
    ):
        raise RuntimeError(f"Failed to load all native P1 dependencies\n{trace.stdout}{trace.stderr}")
    return info["arch"]


def select_gpu(index, arch):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=uuid,compute_cap,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    uuid, capability, free = [s.strip() for s in result.split(",")]
    if arch != capability.replace(".", ""):
        raise ValueError(f"Selected GPU has compute capability {capability}, expected SM{arch}")
    print(f"GPU {index} has {free} MiB free. Check the memory margin under your workload.", flush=True)
    return uuid


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Output directory from build.py")
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--engram", type=Path, required=True)
    cli.add_argument("--mmproj", type=Path, help="F16 vision projector for the h100 profile")
    cli.add_argument("--profile", choices=PROFILES, default="12gb")
    cli.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi index")
    cli.add_argument("--port", type=int, default=8080)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the runtime and files without loading the model")
    mode.add_argument("--start", action="store_true")
    args = cli.parse_args()
    if not 0 < args.port < 65536 or args.gpu < 0:
        cli.error("Invalid port or device index")
    root = args.directory.resolve()
    if args.mmproj and args.profile != "h100":
        cli.error("--mmproj requires --profile h100")
    projector = args.mmproj.resolve() if args.mmproj else None
    cmd = command(root, args.profile, args.model.resolve(), args.engram.resolve(), args.port, projector)
    print(shlex.join(cmd), flush=True)
    if not (args.check or args.start):
        print("Preview only. Use --check for offline verification or --start to run.")
        return
    env = environment(root, args.profile, str(args.gpu), projector is not None)
    arch = check_runtime(root, args.profile, cmd, env)
    verify(args.model, P1)
    verify(args.engram, ENGRAM)
    if projector is not None:
        verify(projector, PROJECTOR)
    print("Verified native libraries and selected GGUF files.", flush=True)
    if args.start:
        env["CUDA_VISIBLE_DEVICES"] = select_gpu(args.gpu, arch)
        os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
