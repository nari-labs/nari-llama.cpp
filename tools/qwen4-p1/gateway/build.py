"""Install the P1 request adapter into a detached, vision-patched source tree."""

import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PATCH = HERE / "server.patch"
PATCH_SHA256 = "27b736ddbde30b7cc7d4c96f1bf89d91a704eabb4b4a548294c935f2aee84c11"
SOURCES = {
    "tools/server/server-context.cpp": (
        "a069ba8b9a453c046e8957163cbaefe2c0ce0543ec012c22c7ec198fbe024f7f",
        "e6c0a84f201d8dea6fee9debaf49d54f6568f5b7e4be6b95bfb5b48e7aca2c32",
    ),
    "tools/server/server-http.cpp": (
        "7f3bff91d13a629d25e95fa7f7cbad11fc3de736a0988855525828dd36ab9e26",
        "a69c277f3a6c419ae509a45dc165b138e461a3989b614fa691f4c4534cdabbb0",
    ),
    "tools/server/server-queue.cpp": (
        "c767abbf9415b02689221fc83d234bb9e04a32da006b62df3558d7f6f331ba8b",
        "af845a9b4967727aeac20d5717e2e0645d054c76e6c79e4f40c7cfe9c5679f73",
    ),
    "tools/server/server-task.h": (
        "9c90e40a9dd8b527cb401464efe9a328cdb657fb439ea12f3354748130faf3f3",
        "ec4d18ac3ffa69eac2c7b68b97f9231e58d0e65e607b9d022c440ce6354e2ccb",
    ),
}
ASSETS = {
    "agent.jinja": "64ddf83035bd429ea6f2eb458e23e09a5a67f534d2a349bde091b7d7a74cf68f",
    "p1-gateway.h": "8424e944ff61692cabb9975dc13eb512db5780874200860b29650dcc1c856f17",
}


def check(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected P1 gateway revision: {path}")


def install_audit(dest: Path) -> None:
    """Optional instrumentation for paired HTTP and server token checks."""
    path = dest / "tools/server/server-context.cpp"
    check(path, "e6c0a84f201d8dea6fee9debaf49d54f6568f5b7e4be6b95bfb5b48e7aca2c32")
    patch = HERE / "audit.patch"
    check(patch, "653248508caee9431a093db6ac89565c4d3d8ec800f2d0b0af3f2a301ee8dfe0")
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", path, patch], check=True)
    check(path, "7410b6cddc2e29685fbf20988aaab89827a94790a8c76188dcea746e57b00680")


def apply(dest: Path) -> None:
    """Apply after vision. Reject mixed source revisions before installing anything."""
    dest = dest.resolve(strict=True)
    if dest == HERE.parents[2]:
        raise ValueError("P1 requires a detached source copy")
    check(PATCH, PATCH_SHA256)
    with TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        server = stage / "tools/server"
        server.mkdir(parents=True)
        for name, (before, _) in SOURCES.items():
            target = dest / name
            if target.resolve(strict=True) != target:
                raise ValueError(f"Unexpected symlink in P1 source: {target}")
            check(target, before)
            shutil.copy(target, stage / name)
        for name, digest in ASSETS.items():
            target = dest / "tools/server" / name
            if target.exists() or target.is_symlink():
                raise ValueError(f"Refusing to overwrite {target}")
            shutil.copy(HERE / name, server / name)
            check(server / name, digest)
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", PATCH],
            cwd=stage,
            check=True,
        )
        for name, (_, after) in SOURCES.items():
            check(stage / name, after)
        install_audit(stage)
        for name in SOURCES:
            (stage / name).replace(dest / name)
        for name in ASSETS:
            (server / name).replace(dest / "tools/server" / name)
