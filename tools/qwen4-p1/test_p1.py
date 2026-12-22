"""CPU checks for the NariQ Qwen4 build and launcher."""

import hashlib
import io
import json
import os
import socket
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build
import serve


class TestP1(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cmd = serve.command(self.root, "12gb", "core.gguf", "engram.gguf", 8080)
        self.env = serve.environment(self.root, "12gb", "0")

    def test_slot_geometry(self):
        for profile, count, context, batch in [("12gb", 1, 131584, 128), ("h100", 8, 262144, 1024)]:
            cmd = serve.command(self.root, profile, "core", "engram", 8080)
            for flag, value in [
                ("--host", "127.0.0.1"),
                ("--fit", "off"),
                ("-c", context * count),
                ("-np", count),
                ("-ngl", 999),
                ("-b", batch),
                ("-ub", 128),
                ("-ctk", "q4_0"),
                ("-ctv", "q4_0"),
                ("--ctx-checkpoints", 1),
                ("--chat-template-file", self.root / serve.TEMPLATE),
                ("--seed", 323198294),
                ("--reasoning-effort", "xhigh"),
                ("--ple", "engram"),
                ("--cache-ram", 0),
            ]:
                self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
            for flag in ["--offline", "--no-context-shift", "--no-kv-unified", "--backend-sampling"]:
                self.assertIn(flag, cmd)
            env = serve.environment(self.root, profile, "2")
            self.assertEqual(env["P1_SESSION_CAPACITY"], str(context))
            self.assertEqual(env["LLAMA_ATTN_ROT_DISABLE"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")

            self.assertEqual(env["P1_SEAL_REWIND"], "1")
            self.assertEqual(env.get("P1_PREFILL_DECODE_TURNS"), "2" if count > 1 else None)

    def test_vision_preload(self):
        with self.assertRaises(ValueError):
            serve.command(self.root, "12gb", "core", "engram", 8080, "projector")
        cmd = serve.command(self.root, "h100", "core", "engram", 8080, "projector")
        self.assertIn("--mmproj-offload", cmd)
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], "projector")
        env = serve.environment(self.root, "h100", "1", True)
        hooks = env["LD_PRELOAD"].split(":")
        self.assertEqual(hooks[-2:], [str(self.root / p) for p in ("vision.so", "seal/fast.so")])
        self.fake_runtime()
        with self.assertRaises(ValueError):
            serve.check_runtime(self.root, "h100", cmd, self.env)
        (self.root / serve.TEMPLATE).write_text("changed")
        with self.assertRaises(ValueError):
            serve.check_runtime(self.root, "h100", cmd, env)

    def test_no_inherited_runtime_override(self):
        with patch.dict(
            os.environ,
            LLAMA_ARG_HOST="0.0.0.0",
            P1_SEALKV_ROLLBACK="8",
            GGML_CUDA_DISABLE_GRAPHS="1",
            MTMD_DEBUG_EMBEDDINGS="1",
            MTMD_BACKEND_DEVICE="CPU",
            NARI_P1_AUDIT_FD="3",
        ):
            env = serve.environment(self.root, "12gb", "0")
            for key in ("LLAMA_ARG_HOST", "MTMD_DEBUG_EMBEDDINGS", "MTMD_BACKEND_DEVICE", "NARI_P1_AUDIT_FD"):
                self.assertNotIn(key, env)
            self.assertNotIn("P1_SEALKV_ROLLBACK", env)
            self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env)
            self.assertEqual(env["LD_PRELOAD"].split(":"), [str(self.root / p) for p in serve.PRELOAD])

    def test_build_refuses_live_tree(self):
        with self.assertRaises(ValueError):
            build.build(build.FORK, "90", 4)
        with self.assertRaises(ValueError):
            build.host.apply(build.FORK, build.FORK)

    def test_patch_clean_source(self):
        source = self.root / "source"
        build.snapshot(source)
        self.assertEqual((self.root / serve.TEMPLATE).read_bytes(), (build.gateway.HERE / "agent.jinja").read_bytes())
        self.assertFalse((source / "tools/qwen4-p1").exists())

    def test_weight_check(self):
        sample = self.root / "gguf"
        sample.write_bytes(b"abc")
        binding = (3, hashlib.sha256(b"abc").hexdigest())
        serve.verify_weights([(sample, binding)])
        for edited in (b"abcd", b"abb"):
            sample.write_bytes(edited)
            with self.assertRaises(ValueError):
                serve.verify_weights([(sample, binding)])

    def test_all_sizes_checked_before_hashing(self):
        model, engram = self.root / "model", self.root / "engram"
        model.write_bytes(b"abc")
        engram.touch()
        with patch("serve.digest") as digest, self.assertRaisesRegex(ValueError, "size.*engram"):
            serve.verify_weights([(model, (3, "unused")), (engram, (3, "unused"))])
        digest.assert_not_called()

    def fake_runtime(self):
        names = [*serve.ASSETS, "build/bin/llama-server", "build/bin/libllama.so.1"]
        payload = {"sha256": {}, "arch": "90", "preload": serve.PRELOAD}
        for name in names:
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(name)
            payload["sha256"][name] = hashlib.sha256(name.encode()).hexdigest()
        (self.root / "p1.json").write_text(json.dumps(payload))
        return "\n".join(str(self.root / p) + " (0x1234)" for p in serve.PRELOAD)

    def test_runtime_manifest(self):
        self.fake_runtime()
        library = self.root / "build/bin/libllama.so.1"
        alias = library.with_suffix("")
        alias.symlink_to(library.name)
        with patch("serve.digest", wraps=serve.digest) as digest:
            hashes = serve.runtime_hashes(self.root)
        self.assertEqual(hashes["build/bin/libllama.so"], hashes["build/bin/libllama.so.1"])
        self.assertEqual(digest.call_count, len(hashes) - 1)
        alias.unlink()
        alias.symlink_to(Path(__file__).resolve())
        with self.assertRaisesRegex(ValueError, "inside the runtime"):
            serve.runtime_hashes(self.root)
        alias.unlink()
        (self.root / "adapt.so").unlink()
        with self.assertRaises(FileNotFoundError):
            serve.runtime_hashes(self.root)

    @patch("sys.stdout", new=io.StringIO())
    @patch("sys.stderr", new_callable=io.StringIO)
    @patch("serve.os.execve")
    @patch("serve.select_gpu", side_effect=ValueError("incompatible GPU"))
    @patch("serve.check_runtime", return_value="90")
    @patch("serve.verify_weights")
    def test_launch_preflight(self, verify, runtime, gpu, execute, stderr):
        args = [str(self.root), "--model", "core", "--engram", "engram", "--gpu", "2"]
        serve.main(args)
        runtime.assert_not_called()
        verify.assert_not_called()
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            args += ["--port", str(busy.getsockname()[1])]
            with self.assertRaises(SystemExit):
                serve.main([*args, "--start"])
            self.assertIn("Cannot bind 127.0.0.1", stderr.getvalue())
            runtime.assert_not_called()
            gpu.assert_not_called()
            verify.assert_not_called()
            serve.main([*args, "--check"])
            verify.assert_called_once()
            gpu.assert_not_called()
        with self.assertRaises(SystemExit):
            serve.main([*args, "--start"])
        self.assertIn("incompatible GPU", stderr.getvalue())
        gpu.assert_called_once_with(2, "90")
        verify.assert_called_once()
        execute.assert_not_called()

    @patch("serve.subprocess.run")
    def test_loader_rejects_missing_preload_or_fallback(self, run):
        trace = self.fake_runtime()
        for stdout, stderr in [
            (trace.split("\n", 1)[1], ""),
            (trace, "ignored hook"),
            (trace + "\nlibx => not found", ""),
            (trace + "\nlibllama.so.1 => /tmp/libllama.so.1 (0x456)", ""),
        ]:
            run.return_value = CompletedProcess([], 0, stdout, stderr)
            with self.assertRaises(RuntimeError):
                serve.check_runtime(self.root, "12gb", self.cmd, self.env)
        run.return_value = CompletedProcess([], 0, trace, "")
        self.assertEqual(serve.check_runtime(self.root, "12gb", self.cmd, self.env), "90")

    @patch("serve.subprocess.run")
    def test_loader_never_invoked_on_file_mismatch(self, run):
        self.fake_runtime()
        (self.root / "gemv.so").write_text("changed")
        with self.assertRaises(ValueError):
            serve.check_runtime(self.root, "12gb", self.cmd, self.env)
        (self.root / "build/bin/libllama.so.1").unlink()
        with self.assertRaises(ValueError):
            serve.check_runtime(self.root, "12gb", self.cmd, self.env)
        (self.root / "p1.json").write_text('{"sha256": null, "arch": "90"}')
        with self.assertRaisesRegex(ValueError, "runtime manifest"):
            serve.check_runtime(self.root, "12gb", self.cmd, self.env)
        run.assert_not_called()

    @patch("serve.subprocess.check_output", return_value="GPU-123, 8.6, 12100\n")
    def test_gpu_capability(self, _):
        self.assertEqual(serve.select_gpu(0, "86"), "GPU-123")
        with self.assertRaises(ValueError):
            serve.select_gpu(0, "90")


if __name__ == "__main__":
    unittest.main()
