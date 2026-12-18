#!/usr/bin/env python3
"""Mistral 5 NVFP4 KV cache parity test on synthetic Mini fixtures.

The fixtures are supplied by environment so the tree carries no model paths:
  DS4_BIN                              host binary (default: ./ds4)
  DS4_MISTRAL5_NVFP4_FIXTURE           Mini F32 GGUF (required)
  DS4_MISTRAL5_NVFP4_DSA_FIXTURE       optional Mini F32 DSA GGUF
  DS4_MISTRAL5_NVFP4_BACKENDS          comma list of cpu/cuda (default: cpu)
"""

import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("DS4_BIN", str(ROOT / "ds4"))
FIXTURE = os.environ.get("DS4_MISTRAL5_NVFP4_FIXTURE")
DSA_FIXTURE = os.environ.get("DS4_MISTRAL5_NVFP4_DSA_FIXTURE")
BACKENDS = [
    backend
    for backend in os.environ.get("DS4_MISTRAL5_NVFP4_BACKENDS", "cpu").split(",")
    if backend
]


def run(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(
        [BINARY, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=full_env,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "command failed: "
            + " ".join([BINARY, *args])
            + f"\nexit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def logits(backend: str, model: str, out: str, nvfp4: bool, env=None) -> dict:
    args = [
        "--backend", backend,
        "-m", model,
        "-c", "256",
        "-p", "hello",
        "--nothink",
        "--dump-logits", out,
    ]
    if nvfp4:
        args += ["-ctk", "nvfp4", "-ctv", "nvfp4"]
    run(args, env)
    with open(out, "rb") as fp:
        return json.load(fp)


def metrics(a: list[float], b: list[float]) -> tuple[float, float, float]:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    cosine = dot / (na * nb)
    mad = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
    max_abs = max(abs(x - y) for x, y in zip(a, b))
    return cosine, mad, max_abs


def greedy(backend: str, model: str, nvfp4: bool, predict: int = 12) -> list[int]:
    args = [
        "--backend", backend,
        "-m", model,
        "-c", "256",
        "--token-ids", "1,2,3,4,5",
        "--predict", str(predict),
    ]
    if nvfp4:
        args += ["-ctk", "nvfp4", "-ctv", "nvfp4"]
    proc = run(args)
    line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return [int(v) for v in line.split()]


@unittest.skipUnless(FIXTURE, "set DS4_MISTRAL5_NVFP4_FIXTURE to a Mini F32 GGUF")
class Mistral5Nvfp4Parity(unittest.TestCase):
    def test_dense_logits_greedy_and_chunks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5-nvfp4-") as work:
            for backend in BACKENDS:
                f32_path = str(Path(work) / f"{backend}-f32.json")
                nvfp4_path = str(Path(work) / f"{backend}-nvfp4.json")
                f32 = logits(backend, FIXTURE, f32_path, False)
                nv = logits(backend, FIXTURE, nvfp4_path, True)
                self.assertEqual(f32["prompt_tokens"], nv["prompt_tokens"])
                self.assertEqual(f32["argmax_token"]["id"], nv["argmax_token"]["id"])
                cosine, mad, max_abs = metrics(f32["logits"], nv["logits"])
                print(
                    f"PASS {backend} dense logits: cosine={cosine:.8f} "
                    f"mad={mad:.6f} max_abs={max_abs:.6f}",
                    flush=True,
                )
                self.assertGreater(cosine, 0.99)
                self.assertEqual(
                    greedy(backend, FIXTURE, False),
                    greedy(backend, FIXTURE, True),
                    f"{backend}: greedy stream moved",
                )

                explicit = logits(
                    backend, FIXTURE, str(Path(work) / f"{backend}-f32-explicit.json"),
                    False,
                )
                run(
                    [
                        "--backend", backend,
                        "-m", FIXTURE,
                        "-c", "256",
                        "-p", "hello",
                        "--nothink",
                        "-ctk", "f32",
                        "-ctv", "f32",
                        "--dump-logits", str(Path(work) / f"{backend}-f32-flag.json"),
                    ]
                )
                with open(Path(work) / f"{backend}-f32-flag.json", "rb") as fp:
                    flagged = json.load(fp)
                self.assertEqual(explicit["logits"], flagged["logits"])

                if backend == "cuda":
                    for chunk in (1, 3, 8):
                        chunk_path = str(Path(work) / f"cuda-chunk{chunk}.json")
                        chunk_data = logits(
                            backend, FIXTURE, chunk_path, True,
                            {"DS4_MISTRAL5_PREFILL_CHUNK": str(chunk)},
                        )
                        chunk_cos, chunk_mad, _ = metrics(
                            nv["logits"], chunk_data["logits"]
                        )
                        print(
                            f"PASS cuda prefill chunk {chunk}: "
                            f"cosine={chunk_cos:.8f} mad={chunk_mad:.6f}",
                            flush=True,
                        )
                        self.assertGreater(chunk_cos, 0.999)

    @unittest.skipUnless(DSA_FIXTURE, "set DS4_MISTRAL5_NVFP4_DSA_FIXTURE")
    def test_dsa_logits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5-nvfp4-dsa-") as work:
            for backend in BACKENDS:
                f32 = logits(
                    backend, DSA_FIXTURE, str(Path(work) / f"{backend}-f32.json"), False
                )
                nv = logits(
                    backend, DSA_FIXTURE, str(Path(work) / f"{backend}-nvfp4.json"), True
                )
                self.assertEqual(f32["argmax_token"]["id"], nv["argmax_token"]["id"])
                cosine, mad, max_abs = metrics(f32["logits"], nv["logits"])
                print(
                    f"PASS {backend} dsa logits: cosine={cosine:.8f} "
                    f"mad={mad:.6f} max_abs={max_abs:.6f}",
                    flush=True,
                )
                self.assertGreater(cosine, 0.98)

    def test_flag_rejections(self) -> None:
        for args in (
            ["-ctk", "q8_0", "-ctv", "q8_0"],
            ["-ctk", "nvfp4"],
            ["-ctv", "nvfp4"],
        ):
            proc = subprocess.run(
                [BINARY, "--cpu", "-m", FIXTURE, "-c", "256", "-p", "hello", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, args)
            self.assertTrue(
                "KV cache" in proc.stderr or "NVFP4 KV cache" in proc.stderr,
                proc.stderr,
            )


if __name__ == "__main__":
    unittest.main()
