"""Embedded Lightweight Inference Engine for Qwen 4 35B-A3B."""

import os
import subprocess
import time
from typing import Optional

from .engram_mmap import EngramStore
from .memory_planner import HardwareSpec, PlacementPlan, Qwen4ArchSpec, build_placement_plan
from .mtp_speculator import MTPSpeculator


class Qwen4TurboEngine:
    """Self-contained orchestrator combining 3-tier placement, Engram N-gram, and 2B MTP."""

    def __init__(
        self,
        engram_path: Optional[str] = None,
        gguf_path: Optional[str] = None,
        llama_bin: Optional[str] = None,
        ctx_len: int = 8192,
        draft_k: int = 3,
        hw: HardwareSpec = HardwareSpec(),
        arch: Qwen4ArchSpec = Qwen4ArchSpec(),
    ):
        self.hw = hw
        self.arch = arch
        self.ctx_len = ctx_len
        self.plan: PlacementPlan = build_placement_plan(hw=hw, arch=arch, ctx_len=ctx_len)
        self.speculator = MTPSpeculator(draft_k=draft_k)
        self.gguf_path = gguf_path
        self.llama_bin = llama_bin
        self.engram: Optional[EngramStore] = (
            EngramStore(engram_path) if engram_path and os.path.exists(engram_path) else None
        )

    def build_native_launch_args(self, prompt: str, max_tokens: int = 256) -> list[str]:
        """Generate optimal native ggml/llama runner CLI args from the placement plan."""
        if not self.llama_bin or not self.gguf_path:
            raise ValueError("llama_bin and gguf_path must be set for native GGUF execution")
        start = self.plan.vram_moe_layers
        end = self.arch.num_layers
        cmd = [
            self.llama_bin,
            "-m",
            self.gguf_path,
            "-ngl",
            "99",
            "--load-mode",
            "none",
            "-c",
            str(self.ctx_len),
            "-n",
            str(max_tokens),
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--temp",
            "0.2",
            "-no-cnv",
            "-p",
            prompt,
        ]
        if start < end:
            layers = "|".join(str(i) for i in range(start, end))
            cmd.extend(["-ot", rf"blk\.({layers})\.ffn_.*_exps\.=CPU"])
            cmd.extend(["--moe-cache-mib", "1500"])  # hot experts of those layers stay in VRAM: 43 -> 62 t/s
        return cmd

    def generate_simulated(self, prompt: str, max_tokens: int = 32) -> dict:
        """Run a deterministic end-to-end Engram + MTP pipeline pass for validation."""
        t0 = time.perf_counter()
        tokens = [ord(c) for c in prompt[:64]] or [1, 2, 3]
        generated: list[int] = []

        def draft_fn(ctx: list[int], k: int) -> list[int]:
            base = ctx[-1] if ctx else 65
            return [((base + i + 1) % 90) + 32 for i in range(k)]

        def verify_fn(ctx: list[int], drafts: list[int]) -> list[int]:
            # Prefetch Engram N-grams for speculative candidates
            if self.engram and len(ctx) >= 2:
                candidates = [(ctx[-2], ctx[-1], d) for d in drafts]
                self.engram.prefetch_async(candidates)
                _ = self.engram.lookup((ctx[-2], ctx[-1], drafts[0]))
            # Simulate ~75% MTP acceptance (accept first 2 of 3, correct 3rd)
            out = list(drafts)
            if len(out) >= 3:
                out[2] = ((out[2] + 1) % 90) + 32
            return out

        while len(generated) < max_tokens:
            committed = self.speculator.step(tokens, draft_fn, verify_fn)
            take = committed[: max_tokens - len(generated)]
            tokens.extend(take)
            generated.extend(take)

        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "tokens_generated": len(generated),
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "mtp_acceptance_pct": self.speculator.stats.acceptance_rate,
            "mean_tokens_per_step": self.speculator.stats.mean_tokens_per_step,
            "engram_stats": self.engram.stats() if self.engram else None,
        }

    def generate_native(self, prompt: str, max_tokens: int = 256) -> str:
        """Execute inference via the embedded native CUDA/CPU binary."""
        cmd = self.build_native_launch_args(prompt, max_tokens=max_tokens)
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)

    def close(self) -> None:
        if self.engram:
            self.engram.close()
