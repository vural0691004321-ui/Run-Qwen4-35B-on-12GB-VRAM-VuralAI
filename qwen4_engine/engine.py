"""Embedded Lightweight Inference Engine for Qwen 4 35B-A3B."""

import json
import os
import time
from typing import Optional

from .engram_store import EngramStore
from .memory_planner import HardwareSpec, PlacementPlan, Qwen4ArchSpec, build_placement_plan
from .mtp_speculator import MTPSpeculator

PROFILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "profile_rtx3060.json")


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

    def build_server_args(self, host: str = "127.0.0.1", port: int = 8095) -> list[str]:
        """The llama-server command for this placement plan: OpenAI-compatible, loads the model once and keeps it."""
        if not self.llama_bin or not self.gguf_path:
            raise ValueError("llama_bin and gguf_path must be set for native GGUF execution")
        with open(PROFILE, encoding="utf-8") as f:
            sampling = json.load(f)["zero_repeat_sampling"]
        cmd = [
            self.llama_bin, "-m", self.gguf_path, "--alias", "qwen4-35b-a3b-turbo", "--host", host, "--port", str(port),
            "-ngl", "99", "--load-mode", "none", "-c", str(self.ctx_len), "-np", "1", "-t", str(os.cpu_count() or 8),
            "-ctk", "q8_0", "-ctv", "q8_0", "--jinja",
        ]
        for key, flag in (("temperature", "--temp"), ("top_p", "--top-p"), ("top_k", "--top-k"), ("min_p", "--min-p"),
                          ("repeat_penalty", "--repeat-penalty"), ("dry_multiplier", "--dry-multiplier")):
            cmd += [flag, str(sampling[key])]
        cold = range(self.plan.vram_moe_layers, self.arch.num_layers)
        in_ram = r".*engram.*=CPU"
        if cold:
            in_ram += rf",blk\.({'|'.join(map(str, cold))})\.ffn_.*_exps\.=CPU"
            moe_cache_mib = 1100 if self.ctx_len >= 8192 else 1400
            cmd += ["--moe-cache-mib", str(moe_cache_mib)]  # hot experts stay in VRAM without WDDM spill
        return cmd + ["-ot", in_ram]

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

    def close(self) -> None:
        if self.engram:
            self.engram.close()
