"""Micro-benchmark suite for Engram NVMe mmap, Dynamic Expert Cache, and MTP."""

import os
import random
import tempfile
import time

from qwen4_engine import EngramStore, MTPSpeculator, build_placement_plan
from qwen4_engine.expert_cache import DynamicExpertCache


def bench_engram_nvme_and_cache(num_lookups: int = 20000) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "engram_bench.bin")
        # 65,536 buckets * 256 bytes = 16 MB binary mmap test table
        EngramStore.create_empty(path, num_buckets=65536, dim_bytes=256)
        store = EngramStore(path, max_cache_entries=16384)
        try:
            rng = random.Random(42)
            # Zipf-like hot distribution (80% queries hit top 10% N-grams)
            queries = [
                (rng.randint(1, 40) if rng.random() < 0.8 else rng.randint(1, 5000),
                 rng.randint(1, 40),
                 rng.randint(1, 10))
                for _ in range(num_lookups)
            ]
            t0 = time.perf_counter()
            for q in queries:
                _ = store.lookup(q)
            dt = max(1e-6, time.perf_counter() - t0)
            st = store.stats()
            return {
                "lookups": num_lookups,
                "elapsed_ms": round(dt * 1000.0, 2),
                "lookups_per_sec": round(num_lookups / dt, 1),
                "hit_rate_pct": st["hit_rate_pct"],
            }
        finally:
            store.close()


def bench_dynamic_expert_cache(num_tokens: int = 500) -> dict:
    # 40 layers * 256 experts = 10,240 total experts; 5,600 fit in 12GB VRAM (~55%)
    cache = DynamicExpertCache(vram_slots=5600, expert_size_bytes=1_300_000)
    rng = random.Random(7)
    t0 = time.perf_counter()
    for _ in range(num_tokens):
        for layer_id in range(40):
            # Realistic MoE skew: 8 active experts, 75% drawn from domain-hot pool of 64
            active = [
                rng.randint(0, 63) if rng.random() < 0.75 else rng.randint(64, 255)
                for _ in range(8)
            ]
            cache.access_experts(layer_id, active)
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "tokens": num_tokens,
        "vram_hit_rate_pct": cache.stats.hit_rate_pct,
        "swaps_in": cache.stats.swaps_in,
        "pcie_gb_transferred": round(cache.stats.pcie_bytes_transferred / (1024**3), 2),
        "elapsed_ms": round(dt * 1000.0, 2),
    }


def main() -> int:
    plan = build_placement_plan(ctx_len=8192)
    eng = bench_engram_nvme_and_cache()
    exp = bench_dynamic_expert_cache()
    print("=== Qwen 4 35B-A3B Engine Micro-Benchmarks ===")
    print(f"Placement Plan : VRAM={plan.vram_used_gb} GB | RAM={plan.ram_used_gb} GB | NVMe={plan.nvme_mapped_gb} GB | Fits={plan.fits_strictly}")
    print(f"Engram Lookup  : {eng['lookups_per_sec']} lookups/s | HitRate={eng['hit_rate_pct']}% | {eng['elapsed_ms']} ms")
    print(f"Dynamic Experts: VRAM HitRate={exp['vram_hit_rate_pct']}% | Swaps={exp['swaps_in']} | PCIe={exp['pcie_gb_transferred']} GB | {exp['elapsed_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
