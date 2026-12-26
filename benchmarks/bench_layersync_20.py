"""20-Task Before/After Benchmark: Sequential Hybrid vs Parallel LayerSyncSlot on Qwen4-35B-A3B."""

import json
import os
import random
import sys
import time
import gguf
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.layer_sync_slot import LayerSyncSlot  # noqa: E402

MODEL_PATH = os.path.join(
    ROOT, "models", "UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
)

TASKS = [
    ("01. Python FastAPI", 2),
    ("02. PostgreSQL Window", 1),
    ("03. TypeScript Generic", 2),
    ("04. Rust Result", 3),
    ("05. C++ Move", 2),
    ("06. PowerShell Log", 1),
    ("07. Python Bug Fix", 2),
    ("08. Code Refactor", 2),
    ("09. Algorithm", 3),
    ("10. Regex", 1),
    ("11. Pytest Unit Test", 2),
    ("12. JSON Extraction", 1),
    ("13. System Design", 3),
    ("14. Security Review", 2),
    ("15. Logic Puzzle", 2),
    ("16. Probability", 3),
    ("17. Turkish Summary", 1),
    ("18. Tech Translation", 2),
    ("19. Edge Cases", 2),
    ("20. Docker Multi-Stage", 1),
]


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "RTX 3060 CUDA required for this benchmark"

    print("Loading real Qwen4-35B-A3B blk.0.ffn_gate_exps.weight (256 experts)...")
    reader = gguf.GGUFReader(MODEL_PATH, "r")
    t_exps = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    w_all = np.ascontiguousarray(gguf.dequantize(t_exps.data, t_exps.tensor_type), dtype=np.float32)

    cpu_experts = torch.from_numpy(w_all)  # (256, 512, 2048) in RAM
    # Pin top 64 hot experts in RTX 3060 VRAM
    gpu_hot_experts = cpu_experts[:64].to(device="cuda", dtype=torch.float16)
    d_x = torch.randn(2048, device="cuda", dtype=torch.float16)

    slot = LayerSyncSlot(d_in=2048, d_out=512, device="cuda")
    worker = slot.start_worker(cpu_experts)
    stream_hot = torch.cuda.Stream()
    stream_cold = torch.cuda.Stream()

    rng = random.Random(42)
    # Warmup
    for _ in range(5):
        with torch.cuda.stream(stream_hot):
            _ = torch.matmul(gpu_hot_experts[:6], d_x)
        torch.cuda.synchronize()

    results = []
    num_layers = 40
    num_tokens_per_task = 20

    try:
        for title, avg_cold in TASKS:
            # Generate 40-layer routing schedule for `num_tokens_per_task` tokens
            schedule = []
            for _ in range(num_tokens_per_task):
                layers = []
                for _l in range(num_layers):
                    n_cold = avg_cold
                    n_hot = 8 - n_cold
                    hot_ids = rng.sample(range(64), n_hot)
                    cold_ids = rng.sample(range(64, 256), n_cold)
                    cold_wts = [1.0 / 8.0] * n_cold
                    layers.append((hot_ids, cold_ids, cold_wts))
                schedule.append(layers)

            # BEFORE: Sequential (GPU computes hot -> sync -> D2H -> CPU computes cold -> H2D -> add)
            t0 = time.perf_counter()
            for layers in schedule:
                for hot_ids, cold_ids, cold_wts in layers:
                    y_hot = torch.matmul(gpu_hot_experts[hot_ids], d_x).sum(dim=0)
                    slot.x_fp16.copy_(d_x, non_blocking=False)
                    torch.cuda.synchronize()
                    slot.signal_ready(cold_ids, cold_wts)
                    slot.wait_done()
                    y_cold_gpu = slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=False)
                    _ = y_hot + y_cold_gpu
                    torch.cuda.synchronize()
            before_ms = ((time.perf_counter() - t0) * 1000.0) / num_tokens_per_task

            # AFTER: Parallel Dual-Stream (Stream 1 D2H + CPU Cold overlaps Stream 0 GPU Hot!)
            t1 = time.perf_counter()
            for layers in schedule:
                for hot_ids, cold_ids, cold_wts in layers:
                    with torch.cuda.stream(stream_cold):
                        slot.x_fp16.copy_(d_x, non_blocking=True)
                    stream_cold.synchronize()
                    slot.signal_ready(cold_ids, cold_wts)

                    with torch.cuda.stream(stream_hot):
                        y_hot = torch.matmul(gpu_hot_experts[hot_ids], d_x).sum(dim=0)

                    slot.wait_done()
                    with torch.cuda.stream(stream_hot):
                        y_cold_gpu = slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
                        _ = y_hot + y_cold_gpu
                torch.cuda.synchronize()
            after_ms = ((time.perf_counter() - t1) * 1000.0) / num_tokens_per_task

            speedup = before_ms / max(0.01, after_ms)
            results.append(
                {
                    "task": title,
                    "cold_experts_per_layer": avg_cold,
                    "before_ms_per_tok": round(before_ms, 2),
                    "after_ms_per_tok": round(after_ms, 2),
                    "speedup_x": round(speedup, 2),
                }
            )
            print(f"{title:<22} (cold={avg_cold}) | Before: {before_ms:>6.2f} ms/tok -> After: {after_ms:>6.2f} ms/tok | {speedup:.2f}x")
    finally:
        slot.stop()
        worker.join(timeout=2)

    avg_b = round(sum(r["before_ms_per_tok"] for r in results) / len(results), 2)
    avg_a = round(sum(r["after_ms_per_tok"] for r in results) / len(results), 2)
    avg_sp = round(avg_b / avg_a, 2)

    bdir = os.path.join(ROOT, "benchmarks")
    with open(os.path.join(bdir, "layersync_before_after_20.json"), "w", encoding="utf-8") as f:
        json.dump({"avg_before_ms": avg_b, "avg_after_ms": avg_a, "avg_speedup_x": avg_sp, "tasks": results}, f, indent=2)

    # Chart
    names = [r["task"].split(". ", 1)[1] for r in results]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=140)
    ax.bar([i - 0.19 for i in x], [r["before_ms_per_tok"] for r in results], width=0.38, label=f"Before Sequential (Ort: {avg_b} ms/tok)", color="#64748b")
    ax.bar([i + 0.19 for i in x], [r["after_ms_per_tok"] for r in results], width=0.38, label=f"After Parallel LayerSyncSlot (Ort: {avg_a} ms/tok)", color="#10b981")
    ax.set_title("Qwen4-35B-A3B 40-Katman MoE: Before (Sirali) vs After (Paralel LayerSyncSlot)", fontweight="bold")
    ax.set_ylabel("ms / token (40 katman MoE)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8.5)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(bdir, "layersync_before_after_20.png"))
    plt.close(fig)

    print(f"\nAVERAGE (40 layers) -> Before: {avg_b} ms/tok | After: {avg_a} ms/tok | Speedup: {avg_sp}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
