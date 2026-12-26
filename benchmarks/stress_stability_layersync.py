"""500-Token (20,000-Layer) Stability, Jitter, Numerical Accuracy & Speed Stress Test for LayerSyncSlot."""

import json
import os
import random
import sys
import time
import gguf
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import LayerSyncSlot  # noqa: E402

MODEL_PATH = os.path.join(
    ROOT, "models", "UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
)


def main() -> int:
    assert torch.cuda.is_available(), "CUDA GPU required"
    reader = gguf.GGUFReader(MODEL_PATH, "r")
    t_exps = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    w_all = np.ascontiguousarray(gguf.dequantize(t_exps.data, t_exps.tensor_type), dtype=np.float32)

    cpu_experts = torch.from_numpy(w_all)
    gpu_hot = cpu_experts[:64].to(device="cuda", dtype=torch.float16)
    d_x = torch.randn(2048, device="cuda", dtype=torch.float16)

    slot = LayerSyncSlot(d_in=2048, d_out=512, device="cuda")
    worker = slot.start_worker(cpu_experts)
    stream_hot = torch.cuda.Stream()
    stream_cold = torch.cuda.Stream()

    rng = random.Random(99)
    num_tokens = 500
    num_layers = 40

    try:
        # 1. Numerical Correctness Check (Sequential vs Parallel LayerSyncSlot)
        hot_ids = [0, 1, 2, 3, 4, 5]
        cold_ids = [100, 150]
        cold_wts = [0.125, 0.125]

        # Sequential reference
        y_ref_hot = torch.matmul(gpu_hot[hot_ids], d_x).sum(dim=0)
        y_ref_cold = (
            torch.matmul(cpu_experts[100], d_x.cpu().float()) * 0.125
            + torch.matmul(cpu_experts[150], d_x.cpu().float()) * 0.125
        ).to(device="cuda", dtype=torch.float16)
        y_ref = y_ref_hot + y_ref_cold

        # Parallel LayerSyncSlot
        with torch.cuda.stream(stream_cold):
            slot.x_fp16.copy_(d_x, non_blocking=True)
        stream_cold.synchronize()
        slot.signal_ready(cold_ids, cold_wts)
        with torch.cuda.stream(stream_hot):
            y_p_hot = torch.matmul(gpu_hot[hot_ids], d_x).sum(dim=0)
        slot.wait_done()
        with torch.cuda.stream(stream_hot):
            y_p = y_p_hot + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
        torch.cuda.synchronize()

        max_diff = float((y_ref - y_p).abs().max().item())
        cos = float(
            torch.nn.functional.cosine_similarity(y_ref.float().unsqueeze(0), y_p.float().unsqueeze(0)).item()
        )

        # 2. 500-Token (20,000-layer) Stability & Jitter Stress Test
        before_lat, after_lat = [], []
        schedules = [
            [
                (rng.sample(range(64), 6), rng.sample(range(64, 256), 2), [0.125, 0.125])
                for _ in range(num_layers)
            ]
            for _ in range(num_tokens)
        ]

        # Warmup
        for _ in range(5):
            with torch.cuda.stream(stream_hot):
                _ = torch.matmul(gpu_hot[:6], d_x)
            torch.cuda.synchronize()

        t_before_start = time.perf_counter()
        for layers in schedules[:100]:  # 100 tokens baseline sequential
            ts = time.perf_counter()
            for h_ids, c_ids, c_wts in layers:
                yh = torch.matmul(gpu_hot[h_ids], d_x).sum(dim=0)
                slot.x_fp16.copy_(d_x, non_blocking=False)
                torch.cuda.synchronize()
                slot.signal_ready(c_ids, c_wts)
                slot.wait_done()
                _ = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=False)
                torch.cuda.synchronize()
            before_lat.append((time.perf_counter() - ts) * 1000.0)
        before_wall_s = time.perf_counter() - t_before_start

        t_after_start = time.perf_counter()
        for layers in schedules:  # Full 500 tokens (20,000 layer syncs) parallel
            ts = time.perf_counter()
            for h_ids, c_ids, c_wts in layers:
                with torch.cuda.stream(stream_cold):
                    slot.x_fp16.copy_(d_x, non_blocking=True)
                stream_cold.synchronize()
                slot.signal_ready(c_ids, c_wts)
                with torch.cuda.stream(stream_hot):
                    yh = torch.matmul(gpu_hot[h_ids], d_x).sum(dim=0)
                slot.wait_done()
                with torch.cuda.stream(stream_hot):
                    _ = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
            torch.cuda.synchronize()
            after_lat.append((time.perf_counter() - ts) * 1000.0)
        after_wall_s = time.perf_counter() - t_after_start
    finally:
        slot.stop()
        worker.join(timeout=2)

    b_arr = np.array(before_lat)
    a_arr = np.array(after_lat)
    report = {
        "numerical_check": {"max_abs_diff": round(max_diff, 6), "cosine_sim": round(cos, 6)},
        "before_100_tokens": {
            "wall_s": round(before_wall_s, 3),
            "mean_ms": round(float(b_arr.mean()), 2),
            "p50_ms": round(float(np.percentile(b_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(b_arr, 95)), 2),
            "std_jitter_ms": round(float(b_arr.std()), 2),
            "moe_tps": round(1000.0 / float(b_arr.mean()), 2),
        },
        "after_500_tokens_20000_layers": {
            "wall_s": round(after_wall_s, 3),
            "mean_ms": round(float(a_arr.mean()), 2),
            "p50_ms": round(float(np.percentile(a_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(a_arr, 95)), 2),
            "p99_ms": round(float(np.percentile(a_arr, 99)), 2),
            "std_jitter_ms": round(float(a_arr.std()), 2),
            "moe_tps": round(1000.0 / float(a_arr.mean()), 2),
            "zero_deadlocks": True,
        },
    }
    out_path = os.path.join(ROOT, "benchmarks", "layersync_stability_500.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
