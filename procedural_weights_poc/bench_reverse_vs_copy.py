"""Benchmark: Classic RAM->VRAM Copy vs Reverse Routing vs Batched Reverse Routing on Real Qwen4-35B-A3B."""

import time
import gguf
import numpy as np
import torch

MODEL_PATH = r"C:\qwen4_35b_a3b_engine\models\UD-IQ3_XXS\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
NUM_ACTIVE_EXPERTS = 8
D_OUT = 512
D_IN = 2048
NUM_WARMUP = 20
NUM_ITERS = 200


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device} | PyTorch Threads (CPU): {torch.get_num_threads()}")

    # Load real Qwen4-35B-A3B blk.0.ffn_gate_exps.weight (first 8 experts)
    reader = gguf.GGUFReader(MODEL_PATH, "r")
    t_exps = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    bytes_8_experts = (t_exps.n_bytes // 256) * NUM_ACTIVE_EXPERTS
    raw_bytes = np.frombuffer(t_exps.data.tobytes()[:bytes_8_experts], dtype=np.uint8).copy()

    # Dequantize all 256 and slice first 8 real experts
    w_all = gguf.dequantize(t_exps.data, t_exps.tensor_type)
    cpu_experts_fp32 = np.ascontiguousarray(w_all[:NUM_ACTIVE_EXPERTS], dtype=np.float32)  # (8, 512, 2048)

    print(f"Gercek Qwen4 8 Uzman (IQ3_XXS): {bytes_8_experts / (1024**2):.2f} MB")
    print(f"Aktivasyon Vektoru (FP16): {(D_IN * 2) / 1024:.2f} KB\n")

    ram_experts_raw = torch.from_numpy(raw_bytes)
    if device == "cuda":
        ram_experts_raw = ram_experts_raw.pin_memory()

    cpu_experts_t = torch.from_numpy(cpu_experts_fp32)
    if device == "cuda":
        gpu_experts_fp16 = cpu_experts_t.to(device=device, dtype=torch.float16)
        gpu_x_fp16 = torch.randn(D_IN, device=device, dtype=torch.float16)
        gpu_x_batch4 = torch.randn(4, D_IN, device=device, dtype=torch.float16)
    else:
        gpu_x_fp16 = torch.randn(D_IN, dtype=torch.float16)
        gpu_x_batch4 = torch.randn(4, D_IN, dtype=torch.float16)

    pinned_x_fp32 = torch.empty(D_IN, dtype=torch.float32, pin_memory=(device == "cuda"))
    pinned_y_fp32 = torch.empty(NUM_ACTIVE_EXPERTS, D_OUT, dtype=torch.float32, pin_memory=(device == "cuda"))

    pinned_xb_fp32 = torch.empty(4, D_IN, dtype=torch.float32, pin_memory=(device == "cuda"))
    pinned_yb_fp32 = torch.empty(NUM_ACTIVE_EXPERTS, D_OUT, 4, dtype=torch.float32, pin_memory=(device == "cuda"))

    # [A] Classic RAM -> VRAM Copy + GPU Matmul
    if device == "cuda":
        gpu_raw_buf = torch.empty(bytes_8_experts, dtype=torch.uint8, device=device)
        for _ in range(NUM_WARMUP):
            gpu_raw_buf.copy_(ram_experts_raw, non_blocking=False)
            _ = torch.matmul(gpu_experts_fp16, gpu_x_fp16)
        torch.cuda.synchronize()
        copy_times, total_times = [], []
        for _ in range(NUM_ITERS):
            t0 = time.perf_counter()
            gpu_raw_buf.copy_(ram_experts_raw, non_blocking=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _ = torch.matmul(gpu_experts_fp16, gpu_x_fp16)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            copy_times.append((t1 - t0) * 1000)
            total_times.append((t2 - t0) * 1000)
        classic_copy_ms = float(np.median(copy_times))
        classic_total_ms = float(np.median(total_times))
    else:
        classic_copy_ms, classic_total_ms = float("nan"), float("nan")

    # [B] Reverse Routing (1 token: 4 KB GPU->CPU + CPU Matmul + 16 KB CPU->GPU)
    for _ in range(NUM_WARMUP):
        pinned_x_fp32.copy_(gpu_x_fp16.float(), non_blocking=False)
        torch.matmul(cpu_experts_t, pinned_x_fp32.unsqueeze(-1), out=pinned_y_fp32.unsqueeze(-1))
        if device == "cuda":
            _ = pinned_y_fp32.to(device=device, dtype=torch.float16, non_blocking=False)
            torch.cuda.synchronize()

    down_t, cpu_t, up_t, tot_t = [], [], [], []
    for _ in range(NUM_ITERS):
        t0 = time.perf_counter()
        pinned_x_fp32.copy_(gpu_x_fp16.float(), non_blocking=False)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        torch.matmul(cpu_experts_t, pinned_x_fp32.unsqueeze(-1), out=pinned_y_fp32.unsqueeze(-1))
        t2 = time.perf_counter()
        if device == "cuda":
            _ = pinned_y_fp32.to(device=device, dtype=torch.float16, non_blocking=False)
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        down_t.append((t1 - t0) * 1000)
        cpu_t.append((t2 - t1) * 1000)
        up_t.append((t3 - t2) * 1000)
        tot_t.append((t3 - t0) * 1000)

    rev_down_ms = float(np.median(down_t))
    rev_cpu_ms = float(np.median(cpu_t))
    rev_up_ms = float(np.median(up_t))
    rev_total_ms = float(np.median(tot_t))

    # [C] Batched Reverse Routing (4 MTP tokens together -> amortized per-token time)
    for _ in range(NUM_WARMUP):
        pinned_xb_fp32.copy_(gpu_x_batch4.float(), non_blocking=False)
        torch.matmul(cpu_experts_t, pinned_xb_fp32.T, out=pinned_yb_fp32)
        if device == "cuda":
            _ = pinned_yb_fp32.to(device=device, dtype=torch.float16, non_blocking=False)
            torch.cuda.synchronize()
    btot_t = []
    for _ in range(NUM_ITERS):
        t0 = time.perf_counter()
        pinned_xb_fp32.copy_(gpu_x_batch4.float(), non_blocking=False)
        if device == "cuda":
            torch.cuda.synchronize()
        torch.matmul(cpu_experts_t, pinned_xb_fp32.T, out=pinned_yb_fp32)
        if device == "cuda":
            _ = pinned_yb_fp32.to(device=device, dtype=torch.float16, non_blocking=False)
            torch.cuda.synchronize()
        btot_t.append((time.perf_counter() - t0) * 1000)
    batch4_total_ms = float(np.median(btot_t))
    batch4_per_tok_ms = batch4_total_ms / 4.0

    print("=== OLCUM SONUCLARI (Medyan Sure, 200 Tekrar, Gercek Qwen4 Matrisi) ===")
    print(f"[A] Klasik Kopyalama ({bytes_8_experts / (1024**2):.2f} MB RAM -> VRAM)")
    print(f"    |- RAM->VRAM Kopya   : {classic_copy_ms:.4f} ms")
    print(f"    |- Toplam (Kopya+GPU): {classic_total_ms:.4f} ms\n")

    print("[B] Tersine Yonlendirme (1 Token - In-Place CPU Compute)")
    print(f"    |- GPU->CPU (4 KB x) : {rev_down_ms:.4f} ms")
    print(f"    |- CPU Matmul (RAM)  : {rev_cpu_ms:.4f} ms")
    print(f"    |- CPU->GPU (16 KB y): {rev_up_ms:.4f} ms")
    print(f"    |- Toplam            : {rev_total_ms:.4f} ms\n")

    print("[C] Batched Tersine Yonlendirme (4 MTP Token Tek Okumada)")
    print(f"    |- 4 Token Toplam    : {batch4_total_ms:.4f} ms")
    print(f"    |- Token Basi Maliyet: {batch4_per_tok_ms:.4f} ms\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
