"""Procedural / Implicit Neural Weights PoC on Real Qwen4-35B-A3B MoE Experts."""

import json
import os
import time
import gguf
import numpy as np
from scipy.fft import dctn, idctn

MODEL_PATH = r"C:\qwen4_35b_a3b_engine\models\UD-IQ3_XXS\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


def eval_fidelity(W: np.ndarray, W_hat: np.ndarray, x_test: np.ndarray) -> dict:
    mse = float(np.mean((W - W_hat) ** 2))
    w_cos = cosine_sim(W, W_hat)
    y_true = x_test @ W.T
    y_hat = x_test @ W_hat.T
    y_cos = cosine_sim(y_true, y_hat)
    return {
        "mse": round(mse, 8),
        "weight_cosine_sim": round(w_cos, 4),
        "output_y_cosine_sim": round(y_cos, 4),
    }


def main() -> int:
    print("Loading real Qwen4-35B-A3B blk.0 tensors...")
    reader = gguf.GGUFReader(MODEL_PATH, "r")
    t_exps = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    t_shexp = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_shexp.weight")

    W_exps = gguf.dequantize(t_exps.data, t_exps.tensor_type)  # (256, 512, 2048)
    W_shexp = gguf.dequantize(t_shexp.data, t_shexp.tensor_type)  # (512, 2048)

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((8, 2048), dtype=np.float32)

    results = {}

    # 1. Method A: 2D DCT (Fourier/Sinusoidal Basis) at 5% and 10% coefficients on W_shexp
    print("Running Method A: 2D DCT (Fourier Basis) on blk.0.ffn_gate_shexp...")
    spec = dctn(W_shexp, norm="ortho")
    flat_abs = np.abs(spec).ravel()
    for ratio in (0.05, 0.10):
        k = int(flat_abs.size * ratio)
        thresh = np.partition(flat_abs, -k)[-k]
        mask = np.abs(spec) >= thresh
        t0 = time.perf_counter()
        W_hat = idctn(spec * mask, norm="ortho").astype(np.float32)
        synth_ms = (time.perf_counter() - t0) * 1000.0
        fid = eval_fidelity(W_shexp, W_hat, x_test)
        results[f"dct_{int(ratio*100)}pct"] = {**fid, "synth_ms": round(synth_ms, 3)}

    # 2. Method B: Low-Rank SVD Synthesis W_i = U_i @ V_i (rank=20 ~4.9% params, rank=40 ~9.8% params)
    print("Running Method B: Low-Rank SVD Synthesis on first 16 experts...")
    for rank in (20, 40):
        w_cos_list, y_cos_list, mse_list, synth_times = [], [], [], []
        param_ratio = ((512 * rank + rank * 2048) / (512 * 2048)) * 100.0
        for eid in range(16):
            W = W_exps[eid]
            U, S, Vt = np.linalg.svd(W, full_matrices=False)
            U_r = U[:, :rank] * S[:rank]
            V_r = Vt[:rank, :]
            t0 = time.perf_counter()
            W_hat = U_r @ V_r
            _ = x_test @ W_hat.T
            synth_times.append((time.perf_counter() - t0) * 1000.0)
            fid = eval_fidelity(W, W_hat, x_test)
            w_cos_list.append(fid["weight_cosine_sim"])
            y_cos_list.append(fid["output_y_cosine_sim"])
            mse_list.append(fid["mse"])
        results[f"svd_rank{rank}"] = {
            "param_budget_pct": round(param_ratio, 2),
            "mse": round(float(np.mean(mse_list)), 8),
            "weight_cosine_sim": round(float(np.mean(w_cos_list)), 4),
            "output_y_cosine_sim": round(float(np.mean(y_cos_list)), 4),
            "synth_plus_matmul_ms": round(float(np.mean(synth_times)), 3),
        }

    # 3. Method C: Shared Hyper-Basis + Latent Seed W_i = sum_k z_{i,k} * B_k across all 256 experts
    print("Running Method C: Shared Hyper-Basis G_theta(z_i) across all 256 experts...")
    M = W_exps.reshape(256, -1)  # (256, 1048576)
    for n_basis in (16, 32):
        # Compute SVD across the 256 experts to extract K shared basis matrices B_k
        # M = U_exp @ S_exp @ Vt_basis -> z_i = U_exp[i] * S_exp, B = Vt_basis
        # Using fast covariance trick (256 x 256)
        cov = M @ M.T
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1][:n_basis]
        U_k = eigvecs[:, idx]  # (256, K)
        B_k = U_k.T @ M  # (K, 1048576) orthonormal shared basis
        # Storage: K shared bases + 256 tiny K-dim seeds z_i
        size_ratio_pct = ((n_basis * 1048576 + 256 * n_basis) / (256 * 1048576)) * 100.0
        t0 = time.perf_counter()
        # Reconstruct 8 active experts from seeds z_i and shared basis B_k
        W_active_hat = (U_k[:8] @ B_k).reshape(8, 512, 2048)
        synth_8_ms = (time.perf_counter() - t0) * 1000.0

        fids = [eval_fidelity(W_exps[i], W_active_hat[i], x_test) for i in range(8)]
        results[f"hyper_basis_k{n_basis}"] = {
            "size_budget_pct": round(size_ratio_pct, 2),
            "mse": round(float(np.mean([f["mse"] for f in fids])), 8),
            "weight_cosine_sim": round(float(np.mean([f["weight_cosine_sim"] for f in fids])), 4),
            "output_y_cosine_sim": round(float(np.mean([f["output_y_cosine_sim"] for f in fids])), 4),
            "synth_8_experts_ms": round(synth_8_ms, 3),
        }

    # 4. Reference baseline: copying raw quantized expert bytes (~0.38 MB/expert in IQ3_XXS)
    raw_bytes_8 = (t_exps.n_bytes // 256) * 8
    buf = np.empty(raw_bytes_8, dtype=np.uint8)
    src = np.frombuffer(t_exps.data.tobytes()[:raw_bytes_8], dtype=np.uint8)
    t0 = time.perf_counter()
    np.copyto(buf, src)
    ram_copy_ms = (time.perf_counter() - t0) * 1000.0
    pcie4_est_ms = (raw_bytes_8 / (25.0 * 1024**3)) * 1000.0
    results["baseline_copy_8_experts"] = {
        "bytes_8_experts": int(raw_bytes_8),
        "ram_memcpy_ms": round(ram_copy_ms, 4),
        "pcie4_25gbps_theoretical_ms": round(pcie4_est_ms, 4),
    }

    out_path = os.path.join(OUT_DIR, "poc_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n=== REAL QWEN4-35B-A3B PROCEDURAL WEIGHTS POC RESULTS ===")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
