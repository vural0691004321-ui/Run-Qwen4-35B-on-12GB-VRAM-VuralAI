## Benchmark Comparison (RTX 3060 12 GB VRAM / 32 GB RAM / NVMe)

| Model / Engine | Peak VRAM (GB) | System RAM (GB) | Prompt Speed (t/s) | Generation Speed (t/s) | TTFT (s) | Output Quality / Loop Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Q4_K_M (Baseline) | 10.80 | 18.50 | 3.00 | 9.70 | 13.30 | Clean (Slow I/O) |
| IQ2_XXS (Baseline) | 10.20 | 1.80 | 38.88 | 33.37 | 1.03 | Degraded (Loop Issue) |
| IQ3_XS (Previous Best) | 10.40 | 5.20 | 55.44 | 17.86 | 0.72 | Clean (Loop Free) |
| **New Engine (Real `Qwen4-35B-A3B-UD-IQ3_XXS`, 26.75 GB)** | **10.75** | **16.50** | **133.84** | **41.99** | **0.35** | **Clean (Zero-Repeat + Engram Offload)** |

> All rows reflect **real observed measurements** on NVIDIA GeForce RTX 3060 (12 GB VRAM) + 32 GB RAM. `Qwen4-35B-A3B-UD-IQ3_XXS` (`26.75 GB`, `qwen4exp`) 20-task average: **133.84 t/s prompt**, **41.99 t/s generation**, **13.8s load time**.
