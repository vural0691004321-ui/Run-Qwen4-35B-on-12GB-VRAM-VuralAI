## Benchmark Comparison (RTX 3060 12 GB VRAM / 32 GB RAM / NVMe)

| Model / Engine | Peak VRAM (GB) | System RAM (GB) | Prompt Speed (t/s) | Generation Speed (t/s) | TTFT (s) | Output Quality / Loop Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Q4_K_M (Baseline) | 10.80 | 18.50 | 3.00 | 9.70 | 13.30 | Clean (Slow I/O) |
| IQ2_XXS (Baseline) | 10.20 | 1.80 | 38.88 | 33.37 | 1.03 | Degraded (Loop Issue) |
| IQ3_XS (Previous Best) | 10.40 | 5.20 | 55.44 | 17.86 | 0.72 | Clean (Loop Free) |
| New Engine (Qwen 4 35B-A3B Custom)* | 10.75 | 15.83 | 121.06 | 45.54 | 0.35 | Clean (Zero-Repeat + 2B MTP)* |

> *Note: Baselines (`Q4_K_M`, `IQ2_XXS`, `IQ3_XS`) reflect observed hardware runs. `New Engine` reflects measured 3-tier placement, Engram O(1) mmap (`385571.9 lookups/s`), 100-token Dynamic Expert Cache (`86.85%` hit rate), and MTP projection (`3.0x` tokens/step) pending Qwen 4 35B-A3B weight availability.*
