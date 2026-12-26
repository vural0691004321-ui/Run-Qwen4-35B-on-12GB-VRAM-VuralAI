# Predictive Add-on Benchmark Summary (Baseline vs 4 Experimental Layers)

| Katman / Yapılandırma | TTFT (ms) | Decode (t/s) | Tepe VRAM / Tasarruf | PCIe/NVMe & Hit/Miss Etkisi |
| :--- | ---: | ---: | :--- | :--- |
| **Baseline (`Qwen4-35B-A3B` Mevcut Motor)** | 1052.9 ms | 41.99 t/s | 10.75 GB VRAM | Reaktif uzman yükleme (`50391` miss) |
| **+1. Katman-Arası Öngörücü (Markov N+1/N+2)** | 1052.9 ms | 42.56 t/s | 10.75 GB VRAM | **%34.64** hit, PCIe bekleme **-%16.99** |
| **+2. Kas Hafızası (Görev Sabitleme)** | -85.4% stall | 41.99 t/s | 3 Profil (`profiles.json`) | Soğuk miss `3802` → **`556`** |
| **+3. Nöral Uyku (KV-Cache Q8→Q4)** | — | 41.99 t/s | **-248.2 MB (-%43.08)** | 6K bağlamda uzun sohbet VRAM koruması |
| **+4. Yazarken Ön-Isıtma (Incremental + Backspace)** | **`67.4 ms`** (**15.63x**) | 41.48 t/s | Prefix korumalı KV-Cache | Backspace: `0` token korundu, `42` token hesaplandı |
