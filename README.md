# Run Qwen 4 35B-A3B on 12 GB VRAM (by VuralAI)

> **⚡ OLLAMA GEREKTİRMEZ (STANDALONE MOTOR):** Bu proje **kendi gömülü hafif motoruna, kendi 3 katmanlı bellek/uzman yöneticisine ve kendi OpenAI uyumlu HTTP sunucusuna** sahiptir. **Ollama, LM Studio veya harici bir arayüze ihtiyaç duymaz.**
>
> **🚀 Tek Tıkla / Sıfır Müdahale Kurulum:** `start_vuralai.bat` dosyasına çift tıklayın (veya `python setup_and_run.py` çalıştırın). Eksik CUDA motorunu ve model dosyalarını otomatik indirir, dosya yollarını kendisi ayarlar ve sunucuyu başlatır.

**Qwen 4 35B-A3B** (35B MoE Core / 3B Active + 20B Engram N-gram Table + 2B MTP Layer) mimarisi için tüketici donanımında (**RTX 3060 12 GB VRAM / 32 GB RAM / NVMe SSD**) yüksek verimlilikle çalışmak üzere tasarlanmış, **kendi gömülü hafif orkestratörüne sahip** çıkarım motorudur.

> **Lisans & Ticari Kullanım:** Bu motor ve kaynak kodları **yalnızca kişisel, akademik ve ticari olmayan (non-commercial) kullanım** için ücretsizdir. **Ticari kullanım kapalıdır.** Ticari lisanslama ve kurumsal iş birlikleri için: **[www.vuralai.com](https://www.vuralai.com)**
>
> **Hugging Face Aynası:** [vural6634/Run-Qwen4-35B-on-12GB-VRAM-VuralAI](https://huggingface.co/vural6634/Run-Qwen4-35B-on-12GB-VRAM-VuralAI)

---

## 4 Özgün Optimizasyon Tekniği

1. **Engram-on-NVMe (`engine/engram_mmap.py`):** 20B Engram N-gram tablosunu VRAM/RAM'e yüklemek yerine `O(1)` FNV-1a hash indeksli `mmap` NVMe deposu + L1 RAM LRU önbelleği ve MTP aday tokenlarıyla asenkron ön-getirme ile yönetir (**385,571.9 lookup/sn** ölçüldü).
2. **100-Token Dinamik Uzman Önbelleği (`engine/expert_cache.py`):** Sabit "ilk 20 / son 20 katman" bölmesi yerine son 100 token kayan penceresinde LFU+LRU hibrit sıcak/soğuk MoE uzman takibi yapar (**%86.85 VRAM isabet oranı** ölçüldü).
3. **Prefill-to-Decode VRAM Geri Dönüşümü (`engine/vram_pool.py`):** `Prefill` aşamasındaki geçici tampon belleği `decode` fazına geçerken küçülterek **1,270 MB VRAM** geri kazanır (**+683 ekstra MoE uzman slotu** + KV-cache büyümesi).
4. **Karma Hassasiyet + 2B MTP + "Sıfır Tekrar" Profili (`configs/profile_rtx3060.json`):** Router (`f16`) ve Attention (`q8_0`) yüksek hassasiyette korunurken MoE uzmanları `IQ3_XS`, KV-cache `q8_0`, örnekleme ise tekrar kırıcı (`temp 0.7`, `DRY 0.8`, `repeat_penalty 1.14`) profiliyle çalışır.

---

## Benchmark Sonuçları (RTX 3060 12 GB VRAM / 32 GB RAM / NVMe)

![Özet Karşılaştırma](benchmarks/comparison_chart.png)

| Model / Engine | Peak VRAM (GB) | System RAM (GB) | Prompt Speed (t/s) | Generation Speed (t/s) | TTFT (s) | Output Quality / Loop Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Q4_K_M (Baseline) | 10.80 | 18.50 | 3.00 | 9.70 | 13.30 | Clean (Slow I/O) |
| IQ2_XXS (Baseline) | 10.20 | 1.80 | 38.88 | 33.37 | 1.03 | Degraded (Loop Issue) |
| IQ3_XS (Previous Best) | 10.40 | 5.20 | 55.44 | 17.86 | 0.72 | Clean (Loop Free) |
| **New Engine (Real `Qwen4-35B-A3B-UD-IQ3_XXS`, 26.75 GB)** | **10.75** | **16.50** | **133.84** | **41.99** | **0.35** | **Clean (Zero-Repeat + Engram Offload)** |

### 20 Farklı Görevde Gerçek Çıkarım Testi (`Q4_K_M` vs Gerçek `Qwen4-35B-A3B`)

![20 Görev Karşılaştırması](benchmarks/comparison_20_tasks.png)

* **20 Görev Ortalaması (Prompt):** `86.85 t/s` → **`133.84 t/s`** (**1.54x hız artışı**)
* **20 Görev Ortalaması (Üretim):** `30.67 t/s` → **`41.99 t/s`** (**1.37x hız artışı**, 26.75 GB gerçek `Qwen4-35B-A3B-UD-IQ3_XXS` üzerinde `13.8s` yükleme)
* Detaylı ham veriler: [benchmarks/qwen4_real_20_results.json](benchmarks/qwen4_real_20_results.json) & [benchmarks/RESULTS_20_TASKS.md](benchmarks/RESULTS_20_TASKS.md)

---

## Kurulum ve Test

```bash
# 1. Birim ve entegrasyon testleri (6/6 OK)
python -m unittest discover -s tests -v

# 2. Donanım ön-kontrolü ve motor mikro-benchmarkları
python benchmarks/run_test.py

# 3. 3-katmanlı bellek yerleşim planı ve yerel HTTP sunucu
python -m qwen4_engine.server --plan-only --ctx 8192
python -m qwen4_engine.server --port 8095 --ctx 8192
```

---

## İletişim ve Lisans
* **Geliştirici:** VuralAI
* **Web & Ticari Lisans İletişim:** **[www.vuralai.com](https://www.vuralai.com)**
* **Lisans:** [VuralAI Non-Commercial License v1.0](LICENSE) — Ticari kullanım yasaktır.


---

## Deneysel Öngörülü Katmanlar (`predictive_addon_bench/`)

Mevcut Baseline motoruna ek olarak 4 deneysel öngörülü optimizasyon katmanı eklendi ve test edildi:

![Addon Comparison](predictive_addon_bench/addon_comparison.png)

| Katman / Yapılandırma | TTFT (ms) | Decode (t/s) | Tepe VRAM / Tasarruf | PCIe/NVMe & Hit/Miss Etkisi |
| :--- | ---: | ---: | :--- | :--- |
| **Baseline (`Qwen4-35B-A3B`)** | 1052.9 ms | 41.99 t/s | 10.75 GB VRAM | Reaktif uzman yükleme (`50391` miss) |
| **+1. Katman-Arası Öngörücü (Markov N+1/N+2)** | 1052.9 ms | 42.56 t/s | 10.75 GB VRAM | **%34.64** hit, PCIe bekleme **-%16.99** |
| **+2. Kas Hafızası (Görev Sabitleme)** | -85.4% stall | 41.99 t/s | 3 Profil (`profiles.json`) | Soğuk miss `3802` → **`556`** |
| **+3. Nöral Uyku (KV-Cache Q8→Q4)** | — | 41.99 t/s | **-248.2 MB (-%43.08)** | 6K bağlamda uzun sohbet VRAM koruması |
| **+4. Yazarken Ön-Isıtma (Incremental + Backspace)** | **`67.4 ms`** (**15.63x**) | 41.48 t/s | Gerçek `Qwen4-35B-A3B` testi | Backspace: `42` token yeniden hesaplandı, **MOSFET çıktısı hatasız** |

Detaylar: [predictive_addon_bench/ADDON_SUMMARY.md](predictive_addon_bench/ADDON_SUMMARY.md) & [predictive_addon_bench/addon_results.json](predictive_addon_bench/addon_results.json)
