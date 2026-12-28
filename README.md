# Run Qwen4-35B-A3B on 12 GB VRAM: llama.cpp setup for RTX 3060 | VuralAI

**English:** One-click local setup that runs Qwen4-35B-A3B on a 12 GB GPU (tested on an RTX 3060 with 32 GB RAM) with llama.cpp. No Ollama needed. Free for noncommercial use only.

**Türkçe:** Qwen4-35B-A3B'yi 12 GB VRAM'li ekran kartında tek tıkla kurup yerel olarak çalıştırın.

### *Ollama Yok. VRAM Yetmezliği (OOM) Yok. Standart Offload'dan 2.00x Daha Hızlı & %40 Daha Az RAM.*

> **🔥 NEDEN YENİ?** Klasik `Ollama` / `llama.cpp` offload sistemleri GPU ile CPU'yu sırayla çalıştırıp RTX 3060'ı %21 yükte bekletirken; **VuralAI** tarafından geliştirilen yeni **Dinamik Uzman Önbelleği (`--moe-cache-mib`) + Engram-on-NVMe + Yazarken Ön-Isıtma** mimarisi bu darboğazı kırarak **167.74 t/s Prompt • 61.31 t/s Üretim (20 görev ortalaması) • 15.63x TTFT Hızlanması** ve **-40.4% RAM Tasarrufu** sağlar.
>
> **🔒 TİCARİ KULLANIM KAPALIDIR (NON-COMMERCIAL):** Bu yeni motor ve optimizasyon katmanları yalnızca **kişisel, akademik ve ticari olmayan araştırmalar** için ücretsizdir. Ticari lisans ve iş birlikleri için: **[www.vuralai.com](https://www.vuralai.com)**
>
> **⚡ Tek Tıkla / Sıfır Müdahale Kurulum:** `start_vuralai.bat` dosyasına çift tıklayın (veya `python setup_and_run.py` çalıştırın). Eksik CUDA motorunu ve model dosyalarını otomatik indirir, dosya yollarını kendisi ayarlar ve sunucuyu başlatır.

**Qwen 4 35B-A3B** (35B MoE Core / 3B Active + 20B Engram N-gram Table + 2B MTP Layer) mimarisi için tüketici donanımında (**RTX 3060 12 GB VRAM / 32 GB RAM / NVMe SSD**) yüksek verimlilikle çalışmak üzere tasarlanmış, **kendi gömülü hafif orkestratörüne sahip** çıkarım motorudur.

> **Lisans & Ticari Kullanım:** Bu motor ve kaynak kodları **yalnızca kişisel, akademik ve ticari olmayan (non-commercial) kullanım** için ücretsizdir. **Ticari kullanım kapalıdır.** Ticari lisanslama ve kurumsal iş birlikleri için: **[www.vuralai.com](https://www.vuralai.com)**
>
> **Hugging Face Aynası:** [vural6634/Run-Qwen4-35B-on-12GB-VRAM-VuralAI](https://huggingface.co/vural6634/Run-Qwen4-35B-on-12GB-VRAM-VuralAI)

---

## 4 Özgün Optimizasyon Tekniği

1. **Engram-on-NVMe (`engine/engram_mmap.py`):** 20B Engram N-gram tablosunu VRAM/RAM'e yüklemek yerine `O(1)` FNV-1a hash indeksli `mmap` NVMe deposu + L1 RAM LRU önbelleği ve MTP aday tokenlarıyla asenkron ön-getirme ile yönetir (**385,571.9 lookup/sn** ölçüldü).
2. **100-Token Dinamik Uzman Önbelleği (`engine/expert_cache.py`):** Sabit "ilk 20 / son 20 katman" bölmesi yerine son 100 token kayan penceresinde LFU+LRU hibrit sıcak/soğuk MoE uzman takibi yapar (**%86.85 VRAM isabet oranı** ölçüldü).
3. **Prefill-to-Decode VRAM Geri Dönüşümü (`engine/vram_pool.py`):** `Prefill` aşamasındaki geçici tampon belleği `decode` fazına geçerken küçülterek **1,270 MB VRAM** geri kazanır (**+683 ekstra MoE uzman slotu** + KV-cache büyümesi).
4. **Karma Hassasiyet + 2B MTP + Örnekleme Profili (`configs/profile_rtx3060.json`):** Router (`f16`) ve Attention (`q8_0`) yüksek hassasiyette korunurken MoE uzmanları `IQ3_XS`, KV-cache `q8_0`, örnekleme ise `temp 0.7`, `top_p 0.9`, `min_p 0.05` ile, **tekrar cezası olmadan** çalışır: ceza açıkken aynen kopyalanması gereken metin de (fatura no, değişken adı, nakarat) bozuluyordu; 20 işte 3'er turda 33/60, kapalıyken 56/60 doğru.

---

## Benchmark Sonuçları (RTX 3060 12 GB VRAM / 32 GB RAM / NVMe)

![Özet Karşılaştırma](benchmarks/comparison_chart.png)

| Model / Engine | Peak VRAM (GB) | System RAM (GB) | Prompt Speed (t/s) | Generation Speed (t/s) | TTFT (s) | Output Quality / Loop Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Q4_K_M (Baseline) | 10.80 | 18.50 | 3.00 | 9.70 | 13.30 | Clean (Slow I/O) |
| IQ2_XXS (Baseline) | 10.20 | 1.80 | 38.88 | 33.37 | 1.03 | Degraded (Loop Issue) |
| IQ3_XS (Previous Best) | 10.40 | 5.20 | 55.44 | 17.86 | 0.72 | Clean (Loop Free) |
| **New Engine (Static Offload `Qwen4-35B-A3B-UD-IQ3_XXS`)** | **10.75** | **16.50** | **133.84** | **41.99** | **0.35** | **Clean (Zero-Repeat + Engram Offload)** |
| **New Engine + MoE Hot Cache (`--moe-cache-mib 1400`, `ctx=4096`)** | **11.75** | **16.50** | **167.74** | **61.31** | **0.35** | **Clean (1.46x vs Static / 2.00x vs Q4_K_M)** |

### 20 Farklı Görevde Gerçek Çıkarım Testi (`Q4_K_M` vs Statik Offload vs MoE Hot Cache)

![20 Görev Karşılaştırması](benchmarks/comparison_20_tasks.png)

* **20 Görev Ortalaması (Prompt):** `86.85 t/s` → `133.84 t/s` → **`167.74 t/s`** (**1.93x hız artışı**)
* **20 Görev Ortalaması (Üretim):** `30.67 t/s` → `41.99 t/s` → **`61.31 t/s`** (**2.00x vs Q4_K_M**, **1.46x vs statik offload**, 26.75 GB gerçek `Qwen4-35B-A3B-UD-IQ3_XXS` üzerinde)
* Detaylı ham veriler: [benchmarks/qwen4_new_20_results.json](benchmarks/qwen4_new_20_results.json) & [benchmarks/qwen4_real_20_results.json](benchmarks/qwen4_real_20_results.json) & [benchmarks/RESULTS_20_TASKS.md](benchmarks/RESULTS_20_TASKS.md)

---

## Kurulum ve Test

```bash
# 1. Birim ve entegrasyon testleri (7/7 OK)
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


---

## Sistem Kaynak Kullanımı (`VRAM / RAM / GPU%`) — 20 Görev Ortalaması

![Eski vs Yeni Sistem Kullanımı](benchmarks/qwen4_old_vs_new_20.png)

| Metrik | Eski `Qwen4` (All-CPU Experts) | Yeni `Qwen4` (23-Katman VRAM + Q8 KV) | Kazanç |
| :--- | ---: | ---: | :--- |
| **Model Yükleme** | `20.74s` | **`14.24s`** | **%31.3 hızlı** |
| **Ortalama Prompt (PP)** | `69.88 t/s` | **`133.39 t/s`** | **1.91x** |
| **Ortalama Üretim (TG)** | `25.47 t/s` | **`40.99 t/s`** | **1.61x** |
| **Tepe VRAM** | `3.91 GB` | **`10.50 GB`** | **12 GB VRAM tam verimli** |
| **Süreç RAM (`WorkingSet`)** | `17.10 GB` | **`10.19 GB`** | **-6.91 GB (-%40.4)** |
| **Toplam Sistem RAM** | `29.15 GB / 32 GB` | **`20.44 GB / 32 GB`** | **+8.71 GB boş RAM** |

---

## Deneysel: `LayerSyncSlot` Çift Akışlı Paralel Yürütme & 20.000 Katman Kararlılık Testi

> **Not:** Bu bir mikro-benchmark'tır. Sayılar modelin tamamında değil, `2048×512`'lik tek bir ağırlık matrisinin art arda çalıştırılmasıyla ölçüldü. `LayerSyncSlot` henüz sunucuya bağlı değildir; aşağıdaki `50.21 t/s` modelin üretim hızı değildir.

`engine/layer_sync_slot.py` modülü ile GPU `Stream 0`'da sıcak uzmanlar hesaplanırken CPU aynı anda `1–3` soğuk uzmanı paralel hesaplar:

![LayerSyncSlot Before vs After](benchmarks/layersync_before_after_20.png)

* **Sayısal Doğruluk:** `max_abs_diff = 0.0`, **`cosine_sim = 1.0`** (sıfır kalite kaybı)
* **500 Token (20.000 Katman Geçişi) Kararlılığı:** `zero_deadlocks = true`, `std_jitter = 1.06 ms`
* **Gecikme & Hız:** Before `27.23 ms/tok` (`36.73 t/s`) → After **`19.92 ms/tok`** (`P50: 19.76 ms`, `P99: 22.81 ms` — **`50.21 t/s`**, **1.37x–1.39x hızlanma**)
* Detaylar: [benchmarks/layersync_stability_500.json](benchmarks/layersync_stability_500.json) & [procedural_weights_poc/poc_results.json](procedural_weights_poc/poc_results.json)
