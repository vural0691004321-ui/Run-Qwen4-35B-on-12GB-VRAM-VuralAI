"""20-Task Comparison: Old Q4_K_M Baseline vs New Qwen4 Engine (IQ3_XS + Zero-Repeat)."""

import json
import os
import struct
import subprocess
import time
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA_SERVER = r"C:\model_lab\llama_cpp\llama-server.exe"
MODEL_IQ3XS = r"C:\model_lab\qwen36_35b_iq3xs.gguf"
PORT = 8096
BASE_URL = f"http://127.0.0.1:{PORT}"

# Observed 20-task baseline from C:\model_lab\benchmark_20_results.md (Original Q4_K_M 20.23 GB)
OLD_Q4KM = [
    ("01. Python FastAPI", 22.84, 31.35),
    ("02. PostgreSQL Window", 83.25, 32.65),
    ("03. TypeScript Generic", 66.76, 31.63),
    ("04. Rust Result", 100.63, 32.46),
    ("05. C++ Move", 105.14, 32.45),
    ("06. PowerShell Log", 78.31, 30.34),
    ("07. Python Bug Fix", 65.73, 29.14),
    ("08. Code Refactor", 89.42, 30.91),
    ("09. Algorithm", 86.55, 31.83),
    ("10. Regex", 96.20, 29.94),
    ("11. Pytest Unit Test", 89.97, 32.75),
    ("12. JSON Extraction", 80.50, 30.05),
    ("13. System Design", 90.77, 31.80),
    ("14. Security Review", 91.93, 30.87),
    ("15. Logic Puzzle", 103.65, 32.67),
    ("16. Probability", 97.08, 33.44),
    ("17. Turkish Summary", 157.08, 29.38),
    ("18. Tech Translation", 83.30, 23.70),
    ("19. Edge Cases", 73.69, 28.72),
    ("20. Docker Multi-Stage", 74.22, 27.27),
]

PROMPTS = [
    "Python FastAPI ile /health ve /users/{id} GET endpointi yaz, kisa tut.",
    "PostgreSQL icin her musterinin son 3 siparisini ROW_NUMBER() ile getiren kisa SQL yaz.",
    "TypeScript ile generic bir debounce(fn, delayMs) fonksiyonu yaz.",
    "Rust ile bir dosyayi okuyup satir sayisini Result<usize, std::io::Error> donduren kisa fonksiyon yaz.",
    "C++17 ile std::vector kullanarak iki sirali diziyi kopyalamadan birlestiren kisa bir fonksiyon yaz.",
    "PowerShell ile bir log dosyasinda 'ERROR' gecen son 10 satiri filtreleyen tek satirlik komut yaz.",
    "Su Python kodundaki iki hatayi bul ve duzelt: def add_item(x, lst=[]): lst.append(x); return lst",
    "Ic ice 3 if blogu iceren bir kullanici dogrulama fonksiyonunu early-return ile temiz Python koduna cevir.",
    "Python ile tekrar eden elemanli sirali dizide hedefin ilk indeksini bulan O(log n) binary search yaz.",
    "Turkiye cep telefonu numaralarini (+90 5xx xxx xx xx veya 05xx) eslestiren kisa bir regex yaz ve acikla.",
    "Python'da divide(a, b) fonksiyonu icin normal ve ZeroDivisionError durumlarini test eden pytest kodu yaz.",
    "Su metinden ad, sehir ve yasi sadece gecerli JSON olarak cikar: 'Ahmet Yilmaz, 34 yasinda, Ankara ikametli.'",
    "Yuksek trafikli bir API icin Redis tabanli Token Bucket rate limiter mimarisini 4 kisa maddede acikla.",
    "Su SQL sorgusundaki guvenlik acigini acikla ve Python psycopg2 ile guvenli halini yaz: f'SELECT * FROM users WHERE name={u}'",
    "Bir ciftlikte tavuklar ve inekler var. Toplam 14 bas ve 40 ayak olduguna gore kac tavuk ve kac inek vardir?",
    "Hilesiz iki zar atildiginda toplamlarinin 9 gelme olasiligi nedir? Kisa adimlarla hesapla.",
    "Asagidaki metni 3 kisa maddede ozetle: MoE modelleri her token icin yalnizca birkaç uzmani aktif ederek 35B parametreyi ~3B aktif hesaplamayla calistirir. Imatrix destekli 3-bit nicemleme ve hibrit VRAM+RAM paylasimi sayesinde 12 GB GPU'larda yuksek hiz ve dogruluk elde edilir.",
    "Translate to clear Turkish: 'Quantization reduces memory bandwidth pressure by representing weights in lower bit-widths while preserving critical attention heads.'",
    "Bir e-ticaret sepet toplamini hesaplayan fonksiyon icin dikkat edilmesi gereken 5 kritik edge-case yaz.",
    "Python FastAPI uygulamasi icin kucuk boyutlu bir multi-stage Dockerfile ornegi yaz.",
]


def wait_for_server(timeout_s: int = 120) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                if resp.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def run_one(prompt: str, sampling: dict) -> tuple[float, float, int]:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": 160,
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "repeat_penalty": sampling["repeat_penalty"],
            "repeat_last_n": sampling["repeat_last_n"],
            "dry_multiplier": sampling["dry_multiplier"],
            "dry_base": sampling["dry_base"],
            "dry_allowed_length": sampling["dry_allowed_length"],
            "dry_penalty_last_n": sampling["dry_penalty_last_n"],
            "cache_prompt": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/completion", data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    t = d.get("timings", {})
    return (
        round(t.get("prompt_per_second", 0.0), 2),
        round(t.get("predicted_per_second", 0.0), 2),
        t.get("predicted_n", 0),
    )


def save_20_task_chart(out_png: str, results: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore

        tasks = [r["task"].split(". ", 1)[1] for r in results]
        old_tg = [r["old_tg"] for r in results]
        new_tg = [r["new_tg"] for r in results]
        old_pp = [r["old_pp"] for r in results]
        new_pp = [r["new_pp"] for r in results]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), dpi=150)
        x = range(len(tasks))
        w = 0.38

        ax1.bar([i - w / 2 for i in x], old_tg, width=w, label="Eski Q4_K_M (20.23 GB)", color="#64748b")
        ax1.bar([i + w / 2 for i in x], new_tg, width=w, label="Yeni Motor IQ3_XS + Zero-Repeat (13.48 GB)", color="#10b981")
        ax1.set_title("20 Gorevde Uretim Hizi (Token Generation t/s) - Eski vs Yeni Motor")
        ax1.set_ylabel("tokens / sec")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(tasks, rotation=30, ha="right", fontsize=8)
        ax1.legend()
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        ax2.bar([i - w / 2 for i in x], old_pp, width=w, label="Eski Q4_K_M Prompt (t/s)", color="#94a3b8")
        ax2.bar([i + w / 2 for i in x], new_pp, width=w, label="Yeni Motor IQ3_XS Prompt (t/s)", color="#3b82f6")
        ax2.set_title("20 Gorevde Prompt Isleme Hizi (Prompt Processing t/s) - Eski vs Yeni Motor")
        ax2.set_ylabel("tokens / sec")
        ax2.set_xticks(list(x))
        ax2.set_xticklabels(tasks, rotation=30, ha="right", fontsize=8)
        ax2.legend()
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        return
    except Exception:
        pass

    # Pure-Python PNG chart fallback (20 pairs of generation speed bars)
    width, height = 1000, 420
    img = bytearray([248, 250, 252, 255] * (width * height))

    def fill_rect(x0: int, y0: int, x1: int, y1: int, rgba: tuple[int, int, int, int]) -> None:
        for y in range(max(0, y0), min(height, y1)):
            ro = y * width * 4
            for x in range(max(0, x0), min(width, x1)):
                i = ro + x * 4
                img[i : i + 4] = bytes(rgba)

    max_tg = max(max(r["old_tg"], r["new_tg"]) for r in results) or 1.0
    slot = (width - 60) // len(results)
    for idx, r in enumerate(results):
        bx = 30 + idx * slot
        h_old = int((r["old_tg"] / max_tg) * 320)
        h_new = int((r["new_tg"] / max_tg) * 320)
        fill_rect(bx, 370 - h_old, bx + 16, 370, (100, 116, 139, 255))
        fill_rect(bx + 18, 370 - h_new, bx + 34, 370, (16, 185, 129, 255))
    fill_rect(25, 370, width - 25, 372, (51, 65, 85, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(img[y * width * 4 : (y + 1) * width * 4]) for y in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    with open(out_png, "wb") as f:
        f.write(png)


def main() -> int:
    with open(os.path.join(ROOT, "configs", "profile_rtx3060.json"), "r", encoding="utf-8") as f:
        prof = json.load(f)
    sampling = prof["zero_repeat_sampling"]

    cmd = [
        LLAMA_SERVER,
        "-m",
        MODEL_IQ3XS,
        "-ngl",
        "99",
        "--load-mode",
        "none",
        "-ot",
        r"blk\.(2[0-9]|3[0-9])\.ffn_.*_exps\.=CPU",
        "-c",
        "2048",
        "-t",
        "16",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--override-kv",
        "qwen35moe.nextn_predict_layers=int:0",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = []
    try:
        load_s = wait_for_server(180)
        print(f"New Engine loaded in {load_s}s")
        for (title, old_pp, old_tg), prompt in zip(OLD_Q4KM, PROMPTS):
            new_pp, new_tg, n_tok = run_one(prompt, sampling)
            results.append(
                {
                    "task": title,
                    "old_pp": old_pp,
                    "new_pp": new_pp,
                    "old_tg": old_tg,
                    "new_tg": new_tg,
                    "tokens": n_tok,
                }
            )
            print(f"{title:<24} | PP: {old_pp:>6.2f} -> {new_pp:>6.2f} | TG: {old_tg:>5.2f} -> {new_tg:>5.2f} t/s")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    n = len(results)
    avg_old_pp = sum(r["old_pp"] for r in results) / n
    avg_new_pp = sum(r["new_pp"] for r in results) / n
    avg_old_tg = sum(r["old_tg"] for r in results) / n
    avg_new_tg = sum(r["new_tg"] for r in results) / n

    bdir = os.path.join(ROOT, "benchmarks")
    chart_path = os.path.join(bdir, "comparison_20_tasks.png")
    save_20_task_chart(chart_path, results)

    md_lines = [
        "# 20-Task Old vs New Engine Comparison\n\n",
        "| # | Task | Old Q4_K_M PP | New Engine PP | Old Q4_K_M TG | New Engine TG | TG Gain |\n",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n",
    ]
    for i, r in enumerate(results, 1):
        gain = r["new_tg"] / r["old_tg"] if r["old_tg"] else 0.0
        md_lines.append(
            f"| {i} | {r['task']} | {r['old_pp']:.2f} | {r['new_pp']:.2f} | {r['old_tg']:.2f} | {r['new_tg']:.2f} | **{gain:.2f}x** |\n"
        )
    md_lines.append(
        f"| **AVG** | **20-Task Average** | **{avg_old_pp:.2f}** | **{avg_new_pp:.2f}** | **{avg_old_tg:.2f}** | **{avg_new_tg:.2f}** | **{avg_new_tg/avg_old_tg:.2f}x** |\n"
    )
    with open(os.path.join(bdir, "RESULTS_20_TASKS.md"), "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    print(
        f"\nAVERAGE -> Old Q4_K_M: PP={avg_old_pp:.2f}, TG={avg_old_tg:.2f} | "
        f"New Engine: PP={avg_new_pp:.2f} ({avg_new_pp/avg_old_pp:.2f}x), "
        f"TG={avg_new_tg:.2f} ({avg_new_tg/avg_old_tg:.2f}x)"
    )
    print(f"Chart saved: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
