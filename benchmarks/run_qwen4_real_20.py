"""Real 20-Task Benchmark on Actual Qwen4-35B-A3B-UD-IQ3_XXS (26.75 GB) on RTX 3060 12GB."""

import json
import os
import subprocess
import time
import urllib.request

import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA_SERVER = (
    os.path.join(ROOT, "runtime", "llama-server.exe")
    if os.path.isfile(os.path.join(ROOT, "runtime", "llama-server.exe"))
    else (shutil.which("llama-server.exe") or r"C:\model_lab\llama_cpp\llama-server.exe")
)
QWEN4_MODEL = os.path.join(
    ROOT, "models", "UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
)
PORT = 8098
BASE_URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("01. Python FastAPI", "Python FastAPI ile /health ve /users/{id} GET endpointi yaz, kisa tut."),
    ("02. PostgreSQL Window", "PostgreSQL icin her musterinin son 3 siparisini ROW_NUMBER() ile getiren kisa SQL yaz."),
    ("03. TypeScript Generic", "TypeScript ile generic bir debounce(fn, delayMs) fonksiyonu yaz."),
    ("04. Rust Result", "Rust ile bir dosyayi okuyup satir sayisini Result<usize, std::io::Error> donduren kisa fonksiyon yaz."),
    ("05. C++ Move", "C++17 ile std::vector kullanarak iki sirali diziyi kopyalamadan birlestiren kisa bir fonksiyon yaz."),
    ("06. PowerShell Log", "PowerShell ile bir log dosyasinda 'ERROR' gecen son 10 satiri filtreleyen tek satirlik komut yaz."),
    ("07. Python Bug Fix", "Su Python kodundaki iki hatayi bul ve duzelt: def add_item(x, lst=[]): lst.append(x); return lst"),
    ("08. Code Refactor", "Ic ice 3 if blogu iceren bir kullanici dogrulama fonksiyonunu early-return ile temiz Python koduna cevir."),
    ("09. Algorithm", "Python ile tekrar eden elemanli sirali dizide hedefin ilk indeksini bulan O(log n) binary search yaz."),
    ("10. Regex", "Turkiye cep telefonu numaralarini (+90 5xx xxx xx xx veya 05xx) eslestiren kisa bir regex yaz ve acikla."),
    ("11. Pytest Unit Test", "Python'da divide(a, b) fonksiyonu icin normal ve ZeroDivisionError durumlarini test eden pytest kodu yaz."),
    ("12. JSON Extraction", "Su metinden ad, sehir ve yasi sadece gecerli JSON olarak cikar: 'Ahmet Yilmaz, 34 yasinda, Ankara ikametli.'"),
    ("13. System Design", "Yuksek trafikli bir API icin Redis tabanli Token Bucket rate limiter mimarisini 4 kisa maddede acikla."),
    ("14. Security Review", "Su SQL sorgusundaki guvenlik acigini acikla ve Python psycopg2 ile guvenli halini yaz: f'SELECT * FROM users WHERE name={u}'"),
    ("15. Logic Puzzle", "Bir ciftlikte tavuklar ve inekler var. Toplam 14 bas ve 40 ayak olduguna gore kac tavuk ve kac inek vardir?"),
    ("16. Probability", "Hilesiz iki zar atildiginda toplamlarinin 9 gelme olasiligi nedir? Kisa adimlarla hesapla."),
    ("17. Turkish Summary", "Asagidaki metni 3 kisa maddede ozetle: MoE modelleri her token icin yalnizca birkaç uzmani aktif ederek 35B parametreyi ~3B aktif hesaplamayla calistirir. Imatrix destekli 3-bit nicemleme ve hibrit VRAM+RAM paylasimi sayesinde 12 GB GPU'larda yuksek hiz ve dogruluk elde edilir."),
    ("18. Tech Translation", "Translate to clear Turkish: 'Quantization reduces memory bandwidth pressure by representing weights in lower bit-widths while preserving critical attention heads.'"),
    ("19. Edge Cases", "Bir e-ticaret sepet toplamini hesaplayan fonksiyon icin dikkat edilmesi gereken 5 kritik edge-case yaz."),
    ("20. Docker Multi-Stage", "Python FastAPI uygulamasi icin kucuk boyutlu bir multi-stage Dockerfile ornegi yaz."),
]


def wait_for_server(timeout_s: int = 180) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                if resp.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server failed to start")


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


def main() -> int:
    with open(os.path.join(ROOT, "configs", "profile_rtx3060.json"), "r", encoding="utf-8") as f:
        sampling = json.load(f)["zero_repeat_sampling"]

    # Put attention/shared core + layers 0..21 MoE experts in 12GB VRAM;
    # keep Engram 20B table + layers 22..39 cold MoE experts in System RAM/mmap.
    cmd = [
        LLAMA_SERVER,
        "-m",
        QWEN4_MODEL,
        "-ngl",
        "99",
        "--load-mode",
        "none",
        "-ot",
        r"blk\.(2[2-9]|3[0-9])\.ffn_.*_exps\.=CPU",
        "-ot",
        r".*engram.*=CPU",
        "-c",
        "2048",
        "-t",
        "16",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = []
    try:
        load_s = wait_for_server(180)
        print(f"REAL Qwen4-35B-A3B loaded in {load_s}s")
        for title, prompt in PROMPTS:
            pp, tg, n_tok = run_one(prompt, sampling)
            results.append({"task": title, "pp": pp, "tg": tg, "tokens": n_tok})
            print(f"{title:<24} | PP: {pp:>6.2f} t/s | TG: {tg:>5.2f} t/s | Tokens: {n_tok}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    n = len(results)
    avg_pp = round(sum(r["pp"] for r in results) / n, 2)
    avg_tg = round(sum(r["tg"] for r in results) / n, 2)
    out = {
        "model": "unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_XXS, 26.75 GB)",
        "load_time_s": load_s,
        "avg_prompt_tps": avg_pp,
        "avg_gen_tps": avg_tg,
        "tasks": results,
    }
    out_path = os.path.join(ROOT, "benchmarks", "qwen4_real_20_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nREAL Qwen4-35B-A3B 20-TASK AVERAGE -> PP={avg_pp} t/s, TG={avg_tg} t/s (Load={load_s}s)")
    print(f"Saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
