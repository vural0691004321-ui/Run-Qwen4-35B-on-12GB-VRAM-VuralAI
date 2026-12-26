"""Full Qwen4-35B-A3B 20-Task Benchmark: Old (All-CPU Experts) vs New (VuralAI Hybrid + Zero-Repeat) with Live VRAM/RAM/GPU Telemetry."""

import ctypes
from ctypes import wintypes
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request

import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA_SERVER = (
    os.path.join(ROOT, "runtime", "llama-server.exe")
    if os.path.isfile(os.path.join(ROOT, "runtime", "llama-server.exe"))
    else (shutil.which("llama-server.exe") or r"C:\model_lab\llama_cpp\llama-server.exe")
)
QWEN4_MODEL = os.path.join(
    ROOT, "models", "UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
)
PORT = 8099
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


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class MemEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_proc_ram_gb(pid: int) -> float:
    h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return 0.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024**3), 2)
        return 0.0
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def get_sys_ram_used_gb() -> float:
    m = MemEx()
    m.dwLength = ctypes.sizeof(MemEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round((m.ullTotalPhys - m.ullAvailPhys) / (1024**3), 2)


def sample_gpu() -> tuple[float, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        vram_mb, util = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return round(vram_mb / 1024.0, 2), util
    except Exception:
        return 0.0, 0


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
            "n_predict": 140,
            "cache_prompt": False,
            **sampling,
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


def run_profile(name: str, extra_args: list[str], sampling: dict) -> dict:
    cmd = [
        LLAMA_SERVER,
        "-m",
        QWEN4_MODEL,
        "-ngl",
        "99",
        "--load-mode",
        "none",
        "-c",
        "2048",
        "-t",
        "16",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        *extra_args,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stop_flag = threading.Event()
    telemetry = {"vram_gb": [], "gpu_util": [], "proc_ram_gb": [], "sys_ram_gb": []}

    def monitor() -> None:
        while not stop_flag.is_set():
            vgb, util = sample_gpu()
            pram = get_proc_ram_gb(proc.pid)
            sram = get_sys_ram_used_gb()
            telemetry["vram_gb"].append(vgb)
            telemetry["gpu_util"].append(util)
            telemetry["proc_ram_gb"].append(pram)
            telemetry["sys_ram_gb"].append(sram)
            time.sleep(0.5)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    tasks_out = []
    try:
        load_s = wait_for_server(180)
        print(f"\n>>> [{name}] Loaded in {load_s}s")
        for title, prompt in PROMPTS:
            pp, tg, n_tok = run_one(prompt, sampling)
            vgb, util = sample_gpu()
            pram = get_proc_ram_gb(proc.pid)
            tasks_out.append(
                {
                    "task": title,
                    "pp": pp,
                    "tg": tg,
                    "tokens": n_tok,
                    "vram_gb": vgb,
                    "proc_ram_gb": pram,
                    "gpu_util": util,
                }
            )
            print(f"    {title:<22} | PP:{pp:>6.2f} | TG:{tg:>5.2f} | VRAM:{vgb:>5.2f}GB | RAM:{pram:>5.2f}GB | GPU:{util:>3d}%")
    finally:
        stop_flag.set()
        mon.join(timeout=2)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(2)

    return {
        "name": name,
        "load_time_s": load_s,
        "avg_pp": round(sum(x["pp"] for x in tasks_out) / len(tasks_out), 2),
        "avg_tg": round(sum(x["tg"] for x in tasks_out) / len(tasks_out), 2),
        "peak_vram_gb": max(telemetry["vram_gb"] or [0.0]),
        "peak_proc_ram_gb": max(telemetry["proc_ram_gb"] or [0.0]),
        "peak_sys_ram_gb": max(telemetry["sys_ram_gb"] or [0.0]),
        "avg_gpu_util_pct": round(sum(telemetry["gpu_util"] or [0]) / max(1, len(telemetry["gpu_util"])), 1),
        "tasks": tasks_out,
    }


def main() -> int:
    with open(os.path.join(ROOT, "configs", "profile_rtx3060.json"), "r", encoding="utf-8") as f:
        zero_repeat = json.load(f)["zero_repeat_sampling"]

    old_sampling = {"temperature": 0.2, "top_k": 40, "top_p": 0.95, "min_p": 0.05}

    # ESKI HAL: Tum MoE uzmanlari + Engram RAM'de (sadece Attention VRAM'de), FP16 KV
    old_res = run_profile(
        "Eski Qwen4 (All-CPU Experts + FP16 KV)",
        ["-ot", r".ffn_.*_exps.=CPU", "-ot", r".*engram.*=CPU"],
        old_sampling,
    )

    # YENI HAL: Ilk 23 katman MoE uzmani + Attention VRAM'de, 23..39 + Engram RAM'de, q8_0 KV, Zero-Repeat
    new_res = run_profile(
        "Yeni Qwen4 (23-Layer VRAM + Q8 KV + Zero-Repeat)",
        ["-ot", r"blk\.(2[3-9]|3[0-9])\.ffn_.*_exps\.=CPU", "-ot", r".*engram.*=CPU", "-ctk", "q8_0", "-ctv", "q8_0"],
        zero_repeat,
    )

    bdir = os.path.join(ROOT, "benchmarks")
    out_json = os.path.join(bdir, "qwen4_old_vs_new_20.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"old": old_res, "new": new_res}, f, indent=2)

    # Plot 3-panel comparison chart: Generation Speed, Prompt Speed, and System Usage (VRAM/RAM/GPU%)
    tasks = [x["task"].split(". ", 1)[1] for x in old_res["tasks"]]
    x = range(len(tasks))
    w = 0.38
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 11.5), dpi=140)

    ax1.bar([i - w / 2 for i in x], [t["tg"] for t in old_res["tasks"]], width=w, label=f"Eski Qwen4 (Ort: {old_res['avg_tg']} t/s)", color="#64748b")
    ax1.bar([i + w / 2 for i in x], [t["tg"] for t in new_res["tasks"]], width=w, label=f"Yeni Qwen4 (Ort: {new_res['avg_tg']} t/s)", color="#10b981")
    ax1.set_title("Qwen4-35B-A3B 20 Gorevde Uretim Hizi (t/s) - Eski vs Yeni", fontweight="bold")
    ax1.set_ylabel("tokens / sec")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(tasks, rotation=25, ha="right", fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar([i - w / 2 for i in x], [t["pp"] for t in old_res["tasks"]], width=w, label=f"Eski Prompt (Ort: {old_res['avg_pp']} t/s)", color="#94a3b8")
    ax2.bar([i + w / 2 for i in x], [t["pp"] for t in new_res["tasks"]], width=w, label=f"Yeni Prompt (Ort: {new_res['avg_pp']} t/s)", color="#3b82f6")
    ax2.set_title("Qwen4-35B-A3B 20 Gorevde Prompt Hizi (t/s)", fontweight="bold")
    ax2.set_ylabel("tokens / sec")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(tasks, rotation=25, ha="right", fontsize=8)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    sys_labels = ["Peak VRAM (GB)", "Process RAM (GB)", "System RAM (GB)", "Load Time (s)"]
    old_sys = [old_res["peak_vram_gb"], old_res["peak_proc_ram_gb"], old_res["peak_sys_ram_gb"], old_res["load_time_s"]]
    new_sys = [new_res["peak_vram_gb"], new_res["peak_proc_ram_gb"], new_res["peak_sys_ram_gb"], new_res["load_time_s"]]
    sx = range(len(sys_labels))
    ax3.bar([i - 0.18 for i in sx], old_sys, width=0.36, label="Eski Qwen4", color="#64748b")
    ax3.bar([i + 0.18 for i in sx], new_sys, width=0.36, label="Yeni Qwen4", color="#8b5cf6")
    ax3.set_title("Sistem Kaynak Kullanimi (VRAM, Process RAM, Sistem RAM, Yukleme Suresi)", fontweight="bold")
    ax3.set_xticks(list(sx))
    ax3.set_xticklabels(sys_labels, fontsize=9.5)
    ax3.legend()
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    chart_path = os.path.join(bdir, "qwen4_old_vs_new_20.png")
    fig.savefig(chart_path)
    plt.close(fig)

    print("\n=== OZET SISTEM KULLANIMI VE HIZ ===")
    print(f"ESKI -> PP:{old_res['avg_pp']} t/s | TG:{old_res['avg_tg']} t/s | Peak VRAM:{old_res['peak_vram_gb']} GB | Proc RAM:{old_res['peak_proc_ram_gb']} GB | Sys RAM:{old_res['peak_sys_ram_gb']} GB | GPU:{old_res['avg_gpu_util_pct']}%")
    print(f"YENI -> PP:{new_res['avg_pp']} t/s | TG:{new_res['avg_tg']} t/s | Peak VRAM:{new_res['peak_vram_gb']} GB | Proc RAM:{new_res['peak_proc_ram_gb']} GB | Sys RAM:{new_res['peak_sys_ram_gb']} GB | GPU:{new_res['avg_gpu_util_pct']}%")
    print(f"Chart saved: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
