"""Automated 20-Task Accuracy & Pass-Rate Evaluation: Old vs New Qwen4-35B-A3B."""

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA_SERVER = (
    os.path.join(ROOT, "runtime", "llama-server.exe")
    if os.path.isfile(os.path.join(ROOT, "runtime", "llama-server.exe"))
    else (shutil.which("llama-server.exe") or r"C:\model_lab\llama_cpp\llama-server.exe")
)
QWEN4_MODEL = os.path.join(
    ROOT, "models", "UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
)
PORT = 8100
BASE_URL = f"http://127.0.0.1:{PORT}"


def _chk_json(txt: str) -> bool:
    clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", clean, flags=re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
        return "ahmet" in json.dumps(obj, ensure_ascii=False).lower() and "34" in json.dumps(obj)
    except Exception:
        return False


TASKS = [
    ("01. Python FastAPI", "Python FastAPI ile /health ve /users/{id} GET endpointi yaz, kisa tut.", lambda s: "@app.get" in s and "/health" in s and "/users/" in s),
    ("02. PostgreSQL Window", "PostgreSQL icin her musterinin son 3 siparisini ROW_NUMBER() ile getiren kisa SQL yaz.", lambda s: "row_number()" in s.lower() and "over" in s.lower() and "partition by" in s.lower()),
    ("03. TypeScript Generic", "TypeScript ile generic bir debounce(fn, delayMs) fonksiyonu yaz.", lambda s: "function debounce" in s or "const debounce" in s or "debounce<" in s),
    ("04. Rust Result", "Rust ile bir dosyayi okuyup satir sayisini Result<usize, std::io::Error> donduren kisa fonksiyon yaz.", lambda s: "Result<usize" in s and ("lines()" in s or "read_to_string" in s or "BufReader" in s)),
    ("05. C++ Move", "C++17 ile std::vector kullanarak iki sirali diziyi kopyalamadan birlestiren kisa bir fonksiyon yaz.", lambda s: "std::vector" in s and ("std::move" in s or "merge" in s)),
    ("06. PowerShell Log", "PowerShell ile bir log dosyasinda 'ERROR' gecen son 10 satiri filtreleyen tek satirlik komut yaz.", lambda s: ("Select-String" in s or "Where-Object" in s) and ("Tail 10" in s or "-Last 10" in s)),
    ("07. Python Bug Fix", "Su Python kodundaki iki hatayi bul ve duzelt: def add_item(x, lst=[]): lst.append(x); return lst", lambda s: "None" in s and ("if lst is None" in s or "lst or" in s)),
    ("08. Code Refactor", "Ic ice 3 if blogu iceren bir kullanici dogrulama fonksiyonunu early-return ile temiz Python koduna cevir.", lambda s: "def " in s and "return" in s),
    ("09. Algorithm", "Python ile tekrar eden elemanli sirali dizide hedefin ilk indeksini bulan O(log n) binary search yaz.", lambda s: "def " in s and "// 2" in s and "while" in s),
    ("10. Regex", "Turkiye cep telefonu numaralarini (+90 5xx xxx xx xx veya 05xx) eslestiren kisa bir regex yaz ve acikla.", lambda s: "90" in s and "5" in s and ("\\d" in s or "[0-9]" in s)),
    ("11. Pytest Unit Test", "Python'da divide(a, b) fonksiyonu icin normal ve ZeroDivisionError durumlarini test eden pytest kodu yaz.", lambda s: "pytest.raises(ZeroDivisionError)" in s and "assert" in s),
    ("12. JSON Extraction", "Su metinden ad, sehir ve yasi sadece gecerli JSON olarak cikar (baska aciklama yazma): 'Ahmet Yilmaz, 34 yasinda, Ankara ikametli.'", _chk_json),
    ("13. System Design", "Yuksek trafikli bir API icin Redis tabanli Token Bucket rate limiter mimarisini 4 kisa maddede acikla.", lambda s: "redis" in s.lower() and ("lua" in s.lower() or "token" in s.lower())),
    ("14. Security Review", "Su SQL sorgusundaki guvenlik acigini acikla ve Python psycopg2 ile guvenli halini yaz: f'SELECT * FROM users WHERE name={u}'", lambda s: "injection" in s.lower() or "enjeksiyon" in s.lower()),
    ("15. Logic Puzzle", "Bir ciftlikte tavuklar ve inekler var. Toplam 14 bas ve 40 ayak olduguna gore kac tavuk ve kac inek vardir?", lambda s: "8" in s and "6" in s),
    ("16. Probability", "Hilesiz iki zar atildiginda toplamlarinin 9 gelme olasiligi nedir? Kisa adimlarla hesapla.", lambda s: ("1/9" in s or "4/36" in s or "%11" in s)),
    ("17. Turkish Summary", "Asagidaki metni 3 kisa maddede ozetle: MoE modelleri her token icin yalnizca birkaç uzmani aktif ederek 35B parametreyi ~3B aktif hesaplamayla calistirir. Imatrix destekli 3-bit nicemleme ve hibrit VRAM+RAM paylasimi sayesinde 12 GB GPU'larda yuksek hiz ve dogruluk elde edilir.", lambda s: "moe" in s.lower() and ("vram" in s.lower() or "gpu" in s.lower())),
    ("18. Tech Translation", "Translate to clear Turkish: 'Quantization reduces memory bandwidth pressure by representing weights in lower bit-widths while preserving critical attention heads.'", lambda s: any(w in s.lower() for w in ("nicemleme", "kuantizasyon", "bant geni", "bellek"))),
    ("19. Edge Cases", "Bir e-ticaret sepet toplamini hesaplayan fonksiyon icin dikkat edilmesi gereken 5 kritik edge-case yaz.", lambda s: any(w in s.lower() for w in ("indirim", "kupon", "negatif", "boş", "bos", "vergi", "kdv", "ondalık", "float"))),
    ("20. Docker Multi-Stage", "Python FastAPI uygulamasi icin kucuk boyutlu bir multi-stage Dockerfile ornegi yaz.", lambda s: "FROM " in s and "AS " in s.upper() and "COPY --from=" in s),
]


def wait_for_server(timeout_s: int = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server failed to start")


def eval_profile(name: str, extra_args: list[str], sampling: dict) -> dict:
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
    passed = 0
    eos_count = 0
    details = []
    try:
        wait_for_server(180)
        print(f"\n>>> Evaluating Accuracy: {name}")
        for title, prompt, check_fn in TASKS:
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 512,
                    "cache_prompt": False,
                    **sampling,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{BASE_URL}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            choice = d["choices"][0]
            content = choice["message"]["content"]
            finish = choice.get("finish_reason", "")
            ok = bool(check_fn(content))
            eos_ok = finish == "stop"
            if ok:
                passed += 1
            if eos_ok:
                eos_count += 1
            details.append({"task": title, "pass": ok, "finish_reason": finish})
            print(f"    {title:<22} | Pass: {'OK' if ok else 'FAIL'} | Finish: {finish}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(2)

    return {
        "name": name,
        "passed": passed,
        "total": len(TASKS),
        "pass_rate_pct": round((passed / len(TASKS)) * 100.0, 1),
        "eos_rate_pct": round((eos_count / len(TASKS)) * 100.0, 1),
        "details": details,
    }


def main() -> int:
    with open(os.path.join(ROOT, "configs", "profile_rtx3060.json"), "r", encoding="utf-8") as f:
        zero_repeat = json.load(f)["zero_repeat_sampling"]
    old_sampling = {"temperature": 0.2, "top_k": 40, "top_p": 0.95, "min_p": 0.05}

    old_eval = eval_profile(
        "Eski Qwen4 (All-CPU Experts + FP16 KV)",
        ["-ot", r".ffn_.*_exps.=CPU", "-ot", r".*engram.*=CPU"],
        old_sampling,
    )
    new_eval = eval_profile(
        "Yeni Qwen4 (23-Layer VRAM + Q8 KV + Zero-Repeat)",
        ["-ot", r"blk\.(2[3-9]|3[0-9])\.ffn_.*_exps\.=CPU", "-ot", r".*engram.*=CPU", "-ctk", "q8_0", "-ctv", "q8_0"],
        zero_repeat,
    )

    out_path = os.path.join(ROOT, "benchmarks", "qwen4_accuracy_20.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"old": old_eval, "new": new_eval}, f, indent=2)

    print("\n=== DOGRULUK & BASARI ORANI OZETI ===")
    print(f"ESKI -> Basari: {old_eval['passed']}/{old_eval['total']} (%{old_eval['pass_rate_pct']}) | Temiz EOS: %{old_eval['eos_rate_pct']}")
    print(f"YENI -> Basari: {new_eval['passed']}/{new_eval['total']} (%{new_eval['pass_rate_pct']}) | Temiz EOS: %{new_eval['eos_rate_pct']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
