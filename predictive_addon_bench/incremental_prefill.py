"""4. Incremental Prefill + Keyword Expert Warming + Backspace Prefix-Preservation."""

import json
import time
import urllib.request

KEYWORD_DOMAIN_MAP = {
    "python": "kodlama",
    "fastapi": "kodlama",
    "mosfet": "elektronik_ariza",
    "pcb": "elektronik_ariza",
    "binance": "icerik_planlama",
    "seo": "icerik_planlama",
}


def detect_domain_keywords(text: str) -> list[str]:
    low = text.lower()
    return sorted({dom for kw, dom in KEYWORD_DOMAIN_MAP.items() if kw in low})


def _post_completion(base_url: str, payload: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def run_incremental_and_backspace_tests(base_url: str) -> dict:
    """Test 4A: Incremental typing prefill vs Batch; 4B: Backspace topic-switch prefix reuse."""
    long_prompt = (
        "Sistem tasarimi acisindan dusunuldugunde, Python FastAPI ve PostgreSQL kullanarak "
        "yuksek eszamanli bir servis gelistirirken baglanti havuzu, asenkron I/O ve "
        "Redis tabanli hiz sinirlandirma mekanizmalarini kisaca acikla."
    )
    words = long_prompt.split()

    # 4A-1: Baseline (wait for Enter, prefill all at once)
    d_batch, batch_ttft_ms = _post_completion(
        base_url,
        {"prompt": long_prompt, "n_predict": 1, "temperature": 0.2, "cache_prompt": False},
    )

    # 4A-2: Incremental prefill while typing (every ~5 words, 350ms pause) + keyword expert warming
    warmed_domains: list[str] = []
    for end in range(5, len(words), 5):
        partial = " ".join(words[:end])
        for dom in detect_domain_keywords(partial):
            if dom not in warmed_domains:
                warmed_domains.append(dom)
        _, _ = _post_completion(
            base_url,
            {"prompt": partial, "n_predict": 0, "temperature": 0.2, "cache_prompt": True},
        )
        time.sleep(0.35)

    d_inc, inc_ttft_ms = _post_completion(
        base_url,
        {"prompt": long_prompt, "n_predict": 1, "temperature": 0.2, "cache_prompt": True},
    )

    # 4B: Backspace / Mid-sentence Edit Subtest
    # First type original sentence with shared prefix + Python topic
    shared_prefix = (
        "Donanim ve yazilim sistemlerinde ariza analizi yaparken en kritik nokta olcumdur. "
    )
    orig_sentence = shared_prefix + "Python FastAPI servisinde bellek sizintisi nasil bulunur? Kisa yaz."
    edited_sentence = shared_prefix + "MOSFET surucu devresinde gate direnci neden kullanilir? Kisa yaz."

    _, _ = _post_completion(
        base_url,
        {"prompt": orig_sentence, "n_predict": 0, "temperature": 0.2, "cache_prompt": True},
    )
    time.sleep(0.35)

    # User backspaces second half and types MOSFET question -> measure recomputed vs cached prefix
    d_edit, edit_ttft_ms = _post_completion(
        base_url,
        {"prompt": edited_sentence, "n_predict": 90, "temperature": 0.2, "cache_prompt": True},
    )
    edit_timings = d_edit.get("timings", {})
    edit_text = d_edit.get("content", "").strip()
    output_matches_new_topic = any(
        k in edit_text.lower() for k in ("mosfet", "gate", "akım", "akim", "diren", "kapasit", "anahtar")
    )

    return {
        "prompt_tokens": d_batch.get("timings", {}).get("prompt_n", 0),
        "baseline_enter_ttft_ms": round(batch_ttft_ms, 2),
        "incremental_enter_ttft_ms": round(inc_ttft_ms, 2),
        "incremental_cached_tokens": d_inc.get("timings", {}).get("cache_n", 0),
        "warmed_domains_from_keywords": warmed_domains,
        "ttft_speedup_x": round(batch_ttft_ms / max(1.0, inc_ttft_ms), 2),
        "ttft_reduction_pct": round(((batch_ttft_ms - inc_ttft_ms) / max(1.0, batch_ttft_ms)) * 100.0, 2),
        "backspace_test": {
            "edit_ttft_and_gen_ms": round(edit_ttft_ms, 2),
            "prefix_cached_tokens": edit_timings.get("cache_n", 0),
            "recomputed_suffix_tokens": edit_timings.get("prompt_n", 0),
            "gen_tps": round(edit_timings.get("predicted_per_second", 0.0), 2),
            "output_matches_mosfet_topic": output_matches_new_topic,
            "output_preview": edit_text[:220],
        },
    }
