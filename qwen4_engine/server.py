"""Zero-dependency OpenAI-compatible HTTP Server & CLI for Qwen 4 35B-A3B."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys

from .engine import Qwen4TurboEngine


def make_handler(engine: Qwen4TurboEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "fits_strictly": engine.plan.fits_strictly})
            elif self.path == "/stats":
                self._send_json(
                    200,
                    {
                        "placement": engine.plan.__dict__,
                        "mtp": {
                            "steps": engine.speculator.stats.steps,
                            "acceptance_rate_pct": engine.speculator.stats.acceptance_rate,
                            "mean_tokens_per_step": engine.speculator.stats.mean_tokens_per_step,
                        },
                        "engram": engine.engram.stats() if engine.engram else None,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "qwen4-35b-a3b-turbo", "object": "model"}],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = data.get("messages", [])
            prompt = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in messages)
            max_tokens = int(data.get("max_tokens", 128))
            if engine.gguf_path and engine.llama_bin:
                text = engine.generate_native(prompt, max_tokens=max_tokens)
                self._send_json(
                    200,
                    {
                        "object": "chat.completion",
                        "model": "qwen4-35b-a3b-turbo",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
                    },
                )
            else:
                sim = engine.generate_simulated(prompt, max_tokens=max_tokens)
                self._send_json(
                    200,
                    {
                        "object": "chat.completion",
                        "model": "qwen4-35b-a3b-turbo",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(sim)}}],
                    },
                )

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen 4 35B-A3B Embedded Inference Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--engram", default=None, help="Path to Engram binary N-gram store")
    parser.add_argument("--gguf", default=None, help="Optional GGUF weights path")
    parser.add_argument("--llama-bin", default=None, help="Optional native llama-completion binary")
    parser.add_argument("--plan-only", action="store_true", help="Print 3-tier placement plan and exit")
    args = parser.parse_args()

    engine = Qwen4TurboEngine(
        engram_path=args.engram,
        gguf_path=args.gguf,
        llama_bin=args.llama_bin,
        ctx_len=args.ctx,
    )
    print("=== Qwen 4 35B-A3B 3-Tier Placement Plan ===")
    print(f"VRAM Used  : {engine.plan.vram_used_gb} GB / {engine.hw.vram_gb} GB (Free: {engine.plan.vram_free_gb} GB)")
    print(f"RAM Used   : {engine.plan.ram_used_gb} GB / {engine.hw.ram_gb} GB (Free: {engine.plan.ram_free_gb} GB)")
    print(f"NVMe Mmap  : {engine.plan.nvme_mapped_gb} GB Engram N-gram Table")
    print(f"Fits Budget: {engine.plan.fits_strictly}")
    for note in engine.plan.notes:
        print(" -", note)

    if args.plan_only:
        engine.close()
        return 0

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
