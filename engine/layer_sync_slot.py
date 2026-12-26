"""Dual-Stream CUDA + Spin-Wait CPU LayerSyncSlot for Parallel Hot/Cold MoE Execution."""

import threading
import time
import torch


class LayerSyncSlot:
    """Zero-copy pinned-memory synchronization slot between GPU Stream 1 and CPU Worker."""

    def __init__(self, d_in: int = 2048, d_out: int = 512, device: str = "cuda"):
        self.d_in = d_in
        self.d_out = d_out
        self.device = device
        self.state = 0  # 0: IDLE, 1: READY, 2: DONE, -1: STOP
        self.num_cold = 0
        self.cold_ids = [0] * 8
        self.cold_weights = [0.0] * 8
        self._cond = threading.Condition()

        pin = device == "cuda"
        self.x_fp16 = torch.empty(d_in, dtype=torch.float16, pin_memory=pin)
        self.y_cold_accum = torch.empty(d_out, dtype=torch.float32, pin_memory=pin)

    def start_worker(self, cpu_experts_fp32: torch.Tensor) -> threading.Thread:
        """Launch dedicated CPU worker waiting on slot.state == 1."""
        def _worker() -> None:
            while True:
                with self._cond:
                    while self.state not in (1, -1):
                        self._cond.wait()
                    if self.state == -1:
                        return
                    n = self.num_cold
                    ids = self.cold_ids[:n]
                    wts = self.cold_weights[:n]

                # In-place RAM matmul for cold experts -> single accumulated 8 KB vector
                x_f32 = self.x_fp16.float()
                acc = torch.zeros(self.d_out, dtype=torch.float32)
                for eid, w in zip(ids, wts):
                    acc.add_(torch.matmul(cpu_experts_fp32[eid], x_f32), alpha=w)
                self.y_cold_accum.copy_(acc)

                with self._cond:
                    self.state = 2
                    self._cond.notify_all()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t

    def signal_ready(self, cold_ids: list[int], cold_weights: list[float]) -> None:
        with self._cond:
            n = len(cold_ids)
            self.num_cold = n
            self.cold_ids[:n] = cold_ids
            self.cold_weights[:n] = cold_weights
            self.state = 1
            self._cond.notify_all()

    def wait_done(self) -> None:
        with self._cond:
            while self.state != 2:
                self._cond.wait()
            self.state = 0

    def stop(self) -> None:
        with self._cond:
            self.state = -1
            self._cond.notify_all()
