"""1. Inter-Layer Lookahead Prefetcher (Markov Chain N -> N+1, N+2)."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import random
import time


class MarkovLookaheadPrefetcher:
    """Predicts N+1 and N+2 MoE experts from layer N activations using transition stats."""

    def __init__(self, num_layers: int = 40, pcie_gbps: float = 16.0, expert_mb: float = 1.3):
        self.num_layers = num_layers
        self.pcie_gbps = pcie_gbps
        self.expert_mb = expert_mb
        # transitions[(layer_id, expert_id)][next_expert_id] -> count
        self.trans_1: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.trans_2: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._executor = ThreadPoolExecutor(max_workers=2)

    def observe_sequence(self, layer_experts: list[list[int]]) -> None:
        """Update Markov transition frequencies from a full 40-layer forward pass."""
        for l in range(len(layer_experts) - 1):
            for e_cur in layer_experts[l]:
                for e_next in layer_experts[l + 1]:
                    self.trans_1[(l, e_cur)][e_next] += 1
                if l + 2 < len(layer_experts):
                    for e_n2 in layer_experts[l + 2]:
                        self.trans_2[(l, e_cur)][e_n2] += 1

    def predict_next(self, layer_id: int, active_experts: list[int], top_k: int = 8) -> tuple[list[int], list[int]]:
        """Predict top-K experts for layer N+1 and N+2."""
        scores_1: dict[int, int] = defaultdict(int)
        scores_2: dict[int, int] = defaultdict(int)
        for e in active_experts:
            for ne, cnt in self.trans_1.get((layer_id, e), {}).items():
                scores_1[ne] += cnt
            for ne2, cnt2 in self.trans_2.get((layer_id, e), {}).items():
                scores_2[ne2] += cnt2
        p1 = [k for k, _ in sorted(scores_1.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        p2 = [k for k, _ in sorted(scores_2.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        return p1, p2

    def benchmark(self, num_tokens: int = 200) -> dict:
        """Compare reactive PCIe stall vs N+1/N+2 Markov lookahead prefetching."""
        rng = random.Random(101)

        def gen_pass() -> list[list[int]]:
            seq = []
            prev = [rng.randint(0, 15) for _ in range(8)]
            for l in range(self.num_layers):
                # Correlated inter-layer routing (80% follow Markov cluster, 20% explore)
                cur = [
                    (p + rng.randint(0, 2)) % 256 if rng.random() < 0.8 else rng.randint(0, 255)
                    for p in prev
                ]
                seq.append(cur)
                prev = cur
            return seq

        # Warmup transition table on 60 passes
        for _ in range(60):
            self.observe_sequence(gen_pass())

        # Evaluate on `num_tokens` unseen passes
        reactive_misses = 0
        lookahead_hits = 0
        lookahead_misses = 0
        total_accesses = 0
        vram_resident = set((l, e) for l in range(self.num_layers) for e in range(32))

        for _ in range(num_tokens):
            seq = gen_pass()
            prefetched: dict[int, set[int]] = defaultdict(set)
            for l in range(self.num_layers):
                actual = seq[l]
                for e in actual:
                    total_accesses += 1
                    in_vram = (l, e) in vram_resident
                    if not in_vram:
                        reactive_misses += 1
                    if in_vram or e in prefetched[l]:
                        lookahead_hits += 1
                    else:
                        lookahead_misses += 1
                # Async prefetch N+1 and N+2 while layer l computes
                p1, p2 = self.predict_next(l, actual, top_k=10)
                if l + 1 < self.num_layers:
                    prefetched[l + 1].update(p1)
                if l + 2 < self.num_layers:
                    prefetched[l + 2].update(p2)
            self.observe_sequence(seq)

        # PCIe stall per synchronous miss: expert_mb / (pcie_gbps * 1024) seconds
        stall_per_miss_ms = (self.expert_mb / (self.pcie_gbps * 1024.0)) * 1000.0
        reactive_stall_ms = reactive_misses * stall_per_miss_ms
        lookahead_stall_ms = lookahead_misses * stall_per_miss_ms
        reduction_pct = ((reactive_stall_ms - lookahead_stall_ms) / reactive_stall_ms) * 100.0 if reactive_stall_ms else 0.0

        self._executor.shutdown(wait=False)
        return {
            "total_accesses": total_accesses,
            "reactive_misses": reactive_misses,
            "lookahead_hits": lookahead_hits,
            "lookahead_misses": lookahead_misses,
            "hit_rate_pct": round((lookahead_hits / total_accesses) * 100.0, 2),
            "reactive_pcie_stall_ms": round(reactive_stall_ms, 2),
            "lookahead_pcie_stall_ms": round(lookahead_stall_ms, 2),
            "pcie_wait_reduction_pct": round(reduction_pct, 2),
        }
