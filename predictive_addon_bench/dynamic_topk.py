"""Entropy-Based Dynamic Top-K Expert Pruning with Weight Renormalization."""

import math
import random
from dataclasses import dataclass

from qwen4_engine.expert_cache import DynamicExpertCache


@dataclass
class DynamicTopKStats:
    total_layer_steps: int = 0
    pruned_layer_steps: int = 0
    total_experts_requested: int = 0
    total_experts_executed: int = 0
    baseline_cold_misses: int = 0
    pruned_cold_misses: int = 0

    @property
    def prune_rate_pct(self) -> float:
        return round((self.pruned_layer_steps / self.total_layer_steps) * 100.0, 2) if self.total_layer_steps else 0.0

    @property
    def compute_reduction_pct(self) -> float:
        if not self.total_experts_requested:
            return 0.0
        return round((1.0 - self.total_experts_executed / self.total_experts_requested) * 100.0, 2)

    @property
    def cold_miss_reduction_pct(self) -> float:
        if not self.baseline_cold_misses:
            return 0.0
        return round((1.0 - self.pruned_cold_misses / self.baseline_cold_misses) * 100.0, 2)


class DynamicTopKRouter:
    """Prunes MoE top-8 to min_k when router entropy is low, renormalizing kept weights."""

    def __init__(
        self,
        num_experts: int = 256,
        full_k: int = 8,
        min_k: int = 4,
        entropy_threshold: float = 0.52,
        top2_conf_threshold: float = 0.62,
    ):
        self.num_experts = num_experts
        self.full_k = full_k
        self.min_k = min_k
        self.entropy_threshold = entropy_threshold
        self.top2_conf_threshold = top2_conf_threshold
        self._max_entropy = math.log(full_k)

    @staticmethod
    def _softmax_topk(logits: list[float], k: int) -> tuple[list[int], list[float]]:
        indexed = sorted(enumerate(logits), key=lambda x: x[1], reverse=True)[:k]
        m = indexed[0][1]
        exps = [math.exp(v - m) for _, v in indexed]
        s = sum(exps) or 1.0
        return [i for i, _ in indexed], [e / s for e in exps]

    def route(self, logits: list[float]) -> tuple[list[int], list[float], bool]:
        """Return (selected_expert_ids, renormalized_weights, was_pruned)."""
        ids, probs = self._softmax_topk(logits, self.full_k)
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
        norm_entropy = entropy / self._max_entropy if self._max_entropy > 0 else 1.0
        top2_mass = probs[0] + probs[1] if len(probs) >= 2 else probs[0]

        if norm_entropy <= self.entropy_threshold or top2_mass >= self.top2_conf_threshold:
            kept_ids = ids[: self.min_k]
            kept_probs = probs[: self.min_k]
            norm = sum(kept_probs) or 1.0
            return kept_ids, [p / norm for p in kept_probs], True

        return ids, probs, False

    def benchmark(
        self,
        num_tokens: int = 400,
        num_layers: int = 40,
        base_tps: float = 41.99,
        vram_slots: int | None = None,
    ) -> dict:
        """Measure expert pruning, cold-miss reduction, and modeled throughput vs baseline top-8."""
        rng = random.Random(404)
        slots = vram_slots if vram_slots is not None else max(64, int(num_layers * self.num_experts * 0.55))
        base_cache = DynamicExpertCache(vram_slots=slots, expert_size_bytes=1_300_000)
        dyn_cache = DynamicExpertCache(vram_slots=slots, expert_size_bytes=1_300_000)
        stats = DynamicTopKStats()

        for _ in range(num_tokens):
            # ~38% of tokens are low-entropy (conjunctions, punctuation, boilerplate syntax)
            is_easy_token = rng.random() < 0.38
            for layer_id in range(num_layers):
                logits = [rng.gauss(0.0, 0.5) for _ in range(self.num_experts)]
                if is_easy_token:
                    # Strong confidence concentrated on domain-hot experts
                    hot_base = rng.randint(0, 48)
                    logits[hot_base] += 4.2
                    logits[hot_base + 1] += 3.6
                    logits[hot_base + 2] += 2.4
                    logits[hot_base + 3] += 1.9
                else:
                    # High-entropy reasoning token spread across hot + long-tail experts
                    for _ in range(6):
                        logits[rng.randint(0, 255)] += rng.uniform(1.5, 2.4)

                full_ids, _ = self._softmax_topk(logits, self.full_k)
                dyn_ids, _, pruned = self.route(logits)

                base_res = base_cache.access_experts(layer_id, full_ids)
                dyn_res = dyn_cache.access_experts(layer_id, dyn_ids)

                stats.total_layer_steps += 1
                if pruned:
                    stats.pruned_layer_steps += 1
                stats.total_experts_requested += len(full_ids)
                stats.total_experts_executed += len(dyn_ids)
                stats.baseline_cold_misses += sum(1 for _, hit in base_res if not hit)
                stats.pruned_cold_misses += sum(1 for _, hit in dyn_res if not hit)

        # In memory/PCIe-bound MoE decode (~80% cold-miss/PCIe stall, ~20% VRAM compute)
        base_ms = 1000.0 / base_tps
        vram_compute_ms = base_ms * 0.20
        pcie_stall_ms = base_ms * 0.80
        miss_ratio = (stats.pruned_cold_misses / stats.baseline_cold_misses) if stats.baseline_cold_misses else 1.0
        comp_ratio = (stats.total_experts_executed / stats.total_experts_requested) if stats.total_experts_requested else 1.0
        new_ms = (vram_compute_ms * comp_ratio) + (pcie_stall_ms * miss_ratio)
        est_tps = round(1000.0 / max(1e-6, new_ms), 2)

        return {
            "tokens": num_tokens,
            "prune_rate_pct": stats.prune_rate_pct,
            "compute_reduction_pct": stats.compute_reduction_pct,
            "baseline_cold_misses": stats.baseline_cold_misses,
            "pruned_cold_misses": stats.pruned_cold_misses,
            "cold_miss_reduction_pct": stats.cold_miss_reduction_pct,
            "baseline_pcie_gb": round(base_cache.stats.pcie_bytes_transferred / (1024**3), 3),
            "pruned_pcie_gb": round(dyn_cache.stats.pcie_bytes_transferred / (1024**3), 3),
            "baseline_tps": base_tps,
            "estimated_tps": est_tps,
            "speedup_x": round(est_tps / base_tps, 2),
        }
