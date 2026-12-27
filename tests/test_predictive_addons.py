"""Unit tests for the 4 architectural MoE optimizations in predictive_addon_bench."""

import os
import tempfile
import unittest

from predictive_addon_bench.dynamic_topk import DynamicTopKRouter
from predictive_addon_bench.hot_expert_self_draft import HotExpertSelfDrafter
from predictive_addon_bench.lookahead_prefetch import MarkovLookaheadPrefetcher
from predictive_addon_bench.task_muscle_memory import MuscleMemoryManager


class TestPredictiveAddons(unittest.TestCase):
    def test_dynamic_topk_prunes_low_entropy_and_renormalizes(self) -> None:
        router = DynamicTopKRouter(num_experts=256, full_k=8, min_k=4)
        # Sharp confident logits -> should prune to min_k=4 with weights summing to 1.0
        confident = [0.0] * 256
        confident[10] = 6.0
        confident[11] = 5.0
        ids, weights, pruned = router.route(confident)
        self.assertTrue(pruned)
        self.assertEqual(len(ids), 4)
        self.assertAlmostEqual(sum(weights), 1.0, places=5)

        # Flat uncertain logits -> should keep all 8 experts
        uncertain = [1.0] * 256
        ids2, weights2, pruned2 = router.route(uncertain)
        self.assertFalse(pruned2)
        self.assertEqual(len(ids2), 8)
        self.assertAlmostEqual(sum(weights2), 1.0, places=5)

    def test_dynamic_topk_benchmark_reduces_cold_misses(self) -> None:
        res = DynamicTopKRouter().benchmark(num_tokens=150, num_layers=20)
        self.assertGreater(res["prune_rate_pct"], 20.0)
        self.assertGreater(res["cold_miss_reduction_pct"], 10.0)
        self.assertGreater(res["estimated_tps"], res["baseline_tps"])

    def test_hot_expert_self_draft_zero_vram_and_cartridge_synergy(self) -> None:
        res = HotExpertSelfDrafter(draft_k=4).benchmark(num_steps=100)
        self.assertEqual(res["dynamic_lru_only"]["extra_vram_mb"], 0)
        self.assertEqual(res["with_domain_cartridge"]["extra_vram_mb"], 0)
        self.assertGreater(
            res["with_domain_cartridge"]["effective_tps"],
            res["dynamic_lru_only"]["effective_tps"],
        )

    def test_markov_and_muscle_memory_addons(self) -> None:
        mk = MarkovLookaheadPrefetcher(num_layers=16).benchmark(num_tokens=50)
        self.assertGreater(mk["pcie_wait_reduction_pct"], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            mm = MuscleMemoryManager(os.path.join(tmp, "profiles.json")).benchmark_domain_switch()
            self.assertGreater(mm["ttft_stall_reduction_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
