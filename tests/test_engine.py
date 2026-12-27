"""Unit and integration tests for Qwen 4 35B-A3B Embedded Engine."""

import os
import tempfile
import unittest

from engine import (
    DynamicExpertCache,
    EngramStore,
    HardwareSpec,
    MTPSpeculator,
    PrefillDecodeVRAMPool,
    Qwen4ArchSpec,
    Qwen4TurboEngine,
    build_placement_plan,
)


class TestQwen4Engine(unittest.TestCase):
    def test_memory_planner_fits_12gb_vram_32gb_ram(self):
        plan = build_placement_plan(HardwareSpec(), Qwen4ArchSpec(), ctx_len=8192)
        self.assertTrue(plan.fits_strictly)
        self.assertLessEqual(plan.vram_used_gb, 10.9)
        self.assertLessEqual(plan.ram_used_gb, 26.0)
        self.assertGreater(plan.vram_moe_layers, 15)
        self.assertEqual(plan.vram_moe_layers + plan.ram_moe_layers, 40)

    def test_engram_store_o1_lookup_and_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "engram_test.bin")
            EngramStore.create_empty(path, num_buckets=1024, dim_bytes=64)
            vec = bytes([42] * 64)
            EngramStore.write_bucket(path, b"\x01\x00\x00\x00\x02\x00\x00\x00", vec)

            store = EngramStore(path, max_cache_entries=128)
            try:
                out1 = store.lookup((1, 2))
                out2 = store.lookup((1, 2))
                self.assertEqual(out1, vec)
                self.assertEqual(out2, vec)
                st = store.stats()
                self.assertEqual(st["misses"], 1)
                self.assertEqual(st["hits"], 1)
                self.assertEqual(st["hit_rate_pct"], 50.0)
            finally:
                store.close()

    def test_dynamic_expert_cache_100_token_window(self):
        cache = DynamicExpertCache(vram_slots=16, window_tokens=100)
        res1 = cache.access_experts(0, [1, 2, 3])
        res2 = cache.access_experts(0, [1, 2, 3])
        cache.record_token_step([(0, 1), (0, 2), (0, 3)])
        self.assertTrue(all(not hit for _, hit in res1))
        self.assertTrue(all(hit for _, hit in res2))

    def test_prefill_to_decode_vram_recycling(self):
        pool = PrefillDecodeVRAMPool(total_vram_mb=12288, expert_mb=1.3)
        st = pool.transition_to_decode()
        self.assertEqual(st.phase, "decode")
        self.assertGreater(st.recycled_mb, 1000)
        self.assertGreater(st.extra_expert_slots, 500)

    def test_mtp_speculator_accept_and_rollback(self):
        spec = MTPSpeculator(draft_k=3)
        committed = spec.step(
            [10, 20],
            draft_fn=lambda _c, k: [1, 2, 3][:k],
            verify_fn=lambda _c, _d: [1, 2, 99],
        )
        self.assertEqual(committed, [1, 2, 99])
        self.assertEqual(spec.stats.accepted_tokens, 2)
        self.assertEqual(spec.stats.rollbacks, 1)

    def test_end_to_end_engine_with_engram_and_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            epath = os.path.join(tmp, "engram.bin")
            EngramStore.create_empty(epath, num_buckets=4096, dim_bytes=128)
            eng = Qwen4TurboEngine(engram_path=epath, ctx_len=8192, draft_k=3)
            try:
                res = eng.generate_simulated("Qwen 4 35B-A3B test", max_tokens=24)
                self.assertEqual(res["tokens_generated"], 24)
                self.assertGreater(res["mean_tokens_per_step"], 2.0)
                self.assertIsNotNone(res["engram_stats"])
            finally:
                eng.close()

    def test_launch_command_is_a_server_without_repeat_penalties(self):
        import qwen4_engine

        for engine in (Qwen4TurboEngine, qwen4_engine.Qwen4TurboEngine):
            args = engine(gguf_path="m.gguf", llama_bin="llama-server.exe").build_server_args(port=8123)
            value = lambda flag: args[args.index(flag) + 1]
            self.assertEqual((value("--port"), value("--moe-cache-mib")), ("8123", "1500"))
            # any penalty also punishes text that must be copied: invoice numbers, variable names, a chorus (33/60 against 56/60 jobs right)
            self.assertEqual((float(value("--repeat-penalty")), float(value("--dry-multiplier"))), (1.0, 0.0))
            self.assertFalse({"-no-cnv", "-p", "-n"} & set(args))  # a one-shot command: llama-server refuses it
            with self.assertRaises(ValueError):
                engine(gguf_path="m.gguf").build_server_args()


if __name__ == "__main__":
    unittest.main()
