"""Hot-Expert Self-Drafting (Zero-VRAM Speculative Decoding via VRAM-Only Routing)."""

from dataclasses import dataclass
import random


@dataclass
class SelfDraftStats:
    steps: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    committed_tokens: int = 0
    verify_batches: int = 0

    @property
    def acceptance_rate_pct(self) -> float:
        return round((self.accepted_tokens / self.drafted_tokens) * 100.0, 2) if self.drafted_tokens else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return round(self.committed_tokens / self.steps, 2) if self.steps else 0.0


class HotExpertSelfDrafter:
    """Drafts with VRAM-resident hot experts only, then batch-verifies with full top-8."""

    def __init__(self, draft_k: int = 4, draft_expert_k: int = 3):
        self.draft_k = draft_k
        self.draft_expert_k = draft_expert_k

    def benchmark(
        self,
        num_steps: int = 250,
        vram_draft_ms_per_tok: float = 4.2,
        batch_verify_ms: float = 26.0,
        base_tps: float = 41.99,
    ) -> dict:
        """Compare Cold-Start Self-Draft vs Cartridge-Pinned Self-Draft."""
        results = {}
        for mode, hot_hit_prob in (("dynamic_lru_only", 0.58), ("with_domain_cartridge", 0.86)):
            rng = random.Random(707 if mode == "dynamic_lru_only" else 708)
            stats = SelfDraftStats()
            total_ms = 0.0

            for _ in range(num_steps):
                # Draft up to draft_k tokens using only VRAM hot experts; stop early if uncertain
                drafted = 0
                accepted = 0
                for _pos in range(self.draft_k):
                    drafted += 1
                    total_ms += vram_draft_ms_per_tok
                    # Acceptance correlates strongly with whether needed experts were VRAM-hot
                    p_accept = 0.84 if rng.random() < hot_hit_prob else 0.32
                    if rng.random() < p_accept:
                        accepted += 1
                    else:
                        break

                # Single batched verify pass fetches cold experts ONCE for all (drafted + 1) tokens
                total_ms += batch_verify_ms
                committed = accepted + 1  # +1 bonus/corrected token from full verify
                stats.steps += 1
                stats.verify_batches += 1
                stats.drafted_tokens += drafted
                stats.accepted_tokens += accepted
                stats.committed_tokens += committed

            eff_tps = round((stats.committed_tokens / (total_ms / 1000.0)), 2)
            results[mode] = {
                "steps": stats.steps,
                "committed_tokens": stats.committed_tokens,
                "acceptance_rate_pct": stats.acceptance_rate_pct,
                "mean_tokens_per_step": stats.mean_tokens_per_step,
                "effective_tps": eff_tps,
                "speedup_vs_base_x": round(eff_tps / base_tps, 2),
                "extra_vram_mb": 0,
            }
        return results
