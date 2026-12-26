"""Dynamic LRU/Frequency (LFU+LRU) Expert Cache for MoE VRAM/RAM Swapping."""

from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass
class ExpertCacheStats:
    vram_slots: int
    hits: int = 0
    misses: int = 0
    swaps_in: int = 0
    evictions: int = 0
    pcie_bytes_transferred: int = 0

    @property
    def hit_rate_pct(self) -> float:
        total = self.hits + self.misses
        return round((self.hits / total) * 100.0, 2) if total else 0.0


class DynamicExpertCache:
    """Replaces static layer splits with 100-token sliding-window LFU+LRU VRAM pinning."""

    def __init__(self, vram_slots: int, expert_size_bytes: int = 1_300_000, window_tokens: int = 100):
        if vram_slots < 1:
            raise ValueError("vram_slots must be >= 1")
        self.expert_size_bytes = expert_size_bytes
        self.window_tokens = window_tokens
        self._vram: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._freq: dict[tuple[int, int], int] = {}
        self._token_history: deque[list[tuple[int, int]]] = deque(maxlen=window_tokens)
        self.stats = ExpertCacheStats(vram_slots=vram_slots)

    def record_token_step(self, active_keys: list[tuple[int, int]]) -> None:
        """Maintain exact sliding-window expert frequencies over the last N tokens."""
        if len(self._token_history) == self._token_history.maxlen:
            expired = self._token_history.popleft()
            for k in expired:
                if k in self._freq:
                    self._freq[k] = max(0, self._freq[k] - 1)
        self._token_history.append(active_keys)

    def access_experts(self, layer_id: int, expert_ids: list[int]) -> list[tuple[int, bool]]:
        """Access active experts for a layer; returns [(expert_id, was_vram_hit), ...]."""
        results: list[tuple[int, bool]] = []
        for eid in expert_ids:
            key = (layer_id, eid)
            self._freq[key] = self._freq.get(key, 0) + 1
            if key in self._vram:
                self._vram.move_to_end(key)
                self.stats.hits += 1
                results.append((eid, True))
                continue

            self.stats.misses += 1
            self.stats.swaps_in += 1
            self.stats.pcie_bytes_transferred += self.expert_size_bytes

            if len(self._vram) >= self.stats.vram_slots:
                # Evict least-frequently-used among oldest 8 candidates (LFU+LRU hybrid)
                candidates = list(self._vram.keys())[:8]
                victim = min(candidates, key=lambda k: self._freq.get(k, 1))
                del self._vram[victim]
                self.stats.evictions += 1

            self._vram[key] = self._freq[key]
            results.append((eid, False))
        return results
