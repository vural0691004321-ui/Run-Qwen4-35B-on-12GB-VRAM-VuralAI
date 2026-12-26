"""Prefill-to-Decode VRAM Memory Pool Reuse Manager."""

from dataclasses import dataclass


@dataclass
class VRAMPoolState:
    total_vram_mb: int
    phase: str  # "prefill" or "decode"
    scratch_buffer_mb: int
    kv_cache_mb: int
    extra_expert_slots: int
    recycled_mb: int = 0


class PrefillDecodeVRAMPool:
    """Reclaims large prefill scratchpad buffers for decode KV/expert expansion."""

    def __init__(self, total_vram_mb: int = 12288, expert_mb: float = 1.3):
        self.total_vram_mb = total_vram_mb
        self.expert_mb = expert_mb
        self.state = VRAMPoolState(
            total_vram_mb=total_vram_mb,
            phase="prefill",
            scratch_buffer_mb=1450,  # Large batch=2048 prefill activation scratchpad
            kv_cache_mb=640,
            extra_expert_slots=0,
            recycled_mb=0,
        )

    def transition_to_decode(self) -> VRAMPoolState:
        """Shrink prefill scratchpad to single-token decode size and recycle VRAM."""
        if self.state.phase == "decode":
            return self.state
        decode_scratch_mb = 180
        reclaimed = max(0, self.state.scratch_buffer_mb - decode_scratch_mb)
        # Allocate 30% of reclaimed VRAM to KV-cache growth, 70% to extra hot MoE experts
        kv_bonus_mb = int(reclaimed * 0.30)
        expert_bonus_mb = reclaimed - kv_bonus_mb
        extra_slots = int(expert_bonus_mb // self.expert_mb)

        self.state = VRAMPoolState(
            total_vram_mb=self.total_vram_mb,
            phase="decode",
            scratch_buffer_mb=decode_scratch_mb,
            kv_cache_mb=self.state.kv_cache_mb + kv_bonus_mb,
            extra_expert_slots=extra_slots,
            recycled_mb=reclaimed,
        )
        return self.state
