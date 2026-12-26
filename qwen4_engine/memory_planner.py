"""Hardware-aware 3-Tier Memory & Placement Planner for Qwen 4 35B-A3B."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    vram_gb: float = 12.0
    vram_headroom_gb: float = 1.1  # Reserve for display/CUDA driver overhead
    ram_gb: float = 32.0
    ram_os_reserve_gb: float = 6.0  # Reserve for Windows/OS + Python runtime
    nvme_gb: float = 2000.0


@dataclass(frozen=True)
class Qwen4ArchSpec:
    moe_total_b: float = 35.0
    moe_active_b: float = 3.0
    engram_b: float = 20.0
    mtp_b: float = 2.0
    num_layers: int = 40
    moe_bpw: float = 3.26  # IQ3_XS target for MoE experts
    core_bpw: float = 4.50  # Q4_K_M for attention/router/embeddings
    mtp_bpw: float = 4.25  # Q4_K for 2B MTP head
    engram_bpw: float = 4.0  # INT4 quantized N-gram table


@dataclass(frozen=True)
class PlacementPlan:
    vram_used_gb: float
    vram_free_gb: float
    ram_used_gb: float
    ram_free_gb: float
    nvme_mapped_gb: float
    vram_moe_layers: int
    ram_moe_layers: int
    engram_ram_cache_gb: float
    kv_cache_gb: float
    fits_strictly: bool
    notes: list[str]


def build_placement_plan(
    hw: HardwareSpec = HardwareSpec(),
    arch: Qwen4ArchSpec = Qwen4ArchSpec(),
    ctx_len: int = 8192,
) -> PlacementPlan:
    """Compute optimal VRAM / RAM / NVMe placement for Qwen 4 35B-A3B."""
    usable_vram = max(0.0, hw.vram_gb - hw.vram_headroom_gb)
    usable_ram = max(0.0, hw.ram_gb - hw.ram_os_reserve_gb)

    # 1. Fixed high-priority VRAM allocations (Attention/Embeddings + 2B MTP + q8_0 KV)
    # ~3.2B shared/attention/router/embed weights at ~4.5 bpw -> ~1.80 GB
    shared_core_gb = (3.2 * arch.core_bpw) / 8.0
    mtp_gb = (arch.mtp_b * arch.mtp_bpw) / 8.0
    # q8_0 KV-cache for 40 layers, GQA-2/4: ~0.095 GB per 1K tokens
    kv_cache_gb = round(0.095 * (ctx_len / 1024.0), 3)

    fixed_vram_gb = shared_core_gb + mtp_gb + kv_cache_gb
    vram_for_moe_gb = max(0.0, usable_vram - fixed_vram_gb)

    # Remaining ~31.8B MoE expert weights across `num_layers`
    total_moe_experts_gb = ((arch.moe_total_b - 3.2) * arch.moe_bpw) / 8.0
    gb_per_moe_layer = total_moe_experts_gb / arch.num_layers

    vram_moe_layers = min(arch.num_layers, int(vram_for_moe_gb // gb_per_moe_layer))
    ram_moe_layers = arch.num_layers - vram_moe_layers

    vram_moe_gb = vram_moe_layers * gb_per_moe_layer
    ram_moe_gb = ram_moe_layers * gb_per_moe_layer
    vram_used_gb = round(fixed_vram_gb + vram_moe_gb, 2)

    # 2. Engram 20B N-gram Table: NVMe mmap + Hot L1 Cache in System RAM
    engram_total_gb = round((arch.engram_b * arch.engram_bpw) / 8.0, 2)
    ram_for_engram = max(0.0, usable_ram - ram_moe_gb)
    engram_ram_cache_gb = round(min(engram_total_gb, ram_for_engram), 2)

    ram_used_gb = round(ram_moe_gb + engram_ram_cache_gb, 2)
    fits_strictly = (vram_used_gb <= usable_vram) and (ram_used_gb <= usable_ram)

    notes = [
        f"VRAM Pinning: Shared Core ({shared_core_gb:.2f} GB) + 2B MTP ({mtp_gb:.2f} GB) + "
        f"q8_0 KV ({kv_cache_gb:.2f} GB) + {vram_moe_layers}/{arch.num_layers} MoE layers ({vram_moe_gb:.2f} GB).",
        f"RAM Pinning: {ram_moe_layers} Cold MoE layers ({ram_moe_gb:.2f} GB) + "
        f"Engram Hot N-gram Cache ({engram_ram_cache_gb:.2f} / {engram_total_gb:.2f} GB).",
        f"NVMe Streaming: Full {engram_total_gb:.2f} GB INT4 Engram table mmap-backed with MTP lookahead prefetch.",
    ]

    return PlacementPlan(
        vram_used_gb=vram_used_gb,
        vram_free_gb=round(hw.vram_gb - vram_used_gb, 2),
        ram_used_gb=ram_used_gb,
        ram_free_gb=round(hw.ram_gb - ram_used_gb, 2),
        nvme_mapped_gb=engram_total_gb,
        vram_moe_layers=vram_moe_layers,
        ram_moe_layers=ram_moe_layers,
        engram_ram_cache_gb=engram_ram_cache_gb,
        kv_cache_gb=kv_cache_gb,
        fits_strictly=fits_strictly,
        notes=notes,
    )
