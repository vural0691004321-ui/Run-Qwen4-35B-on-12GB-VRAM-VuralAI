"""O(1) Memory-Mapped Engram N-gram Table with Hot RAM LRU Cache & Async Prefetch."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
import struct
import threading

MAGIC = b"ENGM"
HEADER_FMT = "<4sIII"  # magic, version, dim_bytes, num_buckets
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def fnv1a_64(data: bytes) -> int:
    """Fast 64-bit FNV-1a hash for deterministic N-gram bucket indexing."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class EngramStore:
    """Binary mmap-backed Engram N-gram embedding store with RAM L1 LRU cache."""

    def __init__(self, path: str, max_cache_entries: int = 65536, prefetch_workers: int = 2):
        self.path = path
        self.max_cache_entries = max_cache_entries
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._executor = ThreadPoolExecutor(max_workers=prefetch_workers)

        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, ver, self.dim_bytes, self.num_buckets = struct.unpack(
            HEADER_FMT, self._mm[:HEADER_SIZE]
        )
        if magic != MAGIC or ver != 1:
            self.close()
            raise ValueError(f"Invalid Engram file header: {magic!r} v{ver}")

    @staticmethod
    def create_empty(path: str, num_buckets: int, dim_bytes: int = 256) -> None:
        """Create a compact pre-allocated Engram binary table on NVMe."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack(HEADER_FMT, MAGIC, 1, dim_bytes, num_buckets))
            # Sparse-friendly zero-allocation via seek + single trailing byte
            total_payload = num_buckets * dim_bytes
            if total_payload > 0:
                f.seek(HEADER_SIZE + total_payload - 1)
                f.write(b"\x00")

    @staticmethod
    def write_bucket(path: str, ngram_bytes: bytes, vec_bytes: bytes) -> int:
        """Write an N-gram vector into its hashed bucket (for indexing/testing)."""
        with open(path, "r+b") as f:
            magic, _ver, dim_bytes, num_buckets = struct.unpack(
                HEADER_FMT, f.read(HEADER_SIZE)
            )
            if magic != MAGIC or len(vec_bytes) != dim_bytes:
                raise ValueError("Header or vector dimension mismatch")
            idx = fnv1a_64(ngram_bytes) % num_buckets
            f.seek(HEADER_SIZE + idx * dim_bytes)
            f.write(vec_bytes)
            return idx

    def lookup(self, ngram_tokens: tuple[int, ...]) -> bytes:
        """O(1) N-gram lookup: RAM LRU cache first, NVMe mmap on miss."""
        key_bytes = struct.pack(f"<{len(ngram_tokens)}I", *ngram_tokens)
        bucket = fnv1a_64(key_bytes) % self.num_buckets

        with self._lock:
            cached = self._cache.get(bucket)
            if cached is not None:
                self._cache.move_to_end(bucket)
                self._hits += 1
                return cached

        offset = HEADER_SIZE + bucket * self.dim_bytes
        data = self._mm[offset : offset + self.dim_bytes]

        with self._lock:
            self._misses += 1
            self._cache[bucket] = data
            if len(self._cache) > self.max_cache_entries:
                self._cache.popitem(last=False)
        return data

    def prefetch_async(self, candidate_ngrams: list[tuple[int, ...]]) -> None:
        """Warm RAM cache asynchronously using MTP speculative candidate N-grams."""
        for ng in candidate_ngrams:
            self._executor.submit(self.lookup, ng)

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round((self._hits / total) * 100.0, 2) if total else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": hit_rate,
                "cached_buckets": len(self._cache),
                "total_buckets": self.num_buckets,
            }

    def close(self) -> None:
        self._executor.shutdown(wait=False)
        if getattr(self, "_mm", None):
            self._mm.close()
        if getattr(self, "_file", None):
            self._file.close()
