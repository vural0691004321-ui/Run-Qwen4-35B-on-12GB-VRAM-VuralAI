"""2B MTP (Multi-Token Prediction) Speculative Decoding & Verification Controller."""

from dataclasses import dataclass
from typing import Callable


@dataclass
class MTPStats:
    steps: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    rollbacks: int = 0

    @property
    def acceptance_rate(self) -> float:
        return round((self.accepted_tokens / self.drafted_tokens) * 100.0, 2) if self.drafted_tokens else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return round((self.accepted_tokens + self.steps) / self.steps, 2) if self.steps else 0.0


class MTPSpeculator:
    """Drafts K tokens via the VRAM-pinned 2B MTP head and verifies in one MoE pass."""

    def __init__(self, draft_k: int = 3):
        if draft_k < 1 or draft_k > 8:
            raise ValueError("draft_k must be between 1 and 8")
        self.draft_k = draft_k
        self.stats = MTPStats()

    def step(
        self,
        context_tokens: list[int],
        draft_fn: Callable[[list[int], int], list[int]],
        verify_fn: Callable[[list[int], list[int]], list[int]],
    ) -> list[int]:
        """Execute one draft + parallel-verify cycle and return committed tokens."""
        drafts = draft_fn(context_tokens, self.draft_k)
        target_next = verify_fn(context_tokens, drafts)

        committed: list[int] = []
        accepted = 0
        for i, d_tok in enumerate(drafts):
            if i < len(target_next) and d_tok == target_next[i]:
                committed.append(d_tok)
                accepted += 1
            else:
                # Reject remaining drafts; commit the MoE model's correction token
                if i < len(target_next):
                    committed.append(target_next[i])
                self.stats.rollbacks += 1
                break
        else:
            # All K drafts accepted; append bonus token if provided by verify_fn
            if len(target_next) > len(drafts):
                committed.append(target_next[len(drafts)])

        self.stats.steps += 1
        self.stats.drafted_tokens += len(drafts)
        self.stats.accepted_tokens += accepted
        return committed
