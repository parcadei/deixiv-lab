"""Hard-routed single-record shards with empirical retained-output certificates."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn


def _ids(keys: Iterable[int] | Tensor) -> list[int]:
    t = torch.as_tensor(keys if isinstance(keys, Tensor) else list(keys))
    if (
        t.ndim != 1
        or not t.numel()
        or t.is_floating_point()
        or t.is_complex()
        or t.dtype == torch.bool
    ):
        raise ValueError("Expected a nonempty vector of integer keys")
    return t.tolist()


class ShardedErasableBank(nn.Module):
    """Exact identifier WTA router; one independently trainable logit vector per key.

    Class num_classes is reserved for abstention. No shared trainable parameters.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("Need at least two classes")
        self.num_classes = num_classes
        self.shards = nn.ParameterDict()
        abstain = torch.zeros(num_classes + 1)
        abstain[-1] = 1
        self.register_buffer("abstain", abstain)

    def add(self, key: int, label: int, logits: Tensor | None = None) -> None:
        key, label = _ids([key, label])
        if str(key) in self.shards or not 0 <= label < self.num_classes:
            raise ValueError("Duplicate key or invalid class")
        if logits is None:
            logits = self.abstain.new_zeros(self.num_classes)
            logits[label] = 1
        if logits.shape != (self.num_classes,) or not torch.isfinite(logits).all():
            raise ValueError("Expected one finite logit per class")
        self.shards[str(key)] = nn.Parameter(logits.detach().to(self.abstain).clone())
        self.register_buffer(f"target_{key}", self.abstain.new_tensor(label, dtype=torch.long))

    def forward(self, keys: Tensor | Iterable[int]) -> Tensor:
        rows = []
        for key in _ids(keys):
            if str(key) in self.shards:
                scores = self.shards[str(key)]
                rows.append(
                    torch.cat((scores, scores.new_full((1,), torch.finfo(scores.dtype).min)))
                )
            else:
                rows.append(self.abstain)
        return torch.stack(rows)

    def erase(self, key: int) -> None:
        del self.shards[str(key)]
        delattr(self, f"target_{key}")


@torch.no_grad()
def erase_and_certify(bank: ShardedErasableBank, forget_keys, retain_inputs) -> dict:
    """Validate the entire request before excision. Check actual labels and bytes."""
    forget, retain = _ids(forget_keys), _ids(retain_inputs)
    keys = forget + retain
    if len(set(keys)) != len(keys) or any(str(k) not in bank.shards for k in keys):
        raise ValueError("Use disjoint, unique, enrolled keys")
    targets = torch.stack([getattr(bank, f"target_{k}") for k in keys])
    before = bank(keys)
    if not torch.isfinite(before).all() or not torch.equal(before.argmax(1), targets):
        raise ValueError("Baseline must correctly classify every requested key")
    n = len(forget)
    for key in forget:
        bank.erase(key)
    after = bank(keys)
    correct = after.argmax(1) == targets
    same = torch.equal(before[n:].view(torch.uint8), after[n:].view(torch.uint8))
    if not same or correct[:n].any() or not correct[n:].all():
        raise RuntimeError("Shard non-interference check failed")
    return {
        "forget_accuracy": correct[:n].float().mean().item(),
        "retain_accuracy": correct[n:].float().mean().item(),
        "max_logit_diff": (after[n:] - before[n:]).abs().max().item(),
        "bitwise_equal": same,
        "n_forget": n,
        "n_retain": len(retain),
    }
