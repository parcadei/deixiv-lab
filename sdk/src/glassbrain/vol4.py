"""Volume IV: cache-free isolation, spectral readouts and guarded commits."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

import numpy as np
import torch
from torch import Tensor, nn

from glassbrain._math import to_numpy_f64
from glassbrain.silent import KVStateMVCC, coboundary_energy

_Ids = Tensor | Sequence[int]
_Array = Tensor | np.ndarray
_W = TypeVar("_W")


def _runs(ids: _Ids) -> Tensor:
    x = torch.as_tensor(ids)
    if x.ndim != 1 or not x.numel() or x.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a nonempty integer timeline [T]")
    return torch.cat((x.new_zeros(1), x[1:] != x[:-1])).cumsum(0)


def build_worldline_mask(worldline_ids: _Ids) -> Tensor:
    """Additive causal SDPA mask [1,1,T,T]; each ID change starts a fresh run."""
    runs = _runs(worldline_ids)
    blocked = ~(runs[:, None] == runs).tril()
    return torch.zeros_like(blocked, dtype=torch.float32).masked_fill_(blocked, -torch.inf)[
        None, None
    ]


@contextmanager
def HybridConvWorldlineReset(model: nn.Module, worldline_ids: _Ids) -> Iterator[None]:
    """Run each uncached causal convolution independently per contiguous run.

    Supports unit-stride zero-padded Conv1d (including explicit left padding)
    and tensor-returning *ShortConvolution modules with [B,T,C] inputs.
    """
    runs = _runs(worldline_ids)
    n = len(runs)
    lengths = runs.unique_consecutive(return_counts=True)[1].tolist()
    width = max(lengths)

    def pack(x: Tensor, left: int = 0) -> Tensor:
        if x.ndim != 3 or x.size(-1) != n + left:
            raise ValueError("Expected full sequence with causal padding")
        # Separate batch rows cannot share convolution taps.
        chunks = x[..., left:].split(lengths, dim=-1)
        return torch.cat([torch.nn.functional.pad(c, (left, width - c.size(-1))) for c in chunks])

    def before(layer: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        inputs = list(args)
        if isinstance(layer, nn.Conv1d):
            span = layer.dilation[0] * (layer.kernel_size[0] - 1)
            if (
                layer.stride != (1,)
                or layer.padding_mode != "zeros"
                or layer.padding not in ((0,), (span,))
            ):
                raise ValueError("Expected unit-stride causal convolution")
            left = span - layer.padding[0]
            if inputs:
                inputs[0] = pack(inputs[0], left)
            else:
                kwargs["input"] = pack(kwargs["input"], left)
        else:
            if kwargs.get("cache") is not None or (len(args) > 2 and args[2] is not None):
                raise ValueError("Expected uncached short convolution")
            for i, key in enumerate(("hidden_states", "dynamic_input")):
                x = inputs[i] if i < len(inputs) else kwargs.get(key)
                if x is not None:
                    packed = pack(x.transpose(1, 2)).transpose(1, 2)
                    if i < len(inputs):
                        inputs[i] = packed
                    else:
                        kwargs[key] = packed
        return tuple(inputs), kwargs

    def after(layer: nn.Module, args: tuple, output: Tensor) -> Tensor:
        if not isinstance(output, Tensor) or output.ndim != 3:
            raise ValueError("Expected uncached tensor output")
        native = isinstance(layer, nn.Conv1d)
        y = output if native else output.transpose(1, 2)
        tail = layer.padding[0] if native else 0
        if y.size(-1) != width + tail or y.size(0) % len(lengths):
            raise ValueError("Convolution output shape mismatch")
        chunks = y.chunk(len(lengths))
        parts = [chunk[..., :size] for chunk, size in zip(chunks, lengths, strict=True)]
        # Preserve the right padding tail for callers that crop after forward.
        if tail:
            parts.append(chunks[-1][..., lengths[-1] : lengths[-1] + tail])
        result = torch.cat(parts, dim=-1)
        return result if native else result.transpose(1, 2)

    def targets(module: nn.Module) -> Iterator[nn.Module]:
        if isinstance(module, nn.Conv1d) or type(module).__name__.endswith("ShortConvolution"):
            yield module
        else:
            for child in module.children():
                yield from targets(child)

    layers = set(targets(model))
    if not layers:
        raise ValueError("No convolution found")
    with ExitStack() as stack:
        for layer in layers:
            stack.callback(layer.register_forward_pre_hook(before, with_kwargs=True).remove)
            stack.callback(layer.register_forward_hook(after, prepend=True).remove)
        yield


class OASWhitenedBongard:
    """Fit a thin-SVD OAS whitener on independent background rows."""

    def __init__(self, background: _Array):
        x = to_numpy_f64(background)
        if x.ndim != 2 or min(x.shape) < 2:
            raise ValueError("Expected background [n>=2,d>=2]")
        n, d = x.shape
        _, s, self._basis = np.linalg.svd(x - x.mean(0), full_matrices=False)
        eig = s**2 / n
        tr, tr2 = eig.sum(), eig @ eig
        if tr <= 0 or not np.isfinite(tr2):
            raise ValueError("Invalid background variance")
        denom = (n + 1 - 2 / d) * (tr2 - tr**2 / d)
        self.shrinkage = min(1.0, float(((1 - 2 / d) * tr2 + tr**2) / denom)) if denom > 0 else 1.0
        floor = self.shrinkage * tr / d
        self._scale = floor**-0.5
        self._correction = (floor + (1 - self.shrinkage) * eig) ** -0.5 - self._scale

    def whiten(self, rows: _Array) -> np.ndarray:
        x = to_numpy_f64(rows)
        if x.ndim != 2 or x.shape[1] != self._basis.shape[1]:
            raise ValueError("Expected rows matching background width")
        return x * self._scale + ((x @ self._basis.T) * self._correction) @ self._basis

    def score(self, base: _Array, changed: _Array, held_labels: _Array) -> dict[str, float]:
        """Fit on first halves; score absolute held projections and ±1 label agreement."""
        a, b = self.whiten(base), self.whiten(changed)
        labels = to_numpy_f64(held_labels)
        if (
            a.shape != b.shape
            or len(a) < 4
            or len(a) % 2
            or labels.shape != (len(a) // 2,)
            or not np.all(abs(labels) == 1)
        ):
            raise ValueError("Expected matching even batches and held labels in {-1,+1}")
        ref, control = np.split(a, 2)
        train, test = np.split(b, 2)
        center = ref.mean(0)
        old = np.linalg.svd(ref - center, full_matrices=False)[2][0]
        delta = train - train.mean(0)
        residual = delta - np.outer(delta @ old, old)
        _, s, vt = np.linalg.svd(residual, full_matrices=False)
        if s[0] <= np.finfo(float).eps * np.linalg.norm(delta) * max(delta.shape):
            raise ValueError("No residual direction")
        signal = (test - center) @ vt[0]
        null = np.sort(abs((control - center) @ vt[0]))
        ranks = null.searchsorted(abs(signal)) + null.searchsorted(abs(signal), side="right")

        def agreement(p: np.ndarray) -> float:
            return float(0.5 + 0.5 * abs(np.mean(np.sign(p) * labels)))

        return dict(
            shrinkage=self.shrinkage,
            auroc=float(ranks.mean() / (2 * len(null))),
            before=agreement((test - center) @ old),
            after=agreement(signal),
        )


class BelnapValue(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    GAP = "GAP"
    CONFLICT = "CONFLICT"

    @property
    def committed(self) -> bool:
        return self in (self.TRUE, self.FALSE)


class DifferentialWitnessGate:
    """TRUE selects the first parse, FALSE the second; never infer missing evidence."""

    @staticmethod
    def evaluate(
        phi_1: Callable[[_W], bool],
        phi_2: Callable[[_W], bool],
        worlds: Iterable[_W],
        answers: Iterable[bool] = (),
    ) -> tuple[BelnapValue, _W | None]:
        """Answers are independent votes on the first separating world."""
        for w in worlds:
            a, b = phi_1(w), phi_2(w)
            if type(a) is not bool or type(b) is not bool:
                raise ValueError("Parses must return booleans")
            if a != b:
                votes = tuple(answers)
                if not votes or any(type(v) is not bool for v in votes):
                    return BelnapValue.GAP, w
                if len(set(votes)) > 1:
                    return BelnapValue.CONFLICT, w
                return (BelnapValue.TRUE if votes[0] == a else BelnapValue.FALSE), w
        return BelnapValue.GAP, None


@dataclass(frozen=True)
class ContainmentVerdict:
    committed: bool
    blocked_layer: int | None
    reason: str
    late_energy: float | None = None


@dataclass(frozen=True)
class ThreeLayerContainment:
    """Validate the supplied attention mask and DFA before staging a state update."""

    transitions: Mapping[tuple[str, str], str]
    start: str
    accepting: frozenset[str]
    threshold: float = 1.25

    def check(
        self,
        worldline_ids: _Ids,
        mask: Tensor,
        seam: Iterable[str],
        trajectory: _Array,
        state: KVStateMVCC,
        updates: Mapping[str, Tensor],
        *,
        baseline: _Array | None = None,
    ) -> ContainmentVerdict:
        expected = build_worldline_mask(worldline_ids)
        if not torch.equal(mask.to(expected.device), expected):
            return ContainmentVerdict(False, 1, "worldline")
        node = self.start
        for token in seam:
            edge = (node, token)
            if edge not in self.transitions:
                return ContainmentVerdict(False, 2, "invalid transition")
            node = self.transitions[edge]
        if node not in self.accepting:
            return ContainmentVerdict(False, 2, "incomplete seam")
        version = state.snapshot()
        try:
            for key, value in updates.items():
                state.write(key, value)
            trace = to_numpy_f64(trajectory)
            if trace.ndim != 2 or len(trace) != expected.size(-1):
                raise ValueError("Expected one state per timeline step")
            energy = coboundary_energy(
                trace, full_state=True, baseline=baseline, threshold=self.threshold
            )
            peak = energy["late_energy"]
            if energy["alarm"]:
                return ContainmentVerdict(False, 3, "coboundary", peak)
            state.commit(version)
            version = None
            return ContainmentVerdict(True, None, "accepted", peak)
        finally:
            if version is not None:
                state.rollback(version)
