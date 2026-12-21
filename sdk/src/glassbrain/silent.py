"""Goal-projected recurrence monitoring and isolated tensor state versions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from torch import Tensor

from glassbrain._math import to_numpy_f64


def coboundary_energy(
    trajectory, *, probe=None, baseline=None, threshold: float = 1.25, full_state: bool = False
) -> dict:
    """Late anchor deviation plus running peak edge energy.

    Supply a fitted goal direction/matrix and clean reference for calibrated use.
    Use full_state to skip automatic projection onto early displacement.
    Without a baseline the early peak sets the reference.
    """
    h = to_numpy_f64(trajectory)
    if h.ndim != 2 or not h.shape[1] or len(h) < 8 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected [T>=8,d] trajectory and positive finite threshold")
    mid = len(h) // 2
    if probe is None and not full_state:
        delta = h[mid - 1] - h[0]
        norm = np.linalg.norm(delta)
        if norm:
            probe = delta / norm
    if probe is not None:
        probe = to_numpy_f64(probe)
        if probe.ndim not in (1, 2) or probe.shape[0] != h.shape[1] or not probe.any():
            raise ValueError("Expected a nonzero [d] or [d,k] probe")

    def trace(states):
        g = states if probe is None else (states @ probe).reshape(len(states), -1)
        anchor = g[len(h) // 4 : 3 * len(h) // 8].mean(axis=0)
        edges = np.sum(np.diff(g, axis=0) ** 2, axis=1)
        return np.sum((g[1:] - anchor) ** 2, axis=1) + np.maximum.accumulate(edges)

    c = trace(h)
    if baseline is None:
        reference = c[: mid - 1].max()
    else:
        clean = to_numpy_f64(baseline)
        if clean.shape != h.shape:
            raise ValueError("Baseline must match trajectory shape")
        reference = trace(clean).max()
    peak = float(c[mid - 1 :].max())
    limit = max(float(threshold * reference), 1e-6)
    return {
        "late_energy": peak,
        "reference_energy": float(reference),
        "ratio": peak / float(reference) if reference else None,
        "threshold": limit,
        "alarm": peak > limit,
    }


class KVStateMVCC:
    """Single-writer nested savepoints over named KV/hidden tensors.

    Snapshots and forks share immutable tensor storage. Reads never expose it;
    writes replace only the specified entries. Commit closes the newest savepoint.
    """

    def __init__(self, state: Mapping[str, Tensor]):
        self._state: dict[str, Tensor] = {}
        self._versions: dict[int, dict[str, Tensor]] = {}
        self._next = 0
        for name, value in state.items():
            self.write(name, value)

    def read(self, name: str) -> Tensor:
        return self._state[name].clone()

    def write(self, name: str, value: Tensor) -> None:
        self._state[name] = value.detach().clone()

    def fork(self) -> KVStateMVCC:
        branch = KVStateMVCC({})
        branch._state = self._state.copy()
        return branch

    def snapshot(self) -> int:
        self._next += 1
        self._versions[self._next] = self._state.copy()
        return self._next

    def commit(self, version: int) -> None:
        if not self._versions or version != next(reversed(self._versions)):
            raise ValueError("Can only commit the latest open snapshot")
        del self._versions[version]

    def rollback(self, version: int) -> None:
        if version not in self._versions:
            raise ValueError("Unknown or closed snapshot")
        self._state = self._versions[version]
        while self._versions and next(reversed(self._versions)) >= version:
            self._versions.popitem()
