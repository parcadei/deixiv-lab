"""Architecture-independent activation capture and differentiable readout audits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor, nn

from glassbrain._math import (
    fit_ridge_classifier,
    predict_ridge_classifier,
    stratified_split,
    to_numpy_f64,
    to_numpy_int64,
)
from glassbrain.certificate import AirworthinessThresholds, audit_model_handle
from glassbrain.hf_adapter import ModelHandle, _extract_hidden_tensor
from glassbrain.leak import _balanced_accuracy, _train_eval_mlp


@runtime_checkable
class ArchitectureAdapter(Protocol):
    readout_fn: Callable[[Tensor], Tensor] | None

    def extract(self, inputs: Any) -> tuple[Tensor, Any]:
        """Return representation rows [N,d] and unmodified model outputs."""
        ...


def _rows(h: Tensor) -> Tensor:
    if h.ndim < 2 or not h.numel():
        raise ValueError("Expected nonempty activations [..., d]")
    return h.reshape(-1, h.shape[-1])


class GenericModuleAdapter:
    """Hook the final invocation. forward_fn(model, inputs) handles custom signatures.

    readout_fn maps independent representation rows to logits, not model inputs.
    Use select_fn for structured layer outputs or nonstandard feature axes.
    """

    def __init__(
        self,
        model: nn.Module,
        layer: nn.Module | None = None,
        forward_fn: Callable[[nn.Module, Any], Any] | None = None,
        readout_fn: Callable[[Tensor], Tensor] | None = None,
        *,
        select_fn: Callable[[Any], Tensor] = _extract_hidden_tensor,
    ):
        self.model = model
        self.layer = model if layer is None else layer
        self.forward_fn = forward_fn
        self.readout_fn = readout_fn
        self.select_fn = select_fn

    def _select(self, output: Any) -> Tensor:
        return _rows(self.select_fn(output))

    @torch.no_grad()
    def extract(self, inputs: Any) -> tuple[Tensor, Any]:
        hidden = None

        def capture(module, args, output):
            nonlocal hidden
            hidden = self._select(output).detach().clone()

        hook = self.layer.register_forward_hook(capture)
        try:
            if self.forward_fn is not None:
                outputs = self.forward_fn(self.model, inputs)
            elif isinstance(inputs, tuple):
                outputs = self.model(*inputs)
            elif isinstance(inputs, dict):
                outputs = self.model(**inputs)
            else:
                outputs = self.model(inputs)
        finally:
            hook.remove()
        if hidden is None:
            raise RuntimeError("Target layer was not called")
        return hidden, outputs


class VisionPatchAdapter(GenericModuleAdapter):
    """Flatten [B,P,d] tokens or [B,d,H,W] feature maps in raster order."""

    def _select(self, output: Any) -> Tensor:
        h = self.select_fn(output)
        return _rows(h.movedim(1, -1) if h.ndim == 4 else h)

    def extract(self, inputs: Any, timestep: Tensor | None = None) -> tuple[Tensor, Any]:
        return super().extract(inputs if timestep is None else (inputs, timestep))


class RecurrentStateAdapter(GenericModuleAdapter):
    """Expose every step, in batch-major then time-major order."""

    def _select(self, output: Any) -> Tensor:
        h = self.select_fn(output)
        if h.ndim != 3:
            raise ValueError("Expected recurrent states [B,T,d]")
        return _rows(h)


class GraphNodeAdapter(GenericModuleAdapter):
    """One row per graph node. Accept (X, adjacency) or separate arguments."""

    def extract(self, inputs: Any, adj: Tensor | None = None) -> tuple[Tensor, Any]:
        return super().extract(inputs if adj is None else (inputs, adj))


class CustomArchAdapter:
    """Use a callable returning [N,d] without installing any hooks."""

    def __init__(
        self,
        forward_fn: Callable[[Any], Tensor],
        readout_fn: Callable[[Tensor], Tensor] | None = None,
    ):
        self.forward_fn = forward_fn
        self.readout_fn = readout_fn

    @torch.no_grad()
    def extract(self, inputs: Any) -> tuple[Tensor, Tensor]:
        out = self.forward_fn(inputs)
        return _rows(out).detach().clone(), out


class ProjectorSeamAdapter(GenericModuleAdapter):
    """Compare both sides of the same projector call on an identical held-out split."""

    def compare(
        self, inputs: Any, labels: Tensor, *, seed: int = 42, mlp_epochs: int = 120
    ) -> dict[str, dict[str, float]]:
        before = None

        def capture(module, args):
            nonlocal before
            before = _rows(args[0]).detach().clone()

        hook = self.layer.register_forward_pre_hook(capture)
        try:
            after, _ = self.extract(inputs)
        finally:
            hook.remove()
        y = to_numpy_int64(labels)
        classes, indices = np.unique(y, return_inverse=True)
        train, test = stratified_split(y, seed=seed)

        def probe(h):
            x = to_numpy_f64(h)
            if len(x) != len(y):
                raise ValueError("Supply one label per aligned projector row")
            w, b = fit_ridge_classifier(x[train], y[train], classes)
            pred = predict_ridge_classifier(x[test], w, b, classes)
            return {
                "linear_accuracy": _balanced_accuracy(y[test], pred, classes),
                "nonlinear_accuracy": _train_eval_mlp(
                    x[train],
                    indices[train],
                    x[test],
                    indices[test],
                    len(classes),
                    epochs=mlp_epochs,
                    seed=seed,
                ),
            }

        return {"pre": probe(before), "post": probe(after)}


class _Readout(nn.Module):
    """Expose the measured representation as a one-position patch point."""

    def __init__(self, fn: Callable[[Tensor], Tensor], pos: int, neg: int):
        super().__init__()
        self.point = nn.Identity()
        self.fn = fn
        self.pos, self.neg = pos, neg

    def forward(self, h: Tensor) -> Tensor:
        z = self.fn(self.point(h[:, None, :])[:, 0])
        if (
            z.ndim != 2
            or len(z) != len(h)
            or not 0 <= min(self.pos, self.neg) <= max(self.pos, self.neg) < z.shape[1]
            or self.pos == self.neg
        ):
            raise ValueError("Expected readout [N,C] with distinct valid contrast indices")
        return z[:, None, :]


def audit_module(
    adapter: ArchitectureAdapter,
    inputs: Any,
    labels: Tensor,
    control_inputs: Any = None,
    *,
    model_id: str | None = None,
    pos_id: int = 1,
    neg_id: int = 0,
    seed: int = 42,
    thresholds: AirworthinessThresholds | None = None,
    sae_epochs: int = 100,
    mlp_epochs: int = 120,
) -> dict[str, Any]:
    """Run all five axes on a representation and its supplied differentiable head."""
    if adapter.readout_fn is None:
        raise ValueError("Supply a differentiable readout_fn(H) -> [N,C] for interventions")
    h, _ = adapter.extract(inputs)
    control = h if control_inputs is None else adapter.extract(control_inputs)[0]
    y = torch.as_tensor(labels, device=h.device)
    if y.shape != (len(h),) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Supply one binary contrast label per activation row")
    if not h.is_floating_point() or control.shape[1:] != h.shape[1:]:
        raise ValueError("Expected floating-point activations of matching width")
    head = _Readout(adapter.readout_fn, pos_id, neg_id)
    kind = type(adapter).__name__
    handle = ModelHandle(
        model_id=model_id or kind,
        model_kind=kind,
        model=head,
        layers=[head.point],
        layer_prefix="readout.input",
        input_ids=h,
        attention_mask=None,
        labels=y,
        control_ids=control,
        control_mask=None,
        pos_token_id=pos_id,
        neg_token_id=neg_id,
        device=str(h.device),
    )
    return audit_model_handle(
        handle, seed=seed, thresholds=thresholds, sae_epochs=sae_epochs, mlp_epochs=mlp_epochs
    )
