"""OP-6B one-pass activation-coupled fragility scanner (FragilityScanV1).

Measures layer fragility in a single forward pass plus one Rademacher Fisher
pullback backward pass using zero trial edits, emitting a deterministically
sealed ``FragilityScanV1`` JSON receipt.

Includes verified production guards:
  - Left-padding safe token shift mask: ``attn_mask[:, :-1] & attn_mask[:, 1:]``
  - Across-example centering guard: refuses singleton micro-batches (``bsz < 2``)
    unless an explicit cross-prompt ``global_center`` vector is supplied
  - Depth-controlled partial Spearman (``partial_rho``) advisory alongside raw
    marginal Spearman when ``hc_lanes > 1`` (multi-lane hyper-connection models)
  - Optional 1-D ``[B]`` or 2-D ``[B, T]`` ``outcome_mask`` calibration support
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from glassbrain._math import (
    canonical_json_bytes,
    round_canonical,
    sha256_hex,
    to_numpy_f64,
)
from glassbrain.demo_model import build_demo_model_and_suite
from glassbrain.hf_adapter import (
    ModelHandle,
    _extract_hidden_tensor,
    build_forward_kwargs,
    discover_decoder_layers,
    extract_logits,
    load_hf_model_handle,
    resolve_device,
)

SCAN_SCHEMA_VERSION = "FragilityScanV1"
SCAN_GLASSBRAIN_VERSION = "0.4.0"

LOG_FLOOR_EPS = 1e-12
NORM_EPS = 1e-12

# Provenance digest of the sealed 11-model OP-6B LOAO receipt supplying the
# frozen zero-shot Tier2_CalibSens2 Ridge weights below.
OP6B_SOURCE_CANONICAL_SHA256 = (
    "6213edff761e66be6eba43e4d3d646700ac80ba972e5dc6d2bb0c2f95cfca72d"
)

# Frozen OP-6B Tier2_CalibSens2 Ridge weights (within-model z-scored features).
FROZEN_OP6B_TIER2_WEIGHTS: dict[str, dict[str, float]] = {
    "log_kl_rank1": {
        "downstream_sens": 0.62970054,
        "coupled_product": -0.09683636,
    },
    "log_kl_op6f": {
        "downstream_sens": 0.69726786,
        "coupled_product": -0.02911242,
    },
    "log_rel_drift_rank1": {
        "downstream_sens": 0.72533951,
        "coupled_product": -0.11735826,
    },
}

VALID_OBJECTIVES = ("fisher", "shifted_fisher")


def _require(condition: bool, message: str) -> None:
    """Fail-closed invariant check that remains active under ``python -O``."""
    if not condition:
        raise ValueError(message)


def _validate_binary_mask(mask: torch.Tensor, name: str) -> torch.Tensor:
    """Validate that a mask tensor contains strictly boolean or ``{0, 1}`` entries."""
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point() or mask.is_complex():
        raise ValueError(f"{name} must be boolean or integer {{0, 1}}, got dtype {mask.dtype}.")
    uniq = torch.unique(mask.detach())
    bad = uniq[(uniq != 0) & (uniq != 1)]
    if bad.numel() > 0:
        raise ValueError(f"{name} must contain only 0 and 1 values.")
    return mask.to(dtype=torch.bool)


def compute_shift_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute left-padding safe token shift mask ``attn_mask[:, :-1] & attn_mask[:, 1:]``.

    Strictly masks both pad-to-pad and pad-to-first-real token transitions so
    next-token calibration objectives never leak across padding boundaries.
    """
    _require(
        isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2,
        f"attention_mask must be a 2-D tensor, got {type(attention_mask).__name__}.",
    )
    _require(
        int(attention_mask.shape[1]) >= 2,
        f"compute_shift_mask requires seq_len >= 2, got {int(attention_mask.shape[1])}.",
    )
    attn_mask = _validate_binary_mask(attention_mask, "attention_mask")
    return attn_mask[:, :-1] & attn_mask[:, 1:]


def check_centering_batch_size(
    n_active: int,
    *,
    global_center: np.ndarray | torch.Tensor | None = None,
) -> str:
    """Enforce across-example centering guard so singleton batches never zero ``y_cent``."""
    _require(n_active >= 1, "Calibration batch has 0 active examples after masking.")
    if global_center is not None:
        return "global"
    if n_active < 2:
        raise ValueError(
            "Across-example centering requires bsz >= 2 active examples (got "
            f"{n_active}) unless an explicit global_center is provided; refusing to "
            "zero y_cent on a singleton micro-batch."
        )
    return "batch"


def detect_hc_lanes(model: nn.Module) -> int:
    """Detect hyper-connection residual lane count from model config (defaults to 1)."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for candidate in (text_cfg, cfg):
        if candidate is None:
            continue
        for attr in ("hc_count", "hc_mult", "hc_lanes"):
            val = getattr(candidate, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                return val
    return 1


def _collapse_primary_residual(primary: torch.Tensor) -> torch.Tensor:
    """Collapse ``[B, T, H]`` or 4-D hyper-connection ``[B, T, C, H]`` tensor to ``[B, T, H]``."""
    if primary.ndim == 3:
        return primary
    if primary.ndim == 4:
        return primary.mean(dim=-2)
    raise ValueError(f"Unsupported layer activation rank: {primary.ndim} (expected 3 or 4).")


def _combine_token_mask(
    attention_mask: torch.Tensor,
    outcome_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Combine 2-D ``attention_mask`` with optional 1-D ``[B]`` or 2-D ``[B, T]`` outcome mask."""
    attn_bool = _validate_binary_mask(attention_mask, "attention_mask")
    if outcome_mask is None:
        return attn_bool
    out_bool = _validate_binary_mask(outcome_mask, "outcome_mask").to(device=attn_bool.device)
    if out_bool.ndim == 1:
        _require(
            out_bool.shape[0] == attn_bool.shape[0],
            f"1-D outcome_mask length {out_bool.shape[0]} != batch size {attn_bool.shape[0]}.",
        )
        return attn_bool & out_bool[:, None]
    if out_bool.ndim == 2:
        _require(
            tuple(out_bool.shape) == tuple(attn_bool.shape),
            f"2-D outcome_mask shape {tuple(out_bool.shape)} != {tuple(attn_bool.shape)}.",
        )
        return attn_bool & out_bool
    raise ValueError(f"outcome_mask must be 1-D [B] or 2-D [B, T], got ndim={out_bool.ndim}.")


def _last_valid_token_indices(attention_mask_bool: torch.Tensor) -> torch.Tensor:
    """Return the index of the last valid (True) token per row for left- or right-padding."""
    _require(attention_mask_bool.ndim == 2, "attention_mask_bool must be 2-D.")
    seq_len = int(attention_mask_bool.shape[1])
    positions = torch.arange(seq_len, device=attention_mask_bool.device, dtype=torch.long)
    masked_pos = torch.where(
        attention_mask_bool,
        positions.unsqueeze(0).expand_as(attention_mask_bool),
        torch.full_like(attention_mask_bool, -1, dtype=torch.long),
    )
    return masked_pos.max(dim=1).values


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based fractional ranks with exact midranks for tied values."""
    arr = to_numpy_f64(values).reshape(-1)
    n = int(arr.size)
    _require(n >= 1, "average_ranks requires a non-empty 1-D array.")
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    idx = 0
    while idx < n:
        end = idx
        while end + 1 < n and arr[order[end + 1]] == arr[order[idx]]:
            end += 1
        mid = 0.5 * (float(idx) + float(end)) + 1.0
        ranks[order[idx : end + 1]] = mid
        idx = end + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact Pearson product-moment correlation in float64."""
    xa = to_numpy_f64(x).reshape(-1)
    ya = to_numpy_f64(y).reshape(-1)
    _require(xa.size == ya.size and xa.size >= 2, "pearson_r requires equal length >= 2.")
    dx = xa - float(np.mean(xa))
    dy = ya - float(np.mean(ya))
    denom = float(math.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy))))
    if denom <= NORM_EPS:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(dx, dy) / denom))))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact Spearman rank correlation using fractional midranks."""
    xa = to_numpy_f64(x).reshape(-1)
    ya = to_numpy_f64(y).reshape(-1)
    _require(xa.size == ya.size and xa.size >= 2, "spearman_rho requires equal length >= 2.")
    return pearson_r(average_ranks(xa), average_ranks(ya))


def partial_spearman_rho(
    x: np.ndarray,
    y: np.ndarray,
    covariates: np.ndarray,
) -> float:
    """Compute rank-based partial Spearman correlation controlling for depth covariates."""
    rx = average_ranks(x)
    ry = average_ranks(y)
    cov = to_numpy_f64(covariates)
    if cov.ndim == 1:
        cov = cov[:, None]
    _require(cov.shape[0] == rx.size, "Row count mismatch between inputs and covariates.")
    rcov = np.column_stack([average_ranks(cov[:, col]) for col in range(cov.shape[1])])
    design = np.concatenate([np.ones((rx.size, 1), dtype=np.float64), rcov], axis=1)
    beta_x, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    res_x = rx - design @ beta_x
    res_y = ry - design @ beta_y
    if (
        float(np.linalg.norm(res_x)) <= 1e-9 * max(float(np.linalg.norm(rx)), 1.0)
        or float(np.linalg.norm(res_y)) <= 1e-9 * max(float(np.linalg.norm(ry)), 1.0)
    ):
        return 0.0
    return pearson_r(res_x, res_y)


def zscore_1d(values: np.ndarray) -> np.ndarray:
    """Standardize a 1-D array to zero mean and unit std (returns zeros if constant)."""
    arr = to_numpy_f64(values).reshape(-1)
    _require(arr.size >= 1, "zscore_1d requires a non-empty array.")
    std = float(np.std(arr))
    if std <= NORM_EPS:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def predict_frozen_op6b_scores(
    downstream_sens: np.ndarray,
    coupled_product: np.ndarray,
    target_key: str = "log_kl_rank1",
) -> np.ndarray:
    """Apply frozen OP-6B Tier2_CalibSens2 weights zero-shot to within-model z-scored features."""
    _require(target_key in FROZEN_OP6B_TIER2_WEIGHTS, f"Unknown target_key: {target_key!r}.")
    ds_z = zscore_1d(downstream_sens)
    cp_z = zscore_1d(coupled_product)
    _require(ds_z.size == cp_z.size, "Feature vectors must share length.")
    weights = FROZEN_OP6B_TIER2_WEIGHTS[target_key]
    return weights["downstream_sens"] * ds_z + weights["coupled_product"] * cp_z


def build_partial_rho_advisory(
    *,
    hc_lanes: int,
    downstream_sens: np.ndarray,
    rel_depth: np.ndarray,
    boundary_depth: np.ndarray,
    predicted_scores: np.ndarray,
    reference_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build depth-controlled partial Spearman advisory alongside marginal Spearman."""
    _require(isinstance(hc_lanes, int) and hc_lanes >= 1, f"hc_lanes must be >= 1, got {hc_lanes}.")
    n_layers = int(downstream_sens.size)
    if n_layers >= 2:
        depth_rho = spearman_rho(downstream_sens, rel_depth)
        ds_z = zscore_1d(downstream_sens)
        du = rel_depth - float(np.mean(rel_depth))
        denom = float(np.dot(du, du))
        depth_slope = float(np.dot(ds_z, du) / denom) if denom > NORM_EPS else 0.0
    else:
        depth_rho = 0.0
        depth_slope = 0.0

    recommended = hc_lanes > 1
    reason = (
        f"Multi-lane hyper-connection model (hc_lanes={hc_lanes} > 1) can compress marginal "
        "depth slope and exhibit Simpson depth inversion; report partial_rho alongside marginal rho."
        if recommended
        else "Single-lane residual stream (hc_lanes=1); marginal and partial rho both valid."
    )

    advisory: dict[str, Any] = {
        "hc_lanes": int(hc_lanes),
        "recommended": recommended,
        "reason": reason,
        "downstream_sens_depth_rho": depth_rho,
        "downstream_sens_depth_slope": depth_slope,
        "marginal_spearman_rho": None,
        "partial_spearman_rho_ctrl_depth": None,
        "simpson_depth_inversion_detected": False,
    }

    if reference_scores is not None:
        ref = to_numpy_f64(reference_scores).reshape(-1)
        _require(
            ref.size == n_layers,
            f"reference_scores length {ref.size} != num_layers {n_layers}.",
        )
        if n_layers >= 3:
            marg_rho = spearman_rho(predicted_scores, ref)
            covs = np.column_stack([rel_depth, boundary_depth])
            part_rho = partial_spearman_rho(predicted_scores, ref, covs)
            inversion = (marg_rho < 0.0 < part_rho) or (part_rho < 0.0 < marg_rho)
            advisory["marginal_spearman_rho"] = marg_rho
            advisory["partial_spearman_rho_ctrl_depth"] = part_rho
            advisory["simpson_depth_inversion_detected"] = bool(inversion)
        elif n_layers == 2:
            advisory["marginal_spearman_rho"] = spearman_rho(predicted_scores, ref)

    return advisory


def _generate_rademacher_signs(
    shape: tuple[int, ...],
    k_draws: int,
    seed: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Generate K deterministic {-1, +1} Rademacher tensors reproducible across backends."""
    _require(k_draws >= 1, "k_draws must be >= 1.")
    out: list[torch.Tensor] = []
    for k_idx in range(k_draws):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + k_idx)
        rad = torch.randint(0, 2, shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        out.append(rad.to(device=device))
    return out


def _replace_hidden_tensor(output: Any, replacement: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return replacement
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return (replacement,) + output[1:]
    raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}.")


def _extract_input_tensor(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
        return kwargs["hidden_states"]
    for item in args:
        if isinstance(item, torch.Tensor):
            return item
    raise TypeError("Decoder layer forward did not receive a Tensor hidden state input.")


def canonical_scan_sha256(receipt: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest over a ``FragilityScanV1`` receipt excluding digest field."""
    payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    return sha256_hex(payload)


def scan_layers(
    model: nn.Module,
    layers: Sequence[nn.Module],
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    outcome_mask: torch.Tensor | None = None,
    k_draws: int = 4,
    seed: int = 42,
    objective: str = "fisher",
    global_center: np.ndarray | torch.Tensor | None = None,
    hc_lanes: int | None = None,
    reference_scores: Sequence[float] | np.ndarray | None = None,
    model_id: str = "custom-model",
    layer_prefix: str = "layers",
    device: str | None = None,
) -> dict[str, Any]:
    """Run one-pass OP-6B activation-coupled fragility scan on a PyTorch model.

    Performs one ``no_grad`` forward pass to capture clean layer boundaries and
    one autograd forward pass with ``K`` Rademacher Fisher pullback draws (zero
    trial layer edits and zero model weight gradient accumulation).
    """
    _require(len(layers) >= 1, "layers must be non-empty.")
    _require(k_draws >= 1, f"k_draws must be >= 1, got {k_draws}.")
    _require(
        objective in VALID_OBJECTIVES,
        f"objective must be one of {VALID_OBJECTIVES}, got {objective!r}.",
    )
    _require(input_ids.ndim == 2, f"input_ids must be 2-D [B, T], got shape {tuple(input_ids.shape)}.")

    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    ids_dev = input_ids.to(device=target_device, dtype=torch.long)
    bsz, seq_len = int(ids_dev.shape[0]), int(ids_dev.shape[1])

    has_attention_mask = attention_mask is not None
    if attention_mask is None:
        attn_dev = torch.ones((bsz, seq_len), dtype=torch.long, device=target_device)
    else:
        _require(
            tuple(attention_mask.shape) == (bsz, seq_len),
            f"attention_mask shape {tuple(attention_mask.shape)} != input_ids {(bsz, seq_len)}.",
        )
        attn_dev = attention_mask.to(device=target_device)

    attn_bool = _validate_binary_mask(attn_dev, "attention_mask")
    tok_mask_bool = _combine_token_mask(attn_bool, outcome_mask)
    active_example_mask = tok_mask_bool.sum(dim=1) > 0
    n_active = int(active_example_mask.sum().item())
    centering_mode = check_centering_batch_size(n_active, global_center=global_center)

    shift_mask_bool: torch.Tensor | None = None
    eff_shift_mask: torch.Tensor | None = None
    shift_valid_tokens = 0
    if seq_len >= 2:
        shift_mask_bool = compute_shift_mask(attn_bool)
        if outcome_mask is not None:
            out_bool = _validate_binary_mask(outcome_mask, "outcome_mask").to(device=target_device)
            if out_bool.ndim == 1:
                eff_shift_mask = shift_mask_bool & out_bool[:, None]
            else:
                eff_shift_mask = shift_mask_bool & out_bool[:, 1:]
        else:
            eff_shift_mask = shift_mask_bool
        shift_valid_tokens = int(eff_shift_mask.sum().item())

    if objective == "shifted_fisher":
        _require(seq_len >= 2 and eff_shift_mask is not None, "shifted_fisher requires seq_len >= 2.")
        _require(shift_valid_tokens >= 1, "shifted_fisher has 0 valid shifted tokens after masking.")

    resolved_hc_lanes = detect_hc_lanes(model) if hc_lanes is None else int(hc_lanes)
    _require(resolved_hc_lanes >= 1, f"hc_lanes must be >= 1, got {resolved_hc_lanes}.")

    n_layers = len(layers)
    clean_in: list[torch.Tensor | None] = [None] * n_layers
    clean_out: list[torch.Tensor | None] = [None] * n_layers

    # Pass 1: clean forward pass capturing detached inter-layer boundaries.
    was_training = model.training
    fwd_handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        model.eval()
        for l_idx, layer in enumerate(layers):
            def _make_clean_hook(idx: int):
                def _hook(
                    _mod: nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                    out: Any,
                ) -> None:
                    h_in = _extract_input_tensor(args, kwargs)
                    h_out = _extract_hidden_tensor(out)
                    clean_in[idx] = h_in.detach().clone()
                    clean_out[idx] = h_out.detach().clone()

                return _hook

            fwd_handles.append(layer.register_forward_hook(_make_clean_hook(l_idx), with_kwargs=True))

        with torch.no_grad():
            fwd_kwargs = build_forward_kwargs(
                model, ids_dev, attn_bool.long() if has_attention_mask else None
            )
            model(**fwd_kwargs)
    finally:
        for handle in fwd_handles:
            handle.remove()
        if was_training:
            model.train()

    for l_idx in range(n_layers):
        _require(
            clean_in[l_idx] is not None and clean_out[l_idx] is not None,
            f"Forward hook failed to capture activations at layer {l_idx}.",
        )

    # Pass 2: single autograd forward + K Rademacher Fisher pullback VJPs (no weight grads).
    deltas: list[torch.Tensor] = []
    for l_idx in range(n_layers):
        c_out = clean_out[l_idx]
        assert c_out is not None
        deltas.append(
            torch.zeros(
                c_out.shape,
                dtype=torch.float32,
                device=c_out.device,
                requires_grad=True,
            )
        )

    bwd_handles: list[torch.utils.hooks.RemovableHandle] = []
    fisher_grads_by_layer: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    try:
        model.eval()
        for l_idx, layer in enumerate(layers):
            def _make_delta_hook(idx: int):
                def _hook(_mod: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
                    h = _extract_hidden_tensor(out)
                    patched = h + deltas[idx].to(device=h.device, dtype=h.dtype)
                    return _replace_hidden_tensor(out, patched)

                return _hook

            bwd_handles.append(layer.register_forward_hook(_make_delta_hook(l_idx)))

        with torch.enable_grad():
            fwd_kwargs = build_forward_kwargs(
                model, ids_dev, attn_bool.long() if has_attention_mask else None
            )
            outputs = model(**fwd_kwargs)
            logits = extract_logits(outputs)

            if objective == "fisher":
                last_pos = _last_valid_token_indices(attn_bool)
                active_idx = torch.nonzero(active_example_mask, as_tuple=False).squeeze(-1)
                sel_logits = logits[active_idx, last_pos[active_idx], :].float()
            else:
                assert eff_shift_mask is not None
                sel_logits = logits[:, :-1, :].float()[eff_shift_mask]

            log_p = F.log_softmax(sel_logits, dim=-1)
            probs = torch.exp(log_p)
            sqrt_p = torch.sqrt(probs.detach().clamp(min=0.0))
            rad_list = _generate_rademacher_signs(
                tuple(sel_logits.shape),
                k_draws=k_draws,
                seed=seed,
                device=sel_logits.device,
            )

            for k_idx in range(k_draws):
                obj = (sqrt_p * rad_list[k_idx] * log_p).sum()
                grads = torch.autograd.grad(
                    outputs=obj,
                    inputs=deltas,
                    retain_graph=(k_idx < k_draws - 1),
                    allow_unused=True,
                )
                for l_idx in range(n_layers):
                    g_val = grads[l_idx]
                    fisher_grads_by_layer[l_idx].append(
                        torch.zeros_like(deltas[l_idx]) if g_val is None else g_val.detach()
                    )
    finally:
        for handle in bwd_handles:
            handle.remove()
        if was_training:
            model.train()

    # Assemble per-layer fragility metrics in float64 on CPU for deterministic sealing.
    global_center_np: np.ndarray | None = None
    if global_center is not None:
        global_center_np = to_numpy_f64(global_center).reshape(-1)

    tok_mask_f_cpu = tok_mask_bool.detach().to("cpu", dtype=torch.float64).unsqueeze(-1).numpy()
    active_np = active_example_mask.detach().to("cpu").numpy()
    valid_tok_count = max(float(np.sum(tok_mask_f_cpu[active_np])), 1.0)

    raw_rows: list[dict[str, float]] = []
    for l_idx in range(n_layers):
        c_in = clean_in[l_idx]
        c_out = clean_out[l_idx]
        assert c_in is not None and c_out is not None

        h_in_np = _collapse_primary_residual(c_in).detach().to("cpu", dtype=torch.float64).numpy()
        h_out_np = _collapse_primary_residual(c_out).detach().to("cpu", dtype=torch.float64).numpy()
        dh_np = h_out_np - h_in_np

        dh_masked = dh_np * tok_mask_f_cpu
        h_out_masked = h_out_np * tok_mask_f_cpu

        dh_frob = float(np.linalg.norm(dh_masked[active_np]))
        h_out_frob = float(np.linalg.norm(h_out_masked[active_np]))
        branch_res_ratio = float(math.log(dh_frob / (h_out_frob + LOG_FLOOR_EPS) + LOG_FLOOR_EPS))
        dh_rms_sq = float(np.sum(dh_masked[active_np] ** 2) / valid_tok_count)

        denom_rows = np.maximum(np.sum(tok_mask_f_cpu[active_np], axis=1), 1.0)
        y_mean = np.sum(h_out_masked[active_np], axis=1) / denom_rows
        mean_row_h = float(np.mean(np.linalg.norm(y_mean, axis=1)))

        if global_center_np is not None:
            _require(
                global_center_np.shape[0] == y_mean.shape[1],
                f"global_center dim {global_center_np.shape[0]} != hidden_size {y_mean.shape[1]}.",
            )
            y_cent = y_mean - global_center_np[None, :]
        else:
            y_cent = y_mean - np.mean(y_mean, axis=0, keepdims=True)
        y_cent_norm = max(float(np.linalg.norm(y_cent)), LOG_FLOOR_EPS)

        g_act_sq_draws: list[float] = []
        exact_kl_draws: list[float] = []
        for k_idx in range(k_draws):
            g_np = (
                _collapse_primary_residual(fisher_grads_by_layer[l_idx][k_idx])
                .detach()
                .to("cpu", dtype=torch.float64)
                .numpy()
            )
            g_masked = g_np * tok_mask_f_cpu
            g_row = np.sum(g_masked[active_np], axis=1)
            g_proj = g_row @ y_cent.T
            g_act = float(np.linalg.norm(g_proj) / y_cent_norm)
            g_act_sq_draws.append(g_act * g_act)

            inner_per_row = np.sum(g_masked[active_np] * dh_masked[active_np], axis=(1, 2))
            kl_draw = float(np.sum(inner_per_row * inner_per_row) / (2.0 * float(n_active)))
            exact_kl_draws.append(kl_draw)

        g_act_sq_k1 = g_act_sq_draws[0]
        g_act_sq_mean = float(np.mean(g_act_sq_draws))
        ds_k1 = float(math.log(math.sqrt(max(g_act_sq_k1, 0.0)) * mean_row_h + LOG_FLOOR_EPS))
        ds_k = float(math.log(math.sqrt(max(g_act_sq_mean, 0.0)) * mean_row_h + LOG_FLOOR_EPS))

        row_metrics = {
            "branch_res_ratio": branch_res_ratio,
            "g_act_rms_sq_k1": g_act_sq_k1,
            "g_act_rms_sq": g_act_sq_mean,
            "downstream_sens_k1": ds_k1,
            "downstream_sens": ds_k,
            "coupled_product_k1": branch_res_ratio + ds_k1,
            "coupled_product": branch_res_ratio + ds_k,
            "op6b_kkt_scalar_k1": g_act_sq_k1 * dh_rms_sq,
            "op6b_kkt_scalar": g_act_sq_mean * dh_rms_sq,
            "op6b_exact_kl_k1": exact_kl_draws[0],
            "op6b_exact_kl": float(np.mean(exact_kl_draws)),
        }
        for mk, mv in row_metrics.items():
            if not math.isfinite(mv):
                raise ValueError(f"Non-finite scan metric {mk} at layer {l_idx}: {mv!r}.")
        raw_rows.append(row_metrics)

    ds_arr = np.asarray([r["downstream_sens"] for r in raw_rows], dtype=np.float64)
    cp_arr = np.asarray([r["coupled_product"] for r in raw_rows], dtype=np.float64)
    ds_k1_arr = np.asarray([r["downstream_sens_k1"] for r in raw_rows], dtype=np.float64)
    cp_k1_arr = np.asarray([r["coupled_product_k1"] for r in raw_rows], dtype=np.float64)

    pred_r1 = predict_frozen_op6b_scores(ds_arr, cp_arr, "log_kl_rank1")
    pred_r1_k1 = predict_frozen_op6b_scores(ds_k1_arr, cp_k1_arr, "log_kl_rank1")
    pred_op = predict_frozen_op6b_scores(ds_arr, cp_arr, "log_kl_op6f")
    pred_dr = predict_frozen_op6b_scores(ds_arr, cp_arr, "log_rel_drift_rank1")

    rel_depths = np.asarray(
        [float(i) / float(max(n_layers - 1, 1)) for i in range(n_layers)],
        dtype=np.float64,
    )
    boundary_depths = np.asarray(
        [
            float(min(i, n_layers - 1 - i)) / float(max((n_layers - 1) / 2.0, 1.0))
            for i in range(n_layers)
        ],
        dtype=np.float64,
    )

    per_layer: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        entry: dict[str, Any] = {
            "layer_index": int(l_idx),
            "layer_name": f"{layer_prefix}.{l_idx}",
            "rel_depth": float(rel_depths[l_idx]),
            "boundary_depth": float(boundary_depths[l_idx]),
            "pred_fragility_rank1": float(pred_r1[l_idx]),
            "pred_fragility_rank1_k1": float(pred_r1_k1[l_idx]),
            "pred_fragility_op6f": float(pred_op[l_idx]),
            "pred_fragility_drift": float(pred_dr[l_idx]),
        }
        entry.update(raw_rows[l_idx])
        per_layer.append(entry)

    ranking = [int(i) for i in np.argsort(-pred_r1, kind="mergesort").tolist()]
    advisory = build_partial_rho_advisory(
        hc_lanes=resolved_hc_lanes,
        downstream_sens=ds_arr,
        rel_depth=rel_depths,
        boundary_depth=boundary_depths,
        predicted_scores=pred_r1,
        reference_scores=np.asarray(reference_scores, dtype=np.float64)
        if reference_scores is not None
        else None,
    )

    receipt: dict[str, Any] = {
        "schema_version": SCAN_SCHEMA_VERSION,
        "glassbrain_version": SCAN_GLASSBRAIN_VERSION,
        "op6b_source_sha256": OP6B_SOURCE_CANONICAL_SHA256,
        "model_id": model_id,
        "layer_prefix": layer_prefix,
        "num_layers": int(n_layers),
        "device": str(target_device),
        "seed": int(seed),
        "k_draws": int(k_draws),
        "objective": objective,
        "hc_lanes": int(resolved_hc_lanes),
        "guards": {
            "shift_mask_applied": bool(objective == "shifted_fisher"),
            "shift_valid_tokens": int(shift_valid_tokens),
            "active_examples": int(n_active),
            "total_examples": int(bsz),
            "centering_mode": centering_mode,
            "outcome_mask_applied": bool(outcome_mask is not None),
        },
        "top1_fragile_layer": int(ranking[0]),
        "fragility_ranking_desc": ranking,
        "partial_rho_advisory": advisory,
        "per_layer": per_layer,
    }
    receipt = round_canonical(receipt)
    receipt["canonical_sha256"] = canonical_scan_sha256(receipt)
    return receipt


def scan_model_handle(
    handle: ModelHandle,
    *,
    k_draws: int = 4,
    seed: int = 42,
    objective: str = "fisher",
    outcome_mask: torch.Tensor | None = None,
    global_center: np.ndarray | torch.Tensor | None = None,
    hc_lanes: int | None = None,
    reference_scores: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Run ``scan_layers`` on an already-loaded ``ModelHandle``."""
    return scan_layers(
        handle.model,
        handle.layers,
        handle.input_ids,
        attention_mask=handle.attention_mask,
        outcome_mask=outcome_mask,
        k_draws=k_draws,
        seed=seed,
        objective=objective,
        global_center=global_center,
        hc_lanes=hc_lanes,
        reference_scores=reference_scores,
        model_id=handle.model_id,
        layer_prefix=handle.layer_prefix,
        device=handle.device,
    )


def scan_model(
    model_id: str = "builtin-demo",
    *,
    device: str = "cpu",
    seed: int = 42,
    k_draws: int = 4,
    objective: str = "fisher",
    hc_lanes: int | None = None,
) -> dict[str, Any]:
    """Run one-pass OP-6B fragility scan on ``builtin-demo`` or any HuggingFace CausalLM."""
    resolved_device = resolve_device(device)
    if model_id == "builtin-demo":
        model, suite = build_demo_model_and_suite(seed=seed, device=resolved_device)
        handle = ModelHandle(
            model_id="builtin-demo",
            model_kind="builtin-demo",
            model=model,
            layers=list(model.layers),
            layer_prefix="layers",
            input_ids=suite["control_ids"],
            attention_mask=None,
            labels=suite["labels"],
            control_ids=suite["control_ids"],
            control_mask=None,
            pos_token_id=int(suite["pos_token_id"].item()),
            neg_token_id=int(suite["neg_token_id"].item()),
            device=resolved_device,
        )
    else:
        handle = load_hf_model_handle(model_id, device=resolved_device)
    return scan_model_handle(
        handle,
        k_draws=k_draws,
        seed=seed,
        objective=objective,
        hc_lanes=hc_lanes,
    )


def scan_pytorch_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layers: Sequence[nn.Module] | None = None,
    layer_prefix: str | None = None,
    attention_mask: torch.Tensor | None = None,
    outcome_mask: torch.Tensor | None = None,
    k_draws: int = 4,
    seed: int = 42,
    objective: str = "fisher",
    global_center: np.ndarray | torch.Tensor | None = None,
    hc_lanes: int | None = None,
    reference_scores: Sequence[float] | np.ndarray | None = None,
    model_id: str = "pytorch-model",
) -> dict[str, Any]:
    """Auto-discover decoder layers on any PyTorch module and run ``scan_layers``."""
    if layers is None:
        discovered, prefix = discover_decoder_layers(model)
        layers = discovered
        layer_prefix = prefix if layer_prefix is None else layer_prefix
    return scan_layers(
        model,
        layers,
        input_ids,
        attention_mask=attention_mask,
        outcome_mask=outcome_mask,
        k_draws=k_draws,
        seed=seed,
        objective=objective,
        global_center=global_center,
        hc_lanes=hc_lanes,
        reference_scores=reference_scores,
        model_id=model_id,
        layer_prefix=layer_prefix or "layers",
    )


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def verify_scan_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Offline verifier checking ``FragilityScanV1`` schema, guards, bounds, and SHA-256."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["scan receipt must be a JSON object"]

    required = (
        "schema_version",
        "glassbrain_version",
        "op6b_source_sha256",
        "model_id",
        "layer_prefix",
        "num_layers",
        "device",
        "seed",
        "k_draws",
        "objective",
        "hc_lanes",
        "guards",
        "top1_fragile_layer",
        "fragility_ranking_desc",
        "partial_rho_advisory",
        "per_layer",
        "canonical_sha256",
    )
    for key in required:
        if key not in receipt:
            errors.append(f"missing required key: {key}")
    if errors:
        return False, errors

    if receipt["schema_version"] != SCAN_SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {receipt['schema_version']!r}")
    if receipt["objective"] not in VALID_OBJECTIVES:
        errors.append(f"invalid objective: {receipt['objective']!r}")
    if not isinstance(receipt["k_draws"], int) or receipt["k_draws"] < 1:
        errors.append("k_draws must be an integer >= 1")
    if not isinstance(receipt["hc_lanes"], int) or receipt["hc_lanes"] < 1:
        errors.append("hc_lanes must be an integer >= 1")
    if not isinstance(receipt["num_layers"], int) or receipt["num_layers"] < 1:
        errors.append("num_layers must be an integer >= 1")

    guards = receipt["guards"]
    if not isinstance(guards, dict):
        errors.append("guards must be an object")
    else:
        n_act = guards.get("active_examples")
        cmode = guards.get("centering_mode")
        if cmode not in ("batch", "global"):
            errors.append(f"invalid guards.centering_mode: {cmode!r}")
        if not isinstance(n_act, int) or n_act < 1:
            errors.append("guards.active_examples must be an integer >= 1")
        elif cmode == "batch" and n_act < 2:
            errors.append("guards.active_examples must be >= 2 when centering_mode=='batch'")

    per_layer = receipt["per_layer"]
    if not isinstance(per_layer, list) or len(per_layer) != receipt["num_layers"]:
        errors.append("per_layer length must equal num_layers")
    else:
        for idx, row in enumerate(per_layer):
            if not isinstance(row, dict):
                errors.append(f"per_layer[{idx}] must be an object")
                continue
            for key in (
                "branch_res_ratio",
                "downstream_sens",
                "coupled_product",
                "op6b_kkt_scalar",
                "op6b_exact_kl",
                "pred_fragility_rank1",
            ):
                if not _is_real_number(row.get(key)):
                    errors.append(f"per_layer[{idx}].{key} must be a finite number")
            if _is_real_number(row.get("op6b_kkt_scalar")) and row["op6b_kkt_scalar"] < 0.0:
                errors.append(f"per_layer[{idx}].op6b_kkt_scalar must be >= 0")
            if _is_real_number(row.get("op6b_exact_kl")) and row["op6b_exact_kl"] < 0.0:
                errors.append(f"per_layer[{idx}].op6b_exact_kl must be >= 0")

    adv = receipt["partial_rho_advisory"]
    if not isinstance(adv, dict):
        errors.append("partial_rho_advisory must be an object")
    elif isinstance(receipt["hc_lanes"], int) and receipt["hc_lanes"] > 1:
        if adv.get("recommended") is not True:
            errors.append("partial_rho_advisory.recommended must be true when hc_lanes > 1")

    if errors:
        return False, errors

    import json

    payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    try:
        raw_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if raw_bytes != canonical_json_bytes(payload):
            errors.append("scan receipt contains non-canonical float/zero representation")
    except (TypeError, ValueError) as exc:
        errors.append(f"non-canonical scan receipt payload: {exc}")

    try:
        expected_sha = canonical_scan_sha256(receipt)
        if receipt["canonical_sha256"] != expected_sha:
            errors.append(
                f"canonical_sha256 mismatch: declared={receipt['canonical_sha256']!r} "
                f"expected={expected_sha!r}"
            )
    except (TypeError, ValueError) as exc:
        errors.append(f"failed to compute canonical_sha256: {exc}")

    return len(errors) == 0, errors
