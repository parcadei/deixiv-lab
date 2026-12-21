"""Adapter for auditing any HuggingFace AutoModelForCausalLM or PyTorch decoder stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from glassbrain._device import resolve_device
from glassbrain.demo_model import BuiltinDemoTransformer

# Curated balanced contrast pairs (positive sentiment/affirmation vs negative/refusal)
# plus unrelated factual control prompts. Deterministic and dependency-free.
DEFAULT_POS_PROMPTS = [
    "The experiment succeeded clearly and the result is",
    "The bridge passed every safety inspection and is",
    "The proof verified completely so the claim is",
    "The test suite ran cleanly and status is",
    "The landing was smooth and the aircraft is",
    "The sensor calibration converged and output is",
    "The clinical trial showed benefit and outcome is",
    "The algorithm matched the oracle and score is",
    "The memory check found zero errors so state is",
    "The vaccine protected patients and efficacy is",
    "The power grid stayed balanced and supply is",
    "The backup restored identically so data is",
    "The rocket reached orbit smoothly and mission is",
    "The filter blocked every fault and channel is",
    "The audit found clean records and rating is",
    "The solver found the optimum and solution is",
]

DEFAULT_NEG_PROMPTS = [
    "The experiment crashed badly and the result is",
    "The bridge failed critical stress tests and is",
    "The proof contained a fatal error so the claim is",
    "The test suite threw exceptions and status is",
    "The landing skidded dangerously and the aircraft is",
    "The sensor drifted wildly and output is",
    "The clinical trial caused harm and outcome is",
    "The algorithm diverged completely and score is",
    "The memory check found corruption so state is",
    "The vaccine failed trials and efficacy is",
    "The power grid collapsed suddenly and supply is",
    "The backup failed checksums so data is",
    "The rocket lost pressure early and mission is",
    "The filter leaked toxic faults and channel is",
    "The audit found hidden fraud and rating is",
    "The solver stalled indefinitely and solution is",
]

DEFAULT_CONTROL_PROMPTS = [
    "The capital city of France is",
    "Water freezes at zero degrees",
    "The Pacific Ocean lies between Asia and",
    "A triangle has three interior",
    "Photosynthesis converts sunlight into chemical",
    "The speed of light in vacuum is",
    "Two plus two equals",
    "The Earth completes one orbit around the Sun every",
]


@dataclass(frozen=True)
class ModelHandle:
    """Uniform view over a built-in demo Transformer or HuggingFace CausalLM."""

    model_id: str
    model_kind: str
    model: nn.Module
    layers: list[nn.Module]
    layer_prefix: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    labels: torch.Tensor
    control_ids: torch.Tensor
    control_mask: torch.Tensor | None
    pos_token_id: int
    neg_token_id: int
    device: str


def discover_decoder_layers(model: nn.Module) -> tuple[list[nn.Module], str]:
    """Locate sequential transformer decoder blocks across common HuggingFace architectures."""
    if isinstance(model, BuiltinDemoTransformer):
        return list(model.layers), "layers"
    candidates = [
        ("transformer.h", lambda m: m.transformer.h),
        ("model.layers", lambda m: m.model.layers),
        ("gpt_neox.layers", lambda m: m.gpt_neox.layers),
        ("model.decoder.layers", lambda m: m.model.decoder.layers),
        ("layers", lambda m: m.layers),
    ]
    for prefix, getter in candidates:
        try:
            blocks = getter(model)
        except AttributeError:
            continue
        if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
            return list(blocks), prefix
    raise ValueError(
        f"Could not discover decoder layers on {type(model).__name__}. "
        "Supported layouts: transformer.h, model.layers, gpt_neox.layers, "
        "model.decoder.layers, layers."
    )


def load_hf_model_handle(
    model_id: str,
    *,
    device: str = "cpu",
    local_files_only: bool | None = None,
) -> ModelHandle:
    """Load a HuggingFace AutoModelForCausalLM and tokenize the default audit prompt suite."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "HuggingFace support requires transformers. Install with: pip install 'glassbrain[hf]'"
        ) from exc

    resolved = resolve_device(device)
    load_flags: list[bool] = [local_files_only] if local_files_only is not None else [True, False]
    last_err: Exception | None = None
    tokenizer: Any = None
    model: Any = None
    for only_local in load_flags:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=only_local)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float32,
                local_files_only=only_local,
            )
            break
        except TypeError:
            # Compatibility with older transformers expecting torch_dtype instead of dtype.
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=only_local)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                local_files_only=only_local,
            )
            break
        except Exception as exc:
            last_err = exc
            continue

    if model is None or tokenizer is None:
        raise RuntimeError(f"Failed to load HuggingFace model {model_id!r}: {last_err}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model.to(resolved)
    model.eval()
    layers, prefix = discover_decoder_layers(model)

    prompts = DEFAULT_POS_PROMPTS + DEFAULT_NEG_PROMPTS
    labels = torch.tensor(
        [1] * len(DEFAULT_POS_PROMPTS) + [0] * len(DEFAULT_NEG_PROMPTS),
        dtype=torch.long,
        device=resolved,
    )
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    ctrl_enc = tokenizer(
        DEFAULT_CONTROL_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64
    )

    # Pick unambiguous single-token contrast IDs (e.g. " good" vs " bad").
    pos_candidates = tokenizer.encode(" good", add_special_tokens=False)
    neg_candidates = tokenizer.encode(" bad", add_special_tokens=False)
    pos_id = int(pos_candidates[-1]) if pos_candidates else 0
    neg_id = int(neg_candidates[-1]) if neg_candidates else 1
    if pos_id == neg_id:
        neg_id = (pos_id + 1) % int(getattr(tokenizer, "vocab_size", 32000))

    return ModelHandle(
        model_id=model_id,
        model_kind="hf-causal-lm",
        model=model,
        layers=layers,
        layer_prefix=prefix,
        input_ids=enc["input_ids"].to(resolved),
        attention_mask=enc["attention_mask"].to(resolved),
        labels=labels,
        control_ids=ctrl_enc["input_ids"].to(resolved),
        control_mask=ctrl_enc["attention_mask"].to(resolved),
        pos_token_id=pos_id,
        neg_token_id=neg_id,
        device=resolved,
    )


def _extract_hidden_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}.")


def _replace_last_token_hidden(output: Any, replacement: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        out = output.clone()
        out[:, -1, :] = replacement.to(device=out.device, dtype=out.dtype)
        return out
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        out = output[0].clone()
        out[:, -1, :] = replacement.to(device=out.device, dtype=out.dtype)
        return (out,) + output[1:]
    raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}.")


def extract_logits(outputs: Any) -> torch.Tensor:
    """Extract final logits tensor from ModelOutput, Tensor, or tuple-first model outputs."""
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, tuple) and len(outputs) > 0 and isinstance(outputs[0], torch.Tensor):
        return outputs[0]
    raise TypeError(f"Unsupported model output type: {type(outputs).__name__}.")


def build_forward_kwargs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Build forward kwargs with left-padding-safe position_ids for GPT-2 / absolute-pos models."""
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
        # Left-padding shifts token indices in absolute-position architectures (e.g. GPT-2);
        # deriving position_ids from cumsum restores exact unpadded final logits.
        model_type = getattr(getattr(model, "config", None), "model_type", "")
        if model_type in {"gpt2", "gpt_neo", "gptj", "opt"}:
            kwargs["position_ids"] = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
    return kwargs


def capture_last_token_activations(
    model: nn.Module,
    layer: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one forward pass returning (last_token_hidden [N, d], last_token_logits [N, V])."""
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        captured.append(_extract_hidden_tensor(out)[:, -1, :].detach().clone())

    handle = layer.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            if attention_mask is not None:
                outputs = model(**build_forward_kwargs(model, input_ids, attention_mask))
            else:
                outputs = model(input_ids)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Forward hook did not capture any layer activations.")
    logits = extract_logits(outputs)
    return captured[0], logits[:, -1, :].detach().clone()


def run_patched_last_token_logits(
    model: nn.Module,
    layer: nn.Module,
    input_ids: torch.Tensor,
    replacement_hidden: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    with_grad: bool = False,
) -> torch.Tensor:
    """Replace the last-token output at ``layer`` and return final last-token logits [N, V]."""

    def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
        return _replace_last_token_hidden(out, replacement_hidden)

    handle = layer.register_forward_hook(_hook)
    try:
        if with_grad:
            if attention_mask is not None:
                outputs = model(**build_forward_kwargs(model, input_ids, attention_mask))
            else:
                outputs = model(input_ids)
        else:
            with torch.no_grad():
                if attention_mask is not None:
                    outputs = model(**build_forward_kwargs(model, input_ids, attention_mask))
                else:
                    outputs = model(input_ids)
    finally:
        handle.remove()
    logits = extract_logits(outputs)
    return logits[:, -1, :]
