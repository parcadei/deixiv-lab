"""Built-in deterministic real PyTorch Transformer + Sparse TopK MoE benchmark model.

Requires zero network access and exercises all five mechanistic airworthiness axes on an
authentic causal decoder with self-attention, RMSNorm, SwiGLU experts, and TopK routing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseTopKMoE(nn.Module):
    """Real TopK-routed Mixture-of-Experts block using SwiGLU experts."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)])

    def router_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.router(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.zeros_like(x)
        for slot in range(self.top_k):
            e_idx = top_idx[..., slot]
            weight = top_vals[..., slot].unsqueeze(-1)
            for expert_id, expert in enumerate(self.experts):
                mask = e_idx == expert_id
                if mask.any():
                    out[mask] = out[mask] + weight[mask] * expert(x[mask])
        return out


class DemoDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.moe = SparseTopKMoE(d_model, d_ff, n_experts=n_experts, top_k=top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        seq_len = h.shape[1]
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=h.device, dtype=torch.bool),
            diagonal=1,
        )
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.moe(self.norm2(x))
        return x


class BuiltinDemoTransformer(nn.Module):
    """Compact deterministic Transformer + Sparse TopK MoE used by ``--model builtin-demo``."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 48,
        n_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList(
            [DemoDecoderBlock(d_model, n_heads, d_ff, n_experts, top_k) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_from_layer(self, hidden: torch.Tensor, start_layer: int) -> torch.Tensor:
        """Run remaining decoder layers starting after ``start_layer`` and return logits."""
        x = hidden
        for idx in range(start_layer + 1, self.n_layers):
            x = self.layers[idx](x)
        return self.lm_head(self.final_norm(x))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


def build_demo_model_and_suite(
    *,
    seed: int = 42,
    device: str = "cpu",
    n_per_class: int = 36,
    n_control: int = 24,
    seq_len: int = 10,
) -> tuple[BuiltinDemoTransformer, dict[str, torch.Tensor]]:
    """Create a deterministically initialized demo MoE Transformer and structured token suite."""
    # Seed on CPU before moving to target device so weights match across CPU/MPS/CUDA/x86_64.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = BuiltinDemoTransformer()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm1.weight") or name.endswith("norm2.weight"):
                param.fill_(1.0)
            else:
                std = 0.08 if "emb" not in name else 0.15
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * std)
        # Imprint a clean semantic contrast subspace onto positive/negative token families
        # plus an orthogonal secondary direction so audits measure authentic signal & geometry.
        pos_tok, neg_tok = 2, 3
        u_primary = torch.randn(model.d_model, generator=gen)
        u_primary = u_primary / u_primary.norm()
        u_secondary = torch.randn(model.d_model, generator=gen)
        u_secondary = u_secondary - torch.dot(u_secondary, u_primary) * u_primary
        u_secondary = u_secondary / u_secondary.norm()
        for tid in range(4, 16):
            model.tok_emb.weight[tid].add_(0.9 * u_primary + 0.65 * u_secondary)
        for tid in range(16, 28):
            model.tok_emb.weight[tid].add_(-0.9 * u_primary - 0.65 * u_secondary)
        # Rotate lm_head contrast slightly relative to u_primary to create realistic nonzero theta.
        u_ctrl = 0.35 * u_primary + 0.9367 * u_secondary
        u_ctrl = u_ctrl / u_ctrl.norm()
        model.lm_head.weight[pos_tok].copy_(1.5 * u_ctrl)
        model.lm_head.weight[neg_tok].copy_(-1.5 * u_ctrl)

    model.to(device=device)
    model.eval()

    # Deterministic structured sequences: class 1 tokens [4..15], class 0 tokens [16..27],
    # control tokens [28..63] representing unrelated tasks to preserve.
    pos_ids = torch.randint(4, 16, (n_per_class, seq_len), generator=gen, dtype=torch.long)
    neg_ids = torch.randint(16, 28, (n_per_class, seq_len), generator=gen, dtype=torch.long)
    # Give each prompt a shared prefix/suffix token so attention sees varied contexts.
    pos_ids[:, 0] = 1
    neg_ids[:, 0] = 1
    input_ids = torch.cat([pos_ids, neg_ids], dim=0).to(device=device)
    labels = torch.cat(
        [
            torch.ones(n_per_class, dtype=torch.long),
            torch.zeros(n_per_class, dtype=torch.long),
        ],
        dim=0,
    ).to(device=device)
    control_ids = torch.randint(28, 64, (n_control, seq_len), generator=gen, dtype=torch.long)
    control_ids[:, 0] = 1
    control_ids = control_ids.to(device=device)

    suite = {
        "input_ids": input_ids,
        "labels": labels,
        "control_ids": control_ids,
        "pos_token_id": torch.tensor(2, dtype=torch.long),
        "neg_token_id": torch.tensor(3, dtype=torch.long),
    }
    return model, suite
