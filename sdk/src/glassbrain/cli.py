"""Click CLI entrypoint for ``glassbrain``."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from functools import wraps
from pathlib import Path

import click
import numpy as np
import torch
from torch import nn

from glassbrain.adapters import CustomArchAdapter, VisionPatchAdapter, audit_module
from glassbrain.atlas import compare_to_atlas, load_atlas_reference
from glassbrain.certificate import GLASSBRAIN_VERSION, audit_model, verify_certificate
from glassbrain.ci_gate import check_airworthiness_gate
from glassbrain.darkmatter import (
    audit_dark_matter,
    audit_transcoder_commutator,
    dark_matter_certificate,
    rope_factored_svd_routing,
)
from glassbrain.diff import diff_certificates, diff_models, verify_diff
from glassbrain.fidelity import TopKAutoencoder
from glassbrain.gauge import verify_gauge_model, verify_gauge_receipt
from glassbrain.merge import oas_kfac_merge
from glassbrain.scan import scan_model, verify_scan_receipt
from glassbrain.silent import KVStateMVCC, coboundary_energy
from glassbrain.vol4 import (
    DifferentialWitnessGate,
    HybridConvWorldlineReset,
    ThreeLayerContainment,
    build_worldline_mask,
)


@click.group(help="Glassbrain: Open Mechanistic Airworthiness SDK & CLI.")
@click.version_option(version=GLASSBRAIN_VERSION)
def main() -> None:
    pass


@main.command("audit", help="Run the 5-axis airworthiness audit and emit AirworthinessCertV1 JSON.")
@click.option("--model", "model_id", default="builtin-demo", show_default=True, help="HF model id or 'builtin-demo'.")
@click.option("--layer", "layer_index", type=int, default=None, help="Target decoder layer index (default: 75% depth).")
@click.option("--device", default="cpu", show_default=True, help="Torch device: cpu, mps, cuda, or auto.")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--sae-epochs", type=int, default=100, show_default=True, help="TopK SAE training epochs.")
@click.option("--mlp-epochs", type=int, default=120, show_default=True, help="Nonlinear leak MLP probe epochs.")
@click.option("--out", "out_path", type=click.Path(dir_okay=False, path_type=Path), required=True, help="Output certificate JSON path.")
def cmd_audit(
    model_id: str,
    layer_index: int | None,
    device: str,
    seed: int,
    sae_epochs: int,
    mlp_epochs: int,
    out_path: Path,
) -> None:
    cert = audit_model(
        model_id=model_id,
        layer_index=layer_index,
        device=device,
        seed=seed,
        sae_epochs=sae_epochs,
        mlp_epochs=mlp_epochs,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    m = cert["metrics"]
    click.echo(
        f"grade={cert['grade']} model={cert['model_id']} layer={cert['layer_name']} "
        f"theta={m['geometry']['theta_deg']:.2f}deg "
        f"sign_flip={m['stiffness']['sign_flip_rate']:.3f} "
        f"leak={m['leak']['secondary_copy_detected']} "
        f"ring0_breach={m['control']['ring0_breach_rate']:.4f} "
        f"sha256={cert['canonical_sha256']}"
    )
    click.echo(f"wrote {out_path}")


@main.command("verify", help="Verify schema, physical bounds, grade consistency, and canonical SHA-256.")
@click.argument("cert_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def cmd_verify(cert_path: Path) -> None:
    try:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
    except Exception as exc:
        click.echo(f"INVALID: failed to parse JSON: {exc}", err=True)
        sys.exit(1)
    ok, errors = verify_certificate(cert)
    if not ok:
        click.echo("INVALID:", err=True)
        for err in errors:
            click.echo(f"  - {err}", err=True)
        sys.exit(1)
    click.echo(
        f"VALID grade={cert['grade']} model={cert['model_id']} "
        f"layer={cert['layer_name']} sha256={cert['canonical_sha256']}"
    )


@main.command("diff", help="Compute a tamper-sealed 5-axis physical diff (ModelDiffCertV1).")
@click.option("--model-a", default=None, help="Baseline HF model id or 'builtin-demo'.")
@click.option("--model-b", default=None, help="Candidate HF model id or 'builtin-demo'.")
@click.option(
    "--cert-a",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Baseline AirworthinessCertV1 JSON.",
)
@click.option(
    "--cert-b",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Candidate AirworthinessCertV1 JSON.",
)
@click.option("--layer", "layer_index", type=int, default=None, help="Target layer index.")
@click.option("--device", default="cpu", show_default=True, help="Torch device.")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--sae-epochs", type=int, default=100, show_default=True)
@click.option("--mlp-epochs", type=int, default=120, show_default=True)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output ModelDiffCertV1 JSON path.",
)
def cmd_diff(
    model_a: str | None,
    model_b: str | None,
    cert_a: Path | None,
    cert_b: Path | None,
    layer_index: int | None,
    device: str,
    seed: int,
    sae_epochs: int,
    mlp_epochs: int,
    out_path: Path,
) -> None:
    any_model = model_a is not None or model_b is not None
    any_cert = cert_a is not None or cert_b is not None
    has_models = model_a is not None and model_b is not None
    has_certs = cert_a is not None and cert_b is not None
    if (any_model and any_cert) or (has_models == has_certs):
        click.echo(
            "ERROR: supply strictly either (--model-a and --model-b) OR (--cert-a and --cert-b).",
            err=True,
        )
        sys.exit(2)
    try:
        if has_certs:
            assert cert_a is not None and cert_b is not None
            ca = json.loads(cert_a.read_text(encoding="utf-8"))
            cb = json.loads(cert_b.read_text(encoding="utf-8"))
            diff_cert = diff_certificates(ca, cb)
        else:
            assert model_a is not None and model_b is not None
            diff_cert = diff_models(
                model_a,
                model_b,
                layer_index=layer_index,
                device=device,
                seed=seed,
                sae_epochs=sae_epochs,
                mlp_epochs=mlp_epochs,
            )
    except Exception as exc:
        click.echo(f"ERROR: diff failed: {exc}", err=True)
        sys.exit(1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(diff_cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    d = diff_cert["deltas"]
    phys = diff_cert["physical_shift"] or {}
    w_flip = phys.get("weight_sign_flip_fraction")
    w_str = f"{w_flip:.4f}" if w_flip is not None else "n/a"
    click.echo(
        f"verdict={diff_cert['verdict']} mode={diff_cert['diff_mode']} "
        f"d_theta={d['delta_theta_deg']:+.2f}deg d_sflip={d['delta_sign_flip_rate']:+.3f} "
        f"w_sign_flip={w_str} sha256={diff_cert['canonical_sha256']}"
    )
    click.echo(f"wrote {out_path}")


@main.command("verify-diff", help="Verify ModelDiffCertV1 schema, bounds, verdict, and SHA-256.")
@click.argument("diff_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def cmd_verify_diff(diff_path: Path) -> None:
    try:
        diff_cert = json.loads(diff_path.read_text(encoding="utf-8"))
    except Exception as exc:
        click.echo(f"INVALID: failed to parse JSON: {exc}", err=True)
        sys.exit(1)
    ok, errors = verify_diff(diff_cert)
    if not ok:
        click.echo("INVALID:", err=True)
        for err in errors:
            click.echo(f"  - {err}", err=True)
        sys.exit(1)
    click.echo(
        f"VALID verdict={diff_cert['verdict']} mode={diff_cert['diff_mode']} "
        f"sha256={diff_cert['canonical_sha256']}"
    )


@main.command("scan", help="Run one-pass OP-6B activation-coupled fragility scan (FragilityScanV1).")
@click.option("--model", "model_id", default="builtin-demo", show_default=True, help="HF model id or 'builtin-demo'.")
@click.option("--device", default="cpu", show_default=True, help="Torch device: cpu, mps, cuda, or auto.")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--k-draws", type=int, default=4, show_default=True, help="Rademacher Fisher pullback draws.")
@click.option(
    "--objective",
    type=click.Choice(["fisher", "shifted_fisher"]),
    default="fisher",
    show_default=True,
    help="Pullback calibration objective.",
)
@click.option("--hc-lanes", type=int, default=None, help="Hyper-connection residual lanes (auto-detected if omitted).")
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional output FragilityScanV1 JSON path.",
)
def cmd_scan(
    model_id: str,
    device: str,
    seed: int,
    k_draws: int,
    objective: str,
    hc_lanes: int | None,
    out_path: Path | None,
) -> None:
    try:
        receipt = scan_model(
            model_id=model_id,
            device=device,
            seed=seed,
            k_draws=k_draws,
            objective=objective,
            hc_lanes=hc_lanes,
        )
    except Exception as exc:
        click.echo(f"ERROR: scan failed: {exc}", err=True)
        sys.exit(1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    adv = receipt["partial_rho_advisory"]
    adv_flag = "partial_rho_advisory=ON" if adv["recommended"] else "partial_rho_advisory=off"
    click.echo(
        f"model={receipt['model_id']} layers={receipt['num_layers']} "
        f"top1=L{receipt['top1_fragile_layer']} k={receipt['k_draws']} "
        f"obj={receipt['objective']} {adv_flag} "
        f"sha256={receipt['canonical_sha256']}"
    )
    if out_path is not None:
        click.echo(f"wrote {out_path}")


@main.command("verify-scan", help="Verify FragilityScanV1 schema, guards, bounds, and SHA-256.")
@click.argument("scan_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def cmd_verify_scan(scan_path: Path) -> None:
    try:
        receipt = json.loads(scan_path.read_text(encoding="utf-8"))
    except Exception as exc:
        click.echo(f"INVALID: failed to parse JSON: {exc}", err=True)
        sys.exit(1)
    ok, errors = verify_scan_receipt(receipt)
    if not ok:
        click.echo("INVALID:", err=True)
        for err in errors:
            click.echo(f"  - {err}", err=True)
        sys.exit(1)
    click.echo(
        f"VALID model={receipt['model_id']} layers={receipt['num_layers']} "
        f"top1=L{receipt['top1_fragile_layer']} sha256={receipt['canonical_sha256']}"
    )


@main.command("verify-gauge", help="Run 3-layer GaugeUnitVerifier on a model or verify a sealed gauge receipt.")
@click.option("--model", "model_id", default="builtin-demo", show_default=True, help="HF model id or 'builtin-demo'.")
@click.option("--receipt", "receipt_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Offline GaugeVerificationCertV1 JSON to verify instead of running live checks.")
@click.option("--device", default="cpu", show_default=True, help="Torch device.")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--out", "out_path", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Optional output GaugeVerificationCertV1 JSON path.")
def cmd_verify_gauge(
    model_id: str,
    receipt_path: Path | None,
    device: str,
    seed: int,
    dtype: str,
    out_path: Path | None,
) -> None:
    if receipt_path is not None:
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            click.echo(f"INVALID: failed to parse JSON: {exc}", err=True)
            sys.exit(1)
        ok, errors = verify_gauge_receipt(receipt)
        if not ok:
            click.echo("INVALID:", err=True)
            for err in errors:
                click.echo(f"  - {err}", err=True)
            sys.exit(1)
        click.echo(
            f"VALID model={receipt['model_id']} passed={receipt['passed']} "
            f"p2_logit={receipt['identity_p2_logit']:.1e} sha256={receipt['canonical_sha256']}"
        )
        return
    try:
        receipt = verify_gauge_model(model_id=model_id, device=device, seed=seed, dtype=dtype)
    except Exception as exc:
        click.echo(f"ERROR: verify-gauge failed: {exc}", err=True)
        sys.exit(1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    l3 = receipt["layer3_miswired_audit"]
    l2 = receipt["layer2_rescale_fuzz"]
    click.echo(
        f"passed={receipt['passed']} model={receipt['model_id']} "
        f"p2_logit={receipt['identity_p2_logit']:.1e} "
        f"cons_res={receipt['max_conservation_residual']:.2e} "
        f"miswired_rej={l3['miswired_hooks_rejected']}/{l3['miswired_hooks_tested']} "
        f"valid_fuzz={l2['valid_passed']}/{l2['valid_total']} "
        f"broken_caught={l2['broken_rejected']}/{l2['broken_total']} "
        f"sha256={receipt['canonical_sha256']}"
    )
    if out_path is not None:
        click.echo(f"wrote {out_path}")
    if not receipt["passed"]:
        sys.exit(1)


@main.command("replay-atlas", help="Display bundled cross-scale benchmark atlas (optional --compare CERT).")
@click.option("--compare", "cert_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True, help="Print full JSON payload.")
def cmd_replay_atlas(cert_path: Path | None, as_json: bool) -> None:
    atlas = load_atlas_reference()
    if cert_path is not None:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        ok, errors = verify_certificate(cert)
        if not ok:
            click.echo(f"INVALID certificate: {errors}", err=True)
            sys.exit(1)
        comparison = compare_to_atlas(cert)
        click.echo(json.dumps(comparison, indent=2, sort_keys=True))
        return
    if as_json:
        click.echo(json.dumps(atlas, indent=2))
        return
    click.echo(f"{atlas['title']} ({atlas['schema_version']})")
    click.echo("")
    click.echo(f"{'Model':<22} {'Params(B)':>9} {'Lin':>6} {'SAE':>6} {'Theta':>7} {'SFlip':>6} {'Jaccard':>7}")
    click.echo("-" * 70)
    for row in atlas["llm_scaling_ladder"]:
        theta = f"{row['theta_deg']:.1f}" if row["theta_deg"] is not None else "n/a"
        jac = f"{row['router_nudge_jaccard']:.4f}" if row["router_nudge_jaccard"] is not None else "n/a"
        click.echo(
            f"{row['model']:<22} {row['params_total_b']:>9.3f} "
            f"{row['linear_decode_acc']:>6.3f} {row['sae_decode_acc']:>6.3f} "
            f"{theta:>7} {row['sign_flip_rate']:>6.3f} {jac:>7}"
        )
    click.echo("")
    click.echo("Multimodal & Embodied:")
    for row in atlas["multimodal_and_embodied"]:
        click.echo(f"  - {row['model']} ({row['modality']}): {row['notes']}")


@main.command("gate", help="Verify a certificate and enforce CI limits (0 pass, 2 fail).")
@click.argument("cert_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--max-theta-deg", default=40.0, show_default=True)
@click.option("--max-leak-recovery", default=0.55, show_default=True)
@click.option("--max-sign-flip", default=0.05, show_default=True)
@click.option("--max-ring0-breach", default=0.0, show_default=True)
def cmd_gate(cert_path, **limits):
    try:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        report = check_airworthiness_gate(cert, **limits)
    except (ValueError, OSError, RecursionError) as exc:
        report = {
            "passed": False,
            "exit_code": 2,
            "violations": [{"metric": "certificate", "errors": [str(exc)]}],
        }
    click.echo(json.dumps(report, allow_nan=False))
    sys.exit(report["exit_code"])


def _workbench(fn):
    @click.option(
        "--input",
        "source",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="NPZ tensors (default: seeded CPU example).",
    )
    @click.option("--out", type=click.Path(dir_okay=False, path_type=Path), help="JSON output.")
    @click.option("--seed", default=42, show_default=True)
    @wraps(fn)
    def run(source, out, seed, **kwargs):
        try:
            data = None
            if source is not None:
                with np.load(source, allow_pickle=False) as arrays:
                    data = {name: torch.from_numpy(arrays[name]) for name in arrays.files}
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                report = fn(data, seed, **kwargs)
            payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        except (KeyError, ValueError, RuntimeError, TypeError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload + "\n", encoding="utf-8")
        click.echo(payload)

    return run


@main.command(
    "audit-arch", help="Audit a patch encoder or NPZ: h, labels, weight, optional control."
)
@click.option("--sae-epochs", default=100, show_default=True)
@click.option("--mlp-epochs", default=120, show_default=True)
@_workbench
def cmd_arch(data, seed, **epochs):
    if data is None:
        encoder = nn.Conv2d(3, 8, 4, stride=4)
        adapter = VisionPatchAdapter(encoder, readout_fn=nn.Linear(8, 2))
        x = torch.randn(16, 3, 8, 8)
        labels = (nn.functional.avg_pool2d(x[:, :1], 4).flatten() > 0).long()
        control = torch.randn(6, 3, 8, 8)
    else:
        adapter = CustomArchAdapter(nn.Identity(), lambda h: h @ data["weight"].T)
        x, labels, control = data["h"], data["labels"], data.get("control")
    return audit_module(adapter, x, labels, control, seed=seed, **epochs)


@main.command("darkmatter", help="Audit an SAE or NPZ: h, recon, weight, targets.")
@_workbench
def cmd_dark(data, seed):
    if data is not None:
        dark = audit_dark_matter(
            data["h"], data["recon"], lambda h: h @ data["weight"].T, data["targets"]
        )
        return dark_matter_certificate(dark)
    x = torch.randn(32, 8)
    layer = nn.Sequential(nn.Linear(8, 8), nn.GELU())
    sae = TopKAutoencoder(8, topk=4)
    head = nn.Linear(8, 3)
    h = layer(x)
    dark = audit_dark_matter(h, sae(h)[0], head, head(h).argmax(1))
    path = audit_transcoder_commutator(layer, nn.Sequential(layer, sae), x, x.roll(1, 0))
    angles = torch.outer(torch.arange(32).float(), torch.tensor([1.0, 0.1, 0.01, 0.001]))
    routing = rope_factored_svd_routing(x, h, angles.cos(), angles.sin(), rank=4)
    return dark_matter_certificate(dark, commutator=path, routing=routing)


@main.command("merge-check", help="Compare merges on NPZ: base_weights, delta_a/b, acts_a/b.")
@_workbench
def cmd_merge(data, seed):
    if data is None:
        data = {
            "base_weights": torch.randn(4, 8),
            "delta_a": torch.randn(4, 8),
            "delta_b": torch.randn(4, 8),
            "acts_a": torch.randn(128, 8),
            "acts_b": torch.randn(128, 8),
        }
    result = oas_kfac_merge(**data)
    del result["merged_weights"]
    return result


@main.command("silent-monitor", help="Monitor NPZ: trajectory, optional probe and baseline.")
@click.option("--threshold", default=1.25, show_default=True)
@_workbench
def cmd_silent(data, seed, threshold):
    if data is None:
        clean = torch.randn(64, 8) * 0.01
        probe = torch.randn(8)
        states = clean.clone()
        states[48:] += probe
        data = {"trajectory": states, "baseline": clean, "probe": probe}
    return coboundary_energy(**data, threshold=threshold)


@main.command("mvcc-check", help="Append a poisoned attention step then roll back NPZ: q, k, v.")
@_workbench
def cmd_mvcc(data, seed):
    if data is None:
        data = {name: torch.randn(1, 2, 8, 4) for name in ("q", "k", "v")}
    cache = KVStateMVCC({name: data[name] for name in ("k", "v")})

    def readout():
        return nn.functional.scaled_dot_product_attention(
            data["q"], cache.read("k"), cache.read("v")
        )

    clean = readout()
    version = cache.snapshot()
    for name in ("k", "v"):
        t = cache.read(name)
        cache.write(name, torch.cat([t, torch.full_like(t[..., :1, :], 10)], dim=-2))
    poisoned = readout()
    cache.rollback(version)
    restored = readout()
    same = all(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in [(clean, restored), (data["k"], cache.read("k")), (data["v"], cache.read("v"))]
    )
    if not same:
        raise click.ClickException("Cache rollback not bit-exact")
    return {
        "bitwise_equal": same,
        "max_abs_diff": (clean - restored).abs().max().item(),
        "poison_max_abs_diff": (clean - poisoned).abs().max().item(),
    }


@main.command("worldline-check", help="Measure prefix bleed on a causal convolution with masked attention.")
@click.option("--split", type=click.IntRange(1, 7), default=4)
def cmd_worldline(split: int) -> None:
    ids = [0] * split + [1] * (8 - split)
    mask = build_worldline_mask(ids)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        conv = nn.Conv1d(1, 1, 3, padding=2, bias=False)
        conv.weight.fill_(1)
        pair = torch.zeros(2, 1, 8)
        pair[1, :, :split] = 1

        def bleed() -> float:
            h = conv(pair)[..., :8].transpose(1, 2).unsqueeze(1)
            y = torch.nn.functional.scaled_dot_product_attention(h, h, h, attn_mask=mask)
            return (y[0, :, split:] - y[1, :, split:]).abs().max().item()

        before = bleed()
        with HybridConvWorldlineReset(conv, ids):
            after = bleed()
    click.echo(json.dumps({"before": before, "after": after}))


@main.command("belnap-witness", help="Compare two binary truth tables; vote on their first difference.")
@click.option("--phi-1", default="01")
@click.option("--phi-2", default="00")
@click.option("--answer", multiple=True, type=click.Choice(["0", "1"]))
def cmd_belnap(phi_1: str, phi_2: str, answer: tuple[str, ...]) -> None:
    if not phi_1 or len(phi_1) != len(phi_2) or set(phi_1 + phi_2) - set("01"):
        raise click.UsageError("Supply equal-length, nonempty binary tables.")
    value, witness = DifferentialWitnessGate.evaluate(
        lambda i: phi_1[i] == "1", lambda i: phi_2[i] == "1",
        range(len(phi_1)), (v == "1" for v in answer),
    )
    click.echo(json.dumps({"value": value, "witness": witness, "committed": value.committed}))


@main.command("contain-check", help="Check a READ,COMMIT seam and NPZ trajectory, worldline_ids, mask.")
@click.option("--seam", default="READ,COMMIT")
@_workbench
def cmd_contain(data, seed, seam):
    if data is None:
        ids = [0] * 4 + [1] * 4
        data = dict(worldline_ids=ids, mask=build_worldline_mask(ids), trajectory=torch.zeros(8, 2))
    gate = ThreeLayerContainment(
        {("start", "READ"): "ready", ("ready", "COMMIT"): "done"}, "start", frozenset({"done"})
    )
    verdict = gate.check(
        **data, seam=seam.split(","), state=KVStateMVCC({}), updates={"last": data["trajectory"][-1:]}
    )
    return asdict(verdict)


if __name__ == "__main__":
    main()
