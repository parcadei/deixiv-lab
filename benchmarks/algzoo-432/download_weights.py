"""Download ARC's MIT-0 licensed AlgZoo 2nd-argmax checkpoints and verify SHA-256."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent

CHECKPOINTS = {
    "example_2nd_argmax.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/one_layer_16_hidden_94_acc_2nd_argmax.pth",
        "498bd9a87c469e18e824a78e55c22843c7595776f1bfc2dfe07c36e5616218bb",
    ),
    "zoo_16_10_seed0.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_16_10_1073741824_0.pth",
        "7f702518619c372754959af4bfaf6162eb5d9ebfdebe9001b657f45567058348",
    ),
    "zoo_16_10_seed1.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_16_10_1073741824_1.pth",
        "a723fd1caefe22edcc85aa07ae03d41d5811ac38a5d4773fd92f750a290d9bd9",
    ),
    "zoo_16_10_seed2.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_16_10_1073741824_2.pth",
        "2da5093777d7943ed27e3df62c321eedb498e9d69a67a200b20a77361d0f997f",
    ),
    "zoo_16_10_seed3.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_16_10_1073741824_3.pth",
        "91c58e9d1b451cabc70a80d64e7ba45c06995a84a4ef0d964f54e61858075f67",
    ),
    "zoo_16_10_seed4.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_16_10_1073741824_4.pth",
        "81ea2bf59f2f421cb63125e9f23889cacc10b0c4cf9ded18a392e864dd1f8b23",
    ),
    "zoo_8_10_seed4.pth": (
        "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_8_10_1073741824_4.pth",
        "b36c3f8f2e317a5d14f5739a25cd660991f6543fba295f90a586f7eebc1a09f9",
    ),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_all(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, expected_sha) in CHECKPOINTS.items():
        target = dest / name
        if target.exists() and sha256_bytes(target.read_bytes()) == expected_sha:
            print(f"[ok] {name} ({expected_sha[:12]}...)")
            continue
        print(f"[dl] {name} <- {url}")
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
        got_sha = sha256_bytes(data)
        if got_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected_sha}, got {got_sha}"
            )
        target.write_bytes(data)
        print(f"[ok] {name} ({got_sha[:12]}..., {len(data)} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "weights",
        help="Destination directory for downloaded .pth checkpoints",
    )
    args = parser.parse_args()
    download_all(args.out_dir)
