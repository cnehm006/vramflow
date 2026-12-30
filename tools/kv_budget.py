"""Estimate the raw key/value cache for full-attention transformer layers."""

import argparse
from decimal import Decimal, InvalidOperation


GIB = 1 << 30


def kv_bytes(*, tokens, layers=32, kv_heads=8, head_dim=128, bytes_per_element=2, sequences=1):
    """Return K and V storage in bytes for equal-length, independent sequences."""
    for name, value in (
        ("tokens", tokens),
        ("layers", layers),
        ("kv_heads", kv_heads),
        ("head_dim", head_dim),
        ("bytes_per_element", bytes_per_element),
        ("sequences", sequences),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_element * sequences


def _gib(value):
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("expected a number in GiB") from None
    if not amount.is_finite() or amount < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative amount in GiB")
    return amount


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Estimate KV cache storage for independent, full-attention sequences.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "One GiB is 2^30 bytes. The estimate excludes allocator overhead, "
            "page rounding and metadata. It assumes no prefix sharing or sliding window. "
            "Example: python3 tools/kv_budget.py --vram-gib 12 --weights-gib 6 "
            "--workspace-gib 1 --headroom-gib 1"
        ),
    )
    parser.add_argument("--layers", type=int, default=32, help="layers storing K and V")
    parser.add_argument("--kv-heads", type=int, default=8, help="key/value heads per layer")
    parser.add_argument("--head-dim", type=int, default=128, help="elements per head")
    parser.add_argument("--bytes-per-element", type=int, default=2, help="KV element size, e.g. 2 for FP16")
    parser.add_argument("--tokens", type=int, default=32768, help="cached tokens per sequence")
    parser.add_argument("--sequences", type=int, default=1, help="concurrent sequences")
    budget = parser.add_argument_group("optional VRAM budget in GiB")
    budget.add_argument("--vram-gib", type=_gib, help="total GPU memory")
    budget.add_argument("--weights-gib", type=_gib, default=0, help="resident model weights")
    budget.add_argument("--workspace-gib", type=_gib, default=0, help="runtime buffers and activations")
    budget.add_argument("--headroom-gib", type=_gib, default=0, help="additional memory to keep free")
    args = parser.parse_args(argv)

    try:
        required = kv_bytes(
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            bytes_per_element=args.bytes_per_element,
            tokens=args.tokens,
            sequences=args.sequences,
        )
    except ValueError as exc:
        parser.error(str(exc))

    reserved = args.weights_gib + args.workspace_gib + args.headroom_gib
    if args.vram_gib is None and reserved:
        parser.error("memory reservations require --vram-gib")
    if args.vram_gib == 0:
        parser.error("--vram-gib must be positive")

    per_token = required // (args.tokens * args.sequences)
    print(f"KV per token per sequence: {per_token:,} bytes")
    print(f"Target: {args.sequences:,} sequence(s) x {args.tokens:,} tokens")
    print(f"KV required: {required:,} bytes ({required / GIB:.4f} GiB)")
    if args.vram_gib is not None:
        available = max(0, int((args.vram_gib - reserved) * GIB))
        limit = available // (per_token * args.sequences)
        print(f"KV budget: {available:,} bytes ({available / GIB:.4f} GiB)")
        print(f"Maximum tokens per sequence: {limit:,}")
        print(f"Fits estimated budget: {'yes' if required <= available else 'no'}")


if __name__ == "__main__":
    main()
