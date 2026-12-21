"""Compare one vocabulary row of raw little-endian float32 logits per file."""

import argparse
from array import array
import heapq
import json
import math
from pathlib import Path
import sys


def read_logits(path):
    data = path.read_bytes()
    if not data or len(data) % 4:
        raise ValueError(f"{path} must contain complete float32 values")
    values = array("f", data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path} contains NaN or infinity")
    return values


def compare(ref, actual):
    if len(ref) != len(actual):
        raise ValueError(f"Vocabulary size mismatch ({len(ref)} versus {len(actual)})")
    ref_top = heapq.nlargest(5, range(len(ref)), key=ref.__getitem__)
    actual_top = heapq.nlargest(5, range(len(actual)), key=actual.__getitem__)
    dot = math.fsum(x * y for x, y in zip(ref, actual))
    norm = math.sqrt(math.fsum(x * x for x in ref) * math.fsum(y * y for y in actual))
    cosine = max(-1.0, min(1.0, dot / norm)) if norm else None

    # Subtract each maximum before exponentiation. Keep the log ratio in logit space.
    r, a = ref[ref_top[0]], actual[actual_top[0]]
    zr = math.fsum(math.exp(x - r) for x in ref)
    za = math.fsum(math.exp(y - a) for y in actual)
    diff = math.fsum(math.exp(x - r) * ((x - r) - (y - a)) for x, y in zip(ref, actual))
    kl = diff / zr + math.log(za / zr)
    return {
        "vocab": len(ref),
        "cosine": cosine,
        "kl_ref_actual": max(0.0, kl),
        "ref_top1": ref_top[0],
        "actual_top1": actual_top[0],
        "top1_match": ref_top[0] == actual_top[0],
        "ref_top5": ref_top,
        "actual_top5": actual_top,
        "top5_overlap": len(set(ref_top) & set(actual_top)),
        "ref_top1_in_actual_top5": ref_top[0] in actual_top,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(read_logits(args.reference), read_logits(args.actual)), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))
