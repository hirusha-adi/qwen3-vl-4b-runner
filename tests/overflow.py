"""Compare an offloading worker with an otherwise identical pre-sized worker."""

import argparse
import json
from pathlib import Path
import tempfile
import time

from stdio import ROOT, Worker, check, schema, verify
from vision import newspaper_fixture

BASE = 192
LIMIT = 640
PROSE = (ROOT / "tests/prompts/prose.txt").read_text()
CODE = (ROOT / "tests/prompts/fibonacci.txt").read_text()


def signature(reply):
    return reply["text"], reply["input_tokens"], reply["output_tokens"]


def pressure_check(binary):
    # Reserve enough rows to displace the predictor even on an idle GPU.
    # Compare the long prompt against ordinary decoding, then use the
    # restored predictor on the exact same short input as before the loan.
    long_prompt = CODE.replace("\n7 ", "\n" + "7 " * 1152 + "7 ", 1)
    with Worker("-c", "1024", "--reserve", "320", binary=binary) as plain:
        reference = verify(plain.generate("ref", long_prompt, max_tokens=257), "length")
        check(reference["input_tokens"] == 2816, reference)
    with tempfile.NamedTemporaryFile() as log:
        with Worker("--fast", "--kv-offload", binary=binary, stderr=log) as worker:
            before = verify(worker.generate("before", CODE, max_tokens=129), "length")
            for trial in range(2):
                answer = verify(worker.generate(trial, long_prompt, max_tokens=257), "length")
                check(signature(answer) == signature(reference), "Predictor loan changed output")
            check("Using predictor storage" in Path(log.name).read_text(), "Expected predictor loan")
            after = verify(worker.generate("after", CODE, max_tokens=129), "length")
            check(signature(before) == signature(after), "Wrong answer after restoring the predictor")
    print("PASS predictor storage reuse at 3072 rows and recovery", flush=True)


def exercise(worker, build, skip_vision):
    def short(request_id):
        reply = verify(worker.generate(request_id, PROSE, max_tokens=24), "length")
        check(reply["input_tokens"] + 23 <= BASE and reply["output_tokens"] == 24, reply)
        return signature(reply)

    initial = short("initial")
    results = {"short": initial}

    # The prompt fits on its own. Continue past the original KV boundary.
    reply = verify(worker.generate("decode", PROSE, max_tokens=257), "length")
    check(reply["input_tokens"] < BASE and reply["output_tokens"] == 257, reply)
    check(reply["text"].startswith(initial[0]), reply)
    results["decode"] = signature(reply)

    if not skip_vision:
        def read_image(request_id, count):
            return worker.generate(request_id, "Read the main headline. Preserve its original capitalization.",
                                   image=newspaper_fixture(build), max_tokens=count,
                                   json_schema=schema({"headline": {"type": "string"}}))

        reply = verify(read_image("image", 64), "stop")
        check(reply["input_tokens"] > BASE and reply["timing"]["image_ms"] > 0, reply)
        check(json.loads(reply["text"]) == {"headline": "A Powdery Surface Is Closely Explored"}, reply)
        results["image"] = signature(reply)
        # Reserve exactly one row too many once the visual tokens are included.
        verify(read_image("over-image", LIMIT - reply["input_tokens"] + 2), "error")

    # The 512-token prompt crosses the boundary during prefill. Only the
    # first 128 output tokens need KV slots, so 129 outputs fit exactly.
    reply = verify(worker.generate("prefill", CODE, max_tokens=129), "length")
    check(reply["input_tokens"] == 512 and reply["output_tokens"] == 129, reply)
    results["prefill"] = signature(reply)
    # Reuse the allocation and captured graphs at the same capacity, with a
    # different prompt length and a different position for the first output.
    replay = worker.generate("replay", PROSE, max_tokens=LIMIT - initial[1] + 1)
    check(replay["finish_reason"] in ("stop", "length"), replay)
    check(replay["text"].startswith(results["decode"][0]), replay)
    results["replay"] = signature(replay)
    verify(worker.generate("over-limit", CODE, max_tokens=130), "error")
    check(short("after-limit") == initial, "State leaked after hitting the hard limit")
    return results


def run(build, fast, skip_vision):
    options = ["--batch", "64", "--reserve", "320"]
    if fast:
        options.append("--fast")
    binary = build / "bin/qvl"
    # Never keep two workers on the same GPU at once.
    with Worker("-c", str(LIMIT), "--ctx-limit", str(LIMIT), *options, binary=binary) as worker:
        expected = exercise(worker, build, skip_vision)
    with Worker("-c", str(BASE), "--ctx-limit", str(LIMIT), "--kv-offload",
                *options, binary=binary) as worker:
        actual = exercise(worker, build, skip_vision)
        for task, output in expected.items():
            check(actual[task] == output, f"KV offload changed the {task} result")
        worker.submit("cancel", "List the first 1000 integers, one per line.",
                      max_tokens=600, temperature=0.75, seed=42)
        time.sleep(0.2)
        worker.cancel("cancel")
        verify(worker.read(), "cancelled")
        reply = verify(worker.generate("recovered", PROSE, max_tokens=24), "length")
        check(signature(reply) == expected["short"], "State leaked after cancellation")
    print("PASS FP16 KV offload parity, hard limits and recovery", flush=True)
    if fast:
        pressure_check(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()
    run(args.build.resolve(), args.fast, args.skip_vision)
